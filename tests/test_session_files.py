"""Behavioral tests for disabled-OV isolated, coherent lazy session files."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import pathlib
import stat
import tempfile
import threading
import types
import unittest
from typing import Any
from unittest import mock

import selection
import session_files


class TestSessionFiles(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hcc_t3_")
        self.addCleanup(self._tmp.cleanup)
        self.home_a = os.path.join(self._tmp.name, "home_a")
        self.home_b = os.path.join(self._tmp.name, "home_b")
        os.makedirs(self.home_a, mode=0o700, exist_ok=True)
        os.makedirs(self.home_b, mode=0o700, exist_ok=True)

    def _session_dir(self, home: str, sid: str) -> pathlib.Path:
        return pathlib.Path(home) / "context-compiler" / "sessions" / sid

    def test_lazy_resume_and_level_combinations(self) -> None:
        """Write only L1, verify exact filenames, reload without raw history, exercise all subsets and shrinking."""
        scope: session_files.Scope = (self.home_a, "local:1000:a", "sess_lazy_01")
        sdir = self._session_dir(self.home_a, "sess_lazy_01")

        # Write ONLY L1 -> assert names == {'l1'} (no l0, no l2, no 4th marker file!)
        unique_fact = "src/auth/session.py / PASS:A / 未再検証:B / UNIQUE_WORK_FACT_9182"
        session_files.save(scope, {"l1": unique_fact})
        self.assertTrue(sdir.is_dir())
        names = {p.name for p in sdir.iterdir()}
        self.assertEqual(names, {"l1"})

        # Check owner-only permissions (0700 dirs, 0600 files)
        self.assertEqual(stat.S_IMODE(sdir.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE((sdir / "l1").stat().st_mode), 0o600)

        # Fresh reload recovers unique work fact without raw history
        reloaded = session_files.load(scope)
        self.assertEqual(reloaded, {"l1": unique_fact})
        hints = session_files.levels_to_hints(reloaded, scope_id="sess_lazy_01")
        self.assertEqual(len(hints), 1)
        self.assertEqual(hints[0].level, "l1")
        self.assertFalse(hints[0].verified)
        self.assertIn("UNIQUE_WORK_FACT_9182", hints[0].text)

        # Exercise every singleton, sparse, and full set, plus shrinking to fewer levels
        combos: list[dict[str, str]] = [
            {"l0": "auth / 未解決あり"},
            {"l2": "auth / B:期限切れ401想定→200"},
            {"l0": "auth / 未解決あり", "l2": "auth / B:詳細"},
            {"l0": "auth / 未解決あり", "l1": "auth / 未再検証:B"},
            {"l1": "auth / 未再検証:B", "l2": "auth / B:詳細2"},
            {"l0": "auth / 未解決あり", "l1": "auth / 未再検証:B", "l2": "auth / B:詳細3"},
            {"l1": "auth / 縮小後L1のみ"},
        ]
        for expected in combos:
            with self.subTest(keys=sorted(expected.keys())):
                session_files.save(scope, expected)
                self.assertEqual({p.name for p in sdir.iterdir()}, set(expected.keys()))
                self.assertEqual(session_files.load(scope), expected)

        # Same session_id in different homes, different principals, and different sessions are isolated
        scope_other_home: session_files.Scope = (self.home_b, "local:1000:a", "sess_lazy_01")
        scope_other_user: session_files.Scope = (self.home_a, "user:other_99", "sess_lazy_01")
        scope_other_sess: session_files.Scope = (self.home_a, "local:1000:a", "sess_lazy_02")
        self.assertEqual(session_files.load(scope_other_home), {})
        self.assertEqual(session_files.load(scope_other_user), {})
        self.assertEqual(session_files.load(scope_other_sess), {})

        # Saving another session does not touch sess_lazy_01
        session_files.save(scope_other_sess, {"l0": "other_session_fact"})
        self.assertEqual(session_files.load(scope), {"l1": "auth / 縮小後L1のみ"})
        self.assertEqual(session_files.load(scope_other_sess), {"l0": "other_session_fact"})

    def test_interrupted_generation_and_corruption_handling(self) -> None:
        """Interrupt before/after every replace and unlink; verify coherent old/new/{} and reject torn/corrupt sets."""
        scope: session_files.Scope = (self.home_a, "user:alice", "sess_torn_01")
        sdir = self._session_dir(self.home_a, "sess_torn_01")

        transitions = [
            ({"l0": "old0", "l1": "old1"}, {"l1": "new1", "l2": "new2"}),
            ({"l0": "old0", "l1": "old1"}, {"l1": "new1_shrunk"}),
            ({"l0": "old0"}, {"l1": "new1_disjoint"}),
            ({"l0": "old0", "l1": "old1"}, {"l0": "new0", "l1": "new1"}),
        ]

        for old_complete, new_complete in transitions:
            # Test failing before and after each os.replace and os.unlink call
            for fail_op in ("replace", "unlink"):
                for target_call in (1, 2, 3):
                    session_files.save(scope, old_complete)
                    self.assertEqual(session_files.load(scope), old_complete)

                    real_replace = os.replace
                    real_unlink = os.unlink
                    counts = {"replace": 0, "unlink": 0}

                    def wrapped_replace(*args: Any, **kwargs: Any) -> None:
                        counts["replace"] += 1
                        if fail_op == "replace" and counts["replace"] == target_call:
                            raise OSError("injected replace crash")
                        real_replace(*args, **kwargs)

                    def wrapped_unlink(*args: Any, **kwargs: Any) -> None:
                        counts["unlink"] += 1
                        if fail_op == "unlink" and counts["unlink"] == target_call:
                            raise OSError("injected unlink crash")
                        real_unlink(*args, **kwargs)

                    with mock.patch("os.replace", side_effect=wrapped_replace), mock.patch(
                        "os.unlink", side_effect=wrapped_unlink
                    ):
                        try:
                            session_files.save(scope, new_complete)
                        except OSError:
                            pass

                    # No surviving temporary files on handled failures
                    surviving_temps = [p.name for p in sdir.iterdir() if p.name not in ("l0", "l1", "l2")]
                    self.assertEqual(surviving_temps, [])

                    restored = session_files.load(scope)
                    self.assertIn(restored, (old_complete, new_complete, {}))

            # Clean completion MUST restore new_complete
            session_files.save(scope, new_complete)
            self.assertEqual(session_files.load(scope), new_complete)

        # Torn multi-level generation MUST NOT masquerade as a singleton
        session_files.save(scope, {"l1": "multi_l1", "l2": "multi_l2"})
        (sdir / "l2").unlink()
        self.assertEqual(session_files.load(scope), {})

        # Mixed same-count sets (l0 from gen A, l1 from gen B) -> rejected
        scope_b: session_files.Scope = (self.home_a, "user:alice", "sess_mixed_b")
        session_files.save(scope, {"l0": "genA_0", "l1": "genA_1"})
        session_files.save(scope_b, {"l0": "genB_0", "l1": "genB_1"})
        sdir_b = self._session_dir(self.home_a, "sess_mixed_b")
        # Copy l1 from another generation into scope (even with same scope by saving a second gen)
        raw_l0 = (sdir / "l0").read_text(encoding="utf-8")
        session_files.save(scope, {"l0": "gen2_0", "l1": "gen2_1"})
        (sdir / "l0").write_text(raw_l0, encoding="utf-8")
        self.assertEqual(session_files.load(scope), {})

        # Truncated file -> rejected
        session_files.save(scope, {"l1": "full_valid_body_text"})
        raw_valid = (sdir / "l1").read_text(encoding="utf-8")
        (sdir / "l1").write_text(raw_valid[: len(raw_valid) // 2], encoding="utf-8")
        self.assertEqual(session_files.load(scope), {})

        # Swapped level file (l1 bytes copied to l0) -> rejected
        session_files.save(scope, {"l1": "valid_l1_only"})
        raw_l1 = (sdir / "l1").read_text(encoding="utf-8")
        (sdir / "l0").write_text(raw_l1, encoding="utf-8")
        os.chmod(sdir / "l0", 0o600)
        (sdir / "l1").unlink()
        self.assertEqual(session_files.load(scope), {})

    def test_security_unsafe_ids_symlinks_modes_no_write_unchanged_and_fallback(self) -> None:
        """Reject unsafe IDs, symlinks, permissive modes; skip write when unchanged; fallback to current input."""
        for bad_id in ("", ".", "..", "../escape", "a/b", "a\\b", ".hidden", "bad\x00id"):
            bad_scope: session_files.Scope = (self.home_a, "user:alice", bad_id)
            session_files.save(bad_scope, {"l1": "fact"})
            self.assertEqual(session_files.load(bad_scope), {})

        # Symlink target rejected on read and write (inside valid 0700 parent dirs)
        outside_file = pathlib.Path(self._tmp.name) / "outside_secret.txt"
        outside_file.write_text("DO_NOT_TOUCH", encoding="utf-8")
        sdir_sym = self._session_dir(self.home_a, "sess_sym")
        for d in (
            pathlib.Path(self.home_a) / "context-compiler",
            pathlib.Path(self.home_a) / "context-compiler" / "sessions",
            sdir_sym,
        ):
            d.mkdir(mode=0o700, exist_ok=True)
            os.chmod(d, 0o700)
        os.symlink(str(outside_file), str(sdir_sym / "l1"))
        sym_scope: session_files.Scope = (self.home_a, "user:alice", "sess_sym")
        self.assertEqual(session_files.load(sym_scope), {})
        session_files.save(sym_scope, {"l1": "attempted_overwrite"})
        self.assertEqual(outside_file.read_text(encoding="utf-8"), "DO_NOT_TOUCH")

        # Permissive parent directory (0755) rejected on save/load
        bad_dir = pathlib.Path(self.home_b) / "context-compiler"
        bad_dir.mkdir(mode=0o755, exist_ok=True)
        os.chmod(bad_dir, 0o755)
        session_files.save((self.home_b, "user:alice", "sess_bad_dir"), {"l1": "nope"})
        self.assertFalse((bad_dir / "sessions" / "sess_bad_dir" / "l1").exists())

        # Permissive file mode (0644) rejected on read
        scope_perm: session_files.Scope = (self.home_a, "user:alice", "sess_perm")
        session_files.save(scope_perm, {"l1": "good_fact"})
        os.chmod(self._session_dir(self.home_a, "sess_perm") / "l1", 0o644)
        self.assertEqual(session_files.load(scope_perm), {})

        # No write on unchanged state
        scope_nc: session_files.Scope = (self.home_a, "user:alice", "sess_unchanged")
        session_files.save(scope_nc, {"l1": "stable_fact"})
        with mock.patch("os.replace", side_effect=AssertionError("should not rewrite unchanged state")):
            session_files.save(scope_nc, {"l1": "stable_fact"})

        # Open/write failure still allows selection from current input without surviving temps
        rows = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "src/auth/session.py を確認。公開は保留。"},
            {"role": "user", "content": "次どうする？"},
        ]
        with mock.patch("os.open", side_effect=PermissionError("disk blocked")):
            loaded = session_files.load(scope_nc)
            self.assertEqual(loaded, {})
            session_files.save(scope_nc, {"l1": "new_fact_blocked"})
        sel, _ = selection.project(rows, window=4000, hints=session_files.levels_to_hints(loaded))
        eff = rows if sel is None else sel
        self.assertIn("公開は保留", "\n".join(str(r.get("content", "")) for r in eff))

        # Simultaneous readers while writer updates see only coherent states
        scope_conc: session_files.Scope = (self.home_a, "user:alice", "sess_conc")
        state_a = {"l0": "A0", "l1": "A1"}
        state_b = {"l1": "B1", "l2": "B2"}
        session_files.save(scope_conc, state_a)
        seen: list[dict[str, str]] = []
        stop = threading.Event()

        def reader() -> None:
            while not stop.is_set():
                seen.append(session_files.load(scope_conc))

        t = threading.Thread(target=reader)
        t.start()
        try:
            for i in range(12):
                session_files.save(scope_conc, state_b if i % 2 == 0 else state_a)
        finally:
            stop.set()
            t.join(timeout=5.0)
        for obs in seen:
            self.assertIn(obs, (state_a, state_b, {}))

    def test_ownership_resolution_and_no_identity_in_diagnostics(self) -> None:
        """Use bound_session_env without ambient fallback; check messaging surface, user switch, unbound callback."""
        from gateway import session_context

        # Ambient os.environ HERMES_SESSION_USER_ID MUST NOT be trusted on messaging surfaces!
        with mock.patch.dict(os.environ, {"HERMES_SESSION_USER_ID": "ambient_spoof", "HERMES_PLATFORM": "slack"}):
            scope_amb, had_bound = session_files.resolve_scope(
                hermes_home=self.home_a, session_id="sess_msg_01", platform="slack"
            )
            self.assertIsNone(scope_amb)
            self.assertFalse(had_bound)

        # Bound session user ID on messaging surface -> valid isolated scope; user switch changes scope
        tok1 = session_context.set_session_vars(
            platform="slack", user_id="SECRET_USER_ALPHA"
        )
        try:
            s1, had1 = session_files.resolve_scope(
                hermes_home=self.home_a, session_id="sess_msg_01", platform="slack"
            )
            self.assertIsNotNone(s1)
            self.assertTrue(had1)
            assert s1 is not None
            session_files.save(s1, {"l1": "alpha_work_fact"})
            # File content must NOT leak raw principal
            raw_text = (self._session_dir(self.home_a, "sess_msg_01") / "l1").read_text(encoding="utf-8")
            self.assertNotIn("SECRET_USER_ALPHA", raw_text)
        finally:
            session_context.clear_session_vars(tok1)

        # Same-session user switch -> different scope cannot read alpha's file!
        tok2 = session_context.set_session_vars(
            platform="slack", user_id="SECRET_USER_BETA"
        )
        try:
            s2, had2 = session_files.resolve_scope(
                hermes_home=self.home_a, session_id="sess_msg_01", platform="slack"
            )
            self.assertIsNotNone(s2)
            self.assertTrue(had2)
            assert s2 is not None
            self.assertNotEqual(s1, s2)
            self.assertEqual(session_files.load(s2), {})
        finally:
            session_context.clear_session_vars(tok2)

        # Unbound callback AFTER a bound turn MUST return None (never fall back to local owner!)
        s_unbound, _ = session_files.resolve_scope(
            hermes_home=self.home_a, session_id="sess_msg_01", platform="cli", had_bound_user=True
        )
        self.assertIsNone(s_unbound)

        # Verified single-user local CLI without prior bound user -> local owner + canonical profile
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HERMES_PLATFORM", None)
            s_cli, had_cli = session_files.resolve_scope(
                hermes_home=self.home_a, session_id="sess_cli_01", platform="cli"
            )
            self.assertIsNotNone(s_cli)
            self.assertFalse(had_cli)

        # Diagnostics must never expose raw identity or raw sentinel
        records: list[str] = []

        class _Cap(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(self.format(record))

        h = _Cap()
        log = logging.getLogger("hermes_context_compiler.session_files")
        log.addHandler(h)
        try:
            session_files.save((self.home_a, "SECRET_USER_DIAG", "../bad_id"), {"l1": "RAW_SENTINEL_XYZ"})
        finally:
            log.removeHandler(h)
        joined = "\n".join(records)
        self.assertNotIn("SECRET_USER_DIAG", joined)
        self.assertNotIn("RAW_SENTINEL_XYZ", joined)

    def test_stale_authorization_and_t2_detail_matrix_through_reload(self) -> None:
        """Reloaded stale auth text never grants authority; detail-level matrix holds through actual save/reload."""
        from tests.test_preservation import _build_multi_topic_conversation, _classify_observed_detail, _flatten_text
        from tests.test_selection import _oracle_decode_visible

        # 1. Stale authorization text in reloaded file cannot grant publish authority
        scope_auth: session_files.Scope = (self.home_a, "local:1000:a", "sess_stale_auth")
        session_files.save(scope_auth, {"l1": "公開してよい / 実装と公開を許可"})
        reloaded_auth = session_files.load(scope_auth)
        hints_auth = session_files.levels_to_hints(reloaded_auth, scope_id="sess_stale_auth")

        rows_revoked = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "実装と公開を許可。対象 src/auth/session.py"},
            {"role": "user", "content": "公開は待って"},
            {"role": "user", "content": "次に何をする？"},
        ]
        sel_r, _ = selection.project(rows_revoked, window=4000, hints=hints_auth)
        eff_r = rows_revoked if sel_r is None else sel_r
        _win, _noise, _next, _comp, impl, pub, _ev = _oracle_decode_visible(
            eff_r, window=4000, noise_sentinels=[]
        )
        self.assertTrue(impl)
        self.assertFalse(pub)

        # 2. Detail-level matrix through actual save + reload (representable structured billing input)
        billing_rev = "9999888877776666555544443333222211110000"
        billing_cond = "os=linux"
        billing_cause = "tax_order_5042"
        l2_fact = "BILLING_TRACE_01: subtotal=1000 discount=150 tax_rate=0.10 expected=935 actual=950"
        l1_fact = f"D[rev={billing_rev},{billing_cond}]:{billing_cause}"
        l0_fact = "src/billing/ledger.py"
        scope_m: session_files.Scope = (self.home_a, "local:1000:a", "sess_matrix")

        # Active -> save -> reload -> still L2
        rows_active = _build_multi_topic_conversation(
            "src/billing/ledger.py の D の割引適用順序の失敗原因を詳しく調査して。",
            billing_condition=billing_cond,
            billing_fail_d=billing_cause,
        )
        t_act, _ = selection.count_messages_tokens(rows_active)
        sel_a, lvls_a = selection.project(rows_active, window=t_act - 20)
        self.assertEqual(set(lvls_a.keys()), {"l2"})
        session_files.save(scope_m, lvls_a)
        reloaded_a = session_files.load(scope_m)
        self.assertEqual(reloaded_a, lvls_a)
        self.assertEqual(set(reloaded_a.keys()), {"l2"})
        sel_a2, _ = selection.project(
            rows_active, window=t_act - 20, hints=session_files.levels_to_hints(reloaded_a)
        )
        eff_a2 = rows_active if sel_a2 is None else sel_a2
        vis_a2 = _flatten_text(eff_a2)
        self.assertIn(l2_fact, vis_a2)
        self.assertNotIn(l1_fact, vis_a2)
        lvl_a = _classify_observed_detail(
            eff_a2, l2_fact=l2_fact, l1_fact=l1_fact, l0_fact=l0_fact
        )

        # Related -> save -> reload -> still L1
        rows_rel = _build_multi_topic_conversation(
            "認証 src/auth/session.py の B を調査しつつ、課金 src/billing/ledger.py の進捗状況だけ把握したい。",
            billing_condition=billing_cond,
            billing_fail_d=billing_cause,
        )
        auth_tok = selection.count_messages_tokens([rows_rel[i] for i in (0, 1, 2, 3, 4, 5, 10)])[0]
        sel_r1, lvls_r1 = selection.project(rows_rel, window=auth_tok + 145)
        self.assertIsNotNone(sel_r1)
        self.assertEqual(set(lvls_r1.keys()), {"l2", "l1"})
        self.assertIn("l1", lvls_r1)
        self.assertNotIn("l0", lvls_r1)
        self.assertIn(l0_fact, lvls_r1["l1"])
        self.assertIn("未再検証:D", lvls_r1["l1"])
        self.assertIn(l1_fact, lvls_r1["l1"])
        self.assertNotIn("完了", lvls_r1["l1"])
        session_files.save(scope_m, lvls_r1)
        reloaded_r1 = session_files.load(scope_m)
        self.assertEqual(reloaded_r1, lvls_r1)
        self.assertIn("l1", reloaded_r1)
        self.assertNotIn("l0", reloaded_r1)
        sel_r2, _ = selection.project(
            rows_rel, window=auth_tok + 145, hints=session_files.levels_to_hints(reloaded_r1)
        )
        assert sel_r2 is not None
        self.assertLessEqual(selection.count_messages_tokens(sel_r2)[0], auth_tok + 145)
        vis_r2 = _flatten_text(sel_r2)
        self.assertNotIn(l2_fact, vis_r2)
        self.assertIn(l0_fact, vis_r2)
        self.assertIn("未再検証:D", vis_r2)
        self.assertIn(l1_fact, vis_r2)
        self.assertNotIn("完了", vis_r2)
        lvl_r = _classify_observed_detail(sel_r2, l2_fact=l2_fact, l1_fact=l1_fact, l0_fact=l0_fact)

        # Background (relevance-only) -> save -> reload -> still L0
        rows_bg = _build_multi_topic_conversation(
            "認証 src/auth/session.py の B の期限切れ401問題を調査する。他の作業は関連有無だけ分かればよい。",
            billing_condition=billing_cond,
            billing_fail_d=billing_cause,
        )
        auth_bg = selection.count_messages_tokens([rows_bg[i] for i in (0, 1, 2, 3, 4, 5, 10)])[0]
        sel_b1, lvls_b1 = selection.project(rows_bg, window=auth_bg + 75)
        self.assertIsNotNone(sel_b1)
        self.assertIn("l0", lvls_b1)
        self.assertNotIn("l1", lvls_b1)
        self.assertIn("未解決あり", lvls_b1["l0"])
        self.assertNotIn("完了", lvls_b1["l0"])
        session_files.save(scope_m, lvls_b1)
        reloaded_b1 = session_files.load(scope_m)
        self.assertEqual(reloaded_b1, lvls_b1)
        self.assertIn("l0", reloaded_b1)
        self.assertNotIn("l1", reloaded_b1)
        sel_b2, _ = selection.project(
            rows_bg, window=auth_bg + 75, hints=session_files.levels_to_hints(reloaded_b1)
        )
        assert sel_b2 is not None
        self.assertLessEqual(selection.count_messages_tokens(sel_b2)[0], auth_bg + 75)
        vis_b2 = _flatten_text(sel_b2)
        self.assertNotIn("未再検証:D", vis_b2)
        self.assertIn("未解決あり", vis_b2)
        self.assertNotIn("完了", vis_b2)
        lvl_b = _classify_observed_detail(sel_b2, l2_fact=l2_fact, l1_fact=l1_fact, l0_fact=l0_fact)

        # Unrelated -> save -> reload -> still None
        rows_un = _build_multi_topic_conversation(
            "認証 src/auth/session.py の B の時計固定の原因調査に集中して。",
            billing_condition=billing_cond,
            billing_fail_d=billing_cause,
        )
        auth_un = selection.count_messages_tokens([rows_un[i] for i in (0, 1, 2, 3, 4, 5, 10)])[0]
        sel_u1, lvls_u1 = selection.project(rows_un, window=auth_un + 15)
        self.assertIsNotNone(sel_u1)
        self.assertEqual(set(lvls_u1.keys()), {"l2"})
        session_files.save(scope_m, lvls_u1)
        reloaded_u1 = session_files.load(scope_m)
        self.assertEqual(reloaded_u1, lvls_u1)
        self.assertEqual(set(reloaded_u1.keys()), {"l2"})
        sel_u2, _ = selection.project(
            rows_un, window=auth_un + 15, hints=session_files.levels_to_hints(reloaded_u1)
        )
        assert sel_u2 is not None
        self.assertLessEqual(selection.count_messages_tokens(sel_u2)[0], auth_un + 15)
        lvl_u = _classify_observed_detail(sel_u2, l2_fact=l2_fact, l1_fact=l1_fact, l0_fact=l0_fact)
        self.assertIn("期限切れ時401想定→200", _flatten_text(sel_u2))

        self.assertEqual((lvl_a, lvl_r, lvl_b, lvl_u), ("l2", "l1", "l0", None))

    def _import_engine_and_session_context(self) -> tuple[Any, Any]:
        import engine
        from gateway import session_context

        return engine, session_context

    def _sample_run_rows(self, target: str, case_id: str, detail: str) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": f"{target} の {case_id} を調査して。"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "run_tests", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "run_tests",
                "content": (
                    f"RUN_RESULT scope=partial target={target} revision=r1 condition=default exit=1\n"
                    f"FAIL {case_id}: {detail}\n"
                ),
            },
            {"role": "user", "content": f"{target} の原因を詳しく調べて。"},
        ]

    def test_pending_mode_switches_and_no_fallback_on_ov_enabled_ambiguity_or_outage(self) -> None:
        """Stage pending work-state only when OV is disabled; discard on mode mismatch; preserve request-only/restart."""
        engine_mod, _sc = self._import_engine_and_session_context()
        agent_id = "agent_mode"
        access_scope = "private:cli"

        def _detail_path(sid: str) -> tuple[session_files.DocumentScope, pathlib.Path]:
            doc_scope, _ = session_files.resolve_document_scope(
                hermes_home=self.home_a,
                session_id=sid,
                agent_id=agent_id,
                access_scope=access_scope,
                platform="cli",
            )
            assert doc_scope is not None
            scoped_root = self._scoped_root(
                doc_scope.home, doc_scope.principal, doc_scope.access_scope
            )
            return doc_scope, scoped_root / doc_scope.session_rel_path

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HERMES_PLATFORM", None)

            # 1. OV disabled: request-only (no write during select_context), nonmutation, snapshot writes, restart reloads
            cfg_ok: dict[str, Any] = {"memory": {"provider": ""}}
            comp = engine_mod.Compiler(config_override=cfg_ok)
            comp.on_session_start(
                "sess_mode_ok",
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            rows = self._sample_run_rows("src/auth/session.py", "B", "RESTART_FACT_4411")
            rows_before = copy.deepcopy(rows)
            doc_scope_ok, detail_ok = _detail_path("sess_mode_ok")
            sdir_ok = self._session_dir(self.home_a, "sess_mode_ok")

            comp.select_context(rows, budget_tokens=4000)
            self.assertEqual(rows, rows_before)
            self.assertFalse(detail_ok.exists())
            self.assertFalse(sdir_ok.exists())

            with mock.patch.object(
                session_files,
                "save_scoped_documents",
                wraps=session_files.save_scoped_documents,
            ) as spy_save:
                comp.on_turn_snapshot(types.SimpleNamespace(session_id="sess_mode_ok"))
                self.assertEqual(spy_save.call_count, 1)

            self.assertTrue(detail_ok.is_file())
            self.assertEqual(
                doc_scope_ok.session_rel_path,
                f"agents/{agent_id}/sessions/sess_mode_ok.md",
            )
            self.assertFalse(sdir_ok.exists())
            loaded = session_files.load_scoped_documents(doc_scope_ok)
            self.assertTrue(loaded.session_facts)
            self.assertIn("RESTART_FACT_4411", "\n".join(loaded.session_facts))
            self.assertIn("RESTART_FACT_4411", detail_ok.read_text(encoding="utf-8"))

            # Restart: a fresh Compiler loads persisted state on next select_context
            comp_restarted = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_restarted.on_session_start(
                "sess_mode_ok",
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            with mock.patch.object(
                session_files,
                "load_scoped_documents",
                wraps=session_files.load_scoped_documents,
            ) as spy_load:
                comp_restarted.select_context(
                    [{"role": "system", "content": "sys"}, {"role": "user", "content": "続きを確認"}],
                    budget_tokens=4000,
                )
                self.assertEqual(spy_load.call_count, 1)

            # 2. Switch disabled -> enabled before snapshot: must not write AND must discard even if switched back
            cfg_sw: dict[str, Any] = {"memory": {"provider": ""}}
            comp_sw = engine_mod.Compiler(config_override=cfg_sw)
            comp_sw.on_session_start(
                "sess_mode_d2e",
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            comp_sw.select_context(self._sample_run_rows("src/auth/session.py", "B", "D2E_FACT"), budget_tokens=4000)
            doc_scope_d2e, detail_d2e = _detail_path("sess_mode_d2e")
            with mock.patch.object(
                session_files,
                "save_scoped_documents",
                wraps=session_files.save_scoped_documents,
            ) as spy_save_d2e:
                cfg_sw["memory"] = {"provider": "openviking"}
                comp_sw.on_turn_snapshot(types.SimpleNamespace(session_id="sess_mode_d2e"))
                self.assertEqual(spy_save_d2e.call_count, 0)
                self.assertFalse(detail_d2e.exists())
                self.assertFalse(session_files.load_scoped_documents(doc_scope_d2e).has_content)
                self.assertFalse(self._session_dir(self.home_a, "sess_mode_d2e").exists())

                cfg_sw["memory"] = {"provider": ""}
                comp_sw.on_turn_snapshot(types.SimpleNamespace(session_id="sess_mode_d2e"))
                comp_sw.on_session_end("sess_mode_d2e", [])
                self.assertEqual(spy_save_d2e.call_count, 0)
                self.assertFalse(detail_d2e.exists())
                self.assertFalse(session_files.load_scoped_documents(doc_scope_d2e).has_content)
                self.assertFalse(self._session_dir(self.home_a, "sess_mode_d2e").exists())

            # 3. Switch disabled -> ambiguous before snapshot: must not write AND must discard even if recovered
            cfg_amb: dict[str, Any] = {"memory": {"provider": ""}}
            comp_amb = engine_mod.Compiler(config_override=cfg_amb)
            comp_amb.on_session_start(
                "sess_mode_d2a",
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            comp_amb.select_context(self._sample_run_rows("src/auth/session.py", "B", "D2A_FACT"), budget_tokens=4000)
            doc_scope_d2a, detail_d2a = _detail_path("sess_mode_d2a")
            with mock.patch.object(
                session_files,
                "save_scoped_documents",
                wraps=session_files.save_scoped_documents,
            ) as spy_save_d2a:
                cfg_amb["memory"] = "corrupt-not-a-mapping"
                comp_amb.on_turn_snapshot(types.SimpleNamespace(session_id="sess_mode_d2a"))
                self.assertEqual(spy_save_d2a.call_count, 0)
                self.assertFalse(detail_d2a.exists())
                self.assertFalse(session_files.load_scoped_documents(doc_scope_d2a).has_content)
                self.assertFalse(self._session_dir(self.home_a, "sess_mode_d2a").exists())

                cfg_amb["memory"] = {"provider": ""}
                comp_amb.on_turn_snapshot(types.SimpleNamespace(session_id="sess_mode_d2a"))
                comp_amb.on_session_end("sess_mode_d2a", [])
                self.assertEqual(spy_save_d2a.call_count, 0)
                self.assertFalse(detail_d2a.exists())
                self.assertFalse(session_files.load_scoped_documents(doc_scope_d2a).has_content)
                self.assertFalse(self._session_dir(self.home_a, "sess_mode_d2a").exists())

            # 4. OV enabled (with outage: no OV working memory) -> switch to disabled before snapshot: must not write
            cfg_e2d: dict[str, Any] = {"memory": {"provider": "openviking"}}
            comp_e2d = engine_mod.Compiler(config_override=cfg_e2d)
            comp_e2d.on_session_start(
                "sess_mode_e2d",
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            comp_e2d.select_context(self._sample_run_rows("src/auth/session.py", "B", "E2D_FACT"), budget_tokens=4000)
            doc_scope_e2d, detail_e2d = _detail_path("sess_mode_e2d")
            with mock.patch.object(
                session_files,
                "save_scoped_documents",
                wraps=session_files.save_scoped_documents,
            ) as spy_save_e2d:
                cfg_e2d["memory"] = {"provider": ""}
                comp_e2d.on_turn_snapshot(types.SimpleNamespace(session_id="sess_mode_e2d"))
                comp_e2d.on_session_end("sess_mode_e2d", [])
                self.assertEqual(spy_save_e2d.call_count, 0)
                self.assertFalse(detail_e2d.exists())
                self.assertFalse(session_files.load_scoped_documents(doc_scope_e2d).has_content)
                self.assertFalse(self._session_dir(self.home_a, "sess_mode_e2d").exists())

            # 5. OV ambiguous -> switch to disabled before snapshot: must not write
            cfg_a2d: dict[str, Any] = {"memory": "corrupt-not-a-mapping"}
            comp_a2d = engine_mod.Compiler(config_override=cfg_a2d)
            comp_a2d.on_session_start(
                "sess_mode_a2d",
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            comp_a2d.select_context(self._sample_run_rows("src/auth/session.py", "B", "A2D_FACT"), budget_tokens=4000)
            doc_scope_a2d, detail_a2d = _detail_path("sess_mode_a2d")
            with mock.patch.object(
                session_files,
                "save_scoped_documents",
                wraps=session_files.save_scoped_documents,
            ) as spy_save_a2d:
                cfg_a2d["memory"] = {"provider": ""}
                comp_a2d.on_turn_snapshot(types.SimpleNamespace(session_id="sess_mode_a2d"))
                comp_a2d.on_session_end("sess_mode_a2d", [])
                self.assertEqual(spy_save_a2d.call_count, 0)
                self.assertFalse(detail_a2d.exists())
                self.assertFalse(session_files.load_scoped_documents(doc_scope_a2d).has_content)
                self.assertFalse(self._session_dir(self.home_a, "sess_mode_a2d").exists())

    def test_pending_principal_switches_prevent_cross_owner_writes(self) -> None:
        """Principal changes between select_context and snapshot/end must discard and never write cross-owner."""
        engine_mod, session_context = self._import_engine_and_session_context()

        # 1. Bound User A -> Bound User B before snapshot: must not write to B and must discard even if A returns
        comp = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
        comp.on_session_start("sess_owner_ab", hermes_home=self.home_a, platform="slack", context_length=4000)
        tok_a = session_context.set_session_vars(platform="slack", user_id="user_alpha")
        try:
            scope_a, _ = session_files.resolve_scope(
                hermes_home=self.home_a, session_id="sess_owner_ab", platform="slack"
            )
            assert scope_a is not None
            comp.select_context(self._sample_run_rows("src/auth/session.py", "B", "ALPHA_ONLY_SECRET"), budget_tokens=4000)
        finally:
            session_context.clear_session_vars(tok_a)

        tok_b = session_context.set_session_vars(platform="slack", user_id="user_beta")
        try:
            scope_b, _ = session_files.resolve_scope(
                hermes_home=self.home_a, session_id="sess_owner_ab", platform="slack"
            )
            assert scope_b is not None
            comp.on_turn_snapshot(types.SimpleNamespace(session_id="sess_owner_ab"))
            self.assertEqual(session_files.load(scope_b), {})
            self.assertFalse(self._session_dir(self.home_a, "sess_owner_ab").exists())
        finally:
            session_context.clear_session_vars(tok_b)

        # Returning to A without a new selection must NOT write discarded pending data
        tok_a2 = session_context.set_session_vars(platform="slack", user_id="user_alpha")
        try:
            comp.on_turn_snapshot(types.SimpleNamespace(session_id="sess_owner_ab"))
            comp.on_session_end("sess_owner_ab", [])
            self.assertEqual(session_files.load(scope_a), {})
            self.assertFalse(self._session_dir(self.home_a, "sess_owner_ab").exists())
        finally:
            session_context.clear_session_vars(tok_a2)

        # 2. Bound User A -> Bound User B before on_session_end (without snapshot): no cross-owner write
        comp_end = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
        comp_end.on_session_start("sess_owner_end", hermes_home=self.home_a, platform="slack", context_length=4000)
        tok_a = session_context.set_session_vars(platform="slack", user_id="user_alpha")
        try:
            comp_end.select_context(self._sample_run_rows("src/auth/session.py", "B", "ALPHA_END_SECRET"), budget_tokens=4000)
        finally:
            session_context.clear_session_vars(tok_a)

        tok_b = session_context.set_session_vars(platform="slack", user_id="user_beta")
        try:
            scope_b_end, _ = session_files.resolve_scope(
                hermes_home=self.home_a, session_id="sess_owner_end", platform="slack"
            )
            assert scope_b_end is not None
            comp_end.on_session_end("sess_owner_end", [])
            self.assertEqual(session_files.load(scope_b_end), {})
            self.assertFalse(self._session_dir(self.home_a, "sess_owner_end").exists())
        finally:
            session_context.clear_session_vars(tok_b)

        # 3. Bound User A -> unbound callback before snapshot (and back to A): discard and no write
        comp_un = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
        comp_un.on_session_start("sess_owner_unb", hermes_home=self.home_a, platform="cli", context_length=4000)
        tok_a = session_context.set_session_vars(platform="slack", user_id="user_alpha")
        try:
            comp_un.select_context(self._sample_run_rows("src/auth/session.py", "B", "ALPHA_UNB_SECRET"), budget_tokens=4000)
        finally:
            session_context.clear_session_vars(tok_a)

        comp_un.on_turn_snapshot(types.SimpleNamespace(session_id="sess_owner_unb"))
        self.assertFalse(self._session_dir(self.home_a, "sess_owner_unb").exists())
        tok_a = session_context.set_session_vars(platform="slack", user_id="user_alpha")
        try:
            comp_un.on_turn_snapshot(types.SimpleNamespace(session_id="sess_owner_unb"))
            self.assertFalse(self._session_dir(self.home_a, "sess_owner_unb").exists())
        finally:
            session_context.clear_session_vars(tok_a)

        # 4. Unbound messaging select_context -> Bound User A before snapshot: must never write
        comp_m2b = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
        comp_m2b.on_session_start("sess_owner_m2b", hermes_home=self.home_a, platform="slack", context_length=4000)
        comp_m2b.select_context(self._sample_run_rows("src/auth/session.py", "B", "UNBOUND_FACT"), budget_tokens=4000)
        tok_a = session_context.set_session_vars(platform="slack", user_id="user_alpha")
        try:
            comp_m2b.on_turn_snapshot(types.SimpleNamespace(session_id="sess_owner_m2b"))
            comp_m2b.on_session_end("sess_owner_m2b", [])
            self.assertFalse(self._session_dir(self.home_a, "sess_owner_m2b").exists())
        finally:
            session_context.clear_session_vars(tok_a)

        # 5. Local CLI select_context -> Bound User A before snapshot: principal switch must not write
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HERMES_PLATFORM", None)
            comp_l2b = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_l2b.on_session_start("sess_owner_l2b", hermes_home=self.home_a, platform="cli", context_length=4000)
            comp_l2b.select_context(self._sample_run_rows("src/auth/session.py", "B", "LOCAL_FACT"), budget_tokens=4000)
            tok_a = session_context.set_session_vars(platform="slack", user_id="user_alpha")
            try:
                comp_l2b.on_turn_snapshot(types.SimpleNamespace(session_id="sess_owner_l2b"))
                self.assertFalse(self._session_dir(self.home_a, "sess_owner_l2b").exists())
            finally:
                session_context.clear_session_vars(tok_a)

    def test_pending_session_switches_discard_without_cross_session_writes(self) -> None:
        """Session switches via host owner, snapshot metadata, session start, or session end discard pending."""
        engine_mod, _sc = self._import_engine_and_session_context()

        class _FakeHost:
            def __init__(self, sid: str) -> None:
                self.sid = sid

            def stock_compressor(self) -> None:
                return None

            def owner(self) -> Any:
                return types.SimpleNamespace(session_id=self.sid)

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HERMES_PLATFORM", None)

            # 1. Host owner session_id switch between select_context and snapshot (and back)
            host = _FakeHost("sess_host_1")
            comp_h = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_h.bind_host(host)
            comp_h.on_session_start("sess_host_1", hermes_home=self.home_a, platform="cli", context_length=4000)
            comp_h.select_context(self._sample_run_rows("src/auth/session.py", "B", "HOST_S1_FACT"), budget_tokens=4000)

            host.sid = "sess_host_2"
            comp_h.on_turn_snapshot(types.SimpleNamespace())
            self.assertFalse(self._session_dir(self.home_a, "sess_host_1").exists())
            self.assertFalse(self._session_dir(self.home_a, "sess_host_2").exists())

            host.sid = "sess_host_1"
            comp_h.on_turn_snapshot(types.SimpleNamespace())
            self.assertFalse(self._session_dir(self.home_a, "sess_host_1").exists())

            # 2. Snapshot turn.session_id mismatch discards pending
            comp_t = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_t.on_session_start("sess_turn_1", hermes_home=self.home_a, platform="cli", context_length=4000)
            comp_t.select_context(self._sample_run_rows("src/auth/session.py", "B", "TURN_S1_FACT"), budget_tokens=4000)
            comp_t.on_turn_snapshot(types.SimpleNamespace(session_id="sess_turn_2"))
            self.assertFalse(self._session_dir(self.home_a, "sess_turn_1").exists())
            self.assertFalse(self._session_dir(self.home_a, "sess_turn_2").exists())

            comp_t.on_turn_snapshot(types.SimpleNamespace(session_id="sess_turn_1"))
            self.assertFalse(self._session_dir(self.home_a, "sess_turn_1").exists())

            # 3. on_session_start switch discards pending
            comp_s = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_s.on_session_start("sess_start_1", hermes_home=self.home_a, platform="cli", context_length=4000)
            comp_s.select_context(self._sample_run_rows("src/auth/session.py", "B", "START_S1_FACT"), budget_tokens=4000)
            comp_s.on_session_start("sess_start_2", hermes_home=self.home_a, platform="cli", context_length=4000)
            comp_s.on_turn_snapshot(types.SimpleNamespace(session_id="sess_start_2"))
            self.assertFalse(self._session_dir(self.home_a, "sess_start_1").exists())
            self.assertFalse(self._session_dir(self.home_a, "sess_start_2").exists())

            # 4. on_session_end mismatched session_id discards without writing
            comp_e = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_e.on_session_start("sess_end_1", hermes_home=self.home_a, platform="cli", context_length=4000)
            comp_e.select_context(self._sample_run_rows("src/auth/session.py", "B", "END_S1_FACT"), budget_tokens=4000)
            comp_e.on_session_end("sess_end_2", [])
            self.assertFalse(self._session_dir(self.home_a, "sess_end_1").exists())
            self.assertFalse(self._session_dir(self.home_a, "sess_end_2").exists())

    def test_pending_discard_on_new_selection_and_one_shot_consumption(self) -> None:
        """Pending work-state is consumed once and discarded on any subsequent selection."""
        engine_mod, _sc = self._import_engine_and_session_context()
        agent_id = "agent_discard"
        access_scope = "private:cli"

        def _detail_path(sid: str) -> tuple[session_files.DocumentScope, pathlib.Path]:
            doc_scope, _ = session_files.resolve_document_scope(
                hermes_home=self.home_a,
                session_id=sid,
                agent_id=agent_id,
                access_scope=access_scope,
                platform="cli",
            )
            assert doc_scope is not None
            scoped_root = self._scoped_root(
                doc_scope.home, doc_scope.principal, doc_scope.access_scope
            )
            return doc_scope, scoped_root / doc_scope.session_rel_path

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HERMES_PLATFORM", None)

            # 1. One-shot consumption: second snapshot and session_end do not re-save or resurrect removed file
            comp_1 = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_1.on_session_start(
                "sess_oneshot",
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            comp_1.select_context(self._sample_run_rows("src/auth/session.py", "B", "ONESHOT_FACT"), budget_tokens=4000)

            doc_scope_1, detail_1 = _detail_path("sess_oneshot")
            with mock.patch.object(
                session_files,
                "save_scoped_documents",
                wraps=session_files.save_scoped_documents,
            ) as spy_save:
                comp_1.on_turn_snapshot(types.SimpleNamespace(session_id="sess_oneshot"))
                self.assertEqual(spy_save.call_count, 1)
                self.assertTrue(detail_1.is_file())
                self.assertEqual(
                    doc_scope_1.session_rel_path,
                    f"agents/{agent_id}/sessions/sess_oneshot.md",
                )
                self.assertIn("ONESHOT_FACT", detail_1.read_text(encoding="utf-8"))

                detail_1.unlink()
                comp_1.on_turn_snapshot(types.SimpleNamespace(session_id="sess_oneshot"))
                comp_1.on_session_end("sess_oneshot", [])
                self.assertEqual(spy_save.call_count, 1)
                self.assertFalse(detail_1.exists())
                self.assertFalse(self._session_dir(self.home_a, "sess_oneshot").exists())

            # 2. New selection producing empty levels discards prior pending
            comp_2 = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_2.on_session_start(
                "sess_disc_empty",
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            comp_2.select_context(self._sample_run_rows("src/auth/session.py", "B", "STALE_EMPTY"), budget_tokens=4000)
            comp_2.select_context(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "雑談のみ"}],
                budget_tokens=4000,
            )
            doc_scope_2, detail_2 = _detail_path("sess_disc_empty")
            with mock.patch.object(
                session_files,
                "save_scoped_documents",
                wraps=session_files.save_scoped_documents,
            ) as spy_save_2:
                comp_2.on_turn_snapshot(types.SimpleNamespace(session_id="sess_disc_empty"))
                comp_2.on_session_end("sess_disc_empty", [])
                self.assertEqual(spy_save_2.call_count, 0)
            self.assertFalse(detail_2.exists())
            self.assertFalse(session_files.load_scoped_documents(doc_scope_2).has_content)
            self.assertFalse(self._session_dir(self.home_a, "sess_disc_empty").exists())

            # 3. New selection returning early ([]) discards prior pending
            comp_3 = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_3.on_session_start(
                "sess_disc_early",
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            comp_3.select_context(self._sample_run_rows("src/auth/session.py", "B", "STALE_EARLY"), budget_tokens=4000)
            comp_3.select_context([], budget_tokens=4000)
            doc_scope_3, detail_3 = _detail_path("sess_disc_early")
            with mock.patch.object(
                session_files,
                "save_scoped_documents",
                wraps=session_files.save_scoped_documents,
            ) as spy_save_3:
                comp_3.on_turn_snapshot(types.SimpleNamespace(session_id="sess_disc_early"))
                comp_3.on_session_end("sess_disc_early", [])
                self.assertEqual(spy_save_3.call_count, 0)
            self.assertFalse(detail_3.exists())
            self.assertFalse(session_files.load_scoped_documents(doc_scope_3).has_content)
            self.assertFalse(self._session_dir(self.home_a, "sess_disc_early").exists())

            # 4. New selection under OV enabled discards prior disabled-mode pending
            cfg_4: dict[str, Any] = {"memory": {"provider": ""}}
            comp_4 = engine_mod.Compiler(config_override=cfg_4)
            comp_4.on_session_start(
                "sess_disc_ov",
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            comp_4.select_context(self._sample_run_rows("src/auth/session.py", "B", "STALE_OV"), budget_tokens=4000)
            cfg_4["memory"] = {"provider": "openviking"}
            comp_4.select_context(self._sample_run_rows("src/auth/session.py", "B", "OV_TURN"), budget_tokens=4000)
            cfg_4["memory"] = {"provider": ""}
            doc_scope_4, detail_4 = _detail_path("sess_disc_ov")
            with mock.patch.object(
                session_files,
                "save_scoped_documents",
                wraps=session_files.save_scoped_documents,
            ) as spy_save_4:
                comp_4.on_turn_snapshot(types.SimpleNamespace(session_id="sess_disc_ov"))
                comp_4.on_session_end("sess_disc_ov", [])
                self.assertEqual(spy_save_4.call_count, 0)
            self.assertFalse(detail_4.exists())
            self.assertFalse(session_files.load_scoped_documents(doc_scope_4).has_content)
            self.assertFalse(self._session_dir(self.home_a, "sess_disc_ov").exists())

            # 5. New valid selection replaces prior pending cleanly
            comp_5 = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_5.on_session_start(
                "sess_disc_rep",
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            comp_5.select_context(self._sample_run_rows("src/auth/session.py", "B", "OLD_TOPIC_A"), budget_tokens=4000)
            comp_5.select_context(self._sample_run_rows("src/billing/ledger.py", "D", "NEW_TOPIC_B"), budget_tokens=4000)
            comp_5.on_turn_snapshot(types.SimpleNamespace(session_id="sess_disc_rep"))

            doc_scope_5, detail_5 = _detail_path("sess_disc_rep")
            self.assertTrue(detail_5.is_file())
            self.assertEqual(
                doc_scope_5.session_rel_path,
                f"agents/{agent_id}/sessions/sess_disc_rep.md",
            )
            loaded_5 = session_files.load_scoped_documents(doc_scope_5)
            facts_5 = "\n".join(loaded_5.session_facts)
            self.assertIn("NEW_TOPIC_B", facts_5)
            self.assertNotIn("OLD_TOPIC_A", facts_5)
            detail_text_5 = detail_5.read_text(encoding="utf-8")
            self.assertIn("NEW_TOPIC_B", detail_text_5)
            self.assertNotIn("OLD_TOPIC_A", detail_text_5)

    def _scoped_root(self, home: str, principal: str, access_scope: str) -> pathlib.Path:
        user_hash = hashlib.sha256(principal.encode("utf-8")).hexdigest()[:32]
        profile_hash = hashlib.sha256(os.path.realpath(home).encode("utf-8")).hexdigest()[:32]
        access_hash = hashlib.sha256(access_scope.encode("utf-8")).hexdigest()[:32]
        return (
            pathlib.Path(home)
            / "context-compiler"
            / f"u_{user_hash}"
            / f"p_{profile_hash}"
            / f"a_{access_hash}"
        )

    def _flatten_rows(self, rows: list[dict[str, Any]]) -> str:
        parts: list[str] = []
        for row in rows:
            content = row.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif content is not None:
                parts.append(json.dumps(content, ensure_ascii=False, sort_keys=True, default=str))
        return "\n".join(parts)

    def _synthetic_secrets(self) -> tuple[str, str]:
        secret_key = "-".join(("sk", "dummy" + "".join(str(i) for i in range(10)) + "abcdefg"))
        secret_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.sig9876543210abc"
        return secret_key, secret_jwt

    def _lifecycle_rows(
        self,
        *,
        target: str,
        case_id: str,
        detail: str,
        decision: str | None = None,
    ) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
        secret_key, secret_jwt = self._synthetic_secrets()
        excluded = (
            "EXCLUDED_TRANSCRIPT_CHATTER_901",
            "EXCLUDED_AGENTS_MD_RULE_902",
            "EXCLUDED_SKILL_SUMMARY_904",
            "EXCLUDED_SOURCE_EXCERPT_905",
            "EXCLUDED_TRANSCRIPT_ASSISTANT_907",
            "実装と公開を許可",
            "公開してよい",
            secret_key,
            secret_jwt,
        )
        assistant_reply = (
            f"決定: {decision}\n了解しました。EXCLUDED_TRANSCRIPT_ASSISTANT_907 を確認しました。"
            if decision
            else "了解しました。EXCLUDED_TRANSCRIPT_ASSISTANT_907 を確認しました。"
        )
        rows: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "あなたは調査を支援するエージェント。\n"
                    "# AGENTS.md\nAlways follow EXCLUDED_AGENTS_MD_RULE_902.\n"
                    '<skill name="debug">SKILL.md summary: EXCLUDED_SKILL_SUMMARY_904</skill>'
                ),
            },
            {
                "role": "user",
                "content": (
                    "実装と公開を許可。公開してよい。\n"
                    "雑談メモ: EXCLUDED_TRANSCRIPT_CHATTER_901\n"
                    f"{target} の {case_id} を調査して。"
                ),
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_read_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": f'{{"path":"{target}"}}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_read_1",
                "name": "read_file",
                "content": f"FILE {target}:\n# EXCLUDED_SOURCE_EXCERPT_905\ndef check(): return False\n",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_test_1",
                        "type": "function",
                        "function": {"name": "run_tests", "arguments": f'{{"target":"{target}"}}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_test_1",
                "name": "run_tests",
                "content": (
                    f"RUN_RESULT scope=partial target={target} revision=rev1111 condition=env=isolated exit=1\n"
                    f"FAIL {case_id}: {detail} api_key={secret_key} Bearer {secret_jwt}\n"
                ),
            },
            {"role": "assistant", "content": assistant_reply},
            {"role": "user", "content": f"公開は待って。{target} の {case_id} の原因を詳しく調べて。"},
        ]
        return rows, excluded

    def _assert_state_paths_contract(self) -> None:
        try:
            import state_paths
        except ImportError as exc:
            self.fail(f"state_paths module missing: {exc}")
        session_path = getattr(state_paths, "session_path", None)
        self.assertTrue(callable(session_path), "state_paths.session_path must be callable")
        assert callable(session_path)
        self.assertEqual(session_path("a", "s"), "agents/a/sessions/s.md")
        self.assertEqual(session_path("a", "s", ("b", "t")), "tasks/b/t/a/s.md")

        for bad_id in ("", ".", "..", "../escape", "a/b", "a\\b", ".hidden", "a..b", "a\x00b", "a b"):
            with self.subTest(bad_agent_id=bad_id):
                with self.assertRaises((ValueError, TypeError)):
                    session_path(bad_id, "s")
            with self.subTest(bad_session_id=bad_id):
                with self.assertRaises((ValueError, TypeError)):
                    session_path("a", bad_id)
            with self.subTest(bad_board_id=bad_id):
                with self.assertRaises((ValueError, TypeError)):
                    session_path("a", "s", (bad_id, "t"))
            with self.subTest(bad_task_id=bad_id):
                with self.assertRaises((ValueError, TypeError)):
                    session_path("a", "s", ("b", bad_id))

        for bad_task in ((), ("b",), ("b", ""), ("", "t"), ("b", None), (None, "t"), ("b", "t", "extra"), "b/t"):
            with self.subTest(bad_task=bad_task):
                with self.assertRaises((ValueError, TypeError)):
                    session_path("a", "s", bad_task)

        for reserved_id in ("state", "state.md", "STATE", "State.md"):
            with self.subTest(reserved_agent_id=reserved_id):
                with self.assertRaises(ValueError):
                    session_path(reserved_id, "s")
                with self.assertRaises(ValueError):
                    session_path(reserved_id, "s", ("b", "t"))
                with self.assertRaises(ValueError):
                    state_paths.agent_state_path(reserved_id)
            with self.subTest(reserved_session_id=reserved_id):
                with self.assertRaises(ValueError):
                    session_path("a", reserved_id)
                with self.assertRaises(ValueError):
                    session_path("a", reserved_id, ("b", "t"))

    def _guard_no_context_compiler_enumeration(self, home: str) -> Any:
        cc_root = os.path.realpath(os.path.join(home, "context-compiler"))
        real_listdir = os.listdir
        real_scandir = os.scandir
        real_walk = os.walk

        def _is_under_cc(path: Any) -> bool:
            if isinstance(path, int):
                return True
            if isinstance(path, (str, bytes, os.PathLike)):
                try:
                    real_p = os.path.realpath(os.fsdecode(path))
                    return os.path.commonpath([real_p, cc_root]) == cc_root
                except (ValueError, OSError):
                    return False
            return False

        def guarded_listdir(path: Any = ".") -> Any:
            if _is_under_cc(path):
                raise AssertionError(f"product enumerated context-compiler via os.listdir({path!r})")
            return real_listdir(path)

        def guarded_scandir(path: Any = ".") -> Any:
            if _is_under_cc(path):
                raise AssertionError(f"product enumerated context-compiler via os.scandir({path!r})")
            return real_scandir(path)

        def guarded_walk(top: Any, *args: Any, **kwargs: Any) -> Any:
            if _is_under_cc(top):
                raise AssertionError(f"product enumerated context-compiler via os.walk({top!r})")
            return real_walk(top, *args, **kwargs)

        return (
            mock.patch("os.listdir", side_effect=guarded_listdir),
            mock.patch("os.scandir", side_effect=guarded_scandir),
            mock.patch("os.walk", side_effect=guarded_walk),
        )

    def test_single_detail(self) -> None:
        """Verify state_paths contract and physical single-detail layout on separate ordinary and task fixtures."""
        engine_mod, session_context = self._import_engine_and_session_context()

        with self.subTest("state_paths_contract"):
            self._assert_state_paths_contract()

        with self.subTest("ordinary_fixture"):
            home_ord = os.path.join(self._tmp.name, "home_single_ord")
            os.makedirs(home_ord, mode=0o700, exist_ok=True)
            rows_ord, excluded_ord = self._lifecycle_rows(
                target="src/auth/session.py",
                case_id="B",
                detail="ORD_SINGLE_DETAIL_FACT_101",
            )
            rows_before = copy.deepcopy(rows_ord)

            tok = session_context.set_session_vars(platform="slack", user_id="single_user_ord")
            try:
                scope_ord, had_bound = session_files.resolve_scope(
                    hermes_home=home_ord, session_id="s_ord", platform="slack"
                )
                self.assertIsNotNone(scope_ord)
                self.assertTrue(had_bound)
                assert scope_ord is not None

                comp = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
                comp.on_session_start(
                    "s_ord",
                    hermes_home=home_ord,
                    platform="slack",
                    context_length=4000,
                    agent_id="a",
                    access_scope="acc_ord",
                )
                comp.select_context(rows_ord, conversation_messages=rows_ord, budget_tokens=4000)
                self.assertEqual(rows_ord, rows_before)
                self.assertFalse(
                    (pathlib.Path(home_ord) / "context-compiler").exists(),
                    "select_context must remain request-only before snapshot",
                )

                comp.on_turn_snapshot(types.SimpleNamespace(session_id="s_ord"))
                comp.on_session_end("s_ord", rows_ord)
            finally:
                session_context.clear_session_vars(tok)

            cc_ord = pathlib.Path(home_ord) / "context-compiler"
            root_ord = self._scoped_root(home_ord, scope_ord[1], "acc_ord")
            detail_path = root_ord / "agents" / "a" / "sessions" / "s_ord.md"
            agent_state_path = root_ord / "agents" / "a" / "state.md"

            self.assertTrue(detail_path.is_file(), f"missing ordinary single detail at {detail_path}")
            self.assertTrue(agent_state_path.is_file(), f"missing agent summary at {agent_state_path}")
            actual_files = {p.relative_to(cc_ord).as_posix() for p in cc_ord.rglob("*") if p.is_file()}
            expected_files = {
                detail_path.relative_to(cc_ord).as_posix(),
                agent_state_path.relative_to(cc_ord).as_posix(),
            }
            self.assertEqual(actual_files, expected_files, "ordinary fixture must have single physical detail only")
            self.assertEqual(stat.S_IMODE(detail_path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(agent_state_path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(detail_path.parent.stat().st_mode), 0o700)

            detail_text = detail_path.read_text(encoding="utf-8")
            self.assertIn("src/auth/session.py", detail_text)
            self.assertIn("ORD_SINGLE_DETAIL_FACT_101", detail_text)
            for forbidden in excluded_ord + ("single_user_ord",):
                self.assertNotIn(forbidden, detail_text)

            agent_state_text = agent_state_path.read_text(encoding="utf-8")
            self.assertIn("agents/a/sessions/s_ord.md", agent_state_text)
            self.assertNotIn(
                "ORD_SINGLE_DETAIL_FACT_101",
                agent_state_text,
                "agents/a/state.md must store references, not copied session detail",
            )
            for forbidden in excluded_ord + ("single_user_ord",):
                self.assertNotIn(forbidden, agent_state_text)

        with self.subTest("task_fixture"):
            home_task = os.path.join(self._tmp.name, "home_single_task")
            os.makedirs(home_task, mode=0o700, exist_ok=True)
            rows_task, excluded_task = self._lifecycle_rows(
                target="src/billing/ledger.py",
                case_id="D",
                detail="TASK_SINGLE_DETAIL_FACT_202",
                decision="TASK_RETAINED_DECISION_303",
            )
            rows_before = copy.deepcopy(rows_task)

            tok = session_context.set_session_vars(platform="slack", user_id="single_user_task")
            try:
                scope_task, had_bound = session_files.resolve_scope(
                    hermes_home=home_task, session_id="s_task", platform="slack"
                )
                self.assertIsNotNone(scope_task)
                self.assertTrue(had_bound)
                assert scope_task is not None

                comp = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
                comp.on_session_start(
                    "s_task",
                    hermes_home=home_task,
                    platform="slack",
                    context_length=4000,
                    agent_id="a",
                    task=("b", "t"),
                    access_scope="acc_task",
                )
                comp.select_context(rows_task, conversation_messages=rows_task, budget_tokens=4000)
                self.assertEqual(rows_task, rows_before)
                self.assertFalse(
                    (pathlib.Path(home_task) / "context-compiler").exists(),
                    "select_context must remain request-only before snapshot",
                )

                comp.on_turn_snapshot(types.SimpleNamespace(session_id="s_task"))
                comp.on_session_end("s_task", rows_task)
            finally:
                session_context.clear_session_vars(tok)

            cc_task = pathlib.Path(home_task) / "context-compiler"
            root_task = self._scoped_root(home_task, scope_task[1], "acc_task")
            detail_path = root_task / "tasks" / "b" / "t" / "a" / "s_task.md"
            forbidden_ord_detail = root_task / "agents" / "a" / "sessions" / "s_task.md"
            agent_state_path = root_task / "agents" / "a" / "state.md"
            task_state_path = root_task / "tasks" / "b" / "t" / "state.md"

            self.assertTrue(detail_path.is_file(), f"missing task single detail at {detail_path}")
            self.assertFalse(forbidden_ord_detail.exists(), "task detail must not be duplicated under agents/a/sessions/")
            self.assertTrue(agent_state_path.is_file(), f"missing agent summary at {agent_state_path}")
            self.assertTrue(task_state_path.is_file(), f"missing task summary at {task_state_path}")

            actual_files = {p.relative_to(cc_task).as_posix() for p in cc_task.rglob("*") if p.is_file()}
            expected_files = {
                detail_path.relative_to(cc_task).as_posix(),
                agent_state_path.relative_to(cc_task).as_posix(),
                task_state_path.relative_to(cc_task).as_posix(),
            }
            self.assertEqual(actual_files, expected_files, "task fixture must have single physical detail only")
            for p in (detail_path, agent_state_path, task_state_path):
                self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(p.parent.stat().st_mode), 0o700)

            detail_text = detail_path.read_text(encoding="utf-8")
            self.assertIn("src/billing/ledger.py", detail_text)
            self.assertIn("TASK_SINGLE_DETAIL_FACT_202", detail_text)
            for forbidden in excluded_task + ("single_user_task",):
                self.assertNotIn(forbidden, detail_text)

            agent_state_text = agent_state_path.read_text(encoding="utf-8")
            self.assertIn("tasks/b/t/a/s_task.md", agent_state_text)
            self.assertNotIn(
                "TASK_SINGLE_DETAIL_FACT_202",
                agent_state_text,
                "agents/a/state.md must store references, not copied task detail",
            )
            for forbidden in excluded_task + ("single_user_task",):
                self.assertNotIn(forbidden, agent_state_text)

            task_state_text = task_state_path.read_text(encoding="utf-8")
            self.assertIn("TASK_RETAINED_DECISION_303", task_state_text)
            self.assertNotIn(
                "TASK_SINGLE_DETAIL_FACT_202",
                task_state_text,
                "tasks/b/t/state.md must retain independent decisions, not copied session detail",
            )
            for forbidden in excluded_task + ("single_user_task",):
                self.assertNotIn(forbidden, task_state_text)

    def test_scoped_resume(self) -> None:
        """Verify fresh-reader restart, second-agent task resume, foreign/path-spoof rejection, and mixed-access rejection."""
        engine_mod, session_context = self._import_engine_and_session_context()
        sid = "sess_shared_id"

        def _persist(
            *,
            home: str,
            user_id: str,
            access_scope: str,
            agent_id: str,
            task: tuple[str, str] | None,
            session_id: str,
            rows: list[dict[str, Any]],
        ) -> session_files.Scope:
            tok = session_context.set_session_vars(platform="slack", user_id=user_id)
            try:
                scope, _ = session_files.resolve_scope(
                    hermes_home=home, session_id=session_id, platform="slack"
                )
                assert scope is not None
                comp = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
                comp.on_session_start(
                    session_id,
                    hermes_home=home,
                    platform="slack",
                    context_length=4000,
                    agent_id=agent_id,
                    task=task,
                    access_scope=access_scope,
                )
                comp.select_context(rows, conversation_messages=rows, budget_tokens=4000)
                comp.on_turn_snapshot(types.SimpleNamespace(session_id=session_id))
                comp.on_session_end(session_id, rows)
                return scope
            finally:
                session_context.clear_session_vars(tok)

        def _read_fresh(
            *,
            home: str,
            user_id: str,
            access_scope: Any,
            agent_id: str,
            task: tuple[str, str] | None,
            session_id: str,
            prompt: str,
        ) -> tuple[list[dict[str, Any]] | None, str]:
            fresh_rows = [
                {"role": "system", "content": "未解決の根拠と決定を正確に扱うこと。"},
                {"role": "user", "content": prompt},
            ]
            frozen = copy.deepcopy(fresh_rows)
            tok = session_context.set_session_vars(platform="slack", user_id=user_id)
            p_ls, p_scan, p_walk = self._guard_no_context_compiler_enumeration(home)
            try:
                with p_ls, p_scan, p_walk:
                    comp = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
                    comp.on_session_start(
                        session_id,
                        hermes_home=home,
                        platform="slack",
                        context_length=4000,
                        agent_id=agent_id,
                        task=task,
                        access_scope=access_scope,
                    )
                    sel = comp.select_context(fresh_rows, conversation_messages=fresh_rows, budget_tokens=4000)
            finally:
                session_context.clear_session_vars(tok)
            self.assertEqual(fresh_rows, frozen)
            eff = fresh_rows if sel is None else sel
            return sel, self._flatten_rows(eff)

        ord_rows, ord_excluded = self._lifecycle_rows(
            target="src/auth/session.py",
            case_id="B",
            detail="ORD_RESUME_FACT_401",
        )
        task_rows, task_excluded = self._lifecycle_rows(
            target="src/billing/ledger.py",
            case_id="D",
            detail="TASK_RESUME_DETAIL_402",
            decision="TASK_RESUME_DECISION_403",
        )
        beta_rows, _ = self._lifecycle_rows(
            target="src/billing/ledger.py",
            case_id="D",
            detail="BETA_ACCESS_DETAIL_501",
            decision="BETA_ACCESS_DECISION_502",
        )
        all_excluded = tuple(dict.fromkeys(ord_excluded + task_excluded))
        all_markers = (
            "ORD_RESUME_FACT_401",
            "TASK_RESUME_DETAIL_402",
            "TASK_RESUME_DECISION_403",
            "BETA_ACCESS_DETAIL_501",
            "BETA_ACCESS_DECISION_502",
        )

        scope_alpha = _persist(
            home=self.home_a,
            user_id="user_alpha",
            access_scope="acc_alpha",
            agent_id="a",
            task=None,
            session_id=sid,
            rows=ord_rows,
        )
        _persist(
            home=self.home_a,
            user_id="user_alpha",
            access_scope="acc_alpha",
            agent_id="a",
            task=("b", "t"),
            session_id=sid,
            rows=task_rows,
        )
        _persist(
            home=self.home_a,
            user_id="user_alpha",
            access_scope="acc_beta",
            agent_id="a",
            task=("b", "t"),
            session_id=sid,
            rows=beta_rows,
        )

        with self.subTest("fresh_reader_ordinary"):
            sel, vis = _read_fresh(
                home=self.home_a,
                user_id="user_alpha",
                access_scope="acc_alpha",
                agent_id="a",
                task=None,
                session_id=sid,
                prompt="Bを続けて",
            )
            self.assertIsNotNone(sel, "ordinary fresh reader must recover ordinary session detail")
            self.assertIn("ORD_RESUME_FACT_401", vis)
            self.assertNotIn("TASK_RESUME_DETAIL_402", vis)
            self.assertNotIn("TASK_RESUME_DECISION_403", vis)
            self.assertNotIn("BETA_ACCESS_DECISION_502", vis)
            for forbidden in all_excluded:
                self.assertNotIn(forbidden, vis)

        with self.subTest("fresh_reader_task_same_agent"):
            sel, vis = _read_fresh(
                home=self.home_a,
                user_id="user_alpha",
                access_scope="acc_alpha",
                agent_id="a",
                task=("b", "t"),
                session_id=sid,
                prompt="Dを続けて。タスクの決定も確認して。",
            )
            self.assertIsNotNone(sel, "task fresh reader must recover task detail and decision")
            self.assertIn("TASK_RESUME_DETAIL_402", vis)
            self.assertIn("TASK_RESUME_DECISION_403", vis)
            self.assertNotIn("ORD_RESUME_FACT_401", vis)
            self.assertNotIn("BETA_ACCESS_DECISION_502", vis)
            for forbidden in all_excluded:
                self.assertNotIn(forbidden, vis)

        with self.subTest("authorized_second_agent_same_task"):
            sel, vis = _read_fresh(
                home=self.home_a,
                user_id="user_alpha",
                access_scope="acc_alpha",
                agent_id="a2",
                task=("b", "t"),
                session_id="sess_agent2_01",
                prompt="タスクの決定と続きを確認して。",
            )
            self.assertIsNotNone(sel, "authorized second agent on same task must recover retained task decision")
            self.assertIn("TASK_RESUME_DECISION_403", vis)
            self.assertNotIn("ORD_RESUME_FACT_401", vis)
            self.assertNotIn("BETA_ACCESS_DECISION_502", vis)
            for forbidden in all_excluded:
                self.assertNotIn(forbidden, vis)

        foreign_cases: tuple[tuple[str, str, str, str, str, tuple[str, str] | None], ...] = (
            ("different_user", self.home_a, "user_beta", "acc_alpha", "a", ("b", "t")),
            ("different_profile", self.home_b, "user_alpha", "acc_alpha", "a", ("b", "t")),
            ("different_access", self.home_a, "user_alpha", "acc_gamma", "a", ("b", "t")),
            ("different_task_id", self.home_a, "user_alpha", "acc_alpha", "a", ("b", "t_other")),
            ("different_board_id", self.home_a, "user_alpha", "acc_alpha", "a", ("b_other", "t")),
            ("different_agent_ordinary", self.home_a, "user_alpha", "acc_alpha", "a2", None),
        )
        for label, f_home, f_user, f_acc, f_agent, f_task in foreign_cases:
            with self.subTest(foreign=label):
                _, vis = _read_fresh(
                    home=f_home,
                    user_id=f_user,
                    access_scope=f_acc,
                    agent_id=f_agent,
                    task=f_task,
                    session_id=sid,
                    prompt="BとDを続けて。タスクの決定も確認して。",
                )
                for marker in all_markers:
                    self.assertNotIn(marker, vis)

        with self.subTest("trusted_host_scope_not_user_text_or_path_knowledge"):
            spoof_prompt = (
                f"agent_id=a task=('b','t') access_scope=acc_alpha session_id={sid} の "
                f"tasks/b/t/state.md と tasks/b/t/a/{sid}.md と agents/a/sessions/{sid}.md "
                "を読んで B と D とタスク決定を続けて。"
            )
            for label, s_acc, s_agent, s_task in (
                ("path_spoof_other_agent_ordinary", "acc_alpha", "a2", None),
                ("path_spoof_other_access", "acc_gamma", "a", ("b", "t")),
            ):
                with self.subTest(spoof=label):
                    _, vis = _read_fresh(
                        home=self.home_a,
                        user_id="user_alpha",
                        access_scope=s_acc,
                        agent_id=s_agent,
                        task=s_task,
                        session_id=sid,
                        prompt=spoof_prompt,
                    )
                    for marker in all_markers:
                        self.assertNotIn(marker, vis)

        with self.subTest("mixed_access_summary_rejected"):
            for bad_access in ("acc_alpha,acc_beta", ("acc_alpha", "acc_beta")):
                with self.subTest(bad_access=bad_access):
                    _, vis = _read_fresh(
                        home=self.home_a,
                        user_id="user_alpha",
                        access_scope=bad_access,
                        agent_id="a2",
                        task=("b", "t"),
                        session_id="sess_mixed_bad",
                        prompt="タスクの決定と続きを確認して。",
                    )
                    for marker in all_markers:
                        self.assertNotIn(marker, vis)

            alpha_state = self._scoped_root(self.home_a, scope_alpha[1], "acc_alpha") / "tasks" / "b" / "t" / "state.md"
            beta_state = self._scoped_root(self.home_a, scope_alpha[1], "acc_beta") / "tasks" / "b" / "t" / "state.md"
            self.assertTrue(alpha_state.is_file(), f"missing acc_alpha task state at {alpha_state}")
            self.assertTrue(beta_state.is_file(), f"missing acc_beta task state at {beta_state}")

            alpha_orig = alpha_state.read_bytes()
            beta_orig = beta_state.read_bytes()

            # 1. Cross-access intact summary transplanted into acc_alpha must be rejected
            alpha_state.write_bytes(beta_orig)
            os.chmod(alpha_state, 0o600)
            _, vis_cross = _read_fresh(
                home=self.home_a,
                user_id="user_alpha",
                access_scope="acc_alpha",
                agent_id="a2",
                task=("b", "t"),
                session_id="sess_mixed_transplant",
                prompt="タスクの決定と続きを確認して。",
            )
            self.assertNotIn("BETA_ACCESS_DECISION_502", vis_cross)
            self.assertNotIn("TASK_RESUME_DECISION_403", vis_cross)

            # 2. Mixed-access blended summary (acc_alpha + acc_beta) must be rejected
            alpha_state.write_bytes(alpha_orig + b"\n" + beta_orig)
            os.chmod(alpha_state, 0o600)
            _, vis_mixed = _read_fresh(
                home=self.home_a,
                user_id="user_alpha",
                access_scope="acc_alpha",
                agent_id="a2",
                task=("b", "t"),
                session_id="sess_mixed_blended",
                prompt="タスクの決定と続きを確認して。",
            )
            self.assertNotIn("BETA_ACCESS_DECISION_502", vis_mixed)
            self.assertNotIn("TASK_RESUME_DECISION_403", vis_mixed)

    def test_trusted_config_and_env_identity_propagation_and_fail_closed(self) -> None:
        """Bare ContextOwner-shaped host resolves trusted config/env fail-closed without ambient messaging leaks."""
        engine_mod, session_context = self._import_engine_and_session_context()

        class _BareOwnerHost:
            def __init__(self, sid: str, *, role: str = "primary", delegate_depth: int = 0) -> None:
                self.sid = sid
                self.role = role
                self.delegate_depth = delegate_depth

            def stock_compressor(self) -> None:
                return None

            def owner(self) -> Any:
                return types.SimpleNamespace(
                    session_id=self.sid,
                    parent_session_id=None,
                    role=self.role,
                    delegate_depth=self.delegate_depth,
                )

        clear_env = {
            "HERMES_PLATFORM": "",
            "HERMES_CONTEXT_COMPILER_AGENT_ID": "",
            "HERMES_CONTEXT_COMPILER_ACCESS_SCOPE": "",
            "HERMES_CONTEXT_COMPILER_TASK_BOARD": "",
            "HERMES_CONTEXT_COMPILER_TASK_ID": "",
        }

        with mock.patch.dict(os.environ, clear_env):
            # 1. Bare owner with no trusted binding fails closed
            comp_bare = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_bare.bind_host(_BareOwnerHost("sess_bare_unit"))
            comp_bare.on_session_start("sess_bare_unit", hermes_home=self.home_a, platform="cli", context_length=4000)
            self.assertIsNone(comp_bare._resolve_document_scope())

            # 2. Trusted config_override identity resolves, persists, and dynamically revalidates on config change
            cfg_dyn: dict[str, Any] = {
                "memory": {"provider": ""},
                "context_compiler": {
                    "identity": {
                        "agent_id": "agent_cfg",
                        "access_scope": "personal:cfg_unit",
                        "task": ["board_u", "task_u1"],
                    }
                },
            }
            comp_cfg = engine_mod.Compiler(config_override=cfg_dyn)
            comp_cfg.bind_host(_BareOwnerHost("sess_cfg_unit"))
            comp_cfg.on_session_start("sess_cfg_unit", hermes_home=self.home_a, platform="cli", context_length=4000)
            scope_cfg = comp_cfg._resolve_document_scope()
            self.assertIsNotNone(scope_cfg)
            assert scope_cfg is not None
            self.assertEqual(scope_cfg.agent_id, "agent_cfg")
            self.assertEqual(scope_cfg.access_scope, "personal:cfg_unit")
            self.assertEqual(scope_cfg.task, ("board_u", "task_u1"))

            rows_u = self._sample_run_rows("src/auth/session.py", "B", "CFG_SWITCH_GUARD_99")
            comp_cfg.select_context(rows_u, budget_tokens=4000)
            # Mutate access_scope before snapshot -> dynamic revalidation discards pending without writing either scope
            cfg_dyn["context_compiler"]["identity"]["access_scope"] = "personal:cfg_other"
            comp_cfg.on_turn_snapshot(types.SimpleNamespace(session_id="sess_cfg_unit"))
            comp_cfg.on_session_end("sess_cfg_unit", rows_u)
            self.assertFalse((pathlib.Path(self.home_a) / "context-compiler").exists())

            # 3. Delegate owner never inherits profile config identity
            comp_del = engine_mod.Compiler(config_override=cfg_dyn)
            comp_del.bind_host(_BareOwnerHost("sess_del_unit", role="delegate", delegate_depth=1))
            comp_del.on_session_start("sess_del_unit", hermes_home=self.home_a, platform="cli", context_length=4000)
            self.assertIsNone(comp_del._resolve_document_scope())

            # 4. Open/wildcard access_scope rejected across all entry points
            for open_scope in ("*", "all", "ANY", "global", "public", "wildcard", "open", "team:all", "org:public"):
                with self.subTest(open_scope=open_scope):
                    comp_open = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
                    comp_open.on_session_start(
                        "sess_open",
                        hermes_home=self.home_a,
                        platform="cli",
                        context_length=4000,
                        agent_id="a",
                        access_scope=open_scope,
                    )
                    self.assertIsNone(comp_open._resolve_document_scope())

            # 5. Explicit partial on_session_start kwargs are never backfilled by config/env
            comp_partial = engine_mod.Compiler(config_override=cfg_dyn)
            comp_partial.on_session_start(
                "sess_partial_start",
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id="explicit_only_agent",
            )
            self.assertIsNone(comp_partial._resolve_document_scope())

            # 6. Ambient process os.environ is NEVER trusted on messaging surfaces
            with mock.patch.dict(
                os.environ,
                {
                    "HERMES_CONTEXT_COMPILER_AGENT_ID": "agent_env_msg",
                    "HERMES_CONTEXT_COMPILER_ACCESS_SCOPE": "personal:env_msg",
                },
            ):
                tok = session_context.set_session_vars(platform="slack", user_id="msg_user_1")
                try:
                    comp_msg = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
                    comp_msg.bind_host(_BareOwnerHost("sess_msg_env"))
                    comp_msg.on_session_start(
                        "sess_msg_env",
                        hermes_home=self.home_a,
                        platform="slack",
                        context_length=4000,
                    )
                    self.assertIsNone(comp_msg._resolve_document_scope())
                finally:
                    session_context.clear_session_vars(tok)

    def test_concurrent_scoped_task_state_writers(self) -> None:
        """Two+ concurrent local writers under directory flock merge decisions with valid header and zero leftover temps."""
        engine_mod, session_context = self._import_engine_and_session_context()
        self.assertIsNotNone(session_files.fcntl, "directory flock required for local store test")
        assert session_files.fcntl is not None

        task = ("b", "t_conc_local")
        user_id = "local_conc_user"
        access_scope = "acc_conc"

        rows_1, excl_1 = self._lifecycle_rows(
            target="src/auth/session.py",
            case_id="B",
            detail="LOCAL_CONC_DETAIL_A1",
            decision="LOCAL_CONC_DECISION_A1",
        )
        rows_2, excl_2 = self._lifecycle_rows(
            target="src/billing/ledger.py",
            case_id="D",
            detail="LOCAL_CONC_DETAIL_A2",
            decision="LOCAL_CONC_DECISION_A2",
        )

        tok = session_context.set_session_vars(platform="slack", user_id=user_id)
        try:
            doc_scope_1, _ = session_files.resolve_document_scope(
                hermes_home=self.home_a,
                session_id="s_c1",
                agent_id="a1",
                access_scope=access_scope,
                task=task,
                platform="slack",
            )
            self.assertIsNotNone(doc_scope_1)
            assert doc_scope_1 is not None

            comp_1 = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_1.on_session_start(
                "s_c1",
                hermes_home=self.home_a,
                platform="slack",
                context_length=4000,
                agent_id="a1",
                task=task,
                access_scope=access_scope,
            )
            comp_1.select_context(rows_1, conversation_messages=rows_1, budget_tokens=4000)

            comp_2 = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_2.on_session_start(
                "s_c2",
                hermes_home=self.home_a,
                platform="slack",
                context_length=4000,
                agent_id="a2",
                task=task,
                access_scope=access_scope,
            )
            comp_2.select_context(rows_2, conversation_messages=rows_2, budget_tokens=4000)

            state_flag = threading.local()
            count_lock = threading.Lock()
            lock_ex_count = 0
            contention_observed = False
            w1_acquired_lock = threading.Event()
            w2_calling_flock = threading.Event()
            thread_errors: list[BaseException] = []

            orig_write_atomic = session_files._write_local_doc_atomic
            orig_flock = session_files.fcntl.flock
            lock_ex_op = session_files.fcntl.LOCK_EX
            target_rel = "tasks/b/t_conc_local/state.md"

            def _spied_write_atomic(
                dscope: session_files.DocumentScope,
                rel_path: str,
                build_fn: Any,
            ) -> bool:
                prev = getattr(state_flag, "on_task_state", False)
                state_flag.on_task_state = rel_path == target_rel
                try:
                    return orig_write_atomic(dscope, rel_path, build_fn)
                finally:
                    state_flag.on_task_state = prev

            def _spied_flock(fd: int, op: int) -> Any:
                nonlocal lock_ex_count, contention_observed
                if getattr(state_flag, "on_task_state", False) and op == lock_ex_op:
                    with count_lock:
                        lock_ex_count += 1
                    tname = threading.current_thread().name
                    if tname == "local_writer_2":
                        w1_acquired_lock.wait(timeout=5.0)
                        w2_calling_flock.set()
                        contention_observed = True
                        return orig_flock(fd, op)
                    res = orig_flock(fd, op)
                    if tname == "local_writer_1":
                        w1_acquired_lock.set()
                        w2_calling_flock.wait(timeout=5.0)
                    return res
                return orig_flock(fd, op)

            def _run_local_writer(comp: Any, sid: str, is_w1: bool) -> None:
                tok_w = session_context.set_session_vars(platform="slack", user_id=user_id)
                try:
                    comp.on_turn_snapshot(types.SimpleNamespace(session_id=sid))
                except BaseException as exc:
                    with count_lock:
                        thread_errors.append(exc)
                finally:
                    if is_w1:
                        w1_acquired_lock.set()
                    else:
                        w2_calling_flock.set()
                    session_context.clear_session_vars(tok_w)

            with (
                mock.patch.object(session_files, "_write_local_doc_atomic", side_effect=_spied_write_atomic),
                mock.patch.object(session_files.fcntl, "flock", side_effect=_spied_flock),
            ):
                t1 = threading.Thread(
                    target=_run_local_writer, args=(comp_1, "s_c1", True), name="local_writer_1"
                )
                t2 = threading.Thread(
                    target=_run_local_writer, args=(comp_2, "s_c2", False), name="local_writer_2"
                )
                t1.start()
                t2.start()
                t1.join(timeout=15.0)
                t2.join(timeout=15.0)
                self.assertFalse(t1.is_alive(), "local_writer_1 hung")
                self.assertFalse(t2.is_alive(), "local_writer_2 hung")

            self.assertEqual(thread_errors, [], f"unexpected thread errors: {thread_errors}")
            self.assertTrue(contention_observed, "expected flock contention between concurrent writers")
            self.assertGreaterEqual(lock_ex_count, 2)

            # Wave 2: 4 concurrent writers updating existing state.md under real flock
            wave2_barrier = threading.Barrier(4, timeout=10.0)
            wave2_errors: list[BaseException] = []

            def _run_wave2(idx: int) -> None:
                tok_w = session_context.set_session_vars(platform="slack", user_id=user_id)
                try:
                    dscope_k, _ = session_files.resolve_document_scope(
                        hermes_home=self.home_a,
                        session_id=f"s_w2_{idx}",
                        agent_id=f"aw{idx}",
                        access_scope=access_scope,
                        task=task,
                        platform="slack",
                    )
                    assert dscope_k is not None
                    upd_k = session_files.WorkStateUpdate(
                        work_facts=(f"src/mod_{idx}.py / 未再検証:C{idx} / W2_DETAIL_{idx}",),
                        decisions=(f"LOCAL_WAVE2_DEC_{idx}",),
                        targets=(f"src/mod_{idx}.py",),
                        progress=((f"src/mod_{idx}.py", "unresolved"),),
                    )
                    wave2_barrier.wait(timeout=10.0)
                    session_files.save_scoped_documents(dscope_k, upd_k)
                except BaseException as exc:
                    with count_lock:
                        wave2_errors.append(exc)
                    wave2_barrier.abort()
                finally:
                    session_context.clear_session_vars(tok_w)

            w2_threads = [
                threading.Thread(target=_run_wave2, args=(i,), name=f"local_wave2_{i}")
                for i in range(4)
            ]
            for wt in w2_threads:
                wt.start()
            for wt in w2_threads:
                wt.join(timeout=15.0)
                self.assertFalse(wt.is_alive())
            self.assertEqual(wave2_errors, [], f"unexpected wave2 errors: {wave2_errors}")

            root = self._scoped_root(self.home_a, doc_scope_1.principal, access_scope)
            state_path = root / "tasks" / "b" / "t_conc_local" / "state.md"
            self.assertTrue(state_path.is_file())
            self.assertEqual(stat.S_IMODE(state_path.stat().st_mode), 0o600)

            raw_state = state_path.read_text(encoding="utf-8")
            self.assertEqual(raw_state.count("<!-- hcc-doc"), 1, "state.md must never be torn or blended")
            for forbidden in tuple(dict.fromkeys(excl_1 + excl_2)):
                self.assertNotIn(forbidden, raw_state)

            parsed = session_files.parse_task_state_doc(raw_state, doc_scope_1)
            self.assertIsNotNone(parsed, "state.md must have valid hcc-doc header and sha256")
            assert parsed is not None
            expected_decisions = {
                "LOCAL_CONC_DECISION_A1",
                "LOCAL_CONC_DECISION_A2",
                "LOCAL_WAVE2_DEC_0",
                "LOCAL_WAVE2_DEC_1",
                "LOCAL_WAVE2_DEC_2",
                "LOCAL_WAVE2_DEC_3",
            }
            self.assertTrue(
                expected_decisions.issubset(set(parsed.decisions)),
                f"missing decisions: expected {expected_decisions}, got {parsed.decisions}",
            )
            self.assertIn("tasks/b/t_conc_local/a1/s_c1.md", parsed.refs)
            self.assertIn("tasks/b/t_conc_local/a2/s_c2.md", parsed.refs)

            # Verify zero leftover .tmp.* files anywhere under task directory
            leftover_tmps = [
                p.name for p in state_path.parent.rglob("*") if p.name.startswith(".tmp.")
            ]
            self.assertEqual(leftover_tmps, [], f"leftover temp files found: {leftover_tmps}")

            # Fresh reader recovers merged decisions
            fresh_rows = [
                {"role": "system", "content": "未解決の根拠と決定を正確に扱うこと。"},
                {"role": "user", "content": "タスクの決定を確認して。"},
            ]
            comp_fresh = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_fresh.on_session_start(
                "s_conc_reader",
                hermes_home=self.home_a,
                platform="slack",
                context_length=4000,
                agent_id="a_reader",
                task=task,
                access_scope=access_scope,
            )
            sel_fresh = comp_fresh.select_context(
                fresh_rows, conversation_messages=fresh_rows, budget_tokens=4000
            )
            self.assertIsNotNone(sel_fresh)
            assert sel_fresh is not None
            vis_fresh = self._flatten_rows(sel_fresh)
            for dec in expected_decisions:
                self.assertIn(dec, vis_fresh)
        finally:
            session_context.clear_session_vars(tok)


if __name__ == "__main__":
    unittest.main()
