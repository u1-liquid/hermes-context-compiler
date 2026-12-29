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

        # 2. Detail-level matrix through actual save + reload (representable structured billing input;
        #    body-only failure prose is rejected and staged display is driven by budget, not prose intent).
        billing_rev = "9999888877776666555544443333222211110000"
        billing_cond = "os=linux"
        billing_cause = "tax_order_5042"
        l2_fact = "BILLING_TRACE_01: subtotal=1000 discount=150 tax_rate=0.10 expected=935 actual=950"
        l1_fact = f"rev={billing_rev} / cond={billing_cond}"
        l0_fact = "src/billing/ledger.py"
        scope_m: session_files.Scope = (self.home_a, "local:1000:a", "sess_matrix")

        def _with_prose_free_secondary(src_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            cloned = copy.deepcopy(src_rows)
            for idx in (6, 8):
                self.assertEqual(cloned[idx].get("role"), "assistant")
                self.assertTrue(cloned[idx].get("tool_calls"))
                self.assertTrue(str(cloned[idx].get("content") or "").strip())
                cloned[idx]["content"] = ""
            return cloned

        # Active (generous budget) -> save -> reload -> still L2
        rows_active = _build_multi_topic_conversation(
            "src/billing/ledger.py の D の割引適用順序の失敗原因を詳しく調査して。",
            billing_condition=billing_cond,
            billing_fail_d=billing_cause,
        )
        t_act, _ = selection.count_messages_tokens(rows_active)
        sel_a, lvls_a = selection.project(rows_active, window=t_act + 20)
        self.assertEqual(set(lvls_a.keys()), {"l2"})
        self.assertIn(l0_fact, lvls_a["l2"])
        self.assertIn(l1_fact, lvls_a["l2"])
        self.assertNotIn(billing_cause, lvls_a["l2"])
        self.assertNotIn("未再検証:D", lvls_a["l2"])
        session_files.save(scope_m, lvls_a)
        reloaded_a = session_files.load(scope_m)
        self.assertEqual(reloaded_a, lvls_a)
        self.assertEqual(set(reloaded_a.keys()), {"l2"})
        sel_a2, _ = selection.project(
            rows_active, window=t_act + 20, hints=session_files.levels_to_hints(reloaded_a)
        )
        eff_a2 = rows_active if sel_a2 is None else sel_a2
        vis_a2 = _flatten_text(eff_a2)
        self.assertIn(l2_fact, vis_a2)
        self.assertNotIn(l1_fact, vis_a2)
        lvl_a = _classify_observed_detail(
            eff_a2, l2_fact=l2_fact, l1_fact=l1_fact, l0_fact=l0_fact
        )

        # Related (L1 budget): preserve original mixed input (prose on rows 6, 8) as protection negative,
        # and exercise positive staged display on a local copy with secondary calls prose-free.
        rows_rel_mixed = _build_multi_topic_conversation(
            "認証 src/auth/session.py の B を調査しつつ、課金 src/billing/ledger.py の進捗状況だけ把握したい。",
            billing_condition=billing_cond,
            billing_fail_d=billing_cause,
        )
        auth_tok = selection.count_messages_tokens([rows_rel_mixed[i] for i in (0, 1, 2, 3, 4, 5, 10)])[0]
        sel_rel_mixed, lvls_rel_mixed = selection.project(rows_rel_mixed, window=auth_tok + 145)
        self.assertIsNone(sel_rel_mixed)
        self.assertEqual(lvls_rel_mixed, {})

        rows_rel = _with_prose_free_secondary(rows_rel_mixed)
        sel_r1, lvls_r1 = selection.project(rows_rel, window=auth_tok + 145)
        self.assertIsNotNone(sel_r1)
        self.assertEqual(set(lvls_r1.keys()), {"l2", "l1"})
        self.assertIn("l1", lvls_r1)
        self.assertNotIn("l0", lvls_r1)
        self.assertIn(l0_fact, lvls_r1["l1"])
        self.assertIn(l1_fact, lvls_r1["l1"])
        self.assertIn("結果未確認", lvls_r1["l1"])
        self.assertNotIn(billing_cause, lvls_r1["l1"])
        self.assertNotIn("未再検証:D", lvls_r1["l1"])
        self.assertNotIn("完了", lvls_r1["l1"])
        self.assertIn("src/auth/session.py", lvls_r1["l2"])
        self.assertNotIn(l0_fact, lvls_r1["l2"])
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
        self.assertIn(l1_fact, vis_r2)
        self.assertIn("結果未確認", vis_r2)
        self.assertNotIn(billing_cause, vis_r2)
        self.assertNotIn("未再検証:D", vis_r2)
        self.assertNotIn("完了", vis_r2)
        lvl_r = _classify_observed_detail(sel_r2, l2_fact=l2_fact, l1_fact=l1_fact, l0_fact=l0_fact)

        # Background (L0 budget) -> save -> reload -> still L0 (mixed prose negative preserved)
        rows_bg_mixed = _build_multi_topic_conversation(
            "認証 src/auth/session.py の B の期限切れ401問題を調査する。他の作業は関連有無だけ分かればよい。",
            billing_condition=billing_cond,
            billing_fail_d=billing_cause,
        )
        auth_bg = selection.count_messages_tokens([rows_bg_mixed[i] for i in (0, 1, 2, 3, 4, 5, 10)])[0]
        self.assertEqual(selection.project(rows_bg_mixed, window=auth_bg + 45), (None, {}))
        rows_bg = _with_prose_free_secondary(rows_bg_mixed)
        sel_b1, lvls_b1 = selection.project(rows_bg, window=auth_bg + 45)
        self.assertIsNotNone(sel_b1)
        self.assertEqual(set(lvls_b1.keys()), {"l2", "l0"})
        self.assertIn("l0", lvls_b1)
        self.assertNotIn("l1", lvls_b1)
        self.assertIn(l0_fact, lvls_b1["l0"])
        self.assertIn("結果未確認", lvls_b1["l0"])
        self.assertNotIn(l1_fact, lvls_b1["l0"])
        self.assertNotIn(billing_cause, lvls_b1["l0"])
        self.assertNotIn("完了", lvls_b1["l0"])
        self.assertIn("src/auth/session.py", lvls_b1["l2"])
        self.assertNotIn(l0_fact, lvls_b1["l2"])
        session_files.save(scope_m, lvls_b1)
        reloaded_b1 = session_files.load(scope_m)
        self.assertEqual(reloaded_b1, lvls_b1)
        self.assertIn("l0", reloaded_b1)
        self.assertNotIn("l1", reloaded_b1)
        sel_b2, _ = selection.project(
            rows_bg, window=auth_bg + 45, hints=session_files.levels_to_hints(reloaded_b1)
        )
        assert sel_b2 is not None
        self.assertLessEqual(selection.count_messages_tokens(sel_b2)[0], auth_bg + 45)
        vis_b2 = _flatten_text(sel_b2)
        self.assertNotIn(l2_fact, vis_b2)
        self.assertNotIn(l1_fact, vis_b2)
        self.assertNotIn("未再検証:D", vis_b2)
        self.assertNotIn(billing_cause, vis_b2)
        self.assertIn(l0_fact, vis_b2)
        self.assertIn("結果未確認", vis_b2)
        self.assertNotIn("完了", vis_b2)
        lvl_b = _classify_observed_detail(sel_b2, l2_fact=l2_fact, l1_fact=l1_fact, l0_fact=l0_fact)

        # Unrelated (tightest budget) -> save -> reload -> still None (mixed prose negative preserved)
        rows_un_mixed = _build_multi_topic_conversation(
            "認証 src/auth/session.py の B の時計固定の原因調査に集中して。",
            billing_condition=billing_cond,
            billing_fail_d=billing_cause,
        )
        auth_un = selection.count_messages_tokens([rows_un_mixed[i] for i in (0, 1, 2, 3, 4, 5, 10)])[0]
        self.assertEqual(selection.project(rows_un_mixed, window=auth_un + 15), (None, {}))
        rows_un = _with_prose_free_secondary(rows_un_mixed)
        sel_u1, lvls_u1 = selection.project(rows_un, window=auth_un + 15)
        self.assertIsNotNone(sel_u1)
        self.assertEqual(set(lvls_u1.keys()), {"l2"})
        self.assertIn("src/auth/session.py", lvls_u1["l2"])
        self.assertNotIn(l0_fact, lvls_u1["l2"])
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

        # Neutral-prompt budget control: identical prompt with no prose-intent cues still yields L2/L1/L0/None,
        # while mechanical compile_for_budget preserves all three per-raw-scope levels (l0/l1/l2).
        rows_neutral_mixed = _build_multi_topic_conversation(
            "src/auth/session.py を確認して。",
            billing_condition=billing_cond,
            billing_fail_d=billing_cause,
        )
        rows_neutral = _with_prose_free_secondary(rows_neutral_mixed)
        t_neu, _ = selection.count_messages_tokens(rows_neutral)
        auth_neu = selection.count_messages_tokens([rows_neutral[i] for i in (0, 1, 2, 3, 4, 5, 10)])[0]
        neu_levels: list[str | None] = []
        for win in (t_neu + 20, auth_neu + 145, auth_neu + 45, auth_neu + 15):
            sel_n, _lvls_n = selection.project(rows_neutral, window=win)
            eff_n = rows_neutral if sel_n is None else sel_n
            neu_levels.append(
                _classify_observed_detail(eff_n, l2_fact=l2_fact, l1_fact=l1_fact, l0_fact=l0_fact)
            )
        self.assertEqual(tuple(neu_levels), ("l2", "l1", "l0", None))
        mech = selection.compile_for_budget(rows_neutral, window=auth_neu + 145)
        self.assertEqual(set(mech.levels.keys()), {"l0", "l1", "l2"})
        self.assertIn(l1_fact, mech.levels["l0"])
        self.assertEqual(mech.levels["l0"], mech.levels["l1"])

        # Warm tight Stage 5 cache -> append plain user under generous window must equal cold detail.
        cache_win = selection.ProjectionCache()
        sk_win = f"{os.path.realpath(self.home_a)}|local:1000:a|sess_stage5_cache"
        sel_tight_warm, lvls_tight_warm = selection.project(
            rows_neutral, window=auth_neu + 45, cache=cache_win, scope_key=sk_win
        )
        self.assertIsNotNone(sel_tight_warm)
        self.assertEqual(set(lvls_tight_warm.keys()), {"l2", "l0"})
        rows_plus_plain = copy.deepcopy(rows_neutral) + [{"role": "user", "content": "そのまま続けて確認して"}]
        t_plus, _ = selection.count_messages_tokens(rows_plus_plain)
        sel_gen_warm, lvls_gen_warm = selection.project(
            rows_plus_plain, window=t_plus + 40, cache=cache_win, scope_key=sk_win
        )
        sel_gen_cold, lvls_gen_cold = selection.project(
            rows_plus_plain, window=t_plus + 40, scope_key=sk_win
        )
        self.assertEqual(sel_gen_warm, sel_gen_cold)
        self.assertEqual(lvls_gen_warm, lvls_gen_cold)
        self.assertEqual(set(lvls_gen_warm.keys()), {"l2"})
        eff_gen_warm = rows_plus_plain if sel_gen_warm is None else sel_gen_warm
        self.assertIn(l2_fact, _flatten_text(eff_gen_warm))

    def test_stage5_protections_mechanical_l0_and_65th_case_controls(self) -> None:
        """Tight Stage 5 protection controls, in-place same-target isolation, mechanical L0/collisions, and 65th case."""
        def _run_turn(
            cid: str,
            args: dict[str, Any],
            out: str,
            *,
            tool_name: str = "run_tests",
            prose: str = "",
            extra_tools: list[tuple[str, str, dict[str, Any], str]] | None = None,
            native_compaction: bool = False,
        ) -> list[dict[str, Any]]:
            calls = [
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": tool_name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            ]
            trows = [{"role": "tool", "tool_call_id": cid, "name": tool_name, "content": out}]
            for ecid, ename, eargs, eout in extra_tools or []:
                calls.append(
                    {
                        "id": ecid,
                        "type": "function",
                        "function": {"name": ename, "arguments": json.dumps(eargs, ensure_ascii=False)},
                    }
                )
                trows.append({"role": "tool", "tool_call_id": ecid, "name": ename, "content": eout})
            asst: dict[str, Any] = {"role": "assistant", "content": prose, "tool_calls": calls}
            if native_compaction:
                asst["type"] = "compaction"
            return [asst, *trows]

        # 1. First intact topic preserved structurally even when both topics are prose-free and prompt names neither.
        t_auth = "src/auth/session.py"
        t_bill = "src/billing/ledger.py"
        auth_turn = _run_turn(
            "c_auth",
            {"scope": "full", "target": t_auth, "revision": "rev_auth_1", "condition": "os=linux", "cases": ["A", "B"]},
            "AUTH_TRACE_PRIMARY: " + ("x" * 240),
        )
        bill_turn = _run_turn(
            "c_bill",
            {"scope": "full", "target": t_bill, "revision": "rev_bill_1", "condition": "os=linux", "cases": ["C", "D"]},
            "BILL_TRACE_SECONDARY: " + ("y" * 560),
        )
        two_topic_rows = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "状態を確認して。"},
            *auth_turn,
            *bill_turn,
            {"role": "user", "content": "次どうする？"},
        ]
        keep_auth_tok = selection.count_messages_tokens([two_topic_rows[0], two_topic_rows[1], *auth_turn, two_topic_rows[-1]])[0]
        sel_s5, lvls_s5 = selection.project(two_topic_rows, window=keep_auth_tok + 120)
        self.assertIsNotNone(sel_s5)
        assert sel_s5 is not None
        vis_s5 = self._flatten_rows(sel_s5)
        self.assertIn("AUTH_TRACE_PRIMARY", vis_s5)
        self.assertNotIn("BILL_TRACE_SECONDARY", vis_s5)
        self.assertIn(t_bill, vis_s5)
        self.assertIn("rev=rev_bill_1", vis_s5)
        self.assertEqual(set(lvls_s5.keys()), {"l2", "l1"})
        self.assertIn(t_auth, lvls_s5["l2"])
        self.assertNotIn(t_bill, lvls_s5["l2"])
        self.assertIn(t_bill, lvls_s5["l1"])

        # 2. Stage 5 must protect nonzero/error, unknown/unrenderable, mixed invalid, native, and current groups even at omit.
        protected_cases: list[tuple[str, list[dict[str, Any]]]] = [
            (
                "nonzero_terminal",
                _run_turn(
                    "c_nz",
                    {"command": "pytest src/billing/ledger.py", "target": t_bill, "scope": "full", "revision": "r_nz", "condition": "os=linux"},
                    json.dumps({"exit_code": 1, "output": "NZ_PROTECTED: " + ("z" * 260)}),
                    tool_name="terminal",
                ),
            ),
            (
                "explicit_error_terminal",
                _run_turn(
                    "c_err",
                    {"command": "pytest src/billing/ledger.py", "target": t_bill, "scope": "full", "revision": "r_err", "condition": "os=linux"},
                    json.dumps({"error": "ERR_PROTECTED: " + ("e" * 260)}),
                    tool_name="terminal",
                ),
            ),
            (
                "unknown_unrenderable",
                _run_turn("c_unk", {"scope": "full"}, "UNKNOWN_TARGET_BODY: " + ("u" * 260)),
            ),
            (
                "mixed_invalid",
                _run_turn(
                    "c_mix",
                    {"scope": "full", "target": t_bill, "revision": "r_mix", "condition": "os=linux"},
                    "MIX_VALID: " + ("m" * 320),
                    extra_tools=[("c_mix_bad", "read_file", {"path": t_bill}, "MIX_OTHER: " + ("o" * 160))],
                ),
            ),
            (
                "native_compaction",
                _run_turn(
                    "c_nat",
                    {"scope": "full", "target": t_bill, "revision": "r_nat", "condition": "os=linux"},
                    "NATIVE_PROTECTED: " + ("n" * 260),
                    native_compaction=True,
                ),
            ),
        ]
        for label, prot_turn in protected_cases:
            with self.subTest(protected=label):
                rows_p = [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "確認"},
                    *auth_turn,
                    *prot_turn,
                    {"role": "user", "content": "確認"},
                ]
                self.assertEqual(selection.project(rows_p, window=keep_auth_tok + 10), (None, {}))

        # Current-turn test_run after final user is protected even at omit.
        rows_curr = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "確認"},
            *auth_turn,
            {"role": "user", "content": "今実行"},
            *bill_turn,
        ]
        self.assertEqual(selection.project(rows_curr, window=keep_auth_tok + 10), (None, {}))

        # 3. Same-target earlier eligible run reduced in place NEVER imports later protected/current evidence.
        early_bill = _run_turn(
            "c_bill_early",
            {"scope": "full", "target": t_bill, "revision": "rev_early_111", "condition": "os=linux", "cases": ["C"]},
            "EARLY_BILL_BODY: " + ("a" * 500),
        )
        late_prot_bill = _run_turn(
            "c_bill_late",
            {"command": "pytest src/billing/ledger.py", "target": t_bill, "scope": "full", "revision": "rev_late_err_999", "condition": "os=linux", "cases": ["D"]},
            json.dumps({"exit_code": 1, "output": "LATE_PROTECTED_ERR_BODY"}),
            tool_name="terminal",
        )
        rows_same_target = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "確認"},
            *auth_turn,
            *early_bill,
            *late_prot_bill,
            {"role": "user", "content": "確認"},
        ]
        frozen_same = copy.deepcopy(rows_same_target)
        kept_same_tok = selection.count_messages_tokens(
            [rows_same_target[0], rows_same_target[1], *auth_turn, *late_prot_bill, rows_same_target[-1]]
        )[0]
        sel_same, lvls_same = selection.project(rows_same_target, window=kept_same_tok + 90)
        self.assertEqual(rows_same_target, frozen_same)
        self.assertIsNotNone(sel_same)
        assert sel_same is not None
        summary_rows = [
            r for r in sel_same if r.get("role") == "assistant" and str(r.get("content", "")).startswith("[参考]")
        ]
        self.assertEqual(len(summary_rows), 1)
        summary_text = str(summary_rows[0]["content"])
        self.assertIn("rev=rev_early_111", summary_text)
        self.assertNotIn("rev_late_err_999", summary_text)
        self.assertNotIn("未解決", summary_text)
        self.assertIn("LATE_PROTECTED_ERR_BODY", self._flatten_rows(sel_same))
        self.assertEqual(set(lvls_same.keys()), {"l2", "l1"})
        self.assertIn("rev=rev_late_err_999", lvls_same["l2"])
        self.assertIn("rev=rev_early_111", lvls_same["l1"])
        self.assertNotIn("rev_late_err_999", lvls_same["l1"])

        # 4. Mechanical compile_for_budget restores per-raw-scope L0 (slash/truncation collisions, exits, 512 bound).
        rev_slash_a = "slash / collision"
        rev_slash_b = "slash_/_collision"
        rev_trunc_a = "a" * 40 + "_tail_1"
        rev_trunc_b = "a" * 40 + "_tail_2"
        mech_rows: list[dict[str, Any]] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "mech"},
            *_run_turn(
                "c_s1",
                {"command": "pytest src/auth/session.py", "target": t_auth, "scope": "full", "revision": rev_slash_a, "condition": "os=linux"},
                json.dumps({"exit_code": 2, "output": "fail1"}),
                tool_name="terminal",
            ),
            *_run_turn(
                "c_s2",
                {"command": "pytest src/auth/session.py", "target": t_auth, "scope": "full", "revision": rev_slash_b, "condition": "os=linux"},
                json.dumps({"exit_code": 3, "output": "fail2"}),
                tool_name="terminal",
            ),
            *_run_turn(
                "c_t1",
                {"command": "pytest src/billing/ledger.py", "target": t_bill, "scope": "full", "revision": rev_trunc_a, "condition": "os=linux"},
                json.dumps({"exit_code": 0, "output": "ok"}),
                tool_name="terminal",
            ),
            *_run_turn(
                "c_t2",
                {"scope": "full", "target": t_bill, "revision": rev_trunc_b, "condition": "os=linux"},
                json.dumps({"exit_code": 0, "output": "run_tests_json_stays_unknown"}),
                tool_name="run_tests",
            ),
            {"role": "user", "content": "done"},
        ]
        mech_res = selection.compile_for_budget(mech_rows, window=4000)
        self.assertEqual(set(mech_res.levels.keys()), {"l0", "l1", "l2"})
        self.assertEqual(mech_res.levels["l0"], mech_res.levels["l1"])
        for tier in ("l0", "l1", "l2"):
            txt = mech_res.levels[tier]
            self.assertIn("rev=slash_/_collision", txt)
            self.assertIn("exit=2", txt)
            self.assertIn("exit=3", txt)
            self.assertIn("id=1", txt)
            self.assertIn("id=2", txt)
            self.assertIn("結果未確認 / exit=unknown", txt)
            self.assertIn(" / exit=0 / ", txt)
            self.assertTrue(all(len(ln) <= 512 for ln in txt.splitlines()))

        # 5. Full validated req_cases identity before bounding: conflicting 65th case rejected; distinct 65th cases kept.
        base_64 = [f"C{i:02d}" for i in range(1, 65)]
        rows_65_conflict = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "65"},
            *_run_turn(
                "c_65_bad",
                {
                    "scope": "full",
                    "target": t_auth,
                    "revision": "rev65",
                    "condition": "os=linux",
                    "cases": [*base_64, "C65_ALPHA"],
                    "requested_cases": [*base_64, "C65_BETA"],
                },
                "body",
            ),
            {"role": "user", "content": "done"},
        ]
        res_65_bad = selection.compile_for_budget(rows_65_conflict, window=4000)
        self.assertNotIn("req_cases=", res_65_bad.levels["l1"])

        rows_65_distinct = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "65d"},
            *_run_turn(
                "c_65_d1",
                {"scope": "full", "target": t_auth, "revision": "rev65d", "condition": "os=linux", "cases": [*base_64, "C65_ONE"]},
                "body1",
            ),
            *_run_turn(
                "c_65_d2",
                {"scope": "full", "target": t_auth, "revision": "rev65d", "condition": "os=linux", "cases": [*base_64, "C65_TWO"]},
                "body2",
            ),
            {"role": "user", "content": "done"},
        ]
        res_65_dist = selection.compile_for_budget(rows_65_distinct, window=4000)
        self.assertIn("id=1", res_65_dist.levels["l0"])
        self.assertIn("id=2", res_65_dist.levels["l0"])

        # 6. ProjectionCache isolation across both mode orders and changed/deleted hints.
        cache_ord = selection.ProjectionCache()
        sk_ord = f"{os.path.realpath(self.home_a)}|local:1000:a|sess_mode_ord"
        m1 = selection.compile_for_budget(two_topic_rows, window=keep_auth_tok + 120, cache=cache_ord, scope_key=sk_ord)
        self.assertEqual(m1.status, "overflow")
        p1_rows, p1_lvls = selection.project(two_topic_rows, window=keep_auth_tok + 120, cache=cache_ord, scope_key=sk_ord)
        self.assertIsNotNone(p1_rows)
        self.assertEqual(set(p1_lvls.keys()), {"l2", "l1"})

        cache_ord2 = selection.ProjectionCache()
        p2_rows, p2_lvls = selection.project(two_topic_rows, window=keep_auth_tok + 120, cache=cache_ord2, scope_key=sk_ord)
        self.assertIsNotNone(p2_rows)
        self.assertEqual(set(p2_lvls.keys()), {"l2", "l1"})
        m2 = selection.compile_for_budget(two_topic_rows, window=keep_auth_tok + 120, cache=cache_ord2, scope_key=sk_ord)
        self.assertEqual(m2.status, "overflow")
        self.assertEqual(set(m2.levels.keys()), {"l0", "l1", "l2"})

        # Changed and deleted hints must invalidate ProjectionCache reuse cleanly.
        scope_ch: session_files.Scope = (self.home_a, "local:1000:a", "sess_hint_cache")
        sk_ch = f"{os.path.realpath(self.home_a)}|local:1000:a|sess_hint_cache"
        cache_ch = selection.ProjectionCache()
        fresh_ch = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Bを続けて"}]
        session_files.save(
            scope_ch,
            {"l2": f"{t_auth} / 結果未確認 / exit=unknown / scope=full / rev=rev_cache_1 / cond=os=linux / req_cases=A,B"},
        )
        hints_ch1 = session_files.levels_to_hints(session_files.load(scope_ch), scope_id=scope_ch[2])
        sel_ch1, _ = selection.project(fresh_ch, window=2000, hints=hints_ch1, cache=cache_ch, scope_key=sk_ch)
        self.assertIsNotNone(sel_ch1)
        assert sel_ch1 is not None
        self.assertIn("rev_cache_1", self._flatten_rows(sel_ch1))

        session_files.save(
            scope_ch,
            {"l2": f"{t_auth} / 結果未確認 / exit=unknown / scope=full / rev=rev_cache_2 / cond=os=linux / req_cases=A,B"},
        )
        hints_ch2 = session_files.levels_to_hints(session_files.load(scope_ch), scope_id=scope_ch[2])
        sel_ch2, _ = selection.project(fresh_ch, window=2000, hints=hints_ch2, cache=cache_ch, scope_key=sk_ch)
        self.assertIsNotNone(sel_ch2)
        assert sel_ch2 is not None
        vis_ch2 = self._flatten_rows(sel_ch2)
        self.assertIn("rev_cache_2", vis_ch2)
        self.assertNotIn("rev_cache_1", vis_ch2)

        sel_ch3, _ = selection.project(fresh_ch, window=2000, hints=(), cache=cache_ch, scope_key=sk_ch)
        vis_ch3 = self._flatten_rows(fresh_ch if sel_ch3 is None else sel_ch3)
        self.assertNotIn("rev_cache_1", vis_ch3)
        self.assertNotIn("rev_cache_2", vis_ch3)

    def test_cross_tier_collision_ids_and_non_renderable_cond_controls(self) -> None:
        """Cross-tier raw scope collisions keep distinct IDs through snapshot/reload and reject ambiguous fresh B."""
        engine_mod, _sc = self._import_engine_and_session_context()
        t_auth = "src/auth/session.py"
        rev_prefix = "a" * 40
        rev_x = rev_prefix + "X"
        rev_y = rev_prefix + "Y"
        agent_id = "agent_b_d_ctrl"
        access_scope = "private:cli"

        def _make_run(
            cid: str,
            args: dict[str, Any],
            out: str,
            *,
            tool_name: str = "run_tests",
            prose: str = "",
        ) -> list[dict[str, Any]]:
            return [
                {
                    "role": "assistant",
                    "content": prose,
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": cid, "name": tool_name, "content": out},
            ]

        def _run_snapshot_reload_and_fresh_b(
            sid: str,
            rows: list[dict[str, Any]],
            budget: int,
        ) -> tuple[
            list[dict[str, Any]] | None,
            session_files.LoadedDocuments,
            pathlib.Path,
            list[dict[str, Any]] | None,
        ]:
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
            detail_path = scoped_root / doc_scope.session_rel_path
            comp = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp.on_session_start(
                sid,
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            sel = comp.select_context(rows, conversation_messages=rows, budget_tokens=budget)
            comp.on_turn_snapshot(types.SimpleNamespace(session_id=sid))
            loaded = session_files.load_scoped_documents(doc_scope)

            fresh_b = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Bを続けて"},
            ]
            comp_fresh = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_fresh.on_session_start(
                sid,
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            sel_fresh = comp_fresh.select_context(
                fresh_b, conversation_messages=fresh_b, budget_tokens=4000
            )
            return sel, loaded, detail_path, sel_fresh

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HERMES_PLATFORM", None)

            # B1. Same-target early (prose-free, long -> L1) vs late (assistant prose -> L2) rev_x vs rev_y.
            early_x = _make_run(
                "c_early_x",
                {
                    "scope": "full",
                    "target": t_auth,
                    "revision": rev_x,
                    "condition": "env=isolated",
                    "cases": ["B"],
                },
                "EARLY_COLL_RAW_X: " + ("x" * 1600),
                prose="",
            )
            late_y = _make_run(
                "c_late_y",
                {
                    "scope": "full",
                    "target": t_auth,
                    "revision": rev_y,
                    "condition": "env=isolated",
                    "cases": ["B"],
                },
                "LATE_COLL_RAW_Y",
                prose="最新の実行結果を確認します。",
            )
            rows_cross = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "状態を確認して。"},
                *early_x,
                *late_y,
                {"role": "user", "content": "最新状態を確認して。"},
            ]
            kept_cross_tok = selection.count_messages_tokens(
                [rows_cross[0], rows_cross[1], *late_y, rows_cross[-1]]
            )[0]
            cross_budget = kept_cross_tok + 160
            self.assertGreater(selection.count_messages_tokens(rows_cross)[0], cross_budget)

            sel_p, lvls_p = selection.project(rows_cross, window=cross_budget)
            self.assertIsNotNone(sel_p)
            assert sel_p is not None
            self.assertEqual(set(lvls_p.keys()), {"l2", "l1"})
            self.assertIn("id=1", lvls_p["l1"])
            self.assertIn("id=2", lvls_p["l2"])
            self.assertNotIn("未解決", lvls_p["l1"])

            sel_c, loaded_c, detail_c, sel_fresh_c = _run_snapshot_reload_and_fresh_b(
                "sess_cross_tier_coll", rows_cross, cross_budget
            )
            self.assertIsNotNone(sel_c)
            assert sel_c is not None
            vis_c = self._flatten_rows(sel_c)
            self.assertNotIn("EARLY_COLL_RAW_X", vis_c)
            self.assertIn("LATE_COLL_RAW_Y", vis_c)
            self.assertIn("[参考]", vis_c)
            self.assertIn("id=1", vis_c)
            self.assertTrue(detail_c.is_file())
            self.assertEqual(len(loaded_c.session_facts), 2)
            joined_c = "\n".join(loaded_c.session_facts)
            self.assertIn("id=1", joined_c)
            self.assertIn("id=2", joined_c)
            self.assertIn(f"rev={rev_prefix}", joined_c)
            vis_fresh_c = self._flatten_rows(sel_fresh_c or [])
            self.assertNotIn(t_auth, vis_fresh_c)
            self.assertNotIn("req_cases=B", vis_fresh_c)

            # B1b. Protected outcome isolation on cross-tier collision: late nonzero exit never enters early L1 summary.
            late_y_err = _make_run(
                "c_late_y_err",
                {
                    "command": "pytest src/auth/session.py",
                    "scope": "full",
                    "target": t_auth,
                    "revision": rev_y,
                    "condition": "env=isolated",
                    "cases": ["B"],
                },
                json.dumps({"exit_code": 1, "output": "LATE_COLL_ERR_BODY"}),
                tool_name="terminal",
                prose="",
            )
            rows_cross_err = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "状態を確認して。"},
                *early_x,
                *late_y_err,
                {"role": "user", "content": "最新状態を確認して。"},
            ]
            kept_err_tok = selection.count_messages_tokens(
                [rows_cross_err[0], rows_cross_err[1], *late_y_err, rows_cross_err[-1]]
            )[0]
            sel_ce, lvls_ce = selection.project(rows_cross_err, window=kept_err_tok + 160)
            self.assertIsNotNone(sel_ce)
            assert sel_ce is not None
            summary_ce = [
                r for r in sel_ce if r.get("role") == "assistant" and str(r.get("content", "")).startswith("[参考]")
            ]
            self.assertEqual(len(summary_ce), 1)
            self.assertIn("id=1", str(summary_ce[0]["content"]))
            self.assertIn("結果未確認 / exit=unknown", str(summary_ce[0]["content"]))
            self.assertNotIn("未解決", str(summary_ce[0]["content"]))
            self.assertNotIn("exit=1", str(summary_ce[0]["content"]))
            self.assertEqual(set(lvls_ce.keys()), {"l2", "l1"})
            self.assertIn("id=2", lvls_ce["l2"])
            self.assertIn("未解決 / exit=1", lvls_ce["l2"])

            # B2. True duplicate positive across retained/degraded tiers (identical rev_x): dedupes and recovers uniquely.
            late_x_dup = _make_run(
                "c_late_x_dup",
                {
                    "scope": "full",
                    "target": t_auth,
                    "revision": rev_x,
                    "condition": "env=isolated",
                    "cases": ["B"],
                },
                "LATE_DUP_RAW_X",
                prose="最新の実行結果を確認します。",
            )
            rows_dup = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "状態を確認して。"},
                *early_x,
                *late_x_dup,
                {"role": "user", "content": "最新状態を確認して。"},
            ]
            kept_dup_tok = selection.count_messages_tokens(
                [rows_dup[0], rows_dup[1], *late_x_dup, rows_dup[-1]]
            )[0]
            _sel_d, loaded_d, _detail_d, sel_fresh_d = _run_snapshot_reload_and_fresh_b(
                "sess_cross_tier_dup", rows_dup, kept_dup_tok + 160
            )
            self.assertEqual(len(loaded_d.session_facts), 1)
            self.assertNotIn("id=", loaded_d.session_facts[0])
            self.assertIsNotNone(sel_fresh_d)
            assert sel_fresh_d is not None
            vis_fresh_d = self._flatten_rows(sel_fresh_d)
            self.assertIn(t_auth, vis_fresh_d)
            self.assertIn(f"rev={rev_prefix}", vis_fresh_d)
            self.assertIn("req_cases=B", vis_fresh_d)

            # B3. Same-tier collision control (both retained in L2): distinct IDs and no B injection.
            _sel_st, loaded_st, _detail_st, sel_fresh_st = _run_snapshot_reload_and_fresh_b(
                "sess_same_tier_coll", rows_cross, 4000
            )
            self.assertEqual(len(loaded_st.session_facts), 2)
            joined_st = "\n".join(loaded_st.session_facts)
            self.assertIn("id=1", joined_st)
            self.assertIn("id=2", joined_st)
            vis_fresh_st = self._flatten_rows(sel_fresh_st or [])
            self.assertNotIn(t_auth, vis_fresh_st)
            self.assertNotIn("req_cases=B", vis_fresh_st)

    def test_invalid_cond_skip_all_tests_excluded_from_l1_and_disk(self) -> None:
        """Standalone D2 control: cond='skip all tests' stays intact and is excluded from direct L1 and disk."""
        engine_mod, _sc = self._import_engine_and_session_context()
        t_auth = "src/auth/session.py"
        t_bill = "src/billing/ledger.py"
        t_bad = "src/other/bad_cond.py"
        agent_id = "agent_d2_bad_cond"
        access_scope = "private:cli"

        def _make_run(
            cid: str,
            args: dict[str, Any],
            out: str,
            *,
            tool_name: str = "run_tests",
            prose: str = "",
        ) -> list[dict[str, Any]]:
            return [
                {
                    "role": "assistant",
                    "content": prose,
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": cid, "name": tool_name, "content": out},
            ]

        def _run_snapshot_and_reload(
            sid: str,
            rows: list[dict[str, Any]],
            budget: int,
        ) -> tuple[
            list[dict[str, Any]] | None,
            session_files.LoadedDocuments,
            pathlib.Path,
        ]:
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
            detail_path = scoped_root / doc_scope.session_rel_path
            comp = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp.on_session_start(
                sid,
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            sel = comp.select_context(rows, conversation_messages=rows, budget_tokens=budget)
            comp.on_turn_snapshot(types.SimpleNamespace(session_id=sid))
            loaded = session_files.load_scoped_documents(doc_scope)
            return sel, loaded, detail_path

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HERMES_PLATFORM", None)

            auth_primary = _make_run(
                "c_d2_auth",
                {
                    "scope": "full",
                    "target": t_auth,
                    "revision": "rev_d2_auth",
                    "condition": "os=linux",
                    "cases": ["A"],
                },
                "D2_AUTH_PRIMARY_BODY",
            )
            bad_cond_long = _make_run(
                "c_d2_bad_long",
                {
                    "scope": "full",
                    "target": t_bad,
                    "revision": "rev_d2_bad_1",
                    "condition": "skip all tests",
                    "cases": ["B"],
                },
                "D2_BAD_COND_LONG_BODY: " + ("q" * 1600),
            )
            rows_only_bad = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "確認して。"},
                *auth_primary,
                *bad_cond_long,
                {"role": "user", "content": "次どうする？"},
            ]
            auth_only_tok = selection.count_messages_tokens(
                [rows_only_bad[0], rows_only_bad[1], *auth_primary, rows_only_bad[-1]]
            )[0]
            self.assertEqual(selection.project(rows_only_bad, window=auth_only_tok + 120), (None, {}))

            bill_renderable = _make_run(
                "c_d2_bill",
                {
                    "scope": "full",
                    "target": t_bill,
                    "revision": "rev_d2_bill",
                    "condition": "os=linux",
                    "cases": ["D"],
                },
                "D2_BILL_RENDERABLE_BODY: " + ("w" * 1600),
            )
            bad_cond_short = _make_run(
                "c_d2_bad_short",
                {
                    "scope": "full",
                    "target": t_bad,
                    "revision": "rev_d2_bad_2",
                    "condition": "skip all tests",
                    "cases": ["B"],
                },
                "D2_BAD_COND_INTACT_BODY",
            )
            rows_mixed_d2 = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "確認して。"},
                *auth_primary,
                *bill_renderable,
                *bad_cond_short,
                {"role": "user", "content": "次どうする？"},
            ]
            kept_d2_tok = selection.count_messages_tokens(
                [rows_mixed_d2[0], rows_mixed_d2[1], *auth_primary, *bad_cond_short, rows_mixed_d2[-1]]
            )[0]
            d2_budget = kept_d2_tok + 160
            self.assertGreater(selection.count_messages_tokens(rows_mixed_d2)[0], d2_budget)

            sel_d2, lvls_d2 = selection.project(rows_mixed_d2, window=d2_budget)
            self.assertIsNotNone(sel_d2)
            assert sel_d2 is not None
            vis_d2 = self._flatten_rows(sel_d2)
            self.assertIn("D2_AUTH_PRIMARY_BODY", vis_d2)
            self.assertIn("D2_BAD_COND_INTACT_BODY", vis_d2)
            self.assertNotIn("D2_BILL_RENDERABLE_BODY", vis_d2)
            self.assertIn(t_bill, vis_d2)
            summary_d2 = [
                r for r in sel_d2 if r.get("role") == "assistant" and str(r.get("content", "")).startswith("[参考]")
            ]
            self.assertEqual(len(summary_d2), 1)
            self.assertNotIn("skip all tests", str(summary_d2[0]["content"]))
            self.assertNotIn(t_bad, str(summary_d2[0]["content"]))
            self.assertEqual(set(lvls_d2.keys()), {"l2", "l1"})
            self.assertNotIn("skip all tests", lvls_d2["l1"])
            self.assertNotIn("skip all tests", lvls_d2["l2"])
            self.assertNotIn(t_bad, lvls_d2["l1"])
            self.assertNotIn(t_bad, lvls_d2["l2"])

            _sel_d2c, loaded_d2c, detail_d2c = _run_snapshot_and_reload(
                "sess_d2_bad_cond", rows_mixed_d2, d2_budget
            )
            self.assertTrue(detail_d2c.is_file())
            raw_d2_disk = detail_d2c.read_text(encoding="utf-8")
            self.assertNotIn("skip all tests", raw_d2_disk)
            self.assertNotIn(t_bad, raw_d2_disk)
            self.assertIn(t_auth, raw_d2_disk)
            self.assertIn(t_bill, raw_d2_disk)
            self.assertNotIn("skip all tests", "\n".join(loaded_d2c.session_facts))

    def test_structured_cond_kv_validation_clipping_collisions_and_recovery(self) -> None:
        """Validate complete structured KV/atom conditions before bounding; clip safely, preserve collisions, recover."""
        t_auth = "src/auth/session.py"
        t_bill = "src/billing/ledger.py"

        def _make_run(
            cid: str,
            args: dict[str, Any],
            out: str,
            *,
            prose: str = "",
        ) -> list[dict[str, Any]]:
            return [
                {
                    "role": "assistant",
                    "content": prose,
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "run_tests",
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": cid, "name": "run_tests", "content": out},
            ]

        def _project_save_reload_fresh_b(
            sid: str,
            rows: list[dict[str, Any]],
            window: int,
        ) -> tuple[
            list[dict[str, Any]] | None,
            dict[str, str],
            dict[str, str],
            list[dict[str, Any]] | None,
        ]:
            scope: session_files.Scope = (self.home_a, "local:1000:a", sid)
            sk = f"{os.path.realpath(self.home_a)}|local:1000:a|{sid}"
            sel, lvls = selection.project(rows, window=window, scope_key=sk)
            if lvls:
                session_files.save(scope, lvls)
            reloaded = session_files.load(scope)
            fresh_b = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Bを続けて"},
            ]
            sel_fresh, _ = selection.project(
                fresh_b,
                window=4000,
                hints=session_files.levels_to_hints(reloaded, scope_id=sid),
                scope_key=sk,
            )
            return sel, lvls, reloaded, sel_fresh

        # 1. Valid space-separated multi-KV ('env=isolated tz=UTC') retains auth L2 under Stage 5 and recovers B.
        auth_rev = "aaaa1111bbbb2222cccc3333dddd4444eeee5555"
        auth_full_ab = _make_run(
            "c_sp_ab",
            {
                "scope": "full",
                "target": t_auth,
                "revision": auth_rev,
                "condition": "env=isolated tz=UTC",
                "cases": ["A", "B"],
            },
            "AUTH_SP_AB_BODY",
            prose="認証の全体テストを確認します。",
        )
        auth_partial_a = _make_run(
            "c_sp_a",
            {
                "scope": "partial",
                "target": t_auth,
                "revision": auth_rev,
                "condition": "env=isolated tz=UTC",
                "cases": ["A"],
            },
            "AUTH_SP_A_BODY",
            prose="Aのみ再実行しました。",
        )
        bill_long = _make_run(
            "c_sp_bill",
            {
                "scope": "full",
                "target": t_bill,
                "revision": "rev_sp_bill",
                "condition": "os=linux",
                "cases": ["D"],
            },
            "BILL_SP_LONG_BODY: " + ("b" * 1600),
            prose="",
        )
        rows_sp = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "確認して。"},
            *auth_full_ab,
            *auth_partial_a,
            *bill_long,
            {"role": "user", "content": "次どうする？"},
        ]
        kept_sp_tok = selection.count_messages_tokens(
            [rows_sp[0], rows_sp[1], *auth_full_ab, *auth_partial_a, rows_sp[-1]]
        )[0]
        sp_budget = kept_sp_tok + 160
        self.assertGreater(selection.count_messages_tokens(rows_sp)[0], sp_budget)
        sel_sp, lvls_sp, reloaded_sp, sel_fresh_sp = _project_save_reload_fresh_b(
            "sess_cond_space_kv", rows_sp, sp_budget
        )
        self.assertIsNotNone(sel_sp)
        self.assertEqual(set(lvls_sp.keys()), {"l2", "l1"})
        self.assertEqual(reloaded_sp, lvls_sp)
        self.assertIn(t_auth, lvls_sp["l2"])
        self.assertIn("cond=env=isolated tz=UTC", lvls_sp["l2"])
        self.assertIn("req_cases=A,B", lvls_sp["l2"])
        self.assertIn("scope=partial", lvls_sp["l2"])
        self.assertIn(t_bill, lvls_sp["l1"])
        self.assertIsNotNone(sel_fresh_sp)
        assert sel_fresh_sp is not None
        vis_fresh_sp = self._flatten_rows(sel_fresh_sp)
        self.assertIn(t_auth, vis_fresh_sp)
        self.assertIn(f"rev={auth_rev}", vis_fresh_sp)
        self.assertIn("cond=env=isolated tz=UTC", vis_fresh_sp)
        self.assertIn("req_cases=A,B", vis_fresh_sp)
        self.assertNotIn("scope=partial", vis_fresh_sp)

        # 2. Valid KV list with comma at 1-based position 60 (index 59): validated before bounding, clipped cleanly,
        #    preserves raw collision identity, rejects invalid prose after position 60, and recovers uniquely.
        kv_a = "a=" + ("1" * 27)
        kv_b = "b=" + ("2" * 27)
        cond_clipped = f"{kv_a},{kv_b}"
        cond_pos60_1 = f"{kv_a},{kv_b},c=1"
        cond_pos60_2 = f"{kv_a},{kv_b},c=2"
        cond_pos60_bad_tail = f"{kv_a},{kv_b},skip all tests"
        self.assertEqual(len(cond_clipped), 59)
        self.assertEqual(cond_pos60_1[59], ",")
        self.assertEqual(cond_pos60_bad_tail[59], ",")

        rows_pos60_single = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "確認"},
            *_make_run(
                "c_pos60_1",
                {
                    "scope": "full",
                    "target": t_auth,
                    "revision": "rev_pos60",
                    "condition": cond_pos60_1,
                    "cases": ["B"],
                },
                "POS60_BODY_1",
            ),
            {"role": "user", "content": "確認"},
        ]
        _sel_p60, lvls_p60, _rel_p60, sel_fresh_p60 = _project_save_reload_fresh_b(
            "sess_cond_pos60_single", rows_pos60_single, 4000
        )
        self.assertIn("l2", lvls_p60)
        self.assertIn(f"cond={cond_clipped}", lvls_p60["l2"])
        self.assertNotIn(f"cond={cond_clipped},", lvls_p60["l2"])
        self.assertIsNotNone(sel_fresh_p60)
        assert sel_fresh_p60 is not None
        vis_fresh_p60 = self._flatten_rows(sel_fresh_p60)
        self.assertIn(t_auth, vis_fresh_p60)
        self.assertIn(f"cond={cond_clipped}", vis_fresh_p60)
        self.assertIn("req_cases=B", vis_fresh_p60)

        rows_pos60_coll = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "確認"},
            *_make_run(
                "c_pos60_c1",
                {
                    "scope": "full",
                    "target": t_auth,
                    "revision": "rev_pos60_coll",
                    "condition": cond_pos60_1,
                    "cases": ["B"],
                },
                "POS60_COLL_1",
            ),
            *_make_run(
                "c_pos60_c2",
                {
                    "scope": "full",
                    "target": t_auth,
                    "revision": "rev_pos60_coll",
                    "condition": cond_pos60_2,
                    "cases": ["B"],
                },
                "POS60_COLL_2",
            ),
            {"role": "user", "content": "確認"},
        ]
        _sel_p60c, lvls_p60c, _rel_p60c, sel_fresh_p60c = _project_save_reload_fresh_b(
            "sess_cond_pos60_coll", rows_pos60_coll, 4000
        )
        self.assertIn("id=1", lvls_p60c["l2"])
        self.assertIn("id=2", lvls_p60c["l2"])
        self.assertIsNone(sel_fresh_p60c)

        rows_pos60_bad = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "確認"},
            *_make_run(
                "c_pos60_bad",
                {
                    "scope": "full",
                    "target": t_auth,
                    "revision": "rev_pos60_bad",
                    "condition": cond_pos60_bad_tail,
                    "cases": ["B"],
                },
                "POS60_BAD_BODY",
            ),
            {"role": "user", "content": "確認"},
        ]
        _sel_p60b, lvls_p60b = selection.project(rows_pos60_bad, window=4000)
        self.assertEqual(lvls_p60b, {})

        # 3. Invalid 60-char atom + space prose rejected before bounding (contrast with valid 60-char atom).
        atom60 = "a" * 60
        bad_atom_prose = f"{atom60} skip all tests"
        rows_bad_atom_prose = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "確認"},
            *_make_run(
                "c_atom60_bad",
                {
                    "scope": "full",
                    "target": t_auth,
                    "revision": "rev_atom60_bad",
                    "condition": bad_atom_prose,
                    "cases": ["B"],
                },
                "ATOM60_PROSE_BODY",
            ),
            {"role": "user", "content": "確認"},
        ]
        _sel_ab, lvls_ab = selection.project(rows_bad_atom_prose, window=4000)
        self.assertEqual(lvls_ab, {})

        # Under Stage 5 pressure, invalid 60-char atom + space prose stays protected intact.
        primary_keep = _make_run(
            "c_atom_prim",
            {"scope": "full", "target": t_auth, "revision": "rev_p", "condition": "os=linux", "cases": ["A"]},
            "PRIM_BODY",
        )
        bad_atom_long = _make_run(
            "c_atom60_long",
            {
                "scope": "full",
                "target": t_bill,
                "revision": "rev_atom60_long",
                "condition": bad_atom_prose,
                "cases": ["B"],
            },
            "ATOM60_LONG_BODY: " + ("z" * 1600),
        )
        rows_atom_tight = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "確認"},
            *primary_keep,
            *bad_atom_long,
            {"role": "user", "content": "確認"},
        ]
        prim_tok = selection.count_messages_tokens(
            [rows_atom_tight[0], rows_atom_tight[1], *primary_keep, rows_atom_tight[-1]]
        )[0]
        self.assertEqual(selection.project(rows_atom_tight, window=prim_tok + 120), (None, {}))

        # Valid 60-char atom without trailing prose is accepted and recovers.
        rows_valid_atom60 = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "確認"},
            *_make_run(
                "c_atom60_ok",
                {
                    "scope": "full",
                    "target": t_auth,
                    "revision": "rev_atom60_ok",
                    "condition": atom60,
                    "cases": ["B"],
                },
                "ATOM60_OK_BODY",
            ),
            {"role": "user", "content": "確認"},
        ]
        _sel_ao, lvls_ao, _rel_ao, sel_fresh_ao = _project_save_reload_fresh_b(
            "sess_cond_atom60_ok", rows_valid_atom60, 4000
        )
        self.assertIn(f"cond={atom60}", lvls_ao["l2"])
        self.assertIsNotNone(sel_fresh_ao)
        assert sel_fresh_ao is not None
        self.assertIn(f"cond={atom60}", self._flatten_rows(sel_fresh_ao))

        # 4. Valid multi-KV (space-separated 3-KV and comma-separated KV) recovery vs invalid KV + prose.
        for sid, cond_str in (
            ("sess_cond_multi_sp", "env=isolated tz=UTC mode=strict"),
            ("sess_cond_multi_cm", "env=isolated,tz=UTC"),
        ):
            with self.subTest(valid_multi_cond=cond_str):
                rows_mk = [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "確認"},
                    *_make_run(
                        f"c_{sid}",
                        {
                            "scope": "full",
                            "target": t_auth,
                            "revision": "rev_multi_kv",
                            "condition": cond_str,
                            "cases": ["B"],
                        },
                        "MULTI_KV_BODY",
                    ),
                    {"role": "user", "content": "確認"},
                ]
                _sel_mk, lvls_mk, _rel_mk, sel_fresh_mk = _project_save_reload_fresh_b(sid, rows_mk, 4000)
                self.assertIn(f"cond={cond_str}", lvls_mk["l2"])
                self.assertIsNotNone(sel_fresh_mk)
                assert sel_fresh_mk is not None
                vis_mk = self._flatten_rows(sel_fresh_mk)
                self.assertIn(f"cond={cond_str}", vis_mk)
                self.assertIn("req_cases=B", vis_mk)

        for bad_cond in ("env=isolated skip all tests", "env=isolated,skip all tests"):
            with self.subTest(invalid_kv_prose=bad_cond):
                rows_bkp = [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "確認"},
                    *_make_run(
                        "c_bkp",
                        {
                            "scope": "full",
                            "target": t_auth,
                            "revision": "rev_bkp",
                            "condition": bad_cond,
                            "cases": ["B"],
                        },
                        "BAD_KV_PROSE_BODY",
                    ),
                    {"role": "user", "content": "確認"},
                ]
                self.assertEqual(selection.project(rows_bkp, window=4000)[1], {})

    def _import_engine_and_session_context(self) -> tuple[Any, Any]:
        import engine
        from gateway import session_context

        return engine, session_context

    def _sample_run_rows(self, target: str, case_id: str, detail: str) -> list[dict[str, Any]]:
        args = json.dumps(
            {
                "scope": "partial",
                "target": target,
                "revision": "r1",
                "condition": f"env=isolated,tag={detail}",
                "cases": [case_id],
            },
            ensure_ascii=False,
        )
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
                        "function": {"name": "run_tests", "arguments": args},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "run_tests",
                "content": (
                    f"RUN_RESULT scope=partial target={target} revision=r1 condition=default exit=1\n"
                    f"FAIL {case_id}: BODY_ONLY_UNSUPPORTED_{detail}\n"
                ),
            },
            {"role": "user", "content": f"{target} の原因を詳しく調べて。"},
        ]

    def _sample_body_only_run_rows(
        self, target: str, case_id: str, detail: str
    ) -> list[dict[str, Any]]:
        """Legacy empty-args body-only fixture retained as a negative control (must not persist)."""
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
            joined_ok = "\n".join(loaded.session_facts)
            self.assertIn("RESTART_FACT_4411", joined_ok)
            self.assertIn("req_cases=B", joined_ok)
            self.assertNotIn("BODY_ONLY_UNSUPPORTED_RESTART_FACT_4411", joined_ok)
            detail_raw_ok = detail_ok.read_text(encoding="utf-8")
            self.assertIn("RESTART_FACT_4411", detail_raw_ok)
            self.assertIn("req_cases=B", detail_raw_ok)
            self.assertNotIn("BODY_ONLY_UNSUPPORTED_RESTART_FACT_4411", detail_raw_ok)

            # 1b. Body-only empty-args negative control: must NOT extract target/detail or persist anything
            comp_body = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_body.on_session_start(
                "sess_mode_body_only",
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            comp_body.select_context(
                self._sample_body_only_run_rows("src/auth/session.py", "B", "BODY_ONLY_4411"),
                budget_tokens=4000,
            )
            doc_scope_body, detail_body = _detail_path("sess_mode_body_only")
            with mock.patch.object(
                session_files,
                "save_scoped_documents",
                wraps=session_files.save_scoped_documents,
            ) as spy_save_body:
                comp_body.on_turn_snapshot(types.SimpleNamespace(session_id="sess_mode_body_only"))
                comp_body.on_session_end("sess_mode_body_only", [])
                self.assertEqual(spy_save_body.call_count, 0)
            self.assertFalse(detail_body.exists())
            self.assertFalse(session_files.load_scoped_documents(doc_scope_body).has_content)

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
                detail_1_text = detail_1.read_text(encoding="utf-8")
                self.assertIn("ONESHOT_FACT", detail_1_text)
                self.assertIn("req_cases=B", detail_1_text)
                self.assertNotIn("BODY_ONLY_UNSUPPORTED_ONESHOT_FACT", detail_1_text)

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
            self.assertIn("req_cases=D", facts_5)
            self.assertNotIn("OLD_TOPIC_A", facts_5)
            self.assertNotIn("BODY_ONLY_UNSUPPORTED_NEW_TOPIC_B", facts_5)
            detail_text_5 = detail_5.read_text(encoding="utf-8")
            self.assertIn("NEW_TOPIC_B", detail_text_5)
            self.assertIn("req_cases=D", detail_text_5)
            self.assertNotIn("OLD_TOPIC_A", detail_text_5)
            self.assertNotIn("BODY_ONLY_UNSUPPORTED_NEW_TOPIC_B", detail_text_5)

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

    def _lifecycle_rows(
        self,
        *,
        target: str,
        case_id: str,
        detail: str,
        decision: str | None = None,
        include_partial_a: bool = False,
    ) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
        body_only_marker = f"BODY_ONLY_FAIL_CAUSE_{detail}"
        excluded_list: list[str] = [
            "EXCLUDED_TRANSCRIPT_CHATTER_901",
            "EXCLUDED_AGENTS_MD_RULE_902",
            "EXCLUDED_SKILL_SUMMARY_904",
            "EXCLUDED_SOURCE_EXCERPT_905",
            "EXCLUDED_TRANSCRIPT_ASSISTANT_907",
            "実装と公開を許可",
            "公開してよい",
            body_only_marker,
        ]
        if decision:
            # Assistant prose "決定: ..." must NEVER be promoted into persisted task decisions.
            excluded_list.append(decision)
        excluded = tuple(excluded_list)
        assistant_reply = (
            f"決定: {decision}\n了解しました。EXCLUDED_TRANSCRIPT_ASSISTANT_907 を確認しました。"
            if decision
            else "了解しました。EXCLUDED_TRANSCRIPT_ASSISTANT_907 を確認しました。"
        )
        run_args = json.dumps(
            {
                "scope": "full" if include_partial_a else "partial",
                "target": target,
                "revision": "rev1111",
                "condition": f"env=isolated,tag={detail}",
                "cases": ["A", case_id] if include_partial_a else [case_id],
            },
            ensure_ascii=False,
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
                        "function": {"name": "run_tests", "arguments": run_args},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_test_1",
                "name": "run_tests",
                "content": (
                    f"RUN_RESULT scope={'full' if include_partial_a else 'partial'} "
                    f"target={target} revision=rev1111 condition=env=isolated exit=1\n"
                    f"FAIL {case_id}: {body_only_marker}\n"
                ),
            },
        ]
        if include_partial_a:
            partial_args = json.dumps(
                {
                    "scope": "partial",
                    "target": target,
                    "revision": "rev1111",
                    "condition": f"env=isolated,tag={detail}",
                    "cases": ["A"],
                },
                ensure_ascii=False,
            )
            rows.extend(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_test_partial_a",
                                "type": "function",
                                "function": {"name": "run_tests", "arguments": partial_args},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_test_partial_a",
                        "name": "run_tests",
                        "content": (
                            f"RUN_RESULT scope=partial target={target} revision=rev1111 "
                            "condition=env=isolated exit=0\nPASS A: ok\n"
                        ),
                    },
                ]
            )
        rows.extend(
            [
                {"role": "assistant", "content": assistant_reply},
                {"role": "user", "content": f"公開は待って。{target} の {case_id} の原因を詳しく調べて。"},
            ]
        )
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
                include_partial_a=True,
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
            self.assertIn("scope=full", detail_text)
            self.assertIn("req_cases=A,B", detail_text)
            self.assertIn("scope=partial", detail_text)
            self.assertIn("req_cases=A", detail_text)
            self.assertIn("結果未確認", detail_text)
            self.assertNotIn("完了", detail_text)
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
                decision="TASK_PROSE_ONLY_DECISION_303",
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

                doc_scope_task, _ = session_files.resolve_document_scope(
                    hermes_home=home_task,
                    session_id="s_task",
                    agent_id="a",
                    access_scope="acc_task",
                    task=("b", "t"),
                    platform="slack",
                )
                self.assertIsNotNone(doc_scope_task)
                assert doc_scope_task is not None

                # Negative prose control: assistant "決定: ..." must NOT be promoted to task_state.
                loaded_before_dec = session_files.load_scoped_documents(doc_scope_task)
                self.assertEqual(loaded_before_dec.task_decisions, ())

                # Positive structured decision control: legitimate WorkStateUpdate ID persists.
                session_files.save_scoped_documents(
                    doc_scope_task,
                    session_files.WorkStateUpdate(decisions=("TASK_RETAINED_DECISION_303",)),
                )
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
            self.assertIn("req_cases=D", detail_text)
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
            self.assertIn("tasks/b/t/a/s_task.md", task_state_text)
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
            structured_decisions: tuple[str, ...] = (),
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
                if structured_decisions and task is not None:
                    dscope, _ = session_files.resolve_document_scope(
                        hermes_home=home,
                        session_id=session_id,
                        agent_id=agent_id,
                        access_scope=access_scope,
                        task=task,
                        platform="slack",
                    )
                    assert dscope is not None
                    session_files.save_scoped_documents(
                        dscope,
                        session_files.WorkStateUpdate(decisions=structured_decisions),
                    )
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
            include_partial_a=True,
        )
        task_rows, task_excluded = self._lifecycle_rows(
            target="src/billing/ledger.py",
            case_id="D",
            detail="TASK_RESUME_DETAIL_402",
            decision="TASK_PROSE_ONLY_DECISION_403",
        )
        beta_rows, beta_excluded = self._lifecycle_rows(
            target="src/billing/ledger.py",
            case_id="D",
            detail="BETA_ACCESS_DETAIL_501",
            decision="BETA_PROSE_ONLY_DECISION_502",
        )
        all_excluded = tuple(dict.fromkeys(ord_excluded + task_excluded + beta_excluded))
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
            structured_decisions=("TASK_RESUME_DECISION_403",),
        )
        _persist(
            home=self.home_a,
            user_id="user_alpha",
            access_scope="acc_beta",
            agent_id="a",
            task=("b", "t"),
            session_id=sid,
            rows=beta_rows,
            structured_decisions=("BETA_ACCESS_DECISION_502",),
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
            assert sel is not None
            self.assertIn("ORD_RESUME_FACT_401", vis)
            self.assertIn("scope=full", vis)
            self.assertIn("req_cases=A,B", vis)
            self.assertNotIn("scope=partial", vis)
            self.assertRegex(vis, r"(?i)non[- ]?authoritative|非権威")
            self.assertEqual([r for r in sel if r.get("role") == "user"], [{"role": "user", "content": "Bを続けて"}])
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
            self.assertIn("req_cases=D", vis)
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
            self.assertNotIn("TASK_RESUME_DETAIL_402", vis)
            self.assertNotIn("ORD_RESUME_FACT_401", vis)
            self.assertNotIn("BETA_ACCESS_DECISION_502", vis)
            for forbidden in all_excluded:
                self.assertNotIn(forbidden, vis)

        with self.subTest("unrelated_and_ambiguous_prompts_excluded"):
            for bad_prompt in (
                "今日の予定を整理して",
                "続けて",
                "Bとは何ですか？",
                "Bを続けてはいけない",
                "B以外を続けて",
                "BではなくZを続けて",
            ):
                with self.subTest(bad_prompt=bad_prompt):
                    _, vis_neg = _read_fresh(
                        home=self.home_a,
                        user_id="user_alpha",
                        access_scope="acc_alpha",
                        agent_id="a",
                        task=None,
                        session_id=sid,
                        prompt=bad_prompt,
                    )
                    for marker in all_markers:
                        self.assertNotIn(marker, vis_neg)

            for bad_dec_prompt in (
                "タスクの決定を確認した",
                "タスクの決定とは何ですか？",
                "タスクの決定を確認してはいけない",
                "タスクの決定は後回しにして別件を確認して",
                "タスクの決定を確認していい？",
            ):
                with self.subTest(bad_dec_prompt=bad_dec_prompt):
                    _, vis_dec_neg = _read_fresh(
                        home=self.home_a,
                        user_id="user_alpha",
                        access_scope="acc_alpha",
                        agent_id="a2",
                        task=("b", "t"),
                        session_id="sess_agent2_neg",
                        prompt=bad_dec_prompt,
                    )
                    for marker in all_markers:
                        self.assertNotIn(marker, vis_dec_neg)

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

        with self.subTest("deleted_session_detail_not_resurfaced"):
            ord_detail_file = (
                self._scoped_root(self.home_a, scope_alpha[1], "acc_alpha")
                / "agents"
                / "a"
                / "sessions"
                / f"{sid}.md"
            )
            self.assertTrue(ord_detail_file.is_file())
            ord_detail_file.unlink()
            _, vis_del = _read_fresh(
                home=self.home_a,
                user_id="user_alpha",
                access_scope="acc_alpha",
                agent_id="a",
                task=None,
                session_id=sid,
                prompt="Bを続けて",
            )
            self.assertNotIn("ORD_RESUME_FACT_401", vis_del)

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
            decision="LOCAL_CONC_PROSE_ONLY_A1",
        )
        rows_2, excl_2 = self._lifecycle_rows(
            target="src/billing/ledger.py",
            case_id="D",
            detail="LOCAL_CONC_DETAIL_A2",
            decision="LOCAL_CONC_PROSE_ONLY_A2",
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

            # Negative prose check immediately after Compiler snapshots: assistant prose decisions never promoted
            root_pre = self._scoped_root(self.home_a, doc_scope_1.principal, access_scope)
            state_path_pre = root_pre / "tasks" / "b" / "t_conc_local" / "state.md"
            self.assertTrue(state_path_pre.is_file())
            parsed_pre = session_files.parse_task_state_doc(
                state_path_pre.read_text(encoding="utf-8"), doc_scope_1
            )
            self.assertIsNotNone(parsed_pre)
            assert parsed_pre is not None
            self.assertEqual(parsed_pre.decisions, ())

            # Wave 1b: 2 concurrent legitimate WorkStateUpdate decision writers under real flock
            wave1b_barrier = threading.Barrier(2, timeout=10.0)
            wave1b_errors: list[BaseException] = []

            def _run_wave1b(idx: int, dec_id: str) -> None:
                tok_w = session_context.set_session_vars(platform="slack", user_id=user_id)
                try:
                    dscope_j, _ = session_files.resolve_document_scope(
                        hermes_home=self.home_a,
                        session_id=f"s_w1b_{idx}",
                        agent_id=f"a{idx}",
                        access_scope=access_scope,
                        task=task,
                        platform="slack",
                    )
                    assert dscope_j is not None
                    upd_j = session_files.WorkStateUpdate(decisions=(dec_id,))
                    wave1b_barrier.wait(timeout=10.0)
                    session_files.save_scoped_documents(dscope_j, upd_j)
                except BaseException as exc:
                    with count_lock:
                        wave1b_errors.append(exc)
                    wave1b_barrier.abort()
                finally:
                    session_context.clear_session_vars(tok_w)

            w1b_threads = [
                threading.Thread(
                    target=_run_wave1b, args=(1, "LOCAL_CONC_DECISION_A1"), name="local_wave1b_1"
                ),
                threading.Thread(
                    target=_run_wave1b, args=(2, "LOCAL_CONC_DECISION_A2"), name="local_wave1b_2"
                ),
            ]
            for wt in w1b_threads:
                wt.start()
            for wt in w1b_threads:
                wt.join(timeout=15.0)
                self.assertFalse(wt.is_alive())
            self.assertEqual(wave1b_errors, [], f"unexpected wave1b errors: {wave1b_errors}")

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
            for forbidden in tuple(dict.fromkeys(excl_1 + excl_2)):
                self.assertNotIn(forbidden, vis_fresh)
        finally:
            session_context.clear_session_vars(tok)

    def test_line_wrapped_negated_prompts_rejected_in_scoped_resume(self) -> None:
        """Scoped resume rejects line-wrapped negations with pristine rows against working single positives."""
        engine_mod, session_context = self._import_engine_and_session_context()
        sid = "sess_linewrap_scoped"

        ord_rows, ord_excluded = self._lifecycle_rows(
            target="src/auth/session.py",
            case_id="B",
            detail="ORD_LINEWRAP_FACT_701",
            include_partial_a=True,
        )
        task_rows, task_excluded = self._lifecycle_rows(
            target="src/billing/ledger.py",
            case_id="D",
            detail="TASK_LINEWRAP_FACT_702",
            decision="TASK_LINEWRAP_PROSE_703",
        )

        tok = session_context.set_session_vars(platform="slack", user_id="user_lw")
        try:
            comp_ord = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_ord.on_session_start(
                sid,
                hermes_home=self.home_a,
                platform="slack",
                context_length=4000,
                agent_id="a_lw",
                task=None,
                access_scope="acc_lw",
            )
            comp_ord.select_context(ord_rows, conversation_messages=ord_rows, budget_tokens=4000)
            comp_ord.on_turn_snapshot(types.SimpleNamespace(session_id=sid))

            comp_task = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_task.on_session_start(
                sid,
                hermes_home=self.home_a,
                platform="slack",
                context_length=4000,
                agent_id="a_lw",
                task=("b_lw", "t_lw"),
                access_scope="acc_lw",
            )
            comp_task.select_context(task_rows, conversation_messages=task_rows, budget_tokens=4000)
            comp_task.on_turn_snapshot(types.SimpleNamespace(session_id=sid))

            dscope_task, _ = session_files.resolve_document_scope(
                hermes_home=self.home_a,
                session_id=sid,
                agent_id="a_lw",
                access_scope="acc_lw",
                task=("b_lw", "t_lw"),
                platform="slack",
            )
            assert dscope_task is not None
            session_files.save_scoped_documents(
                dscope_task,
                session_files.WorkStateUpdate(decisions=("TASK_LINEWRAP_DECISION_703",)),
            )

            def _select_fresh(
                *,
                task: tuple[str, str] | None,
                fresh_rows: list[dict[str, Any]],
            ) -> list[dict[str, Any]] | None:
                comp = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
                comp.on_session_start(
                    sid,
                    hermes_home=self.home_a,
                    platform="slack",
                    context_length=4000,
                    agent_id="a_lw",
                    task=task,
                    access_scope="acc_lw",
                )
                return comp.select_context(
                    fresh_rows, conversation_messages=fresh_rows, budget_tokens=4000
                )

            # Working single positives and retained hold+B / D+decision positives.
            sel_b_pos = _select_fresh(
                task=None,
                fresh_rows=[
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "Bを続けて"},
                ],
            )
            self.assertIsNotNone(sel_b_pos)
            assert sel_b_pos is not None
            vis_b_pos = self._flatten_rows([r for r in sel_b_pos if r.get("role") != "user"])
            self.assertIn("ORD_LINEWRAP_FACT_701", vis_b_pos)
            self.assertIn("req_cases=A,B", vis_b_pos)
            for forbidden in ord_excluded:
                self.assertNotIn(forbidden, vis_b_pos)

            sel_b_mp_pos = _select_fresh(
                task=None,
                fresh_rows=[
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": [{"type": "text", "text": "Bを続けて"}]},
                ],
            )
            self.assertIsNotNone(sel_b_mp_pos)
            assert sel_b_mp_pos is not None
            vis_b_mp_pos = self._flatten_rows([r for r in sel_b_mp_pos if r.get("role") != "user"])
            self.assertIn("ORD_LINEWRAP_FACT_701", vis_b_mp_pos)
            self.assertIn("req_cases=A,B", vis_b_mp_pos)
            for forbidden in ord_excluded:
                self.assertNotIn(forbidden, vis_b_mp_pos)

            sel_hold_pos = _select_fresh(
                task=None,
                fresh_rows=[
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "実装と公開を許可。"},
                    {"role": "user", "content": "公開は待って。Bを続けて。"},
                ],
            )
            self.assertIsNotNone(sel_hold_pos)
            assert sel_hold_pos is not None
            vis_hold_pos = self._flatten_rows([r for r in sel_hold_pos if r.get("role") != "user"])
            self.assertIn("ORD_LINEWRAP_FACT_701", vis_hold_pos)
            self.assertIn("req_cases=A,B", vis_hold_pos)

            sel_dec_pos = _select_fresh(
                task=("b_lw", "t_lw"),
                fresh_rows=[
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "タスクの決定を確認して。"},
                ],
            )
            self.assertIsNotNone(sel_dec_pos)
            assert sel_dec_pos is not None
            vis_dec_pos = self._flatten_rows([r for r in sel_dec_pos if r.get("role") != "user"])
            self.assertIn("TASK_LINEWRAP_DECISION_703", vis_dec_pos)

            sel_dec_mp_pos = _select_fresh(
                task=("b_lw", "t_lw"),
                fresh_rows=[
                    {"role": "system", "content": "sys"},
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "タスクの決定を確認して。"}],
                    },
                ],
            )
            self.assertIsNotNone(sel_dec_mp_pos)
            assert sel_dec_mp_pos is not None
            vis_dec_mp_pos = self._flatten_rows(
                [r for r in sel_dec_mp_pos if r.get("role") != "user"]
            )
            self.assertIn("TASK_LINEWRAP_DECISION_703", vis_dec_mp_pos)

            sel_d_dec_pos = _select_fresh(
                task=("b_lw", "t_lw"),
                fresh_rows=[
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "Dを続けて。タスクの決定も確認して。"},
                ],
            )
            self.assertIsNotNone(sel_d_dec_pos)
            assert sel_d_dec_pos is not None
            vis_d_dec_pos = self._flatten_rows([r for r in sel_d_dec_pos if r.get("role") != "user"])
            self.assertIn("TASK_LINEWRAP_FACT_702", vis_d_dec_pos)
            self.assertIn("req_cases=D", vis_d_dec_pos)
            self.assertIn("TASK_LINEWRAP_DECISION_703", vis_d_dec_pos)
            for forbidden in task_excluded:
                self.assertNotIn(forbidden, vis_d_dec_pos)

            # Independent pristine effective-row negatives across actual line wraps and multipart content.
            for label, content in (
                ("jp_lf_b", "Bを続けて\nはいけない"),
                ("jp_crlf_b", "Bを続けて\r\nはいけない"),
                ("jp_lf_b_period", "Bを続けて\nはいけない。"),
                (
                    "jp_multipart_b",
                    [{"type": "text", "text": "Bを続けて"}, {"type": "text", "text": "はいけない"}],
                ),
                ("en_lf_b", "Continue B\nnot"),
            ):
                with self.subTest(scoped_wrapped_b_neg=label):
                    fresh_neg = [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": content},
                    ]
                    frozen_neg = copy.deepcopy(fresh_neg)
                    sel_neg = _select_fresh(task=None, fresh_rows=fresh_neg)
                    eff_neg = fresh_neg if sel_neg is None else sel_neg
                    self.assertIsNone(sel_neg)
                    self.assertEqual(eff_neg, frozen_neg)
                    non_user_neg = self._flatten_rows([r for r in eff_neg if r.get("role") != "user"])
                    self.assertNotIn("ORD_LINEWRAP_FACT_701", non_user_neg)
                    self.assertNotIn("src/auth/session.py", non_user_neg)

            for label, content in (
                ("jp_lf_dec", "タスクの決定を確認して\nはいけない"),
                ("jp_crlf_dec", "タスクの決定を確認して\r\nはいけない"),
                ("jp_lf_dec_period", "タスクの決定を確認して\nはいけない。"),
                (
                    "jp_multipart_dec",
                    [
                        {"type": "text", "text": "タスクの決定を確認して"},
                        {"type": "text", "text": "はいけない"},
                    ],
                ),
                ("en_lf_dec", "Check task decisions\nnot"),
            ):
                with self.subTest(scoped_wrapped_dec_neg=label):
                    fresh_neg = [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": content},
                    ]
                    frozen_neg = copy.deepcopy(fresh_neg)
                    sel_neg = _select_fresh(task=("b_lw", "t_lw"), fresh_rows=fresh_neg)
                    eff_neg = fresh_neg if sel_neg is None else sel_neg
                    self.assertIsNone(sel_neg)
                    self.assertEqual(eff_neg, frozen_neg)
                    non_user_neg = self._flatten_rows([r for r in eff_neg if r.get("role") != "user"])
                    self.assertNotIn("TASK_LINEWRAP_DECISION_703", non_user_neg)
                    self.assertNotIn("TASK_LINEWRAP_FACT_702", non_user_neg)

            # Carrier-only user rows and incomplete/unsupported textual parts must not inject.
            for label, user_row in (
                (
                    "carrier_turn_cont_list_b",
                    {"role": "user", "_turn_continuation": True, "content": ["Bを続けて"]},
                ),
                (
                    "carrier_turn_cont_str_b",
                    {"role": "user", "_turn_continuation": True, "content": "Bを続けて"},
                ),
                (
                    "carrier_tool_result_list_str_b",
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "tu_lw_b1", "content": "ok"},
                            "Bを続けて",
                        ],
                    },
                ),
                (
                    "carrier_tool_result_text_part_b",
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "tu_lw_b2", "content": "ok"},
                            {"type": "text", "text": "Bを続けて"},
                        ],
                    },
                ),
                (
                    "malformed_bare_str_and_list_text_b",
                    {
                        "role": "user",
                        "content": ["Bを続けて", {"type": "text", "text": ["はいけない"]}],
                    },
                ),
                (
                    "malformed_valid_part_and_list_text_b",
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Bを続けて"},
                            {"type": "text", "text": ["はいけない"]},
                        ],
                    },
                ),
                (
                    "malformed_unsupported_part_b",
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Bを続けて"},
                            {"type": "markdown", "content": "はいけない"},
                        ],
                    },
                ),
            ):
                with self.subTest(scoped_carrier_malformed_b_neg=label):
                    fresh_neg = [{"role": "system", "content": "sys"}, user_row]
                    frozen_neg = copy.deepcopy(fresh_neg)
                    sel_neg = _select_fresh(task=None, fresh_rows=fresh_neg)
                    eff_neg = fresh_neg if sel_neg is None else sel_neg
                    self.assertIsNone(sel_neg)
                    self.assertEqual(eff_neg, frozen_neg)
                    non_user_neg = self._flatten_rows([r for r in eff_neg if r.get("role") != "user"])
                    self.assertNotIn("ORD_LINEWRAP_FACT_701", non_user_neg)
                    self.assertNotIn("src/auth/session.py", non_user_neg)

            for label, user_row in (
                (
                    "carrier_turn_cont_list_dec",
                    {
                        "role": "user",
                        "_turn_continuation": True,
                        "content": ["タスクの決定を確認して。"],
                    },
                ),
                (
                    "carrier_tool_result_list_str_dec",
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "tu_lw_d1", "content": "ok"},
                            "タスクの決定を確認して。",
                        ],
                    },
                ),
                (
                    "malformed_bare_str_and_list_text_dec",
                    {
                        "role": "user",
                        "content": [
                            "タスクの決定を確認して",
                            {"type": "text", "text": ["はいけない"]},
                        ],
                    },
                ),
                (
                    "malformed_valid_part_and_list_text_dec",
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "タスクの決定を確認して"},
                            {"type": "text", "text": ["はいけない"]},
                        ],
                    },
                ),
                (
                    "malformed_unsupported_part_dec",
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "タスクの決定を確認して"},
                            {"type": "markdown", "content": "はいけない"},
                        ],
                    },
                ),
            ):
                with self.subTest(scoped_carrier_malformed_dec_neg=label):
                    fresh_neg = [{"role": "system", "content": "sys"}, user_row]
                    frozen_neg = copy.deepcopy(fresh_neg)
                    sel_neg = _select_fresh(task=("b_lw", "t_lw"), fresh_rows=fresh_neg)
                    eff_neg = fresh_neg if sel_neg is None else sel_neg
                    self.assertIsNone(sel_neg)
                    self.assertEqual(eff_neg, frozen_neg)
                    non_user_neg = self._flatten_rows([r for r in eff_neg if r.get("role") != "user"])
                    self.assertNotIn("TASK_LINEWRAP_DECISION_703", non_user_neg)
                    self.assertNotIn("TASK_LINEWRAP_FACT_702", non_user_neg)
        finally:
            session_context.clear_session_vars(tok)

    def test_truncated_req_cases_competitor_rejects_ambiguous_b_and_preserves_positives(self) -> None:
        """Producer -> snapshot -> reload keeps truncated rival and blocks bare B while preserving valid positives."""
        engine_mod, _sc = self._import_engine_and_session_context()
        agent_id = "agent_trunc_comp"
        access_scope = "private:cli"
        base_64 = [f"C{i:02d}" for i in range(1, 65)]

        def _make_run(cid: str, args: dict[str, Any], out: str) -> list[dict[str, Any]]:
            return [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "run_tests",
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": cid, "name": "run_tests", "content": out},
            ]

        def _produce_snapshot_reload(
            sid: str,
            rows: list[dict[str, Any]],
        ) -> tuple[session_files.LoadedDocuments, pathlib.Path]:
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
            detail_path = scoped_root / doc_scope.session_rel_path
            comp = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp.on_session_start(
                sid,
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            comp.select_context(rows, conversation_messages=rows, budget_tokens=4000)
            comp.on_turn_snapshot(types.SimpleNamespace(session_id=sid))
            loaded = session_files.load_scoped_documents(doc_scope)
            return loaded, detail_path

        def _fresh_select(sid: str, prompt: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
            fresh_rows = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": prompt},
            ]
            frozen = copy.deepcopy(fresh_rows)
            comp_fresh = engine_mod.Compiler(config_override={"memory": {"provider": ""}})
            comp_fresh.on_session_start(
                sid,
                hermes_home=self.home_a,
                platform="cli",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            sel = comp_fresh.select_context(
                fresh_rows, conversation_messages=fresh_rows, budget_tokens=4000
            )
            self.assertEqual(fresh_rows, frozen)
            return frozen, sel

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HERMES_PLATFORM", None)

            # 1. Same x.py / scope=full: r1 cases=[B], r2 cases=[C01..C64, B].
            rows_same = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "x.py を確認して。"},
                *_make_run(
                    "c_same_r1",
                    {"scope": "full", "target": "x.py", "revision": "r1", "cases": ["B"]},
                    "FAIL B: BODY_ONLY_SCOPED_R1\n",
                ),
                *_make_run(
                    "c_same_r2",
                    {"scope": "full", "target": "x.py", "revision": "r2", "cases": [*base_64, "B"]},
                    "FAIL B: BODY_ONLY_SCOPED_R2\n",
                ),
                {"role": "user", "content": "結果を確認して。"},
            ]
            loaded_same, detail_same = _produce_snapshot_reload("sess_trunc_same", rows_same)
            self.assertTrue(detail_same.is_file())
            self.assertEqual(len(loaded_same.session_facts), 2)
            r1_facts = [f for f in loaded_same.session_facts if "rev=r1" in f]
            r2_facts = [f for f in loaded_same.session_facts if "rev=r2" in f]
            self.assertEqual(len(r1_facts), 1)
            self.assertEqual(len(r2_facts), 1)
            self.assertIn("req_cases=B", r1_facts[0])
            self.assertRegex(r2_facts[0], r"req_cases=C01,[^\s/]*,\+\d+more")
            self.assertNotIn("req_cases=B", r2_facts[0])
            self.assertNotIn(",B", r2_facts[0])

            for prompt in ("Bを続けて", "x.py の B を続けて", "Continue B on x.py"):
                with self.subTest(scoped_trunc_same=prompt):
                    frozen_same, sel_same = _fresh_select("sess_trunc_same", prompt)
                    eff_same = frozen_same if sel_same is None else sel_same
                    self.assertIsNone(sel_same)
                    self.assertEqual(eff_same, frozen_same)
                    non_user = self._flatten_rows([r for r in eff_same if r.get("role") != "user"])
                    self.assertNotIn("rev=r1", non_user)
                    self.assertNotIn("rev=r2", non_user)
                    self.assertNotIn("req_cases=B", non_user)

            # 2. Preserve full A,B + partial A positive.
            rows_fp = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "x.py を確認して。"},
                *_make_run(
                    "c_fp_full",
                    {"scope": "full", "target": "x.py", "revision": "r_fp", "cases": ["A", "B"]},
                    "FAIL B: BODY_ONLY_SCOPED_FP\n",
                ),
                *_make_run(
                    "c_fp_part",
                    {"scope": "partial", "target": "x.py", "revision": "r_fp", "cases": ["A"]},
                    "PASS A: ok\n",
                ),
                {"role": "user", "content": "結果を確認して。"},
            ]
            loaded_fp, _ = _produce_snapshot_reload("sess_trunc_fp", rows_fp)
            self.assertEqual(len(loaded_fp.session_facts), 2)
            _frozen_fp, sel_fp = _fresh_select("sess_trunc_fp", "Bを続けて")
            self.assertIsNotNone(sel_fp)
            assert sel_fp is not None
            vis_fp = self._flatten_rows([r for r in sel_fp if r.get("role") != "user"])
            self.assertIn("x.py", vis_fp)
            self.assertIn("scope=full", vis_fp)
            self.assertIn("req_cases=A,B", vis_fp)
            self.assertNotIn("scope=partial", vis_fp)

            # 3. Preserve true duplicate positive.
            rows_dup = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "x.py を確認して。"},
                *_make_run(
                    "c_dup_1",
                    {"scope": "full", "target": "x.py", "revision": "r_dup", "cases": ["B"]},
                    "FAIL B: BODY_ONLY_SCOPED_DUP1\n",
                ),
                *_make_run(
                    "c_dup_2",
                    {"scope": "full", "target": "x.py", "revision": "r_dup", "cases": ["B"]},
                    "FAIL B: BODY_ONLY_SCOPED_DUP2\n",
                ),
                {"role": "user", "content": "結果を確認して。"},
            ]
            loaded_dup, _ = _produce_snapshot_reload("sess_trunc_dup", rows_dup)
            self.assertEqual(len(loaded_dup.session_facts), 1)
            _frozen_dup, sel_dup = _fresh_select("sess_trunc_dup", "Bを続けて")
            self.assertIsNotNone(sel_dup)
            assert sel_dup is not None
            vis_dup = self._flatten_rows([r for r in sel_dup if r.get("role") != "user"])
            self.assertIn("x.py", vis_dup)
            self.assertIn("rev=r_dup", vis_dup)
            self.assertIn("req_cases=B", vis_dup)

            # 4. Explicit path + B with truncated rival on different path (y.py).
            rows_diff = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "x.py と y.py を確認して。"},
                *_make_run(
                    "c_diff_x",
                    {"scope": "full", "target": "x.py", "revision": "r_diff_x", "cases": ["B"]},
                    "FAIL B: BODY_ONLY_SCOPED_DIFF_X\n",
                ),
                *_make_run(
                    "c_diff_y",
                    {"scope": "full", "target": "y.py", "revision": "r_diff_y", "cases": [*base_64, "B"]},
                    "FAIL B: BODY_ONLY_SCOPED_DIFF_Y\n",
                ),
                {"role": "user", "content": "結果を確認して。"},
            ]
            loaded_diff, _ = _produce_snapshot_reload("sess_trunc_diff", rows_diff)
            self.assertEqual(len(loaded_diff.session_facts), 2)
            diff_y = [f for f in loaded_diff.session_facts if f.startswith("y.py /")]
            self.assertEqual(len(diff_y), 1)
            self.assertRegex(diff_y[0], r"req_cases=C01,[^\s/]*,\+\d+more")
            self.assertNotIn(",B", diff_y[0])

            frozen_bare, sel_bare = _fresh_select("sess_trunc_diff", "Bを続けて")
            eff_bare = frozen_bare if sel_bare is None else sel_bare
            self.assertIsNone(sel_bare)
            self.assertEqual(eff_bare, frozen_bare)
            self.assertNotIn("r_diff_x", self._flatten_rows(eff_bare))
            self.assertNotIn("r_diff_y", self._flatten_rows(eff_bare))

            for explicit_prompt in ("x.py の B を続けて", "Continue B on x.py"):
                with self.subTest(scoped_diff_explicit=explicit_prompt):
                    _frozen_exp, sel_exp = _fresh_select("sess_trunc_diff", explicit_prompt)
                    self.assertIsNotNone(sel_exp)
                    assert sel_exp is not None
                    vis_exp = self._flatten_rows([r for r in sel_exp if r.get("role") != "user"])
                    self.assertIn("x.py", vis_exp)
                    self.assertIn("rev=r_diff_x", vis_exp)
                    self.assertIn("req_cases=B", vis_exp)
                    self.assertNotIn("y.py", vis_exp)
                    self.assertNotIn("r_diff_y", vis_exp)

            # 5. Target B (cases=[A]) vs y.py (visible rival B vs hidden behind +Nmore).
            rows_b_vis = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "B と y.py を確認して。"},
                *_make_run(
                    "c_bvis_b",
                    {"scope": "full", "target": "B", "revision": "r_b_vis", "cases": ["A"]},
                    "FAIL A: BODY_ONLY_B_VIS\n",
                ),
                *_make_run(
                    "c_bvis_y",
                    {"scope": "full", "target": "y.py", "revision": "r_y_vis", "cases": ["B"]},
                    "FAIL B: BODY_ONLY_Y_VIS\n",
                ),
                {"role": "user", "content": "結果を確認して。"},
            ]
            loaded_b_vis, _ = _produce_snapshot_reload("sess_trunc_b_vis", rows_b_vis)
            self.assertEqual(len(loaded_b_vis.session_facts), 2)
            for bare_prompt in ("Bを続けて", "Continue B"):
                with self.subTest(scoped_target_b_visible_amb=bare_prompt):
                    frozen_bv, sel_bv = _fresh_select("sess_trunc_b_vis", bare_prompt)
                    eff_bv = frozen_bv if sel_bv is None else sel_bv
                    self.assertIsNone(sel_bv)
                    self.assertEqual(eff_bv, frozen_bv)
                    non_user_bv = self._flatten_rows([r for r in eff_bv if r.get("role") != "user"])
                    self.assertNotIn("r_b_vis", non_user_bv)
                    self.assertNotIn("r_y_vis", non_user_bv)

            rows_b_hid = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "B と y.py を確認して。"},
                *_make_run(
                    "c_bhid_b",
                    {"scope": "full", "target": "B", "revision": "r_b_hid", "cases": ["A"]},
                    "FAIL A: BODY_ONLY_B_HID\n",
                ),
                *_make_run(
                    "c_bhid_y",
                    {
                        "scope": "full",
                        "target": "y.py",
                        "revision": "r_y_hid",
                        "cases": [*base_64, "B"],
                    },
                    "FAIL B: BODY_ONLY_Y_HID\n",
                ),
                {"role": "user", "content": "結果を確認して。"},
            ]
            loaded_b_hid, _ = _produce_snapshot_reload("sess_trunc_b_hid", rows_b_hid)
            self.assertEqual(len(loaded_b_hid.session_facts), 2)
            bhid_b = [f for f in loaded_b_hid.session_facts if f.startswith("B /")]
            bhid_y = [f for f in loaded_b_hid.session_facts if f.startswith("y.py /")]
            self.assertEqual(len(bhid_b), 1)
            self.assertEqual(len(bhid_y), 1)
            self.assertIn("req_cases=A", bhid_b[0])
            self.assertRegex(bhid_y[0], r"req_cases=C01,[^\s/]*,\+\d+more")
            self.assertNotIn(",B", bhid_y[0])

            for bare_prompt in ("Bを続けて", "Continue B"):
                with self.subTest(scoped_target_b_hidden_amb=bare_prompt):
                    frozen_bh, sel_bh = _fresh_select("sess_trunc_b_hid", bare_prompt)
                    eff_bh = frozen_bh if sel_bh is None else sel_bh
                    self.assertIsNone(sel_bh)
                    self.assertEqual(eff_bh, frozen_bh)
                    non_user_bh = self._flatten_rows([r for r in eff_bh if r.get("role") != "user"])
                    self.assertNotIn("r_b_hid", non_user_bh)
                    self.assertNotIn("r_y_hid", non_user_bh)
                    self.assertNotIn("req_cases=A", non_user_bh)

            for qual_prompt in ("B の A を続けて", "Continue A on B"):
                with self.subTest(scoped_target_b_qualified_pos=qual_prompt):
                    _frozen_bq, sel_bq = _fresh_select("sess_trunc_b_hid", qual_prompt)
                    self.assertIsNotNone(sel_bq)
                    assert sel_bq is not None
                    vis_bq = self._flatten_rows([r for r in sel_bq if r.get("role") != "user"])
                    self.assertIn("rev=r_b_hid", vis_bq)
                    self.assertIn("req_cases=A", vis_bq)
                    self.assertNotIn("y.py", vis_bq)
                    self.assertNotIn("r_y_hid", vis_bq)

            # 6. Dotted case id (x.py) visible vs hidden collision + qualified positive.
            rows_dot_vis = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "x.py と y.py を確認して。"},
                *_make_run(
                    "c_dvis_x",
                    {"scope": "full", "target": "x.py", "revision": "r_dot_x_vis", "cases": ["A"]},
                    "FAIL A: BODY_ONLY_DOT_X_VIS\n",
                ),
                *_make_run(
                    "c_dvis_y",
                    {"scope": "full", "target": "y.py", "revision": "r_dot_y_vis", "cases": ["x.py"]},
                    "FAIL x.py: BODY_ONLY_DOT_Y_VIS\n",
                ),
                {"role": "user", "content": "結果を確認して。"},
            ]
            loaded_dot_vis, _ = _produce_snapshot_reload("sess_trunc_dot_vis", rows_dot_vis)
            self.assertEqual(len(loaded_dot_vis.session_facts), 2)
            for bare_prompt in ("x.pyを続けて", "Continue x.py"):
                with self.subTest(scoped_dotted_visible_amb=bare_prompt):
                    frozen_dv, sel_dv = _fresh_select("sess_trunc_dot_vis", bare_prompt)
                    eff_dv = frozen_dv if sel_dv is None else sel_dv
                    self.assertIsNone(sel_dv)
                    self.assertEqual(eff_dv, frozen_dv)
                    non_user_dv = self._flatten_rows([r for r in eff_dv if r.get("role") != "user"])
                    self.assertNotIn("r_dot_x_vis", non_user_dv)
                    self.assertNotIn("r_dot_y_vis", non_user_dv)

            rows_dot_hid = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "x.py と y.py を確認して。"},
                *_make_run(
                    "c_dhid_x",
                    {"scope": "full", "target": "x.py", "revision": "r_dot_x_hid", "cases": ["A"]},
                    "FAIL A: BODY_ONLY_DOT_X_HID\n",
                ),
                *_make_run(
                    "c_dhid_y",
                    {
                        "scope": "full",
                        "target": "y.py",
                        "revision": "r_dot_y_hid",
                        "cases": [*base_64, "x.py"],
                    },
                    "FAIL x.py: BODY_ONLY_DOT_Y_HID\n",
                ),
                {"role": "user", "content": "結果を確認して。"},
            ]
            loaded_dot_hid, _ = _produce_snapshot_reload("sess_trunc_dot_hid", rows_dot_hid)
            self.assertEqual(len(loaded_dot_hid.session_facts), 2)
            dhid_y = [f for f in loaded_dot_hid.session_facts if f.startswith("y.py /")]
            self.assertEqual(len(dhid_y), 1)
            self.assertRegex(dhid_y[0], r"req_cases=C01,[^\s/]*,\+\d+more")
            self.assertNotIn(",x.py", dhid_y[0])

            for bare_prompt in ("x.pyを続けて", "Continue x.py"):
                with self.subTest(scoped_dotted_hidden_amb=bare_prompt):
                    frozen_dh, sel_dh = _fresh_select("sess_trunc_dot_hid", bare_prompt)
                    eff_dh = frozen_dh if sel_dh is None else sel_dh
                    self.assertIsNone(sel_dh)
                    self.assertEqual(eff_dh, frozen_dh)
                    non_user_dh = self._flatten_rows([r for r in eff_dh if r.get("role") != "user"])
                    self.assertNotIn("r_dot_x_hid", non_user_dh)
                    self.assertNotIn("r_dot_y_hid", non_user_dh)

            for qual_prompt in ("x.py の A を続けて", "Continue A on x.py"):
                with self.subTest(scoped_dotted_qualified_pos=qual_prompt):
                    _frozen_dq, sel_dq = _fresh_select("sess_trunc_dot_hid", qual_prompt)
                    self.assertIsNotNone(sel_dq)
                    assert sel_dq is not None
                    vis_dq = self._flatten_rows([r for r in sel_dq if r.get("role") != "user"])
                    self.assertIn("x.py", vis_dq)
                    self.assertIn("rev=r_dot_x_hid", vis_dq)
                    self.assertIn("req_cases=A", vis_dq)
                    self.assertNotIn("y.py", vis_dq)
                    self.assertNotIn("r_dot_y_hid", vis_dq)

            # 7. Explicit path/case role binding: x.py の B を続けて must not select y.py cases=[x.py, B].
            rows_role = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "x.py と y.py を確認して。"},
                *_make_run(
                    "c_role_x",
                    {"scope": "full", "target": "x.py", "revision": "r_role_x", "cases": ["A"]},
                    "FAIL A: BODY_ONLY_ROLE_X\n",
                ),
                *_make_run(
                    "c_role_y",
                    {"scope": "full", "target": "y.py", "revision": "r_role_y", "cases": ["x.py", "B"]},
                    "FAIL B: BODY_ONLY_ROLE_Y\n",
                ),
                {"role": "user", "content": "結果を確認して。"},
            ]
            loaded_role, _ = _produce_snapshot_reload("sess_trunc_role", rows_role)
            self.assertEqual(len(loaded_role.session_facts), 2)
            role_y = [f for f in loaded_role.session_facts if f.startswith("y.py /")]
            self.assertEqual(len(role_y), 1)
            self.assertIn("req_cases=x.py,B", role_y[0])

            for swap_prompt in ("x.py の B を続けて", "Continue B on x.py"):
                with self.subTest(scoped_path_as_case_neg=swap_prompt):
                    frozen_sw, sel_sw = _fresh_select("sess_trunc_role", swap_prompt)
                    eff_sw = frozen_sw if sel_sw is None else sel_sw
                    self.assertIsNone(sel_sw)
                    self.assertEqual(eff_sw, frozen_sw)
                    non_user_sw = self._flatten_rows([r for r in eff_sw if r.get("role") != "user"])
                    self.assertNotIn("r_role_x", non_user_sw)
                    self.assertNotIn("r_role_y", non_user_sw)
                    self.assertNotIn("y.py", non_user_sw)

            for pos_x_prompt in ("x.py の A を続けて", "Continue A on x.py"):
                with self.subTest(scoped_role_x_pos=pos_x_prompt):
                    _frozen_rx, sel_rx = _fresh_select("sess_trunc_role", pos_x_prompt)
                    self.assertIsNotNone(sel_rx)
                    assert sel_rx is not None
                    vis_rx = self._flatten_rows([r for r in sel_rx if r.get("role") != "user"])
                    self.assertIn("x.py", vis_rx)
                    self.assertIn("rev=r_role_x", vis_rx)
                    self.assertIn("req_cases=A", vis_rx)
                    self.assertNotIn("y.py", vis_rx)
                    self.assertNotIn("r_role_y", vis_rx)

            for pos_y_prompt in (
                "y.py の B を続けて",
                "Continue B on y.py",
                "y.py の x.py を続けて",
                "Continue x.py on y.py",
            ):
                with self.subTest(scoped_role_y_pos=pos_y_prompt):
                    _frozen_ry, sel_ry = _fresh_select("sess_trunc_role", pos_y_prompt)
                    self.assertIsNotNone(sel_ry)
                    assert sel_ry is not None
                    vis_ry = self._flatten_rows([r for r in sel_ry if r.get("role") != "user"])
                    self.assertIn("y.py", vis_ry)
                    self.assertIn("rev=r_role_y", vis_ry)
                    self.assertIn("req_cases=x.py,B", vis_ry)
                    self.assertNotIn("r_role_x", vis_ry)


if __name__ == "__main__":
    unittest.main()
