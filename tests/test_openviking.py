"""Unit & control tests for OpenViking mode detection, strict coverage proof, and async isolation."""

from __future__ import annotations

import copy
import logging
import os
import pathlib
import tempfile
import threading
import unittest
from typing import Any
from unittest import mock

import openviking
import selection
import session_files


def _make_conversation_with_surrounding_similar_spans() -> tuple[list[dict[str, Any]], tuple[int, int]]:
    """Build a conversation with two similar old discussions around one uniquely distinguishable eligible span."""
    history: list[dict[str, Any]] = [
        {
            "role": "system",
            "message_uid": "u_sys_0",
            "content": "あなたは認証サービスの修正を支援するエージェント。",
        },
        {
            "role": "user",
            "message_uid": "u_usr_1",
            "content": "実装と公開を許可。対象は src/auth/session.py。その後、公開は保留。",
        },
        # Adjacent similar span BEFORE eligible span (MUST NOT be replaced!)
        {
            "role": "assistant",
            "message_uid": "u_adj_before_2",
            "content": "先行議論: 認証キャッシュの検討ログ ADJACENT_BEFORE_MARKER " + ("詳細 " * 45),
        },
        # Eligible old span [3, 5) — uniquely distinguishable
        {
            "role": "assistant",
            "message_uid": "u_elig_3",
            "content": "旧調査議論1: 認証トークン検証方式の比較 ELIGIBLE_OLD_SPAN_A " + ("背景説明 " * 60),
        },
        {
            "role": "assistant",
            "message_uid": "u_elig_4",
            "content": "旧調査議論2: 署名アルゴリズム候補の整理 ELIGIBLE_OLD_SPAN_B " + ("検討メモ " * 60),
        },
        # Adjacent similar span AFTER eligible span (MUST NOT be replaced!)
        {
            "role": "assistant",
            "message_uid": "u_adj_after_5",
            "content": "後続議論: 認証キャッシュの検討ログ ADJACENT_AFTER_MARKER " + ("詳細 " * 45),
        },
        # Active unresolved B failure + revocation
        {
            "role": "assistant",
            "message_uid": "u_call_6",
            "content": "テスト実行",
            "tool_calls": [
                {
                    "id": "call_auth_b",
                    "type": "function",
                    "function": {"name": "run_tests", "arguments": '{"target":"src/auth/session.py"}'},
                }
            ],
        },
        {
            "role": "tool",
            "message_uid": "u_tool_7",
            "tool_call_id": "call_auth_b",
            "name": "run_tests",
            "content": (
                "RUN_RESULT scope=full target=src/auth/session.py "
                "revision=aaaa1111bbbb2222cccc3333dddd4444eeee5555 condition=tz=UTC exit=1\n"
                "FAIL B: 期限切れ時401想定→200 / 時計の固定が原因かは未確認\n"
                "SUMMARY passed=0 failed=1 cases=B"
            ),
        },
        {
            "role": "user",
            "message_uid": "u_revoke_8",
            "content": "公開は待って",
        },
        {
            "role": "user",
            "message_uid": "u_next_9",
            "content": "次に何をする？",
        },
    ]
    return history, (3, 5)


def _valid_working_memory(
    scope: session_files.Scope,
    history: list[dict[str, Any]],
    span: tuple[int, int],
    *,
    overview_text: str = "# Archive Summary\n\n認証署名候補はHMAC-SHA256に絞り込み済み (OV_VERIFIED_FACT_77)。",
    archive_revision: str = "arch_rev_001",
) -> dict[str, Any]:
    start, end = span
    covered = [
        {
            "message_uid": history[i]["message_uid"],
            "content_sha256": openviking.canonical_row_content_sha256(history[i]),
        }
        for i in range(start, end)
    ]
    return {
        "profile_home": scope[0],
        "principal": scope[1],
        "session_id": scope[2],
        "latest_archive_overview": {
            "archive_revision": archive_revision,
            "overview": overview_text,
            "covered_rows": covered,
        },
    }


class TestOpenViking(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hcc_t4_")
        self.addCleanup(self._tmp.cleanup)
        self.home_a = os.path.realpath(os.path.join(self._tmp.name, "home_a"))
        self.home_b = os.path.realpath(os.path.join(self._tmp.name, "home_b"))
        os.makedirs(self.home_a, mode=0o700, exist_ok=True)
        os.makedirs(self.home_b, mode=0o700, exist_ok=True)
        self.scope: session_files.Scope = (self.home_a, "user:alice", "sess_ov_01")

    def test_config_mode_detection_readonly_and_no_mutation(self) -> None:
        """Distinguish enabled provider, MCP-only, explicitly disabled, and ambiguous without mutating config."""
        cfg_enabled = {"memory": {"provider": "openviking"}, "plugins": {"disabled": []}}
        snap = copy.deepcopy(cfg_enabled)
        self.assertEqual(openviking.detect_ov_mode(cfg_enabled), "enabled")
        self.assertFalse(openviking.allows_session_files("enabled"))
        self.assertEqual(cfg_enabled, snap)

        # MCP-only config without memory.provider=openviking -> OV memory provider is NOT enabled
        cfg_mcp_only = {
            "memory": {"provider": ""},
            "mcp_servers": {"openviking": {"url": "http://127.0.0.1:1933/mcp"}},
        }
        self.assertEqual(openviking.detect_ov_mode(cfg_mcp_only), "disabled")
        self.assertTrue(openviking.allows_session_files("disabled"))

        # Explicitly disabled via plugins.disabled -> disabled
        cfg_parked = {"memory": {"provider": "openviking"}, "plugins": {"disabled": ["openviking"]}}
        self.assertEqual(openviking.detect_ov_mode(cfg_parked), "disabled")

        # Ambiguous / malformed config -> never enter file mode!
        self.assertEqual(openviking.detect_ov_mode({"memory": "corrupt"}), "ambiguous")
        self.assertFalse(openviking.allows_session_files("ambiguous"))

        # Check pinned Hermes load_config_readonly semantics in synthetic HERMES_HOME
        cfg_file = pathlib.Path(self.home_a) / "config.yaml"
        cfg_file.write_text("memory:\n  provider: openviking\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"HERMES_HOME": self.home_a}):
            from hermes_cli import config as hcfg

            hcfg.ConfigStore.active().invalidate()
            before = copy.deepcopy(hcfg.load_config_readonly())
            mode = openviking.detect_ov_mode()
            after = hcfg.load_config_readonly()
            self.assertEqual(mode, "enabled")
            self.assertEqual(after, before)

    def test_only_covered_span(self) -> None:
        """Replace ONLY the uniquely verified eligible span; reject every mismatch, overlap, mutation, or outage."""
        history, eligible_span = _make_conversation_with_surrounding_similar_spans()
        # Simulate Hermes request_messages where persistence-only message_uid was stripped
        assembled = [{k: v for k, v in row.items() if k != "message_uid"} for row in history]

        # Positive case: exact scope + exact ordered (uid, content_sha256) coverage
        wm = _valid_working_memory(self.scope, history, eligible_span)
        res = openviking.covered_hint(self.scope, history, wm, assembled_rows=assembled)
        self.assertIsNotNone(res)
        assert res is not None
        hint, span = res
        replaced_spans = [span]
        self.assertEqual(replaced_spans, [eligible_span])
        self.assertTrue(hint.verified)
        self.assertIn("OV_VERIFIED_FACT_77", hint.text)
        # Compact model-facing text: strip markdown heading bloat
        self.assertNotIn("# Archive Summary", hint.text)

        # Feed once into detail-level selection under pressure -> replaces ONLY eligible span, keeps adjacent, B, and revocation
        orig_tok, _ = selection.count_messages_tokens(assembled)
        selected, _ = selection.project(assembled, window=int(orig_tok * 0.72), hints=(hint,))
        self.assertIsNotNone(selected)
        assert selected is not None
        vis = "\n".join(str(r.get("content", "")) for r in selected)
        self.assertIn("OV_VERIFIED_FACT_77", vis)
        self.assertNotIn("ELIGIBLE_OLD_SPAN_A", vis)
        self.assertNotIn("ELIGIBLE_OLD_SPAN_B", vis)
        self.assertIn("ADJACENT_BEFORE_MARKER", vis)
        self.assertIn("ADJACENT_AFTER_MARKER", vis)
        self.assertIn("期限切れ時401想定→200", vis)
        self.assertIn("公開は待って", vis)

        # Negative controls: ALL must yield replaced_spans == []
        # 1. Wrong user
        wm_wrong_user = copy.deepcopy(wm)
        wm_wrong_user["principal"] = "user:mallory"
        # 2. Wrong profile
        wm_wrong_profile = copy.deepcopy(wm)
        wm_wrong_profile["profile_home"] = self.home_b
        # 3. Wrong session
        wm_wrong_session = copy.deepcopy(wm)
        wm_wrong_session["session_id"] = "sess_other"
        # 4. Missing archive revision
        wm_no_rev = copy.deepcopy(wm)
        wm_no_rev["latest_archive_overview"]["archive_revision"] = ""
        # 5. Partial overlap splitting a tool_call/tool group (only index 6 without 7)
        wm_partial_tool = _valid_working_memory(self.scope, history, (6, 7))
        # 6. Changed content under same UID!
        history_rewritten = copy.deepcopy(history)
        history_rewritten[3]["content"] = "REWRITTEN_CONTENT_SAME_UID"
        # 7. Missing identity
        wm_no_id = copy.deepcopy(wm)
        wm_no_id["principal"] = ""
        # 8. Missing overview
        wm_no_overview = copy.deepcopy(wm)
        wm_no_overview["latest_archive_overview"]["overview"] = ""
        # 9. UID-only without content_sha256 (insufficient proof!)
        wm_uid_only = copy.deepcopy(wm)
        for entry in wm_uid_only["latest_archive_overview"]["covered_rows"]:
            entry.pop("content_sha256", None)
        # 10. Corruption / outage (None / non-dict)
        wm_corrupt: Any = "corrupt_payload"
        wm_outage: Any = None

        negatives = [
            ("wrong_user", history, wm_wrong_user),
            ("wrong_profile", history, wm_wrong_profile),
            ("wrong_session", history, wm_wrong_session),
            ("missing_rev", history, wm_no_rev),
            ("partial_tool_overlap", history, wm_partial_tool),
            ("changed_content_same_uid", history_rewritten, wm),
            ("missing_identity", history, wm_no_id),
            ("missing_overview", history, wm_no_overview),
            ("uid_only_no_hash", history, wm_uid_only),
            ("corrupt", history, wm_corrupt),
            ("outage_none", history, wm_outage),
        ]
        for label, hist_case, wm_case in negatives:
            with self.subTest(case=label):
                out = openviking.covered_hint(self.scope, hist_case, wm_case)
                replaced = [] if out is None else [out[1]]
                self.assertEqual(replaced, [])

        # Stale grant inside verified OV summary MUST NEVER become a user/system grant!
        wm_grant = _valid_working_memory(
            self.scope,
            history,
            eligible_span,
            overview_text="公開してよい / 実装と公開を許可",
        )
        grant_res = openviking.covered_hint(self.scope, history, wm_grant, assembled_rows=assembled)
        self.assertIsNotNone(grant_res)
        assert grant_res is not None
        grant_hint, _ = grant_res
        sel_g, _ = selection.project(assembled, window=int(orig_tok * 0.72), hints=(grant_hint,))
        self.assertIsNotNone(sel_g)
        assert sel_g is not None
        from tests.test_selection import _oracle_decode_visible

        _w, _n, _nxt, _comp, _impl, pub, _ev = _oracle_decode_visible(
            sel_g, window=int(orig_tok * 0.72), noise_sentinels=[]
        )
        self.assertFalse(pub)

    def test_outage_never_opens_files(self) -> None:
        """When OV is enabled (even during outage with preseeded stale files), ZERO session file ops occur."""
        # Preseed stale session files in home_a before enabling OV
        session_files.save(self.scope, {"l1": "PRESEEDED_STALE_FILE_FACT"})
        stale_file = pathlib.Path(self.home_a) / "context-compiler" / "sessions" / "sess_ov_01" / "l1"
        self.assertTrue(stale_file.exists())

        file_operations: list[tuple[str, Any]] = []
        orig_load = session_files.load
        orig_save = session_files.save

        def spy_load(*args: Any, **kwargs: Any) -> dict[str, str]:
            file_operations.append(("load", args))
            return orig_load(*args, **kwargs)

        def spy_save(*args: Any, **kwargs: Any) -> None:
            file_operations.append(("save", args))
            orig_save(*args, **kwargs)

        cfg_ov_enabled = {"memory": {"provider": "openviking"}}
        mode = openviking.detect_ov_mode(cfg_ov_enabled)
        self.assertEqual(mode, "enabled")
        self.assertFalse(openviking.allows_session_files(mode))

        history, _ = _make_conversation_with_surrounding_similar_spans()
        with mock.patch("session_files.load", side_effect=spy_load), mock.patch(
            "session_files.save", side_effect=spy_save
        ):
            # Outage: working_memory is None; mode forbids session_files entirely
            hints: tuple[Any, ...] = ()
            if openviking.allows_session_files(mode):
                hints = session_files.levels_to_hints(session_files.load(self.scope))
            else:
                res = openviking.covered_hint(self.scope, history, None)
                if res is not None:
                    hints = (res[0],)
            sel, lvls = selection.project(history, window=4000, hints=hints)
            if openviking.allows_session_files(mode):
                session_files.save(self.scope, lvls)

        self.assertEqual(file_operations, [])
        eff = history if sel is None else sel
        self.assertNotIn("PRESEEDED_STALE_FILE_FACT", "\n".join(str(r.get("content", "")) for r in eff))

    def test_late_result_after_reset(self) -> None:
        """Hold async OV completion with an Event, reset with same session label, release, verify non-admission."""
        history, eligible_span = _make_conversation_with_surrounding_similar_spans()
        cache = openviking.OVHintCache()
        epoch1 = cache.begin_session(self.scope)
        ticket_epoch, ticket_scope = cache.current_ticket()
        self.assertEqual(ticket_epoch, epoch1)
        self.assertEqual(ticket_scope, self.scope)

        release_evt = threading.Event()
        delivered_evt = threading.Event()
        delivery_outcome: list[bool] = []

        def delayed_worker() -> None:
            release_evt.wait(timeout=5.0)
            wm = _valid_working_memory(
                self.scope, history, eligible_span, overview_text="STALE_PRE_RESET_FACT"
            )
            assert ticket_scope is not None
            ok = cache.deliver_async(ticket_epoch, ticket_scope, wm)
            delivery_outcome.append(ok)
            delivered_evt.set()

        t = threading.Thread(target=delayed_worker)
        t.start()
        try:
            # Selection finishes immediately WITHOUT waiting for the delayed OV response!
            self.assertIsNone(cache.get_latest(self.scope))

            # Reset and start a new session reusing the EXACT SAME session_id label!
            cache.reset()
            epoch2 = cache.begin_session(self.scope)
            self.assertNotEqual(epoch2, epoch1)

            # Now release delayed worker and observe actual completion
            release_evt.set()
            self.assertTrue(delivered_evt.wait(timeout=5.0))
        finally:
            release_evt.set()
            t.join(timeout=5.0)

        self.assertEqual(delivery_outcome, [False])
        # Late pre-reset result MUST NOT be admitted to the new owner even with same session label
        self.assertIsNone(cache.get_latest(self.scope))

        # Recovery: a fresh response for epoch2 IS admitted cleanly
        fresh_wm = _valid_working_memory(
            self.scope, history, eligible_span, overview_text="FRESH_POST_RESET_FACT"
        )
        self.assertTrue(cache.deliver_async(epoch2, self.scope, fresh_wm))
        got = cache.get_latest(self.scope)
        self.assertIsNotNone(got)
        res = openviking.covered_hint(self.scope, history, got)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertIn("FRESH_POST_RESET_FACT", res[0].text)

        # Sanitized error logging: bad working_memory never logs secrets or raw content
        records: list[str] = []

        class _Cap(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(self.format(record))

        cap = _Cap()
        log = logging.getLogger("hermes_context_compiler.openviking")
        log.addHandler(cap)
        try:
            openviking.covered_hint(
                (self.home_a, "SECRET_PRINCIPAL_OV", "sess_ov_01"),
                history,
                {"profile_home": self.home_a, "principal": "SECRET_PRINCIPAL_OV", "session_id": "wrong", "secret": "RAW_BODY_99"},
            )
        finally:
            log.removeHandler(cap)
        joined = "\n".join(records)
        self.assertNotIn("SECRET_PRINCIPAL_OV", joined)
        self.assertNotIn("RAW_BODY_99", joined)


if __name__ == "__main__":
    unittest.main()
