"""Offline regressions for unrepresentable scope-metadata fallback and reuse guards."""

from __future__ import annotations

import copy
import json
import os
import pathlib
import tempfile
import unittest
from typing import Any

import selection
import session_files
import tests.test_restart as restart_tests
import tests.test_scope_retention as scope_retention


class TestScopeFallback(unittest.TestCase):
    TARGET_AUTH = "src/auth/session.py"
    TARGET_BILLING = "src/billing/ledger.py"
    AUTH_REV = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    VALID_BILLING_REV = "9999888877776666555544443333222211110000"
    OTHER_VALID_REV = "111122223333444455556666777788889999aaaa"
    VALID_COND = "os=linux"
    OTHER_VALID_COND = "os=mac"
    AUTH_CAUSE = "clock_skew_401"
    BILLING_CAUSE = "ledger_drift_5041"
    ALT_BILLING_CAUSE = "tax_order_5042"

    def _scope_key(self, scope: session_files.Scope) -> str:
        return f"{os.path.realpath(scope[0])}|{scope[1]}|{scope[2]}"

    def _session_file(self, home: str, sid: str, level: str) -> pathlib.Path:
        return pathlib.Path(home) / "context-compiler" / "sessions" / sid / level

    def _related_progress_rows(
        self,
        *,
        revision: str,
        condition: str,
        extra_billing_turns: tuple[list[dict[str, Any]], ...] = (),
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        auth_fail = scope_retention._run_turn(
            "call_auth_fail",
            target=self.TARGET_AUTH,
            revision=self.AUTH_REV,
            condition=self.VALID_COND,
            case_id="B",
            passed=False,
            detail=self.AUTH_CAUSE,
        )
        billing_fail = scope_retention._run_turn(
            "call_billing_fail",
            target=self.TARGET_BILLING,
            revision=revision,
            condition=condition,
            case_id="D",
            passed=False,
            detail=self.BILLING_CAUSE,
        )
        initial_user = (
            f"{self.TARGET_AUTH} と {self.TARGET_BILLING} のテスト結果を確認して。公開は保留。"
        )
        final_user = (
            f"{self.TARGET_AUTH} の B の原因を詳しく調査して。"
            f"{self.TARGET_BILLING} の進捗状況だけ教えて。"
        )
        rows = scope_retention._build_rows(
            [auth_fail, billing_fail, *extra_billing_turns],
            initial_user=initial_user,
            final_user=final_user,
        )
        auth_only = scope_retention._build_rows(
            [auth_fail],
            initial_user=initial_user,
            final_user=final_user,
        )
        return rows, auth_only, billing_fail

    def _assert_valid_tool_pairing(self, rows: list[dict[str, Any]]) -> None:
        i = 0
        while i < len(rows):
            row = rows[i]
            role = row.get("role")
            self.assertNotEqual(role, "tool", f"Orphan tool row at index {i}")
            tool_calls = row.get("tool_calls")
            if role == "assistant" and isinstance(tool_calls, list) and tool_calls:
                expected_ids = [tc["id"] for tc in tool_calls]
                got_ids: list[str] = []
                for offset in range(1, len(expected_ids) + 1):
                    self.assertLess(i + offset, len(rows), "Missing paired tool row")
                    trow = rows[i + offset]
                    self.assertEqual(trow.get("role"), "tool")
                    got_ids.append(str(trow.get("tool_call_id", "")))
                self.assertEqual(got_ids, expected_ids)
                i += 1 + len(expected_ids)
            else:
                i += 1

    def _assert_original_failure_intact(
        self,
        rows: list[dict[str, Any]],
        *,
        expected_turn: list[dict[str, Any]],
        target: str,
        revision: str,
        condition: str,
        cause: str,
    ) -> None:
        self._assert_valid_tool_pairing(rows)
        orig_asst, orig_tool = expected_turn
        call_id = orig_asst["tool_calls"][0]["id"]
        matched_idx: int | None = None
        for idx, row in enumerate(rows):
            if row.get("role") == "assistant" and any(
                isinstance(tc, dict) and tc.get("id") == call_id
                for tc in (row.get("tool_calls") or ())
            ):
                matched_idx = idx
                break
        self.assertIsNotNone(matched_idx, f"Original failure call {call_id} missing from input")
        assert matched_idx is not None
        self.assertLess(matched_idx + 1, len(rows))
        self.assertEqual(rows[matched_idx], orig_asst)
        self.assertEqual(rows[matched_idx + 1], orig_tool)
        args = json.loads(rows[matched_idx]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args.get("target"), target)
        self.assertEqual(args.get("revision"), revision)
        self.assertEqual(args.get("condition"), condition)
        tool_text = str(rows[matched_idx + 1].get("content", ""))
        self.assertIn(f"target={target}", tool_text)
        self.assertIn(f"revision={revision}", tool_text)
        self.assertIn(f"condition={condition}", tool_text)
        self.assertIn(f"FAIL D: {cause}", tool_text)

    def _assert_positive_related_l1_reduction(self) -> None:
        rows, auth_only, _billing_fail = self._related_progress_rows(
            revision=self.VALID_BILLING_REV,
            condition=self.VALID_COND,
        )
        frozen = copy.deepcopy(rows)
        orig_tok, _ = selection.count_messages_tokens(rows)
        auth_tok, _ = selection.count_messages_tokens(auth_only)
        window = auth_tok + (orig_tok - auth_tok) // 2
        self.assertLess(auth_tok, window)
        self.assertLess(window, orig_tok)

        selected, emitted = selection.project(rows, window=window)
        self.assertEqual(rows, frozen)
        self.assertIsNotNone(selected)
        assert selected is not None
        sel_tok, _ = selection.count_messages_tokens(selected)
        self.assertLessEqual(sel_tok, window)
        self.assertLess(sel_tok, orig_tok)
        self._assert_valid_tool_pairing(selected)
        self.assertFalse(any(r.get("tool_call_id") == "call_billing_fail" for r in selected))

        expected_tag = f"D[rev={self.VALID_BILLING_REV},{self.VALID_COND}]:{self.BILLING_CAUSE}"
        vis = restart_tests._flatten_text(selected)
        self.assertIn(self.TARGET_BILLING, vis)
        self.assertIn("未再検証:D", vis)
        self.assertIn(expected_tag, vis)
        self.assertIn(self.AUTH_CAUSE, vis)
        self.assertNotIn("完了", vis)
        self.assertIn("l1", emitted)
        self.assertIn(expected_tag, emitted["l1"])
        self.assertNotIn("完了", emitted["l1"])

    def test_related_progress_pressure_preserves_unrepresentable_revision(self) -> None:
        """Unrepresentable revision (incl. unsafe suffix after valid prefix) keeps original failure intact."""
        self._assert_positive_related_l1_reduction()

        for label, bad_rev in (
            ("non_hex_revision", "rel-2026-q4-cand"),
            ("valid_prefix_unsafe_suffix", f"{self.VALID_BILLING_REV}-dirty"),
            ("valid_prefix_bracket_suffix", f"{self.VALID_BILLING_REV}]meta"),
        ):
            with self.subTest(revision_case=label):
                rows, auth_only, billing_fail = self._related_progress_rows(
                    revision=bad_rev,
                    condition=self.VALID_COND,
                )
                frozen = copy.deepcopy(rows)
                orig_tok, _ = selection.count_messages_tokens(rows)
                auth_tok, _ = selection.count_messages_tokens(auth_only)
                window = auth_tok + (orig_tok - auth_tok) // 2
                self.assertLess(auth_tok, window)
                self.assertLess(window, orig_tok)

                selected, emitted = selection.project(rows, window=window)
                self.assertEqual(rows, frozen)
                self.assertIsNone(selected)
                self.assertEqual(emitted, {})

                effective = rows if selected is None else selected
                self._assert_original_failure_intact(
                    effective,
                    expected_turn=billing_fail,
                    target=self.TARGET_BILLING,
                    revision=bad_rev,
                    condition=self.VALID_COND,
                    cause=self.BILLING_CAUSE,
                )
                vis = restart_tests._flatten_text(effective)
                self.assertIn(self.AUTH_CAUSE, vis)
                self.assertNotIn("完了", vis)

    def test_related_progress_pressure_preserves_unrepresentable_condition(self) -> None:
        """Unrepresentable condition (incl. unsafe suffix after valid prefix) keeps original failure intact."""
        self._assert_positive_related_l1_reduction()

        for label, bad_cond in (
            ("non_os_condition", "currency=JPY"),
            ("valid_prefix_space_suffix", "os=linux tz=UTC"),
            ("valid_prefix_semi_suffix", "os=linux;arch=arm64"),
        ):
            with self.subTest(condition_case=label):
                rows, auth_only, billing_fail = self._related_progress_rows(
                    revision=self.VALID_BILLING_REV,
                    condition=bad_cond,
                )
                frozen = copy.deepcopy(rows)
                orig_tok, _ = selection.count_messages_tokens(rows)
                auth_tok, _ = selection.count_messages_tokens(auth_only)
                window = auth_tok + (orig_tok - auth_tok) // 2
                self.assertLess(auth_tok, window)
                self.assertLess(window, orig_tok)

                selected, emitted = selection.project(rows, window=window)
                self.assertEqual(rows, frozen)
                self.assertIsNone(selected)
                self.assertEqual(emitted, {})

                effective = rows if selected is None else selected
                self._assert_original_failure_intact(
                    effective,
                    expected_turn=billing_fail,
                    target=self.TARGET_BILLING,
                    revision=self.VALID_BILLING_REV,
                    condition=bad_cond,
                    cause=self.BILLING_CAUSE,
                )
                vis = restart_tests._flatten_text(effective)
                self.assertIn(self.AUTH_CAUSE, vis)
                self.assertNotIn("完了", vis)

    def test_wrong_scope_pass_never_clears_d_under_valid_and_unrepresentable_scopes(self) -> None:
        """Wrong-scope PASS D (including valid-prefix pass) never clears D; matching full pass does."""
        matching_pass = scope_retention._run_turn(
            "call_billing_match_pass",
            target=self.TARGET_BILLING,
            revision=self.VALID_BILLING_REV,
            condition=self.VALID_COND,
            case_id="D",
            passed=True,
            detail="ok_200",
        )
        pos_rows, _, _ = self._related_progress_rows(
            revision=self.VALID_BILLING_REV,
            condition=self.VALID_COND,
            extra_billing_turns=(matching_pass,),
        )
        pos_tok, _ = selection.count_messages_tokens(pos_rows)
        _pos_sel, pos_emitted = selection.project(pos_rows, window=pos_tok + 200)
        self.assertEqual(pos_emitted.get("l1"), f"{self.TARGET_BILLING} / PASS:D / 完了")

        unknown_scope_pass = restart_tests._tool_turn(
            "call_billing_unknown_pass",
            "run_tests",
            {"scope": "full", "target": self.TARGET_BILLING, "cases": ["D"]},
            "exit=0\nPASS D: ok_200\nSUMMARY passed=1 failed=0 cases=D",
        )
        valid_wrong_passes = (
            (
                "changed_revision",
                scope_retention._run_turn(
                    "call_billing_other_rev_pass",
                    target=self.TARGET_BILLING,
                    revision=self.OTHER_VALID_REV,
                    condition=self.VALID_COND,
                    case_id="D",
                    passed=True,
                    detail="ok_200",
                ),
            ),
            (
                "changed_condition",
                scope_retention._run_turn(
                    "call_billing_other_cond_pass",
                    target=self.TARGET_BILLING,
                    revision=self.VALID_BILLING_REV,
                    condition=self.OTHER_VALID_COND,
                    case_id="D",
                    passed=True,
                    detail="ok_200",
                ),
            ),
            ("unknown_scope", unknown_scope_pass),
        )
        base_valid_rows, auth_only, _ = self._related_progress_rows(
            revision=self.VALID_BILLING_REV,
            condition=self.VALID_COND,
        )
        auth_tok, _ = selection.count_messages_tokens(auth_only)
        base_valid_tok, _ = selection.count_messages_tokens(base_valid_rows)
        tight_win = auth_tok + (base_valid_tok - auth_tok) // 2

        for label, pass_turn in valid_wrong_passes:
            with self.subTest(valid_scope_wrong_pass=label):
                rows, _, _ = self._related_progress_rows(
                    revision=self.VALID_BILLING_REV,
                    condition=self.VALID_COND,
                    extra_billing_turns=(pass_turn,),
                )
                frozen = copy.deepcopy(rows)
                orig_tok, _ = selection.count_messages_tokens(rows)
                selected, emitted = selection.project(rows, window=tight_win)
                self.assertEqual(rows, frozen)
                self.assertIsNotNone(selected)
                assert selected is not None
                sel_tok, _ = selection.count_messages_tokens(selected)
                self.assertLessEqual(sel_tok, tight_win)
                self.assertLess(sel_tok, orig_tok)
                expected_tag = (
                    f"D[rev={self.VALID_BILLING_REV},{self.VALID_COND}]:{self.BILLING_CAUSE}"
                )
                vis = restart_tests._flatten_text(selected)
                self.assertIn("未再検証:D", vis)
                self.assertIn(expected_tag, vis)
                self.assertNotIn("完了", vis)
                self.assertNotIn("PASS:D", vis)
                self.assertIn("未再検証:D", emitted.get("l1", ""))
                self.assertIn(expected_tag, emitted.get("l1", ""))
                self.assertNotIn("完了", emitted.get("l1", ""))
                self.assertNotIn("PASS:D", emitted.get("l1", ""))

        # Valid-prefix PASS D must never clear a failure carrying an unsafe suffix on rev or cond,
        # even when pressure succeeds by dropping only the wrong-scope pass turn.
        prefix_guard_cases = (
            (
                "unsafe_rev_vs_valid_prefix_pass",
                f"{self.VALID_BILLING_REV}-dirty",
                self.VALID_COND,
                self.VALID_BILLING_REV,
                self.VALID_COND,
            ),
            (
                "unsafe_cond_vs_valid_prefix_pass",
                self.VALID_BILLING_REV,
                "os=linux tz=UTC",
                self.VALID_BILLING_REV,
                self.VALID_COND,
            ),
        )
        for label, fail_rev, fail_cond, pass_rev, pass_cond in prefix_guard_cases:
            with self.subTest(prefix_guard=label):
                prefix_pass = scope_retention._run_turn(
                    f"call_{label}",
                    target=self.TARGET_BILLING,
                    revision=pass_rev,
                    condition=pass_cond,
                    case_id="D",
                    passed=True,
                    detail="ok_200",
                )
                no_pass_rows, auth_only_u, billing_fail = self._related_progress_rows(
                    revision=fail_rev,
                    condition=fail_cond,
                )
                rows, _, _ = self._related_progress_rows(
                    revision=fail_rev,
                    condition=fail_cond,
                    extra_billing_turns=(prefix_pass,),
                )
                frozen = copy.deepcopy(rows)
                orig_tok, _ = selection.count_messages_tokens(rows)
                no_pass_tok, _ = selection.count_messages_tokens(no_pass_rows)
                auth_u_tok, _ = selection.count_messages_tokens(auth_only_u)

                # Feasible mid-pressure: drops only the wrong-scope pass while keeping failure intact.
                mid_win = no_pass_tok + (orig_tok - no_pass_tok) // 2
                self.assertLess(no_pass_tok, mid_win)
                self.assertLess(mid_win, orig_tok)
                sel_mid, emit_mid = selection.project(rows, window=mid_win)
                self.assertEqual(rows, frozen)
                self.assertIsNotNone(sel_mid)
                assert sel_mid is not None
                mid_tok, _ = selection.count_messages_tokens(sel_mid)
                self.assertLessEqual(mid_tok, mid_win)
                self.assertLess(mid_tok, orig_tok)
                self._assert_original_failure_intact(
                    sel_mid,
                    expected_turn=billing_fail,
                    target=self.TARGET_BILLING,
                    revision=fail_rev,
                    condition=fail_cond,
                    cause=self.BILLING_CAUSE,
                )
                self.assertNotIn("完了", restart_tests._flatten_text(sel_mid))
                self.assertEqual(emit_mid.get("l1"), f"{self.TARGET_BILLING} / 未再検証:D")
                self.assertNotIn("完了", emit_mid.get("l1", ""))

                # Tighter than original failure: falls back safely without dropping or altering failure.
                tight_u_win = auth_u_tok + (no_pass_tok - auth_u_tok) // 2
                self.assertLess(auth_u_tok, tight_u_win)
                self.assertLess(tight_u_win, no_pass_tok)
                sel_tight, emit_tight = selection.project(rows, window=tight_u_win)
                self.assertEqual(rows, frozen)
                self.assertIsNone(sel_tight)
                self.assertEqual(emit_tight, {})
                self._assert_original_failure_intact(
                    rows,
                    expected_turn=billing_fail,
                    target=self.TARGET_BILLING,
                    revision=fail_rev,
                    condition=fail_cond,
                    cause=self.BILLING_CAUSE,
                )

    def test_invalid_scope_markers_absent_on_emission_and_session_file_save(self) -> None:
        """Original model evidence is not persistence permission: invalid rev/cond absent on emit and save."""
        with tempfile.TemporaryDirectory(prefix="hcc_scope_fallback_save_") as tmp:
            home = os.path.join(tmp, "home")
            os.makedirs(home, mode=0o700, exist_ok=True)
            os.chmod(home, 0o700)

            for level, final_user in (
                ("l1", f"{self.TARGET_BILLING} の進捗状況だけ教えて。"),
                ("l2", f"{self.TARGET_BILLING} の D の原因を詳しく調査して。"),
            ):
                # Positive structured counterpart proves actual emission and disk persistence path.
                pos_turn = scope_retention._run_turn(
                    f"call_emit_{level}_valid",
                    target=self.TARGET_BILLING,
                    revision=self.VALID_BILLING_REV,
                    condition=self.VALID_COND,
                    case_id="D",
                    passed=False,
                    detail=self.BILLING_CAUSE,
                )
                pos_rows = scope_retention._build_rows(
                    [pos_turn],
                    initial_user=f"{self.TARGET_BILLING} のテスト結果を確認して。公開は保留。",
                    final_user=final_user,
                )
                pos_tok, _ = selection.count_messages_tokens(pos_rows)
                pos_scope: session_files.Scope = (home, "local:1000:fallback", f"sess_emit_{level}_valid")
                _sel_p, pos_emitted = selection.project(
                    pos_rows, window=pos_tok + 200, scope_key=self._scope_key(pos_scope)
                )
                self.assertEqual(set(pos_emitted.keys()), {level})
                expected_tag = (
                    f"D[rev={self.VALID_BILLING_REV},{self.VALID_COND}]:{self.BILLING_CAUSE}"
                )
                self.assertIn(expected_tag, pos_emitted[level])
                session_files.save(pos_scope, pos_emitted)
                pos_file = self._session_file(home, pos_scope[2], level)
                self.assertTrue(pos_file.is_file())
                self.assertEqual(session_files.load(pos_scope), pos_emitted)
                self.assertIn(expected_tag, pos_file.read_text(encoding="utf-8"))

                # Invalid revision or condition (isolated one variable at a time).
                invalid_cases = (
                    ("non_hex_rev", "rel-2026-q4-cand", self.VALID_COND, "rel-2026-q4-cand"),
                    (
                        "unsafe_suffix_rev",
                        f"{self.VALID_BILLING_REV}-dirty",
                        self.VALID_COND,
                        f"{self.VALID_BILLING_REV}-dirty",
                    ),
                    ("non_os_cond", self.VALID_BILLING_REV, "currency=JPY", "currency=JPY"),
                    (
                        "unsafe_space_cond",
                        self.VALID_BILLING_REV,
                        "os=linux tz=UTC",
                        "os=linux tz=UTC",
                    ),
                    (
                        "unsafe_semi_cond",
                        self.VALID_BILLING_REV,
                        "os=linux;arch=arm64",
                        "os=linux;arch=arm64",
                    ),
                )
                for label, rev, cond, forbidden_marker in invalid_cases:
                    with self.subTest(level=level, case=label):
                        turn = scope_retention._run_turn(
                            f"call_emit_{level}_{label}",
                            target=self.TARGET_BILLING,
                            revision=rev,
                            condition=cond,
                            case_id="D",
                            passed=False,
                            detail=self.BILLING_CAUSE,
                        )
                        rows = scope_retention._build_rows(
                            [turn],
                            initial_user=f"{self.TARGET_BILLING} のテスト結果を確認して。公開は保留。",
                            final_user=final_user,
                        )
                        frozen = copy.deepcopy(rows)
                        orig_tok, _ = selection.count_messages_tokens(rows)
                        scope: session_files.Scope = (
                            home,
                            "local:1000:fallback",
                            f"sess_emit_{level}_{label}",
                        )
                        selected, emitted = selection.project(
                            rows, window=orig_tok + 200, scope_key=self._scope_key(scope)
                        )
                        self.assertEqual(rows, frozen)
                        self.assertIsNone(selected)
                        self.assertEqual(set(emitted.keys()), {level})
                        text = emitted[level]
                        self.assertIn(self.TARGET_BILLING, text)
                        self.assertIn("未再検証:D", text)
                        self.assertNotIn("完了", text)
                        self.assertNotIn(forbidden_marker, text)
                        self.assertNotIn("[rev=", text)
                        self.assertNotIn(self.VALID_BILLING_REV, text)
                        self.assertNotIn(self.VALID_COND, text)

                        session_files.save(scope, emitted)
                        saved_path = self._session_file(home, scope[2], level)
                        self.assertTrue(saved_path.is_file())
                        self.assertEqual(session_files.load(scope), emitted)
                        disk_text = saved_path.read_text(encoding="utf-8")
                        _hdr, disk_body = disk_text.split("\n\n", 1)
                        self.assertIn(self.TARGET_BILLING, disk_body)
                        self.assertIn("未再検証:D", disk_body)
                        self.assertNotIn(forbidden_marker, disk_text)
                        self.assertNotIn("[rev=", disk_text)
                        self.assertNotIn(self.VALID_BILLING_REV, disk_body)
                        self.assertNotIn(self.VALID_COND, disk_body)

    def test_fresh_selector_refuses_malformed_scope_tags_from_same_owner_session_files(self) -> None:
        """Fresh selector without original rows reuses valid scope tags but refuses malformed ones."""
        fresh_rows = [
            {"role": "system", "content": "未解決の根拠を正確に扱うこと。"},
            {"role": "user", "content": "Dを続けて"},
        ]

        with tempfile.TemporaryDirectory(prefix="hcc_scope_fallback_reuse_") as tmp:
            home = os.path.join(tmp, "home")
            os.makedirs(home, mode=0o700, exist_ok=True)
            os.chmod(home, 0o700)

            for level in ("l1", "l2"):
                # Positive structured counterpart via same-owner stored session file.
                pos_scope: session_files.Scope = (
                    home,
                    "local:1000:fallback",
                    f"sess_reuse_{level}_valid",
                )
                pos_payload = (
                    f"{self.TARGET_BILLING} / 未再検証:D / "
                    f"D[rev={self.VALID_BILLING_REV},{self.VALID_COND}]:{self.BILLING_CAUSE}"
                )
                session_files.save(pos_scope, {level: pos_payload})
                pos_loaded = session_files.load(pos_scope)
                self.assertEqual(pos_loaded, {level: pos_payload})
                pos_hints = session_files.levels_to_hints(pos_loaded, scope_id=pos_scope[2])
                self.assertTrue(pos_hints)
                self.assertTrue(all(h.source_span is None and not h.verified for h in pos_hints))

                frozen_pos = copy.deepcopy(fresh_rows)
                pos_sel, pos_meta = selection.project(
                    fresh_rows,
                    window=4000,
                    hints=pos_hints,
                    cache=None,
                    scope_key=self._scope_key(pos_scope),
                )
                self.assertEqual(fresh_rows, frozen_pos)
                self.assertIsNotNone(pos_sel)
                assert pos_sel is not None
                self.assertEqual(pos_meta, {})
                injected = [r for r in pos_sel if r not in fresh_rows]
                self.assertTrue(injected)
                self.assertTrue(all(r.get("role") != "user" for r in injected))
                inj_text = restart_tests._flatten_text(injected)
                self.assertRegex(inj_text, r"(?i)non[- ]?authoritative|非権威")
                self.assertIn(self.TARGET_BILLING, inj_text)
                self.assertIn(self.VALID_BILLING_REV, inj_text)
                self.assertIn(self.VALID_COND, inj_text)
                self.assertIn(self.BILLING_CAUSE, inj_text)

                # Malformed scope tags supplied via the exact same owner and session_files path.
                malformed_payloads = (
                    (
                        "non_hex_rev",
                        f"{self.TARGET_BILLING} / 未再検証:D / "
                        f"D[rev=rel-2026-q4-cand,{self.VALID_COND}]:{self.BILLING_CAUSE}",
                    ),
                    (
                        "unsafe_suffix_rev",
                        f"{self.TARGET_BILLING} / 未再検証:D / "
                        f"D[rev={self.VALID_BILLING_REV}-dirty,{self.VALID_COND}]:{self.BILLING_CAUSE}",
                    ),
                    (
                        "non_os_cond",
                        f"{self.TARGET_BILLING} / 未再検証:D / "
                        f"D[rev={self.VALID_BILLING_REV},currency=JPY]:{self.BILLING_CAUSE}",
                    ),
                    (
                        "unsafe_space_cond",
                        f"{self.TARGET_BILLING} / 未再検証:D / "
                        f"D[rev={self.VALID_BILLING_REV},os=linux tz=UTC]:{self.BILLING_CAUSE}",
                    ),
                    (
                        "unsafe_semi_cond",
                        f"{self.TARGET_BILLING} / 未再検証:D / "
                        f"D[rev={self.VALID_BILLING_REV},os=linux;arch=arm64]:{self.BILLING_CAUSE}",
                    ),
                    (
                        "extra_comma_tag",
                        f"{self.TARGET_BILLING} / 未再検証:D / "
                        f"D[rev={self.VALID_BILLING_REV},os=linux,tz=UTC]:{self.BILLING_CAUSE}",
                    ),
                    (
                        "trailing_bracket_tag",
                        f"{self.TARGET_BILLING} / 未再検証:D / "
                        f"D[rev={self.VALID_BILLING_REV},os=linux]extra:{self.BILLING_CAUSE}",
                    ),
                    (
                        "mixed_valid_and_malformed",
                        f"{self.TARGET_BILLING} / 未再検証:D / "
                        f"D[rev={self.VALID_BILLING_REV},{self.VALID_COND}]:{self.BILLING_CAUSE}; "
                        f"D[rev={self.VALID_BILLING_REV}-dirty,{self.VALID_COND}]:{self.ALT_BILLING_CAUSE}",
                    ),
                )
                for label, bad_payload in malformed_payloads:
                    with self.subTest(level=level, malformed=label):
                        scope: session_files.Scope = (
                            home,
                            "local:1000:fallback",
                            f"sess_reuse_{level}_{label}",
                        )
                        session_files.save(scope, {level: bad_payload})
                        loaded = session_files.load(scope)
                        self.assertEqual(loaded, {level: bad_payload})
                        hints = session_files.levels_to_hints(loaded, scope_id=scope[2])
                        self.assertTrue(hints)

                        frozen = copy.deepcopy(fresh_rows)
                        selected, meta = selection.project(
                            fresh_rows,
                            window=4000,
                            hints=hints,
                            cache=None,
                            scope_key=self._scope_key(scope),
                        )
                        self.assertEqual(fresh_rows, frozen)
                        self.assertIsNone(selected)
                        self.assertEqual(meta, {})
                        effective = fresh_rows if selected is None else selected
                        self.assertEqual(effective, fresh_rows)
                        vis = restart_tests._flatten_text(effective)
                        self.assertNotIn(self.BILLING_CAUSE, vis)
                        self.assertNotIn(self.ALT_BILLING_CAUSE, vis)
                        self.assertNotIn(self.TARGET_BILLING, vis)
                        self.assertNotIn("[rev=", vis)


if __name__ == "__main__":
    unittest.main()
