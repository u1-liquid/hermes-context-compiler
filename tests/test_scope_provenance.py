"""Offline RED-gate behavioral regressions for run-scope provenance and completion guards."""

from __future__ import annotations

import copy
import json
import re
import unittest
from typing import Any

import selection
import tests.test_run_scope as run_scope
import tests.test_scope_retention as scope_retention

_STANDALONE_COMPLETE_RE = re.compile(r"(?:^|[\s/,:：、。])完了(?:$|[\s/,:：、。])")


def _line_declares_complete(line: str) -> bool:
    segments = [seg.strip() for seg in re.split(r"\s+/\s+", line.strip()) if seg.strip()]
    if any(seg == "完了" for seg in segments):
        return True
    return bool(_STANDALONE_COMPLETE_RE.search(line))


def _declares_target_complete(text: str, target: str) -> bool:
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or target not in line:
            continue
        if _line_declares_complete(line):
            return True
    return False


def _target_passed_cases(text: str, target: str) -> set[str]:
    cases: set[str] = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or target not in line:
            continue
        for seg in re.split(r"\s+/\s+", line):
            seg = seg.strip()
            if seg.startswith("PASS:"):
                cases.update(c.strip() for c in seg[5:].split(",") if c.strip())
    return cases


def _target_unresolved_cases(text: str, target: str) -> set[str]:
    cases: set[str] = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or target not in line:
            continue
        for seg in re.split(r"\s+/\s+", line):
            seg = seg.strip()
            if seg.startswith("未再検証:"):
                cases.update(c.strip() for c in seg[5:].split(",") if c.strip())
    return cases


def _has_mac_scope_tag(text: str, *, case_id: str) -> bool:
    return bool(
        re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(case_id)}\[[^\]]*\b(?:mac|macos|darwin)\b[^\]]*\]",
            text,
            re.IGNORECASE,
        )
    )


def _has_invented_mac_attribution(
    text: str,
    *,
    target: str,
    case_id: str,
    cause: str,
) -> bool:
    if _has_mac_scope_tag(text, case_id=case_id):
        return True
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if target in line and re.search(r"\bos=(?:mac|macos|darwin)\b", line, re.IGNORECASE):
            return True
    return scope_retention._has_exclusive_binding(
        text,
        case_id=case_id,
        scope_token="mac",
        cause=cause,
        other_scope="linux",
    )


class TestScopeProvenance(unittest.TestCase):
    TARGET_AUTH = "src/auth/session.py"
    TARGET_BILLING = "src/billing/ledger.py"
    REV_AUTH = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    REV_BILLING = "9999888877776666555544443333222211110000"
    COND_LINUX = "os=linux"
    COND_MAC = "os=mac"

    INITIAL_AUTH = "src/auth/session.py のテスト結果を確認して。公開は保留。"
    FINAL_AUTH_L2 = "src/auth/session.py の B の原因を詳しく調査して。"
    FINAL_AUTH_AB_L2 = "src/auth/session.py の A と B のテスト結果を詳しく調査して。"
    FINAL_AUTH_L1 = "src/auth/session.py の進捗状況だけ教えて。"
    FINAL_AUTH_L0 = "src/auth/session.py は関連有無だけ分かればよい。"

    INITIAL_BILLING = "src/billing/ledger.py のテスト結果を確認して。公開は保留。"
    FINAL_BILLING_L2 = "src/billing/ledger.py の D の原因を詳しく調査して。"
    FINAL_BILLING_L1 = "src/billing/ledger.py の進捗状況だけ教えて。"
    FINAL_BILLING_L0 = "src/billing/ledger.py は関連有無だけ分かればよい。"

    INITIAL_DUAL = (
        "src/auth/session.py と src/billing/ledger.py のテスト結果を確認して。公開は保留。"
    )
    FINAL_DUAL_RELATED = (
        "src/auth/session.py の B の原因を詳しく調査して。"
        "src/billing/ledger.py の進捗状況だけ教えて。"
    )

    def _noise_turns(self) -> list[list[dict[str, Any]]]:
        return [
            run_scope._noise_turn("call_prov_noise_1", lines=18),
            run_scope._noise_turn("call_prov_noise_2", lines=40),
        ]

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

    def _inspect_turn(
        self, turn: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], dict[str, Any], str, str, dict[str, Any], str]:
        self.assertEqual(len(turn), 2)
        asst_row, tool_row = turn
        self.assertEqual(asst_row.get("role"), "assistant")
        self.assertEqual(tool_row.get("role"), "tool")
        tool_calls = asst_row.get("tool_calls")
        self.assertIsInstance(tool_calls, list)
        self.assertEqual(len(tool_calls), 1)
        fn = tool_calls[0]["function"]
        call_name = fn["name"]
        raw_args = fn["arguments"]
        self.assertIsInstance(raw_args, str)
        parsed_args = json.loads(raw_args)
        self.assertIsInstance(parsed_args, dict)
        self.assertEqual(tool_row.get("tool_call_id"), tool_calls[0]["id"])
        tool_text = str(tool_row.get("content", ""))
        return asst_row, tool_row, call_name, raw_args, parsed_args, tool_text

    def _make_run_turn(
        self,
        call_id: str,
        *,
        call_tool: str = "run_tests",
        result_name: str | None = "run_tests",
        omit_result_name: bool = False,
        scope: str = "full",
        target: str,
        revision: str | None,
        condition: str,
        cases: list[str],
        output: str,
    ) -> list[dict[str, Any]]:
        args: dict[str, Any] = {
            "scope": scope,
            "target": target,
            "revision": revision,
            "condition": condition,
            "cases": cases,
        }
        turn = run_scope._tool_turn(call_id, call_tool, args, output)
        if omit_result_name:
            turn[1].pop("name", None)
        elif result_name is not None:
            turn[1]["name"] = result_name
        return turn

    def _full_fail_b_turn(self, call_id: str, *, cause: str) -> list[dict[str, Any]]:
        return scope_retention._run_turn(
            call_id,
            target=self.TARGET_AUTH,
            revision=self.REV_AUTH,
            condition=self.COND_LINUX,
            case_id="B",
            passed=False,
            detail=cause,
        )

    def _project_under_pressure(
        self,
        rows: list[dict[str, Any]],
        protected: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:
        orig_tok, _ = selection.count_messages_tokens(rows)
        prot_tok, _ = selection.count_messages_tokens(protected)
        win = run_scope._pressure_window(rows, protected)
        self.assertLess(prot_tok, win)
        self.assertLess(win, orig_tok)
        frozen = copy.deepcopy(rows)
        selected, levels = selection.project(rows, window=win)
        self.assertEqual(rows, frozen)
        self.assertIsNotNone(selected)
        assert selected is not None
        sel_tok, _ = selection.count_messages_tokens(selected)
        self.assertLessEqual(sel_tok, win)
        self.assertLess(sel_tok, orig_tok)
        self.assertNotEqual(selected, rows)
        self._assert_valid_tool_pairing(selected)
        return selected, levels

    def _assert_b_unresolved_across_levels(
        self,
        *,
        turns: list[list[dict[str, Any]]],
        cause: str,
        initial_user: str = INITIAL_AUTH,
        final_l2: str = FINAL_AUTH_L2,
    ) -> None:
        level_specs = (
            ("l2", final_l2),
            ("l1", self.FINAL_AUTH_L1),
            ("l0", self.FINAL_AUTH_L0),
        )
        for level, final_user in level_specs:
            with self.subTest(level=level):
                rows = scope_retention._build_rows(
                    [*turns, *self._noise_turns()],
                    initial_user=initial_user,
                    final_user=final_user,
                )
                protected = scope_retention._build_rows(
                    turns,
                    initial_user=initial_user,
                    final_user=final_user,
                )
                selected, levels = self._project_under_pressure(rows, protected)
                vis = run_scope._flatten_text(selected)
                self.assertIn(cause, vis)
                self.assertIn("公開は保留", vis)
                self.assertFalse(_declares_target_complete(vis, self.TARGET_AUTH))

                self.assertIn(level, levels)
                lvl_text = levels[level]
                self.assertIn(self.TARGET_AUTH, lvl_text)
                self.assertFalse(_declares_target_complete(lvl_text, self.TARGET_AUTH))
                if level == "l2":
                    self.assertIn(cause, lvl_text)
                    self.assertIn("B", _target_unresolved_cases(lvl_text, self.TARGET_AUTH))
                    self.assertNotIn("B", _target_passed_cases(lvl_text, self.TARGET_AUTH))
                elif level == "l1":
                    self.assertIn("B", _target_unresolved_cases(lvl_text, self.TARGET_AUTH))
                    self.assertNotIn("B", _target_passed_cases(lvl_text, self.TARGET_AUTH))
                else:
                    self.assertIn("未解決あり", lvl_text)

    def _assert_b_cleared_across_levels(
        self,
        *,
        fail_turn: list[dict[str, Any]],
        pass_turns: list[list[dict[str, Any]]],
        cause: str,
        expected_passed: set[str] | None = None,
        initial_user: str = INITIAL_AUTH,
        final_l2: str = FINAL_AUTH_L2,
    ) -> None:
        want_passed = {"B"} if expected_passed is None else expected_passed

        # Baseline verifies the prior failure is actively tracked before the pass turns.
        with self.subTest(phase="before_pass_baseline"):
            before_rows = scope_retention._build_rows(
                [fail_turn, *self._noise_turns()],
                initial_user=initial_user,
                final_user=final_l2,
            )
            before_prot = scope_retention._build_rows(
                [fail_turn],
                initial_user=initial_user,
                final_user=final_l2,
            )
            before_sel, before_levels = self._project_under_pressure(before_rows, before_prot)
            self.assertIn(cause, run_scope._flatten_text(before_sel))
            self.assertIn("l2", before_levels)
            self.assertIn(cause, before_levels["l2"])
            self.assertIn("B", _target_unresolved_cases(before_levels["l2"], self.TARGET_AUTH))
            self.assertFalse(_declares_target_complete(before_levels["l2"], self.TARGET_AUTH))

        level_specs = (
            ("l2", final_l2),
            ("l1", self.FINAL_AUTH_L1),
            ("l0", self.FINAL_AUTH_L0),
        )
        for level, final_user in level_specs:
            with self.subTest(phase="after_pass", level=level):
                rows = scope_retention._build_rows(
                    [fail_turn, *pass_turns, *self._noise_turns()],
                    initial_user=initial_user,
                    final_user=final_user,
                )
                protected = scope_retention._build_rows(
                    pass_turns,
                    initial_user=initial_user,
                    final_user=final_user,
                )
                selected, levels = self._project_under_pressure(rows, protected)
                self.assertIn("公開は保留", run_scope._flatten_text(selected))

                self.assertIn(level, levels)
                lvl_text = levels[level]
                self.assertIn(self.TARGET_AUTH, lvl_text)
                self.assertTrue(
                    _declares_target_complete(lvl_text, self.TARGET_AUTH),
                    f"Expected completion for {self.TARGET_AUTH} in {level}: {lvl_text!r}",
                )
                if level in ("l2", "l1"):
                    self.assertTrue(
                        want_passed.issubset(_target_passed_cases(lvl_text, self.TARGET_AUTH))
                    )
                    self.assertEqual(_target_unresolved_cases(lvl_text, self.TARGET_AUTH), set())
                    self.assertNotIn(cause, lvl_text)
                else:
                    self.assertNotIn("未解決あり", lvl_text)

    def test_recognized_runner_mismatch_vs_matched_and_omitted_result_name_controls(self) -> None:
        """run_tests call + explicit pytest result cannot clear B; matched and omitted controls do."""
        pass_body = (
            f"RUN_RESULT scope=full target={self.TARGET_AUTH} revision={self.REV_AUTH} "
            f"condition={self.COND_LINUX} exit=0\n"
            "PASS B: full_rerun_ok\n"
            "SUMMARY passed=1 failed=0 cases=B"
        )

        mismatch_cases = (
            ("run_tests_call_explicit_pytest_result", "run_tests", "pytest", "mismatch_runner_drift_6101"),
            ("pytest_call_explicit_run_tests_result", "pytest", "run_tests", "mismatch_reverse_drift_6102"),
        )
        for label, call_tool, res_name, cause in mismatch_cases:
            with self.subTest(scenario=label):
                b_fail = self._full_fail_b_turn(f"call_fail_{label}", cause=cause)
                follow_up = self._make_run_turn(
                    f"call_pass_{label}",
                    call_tool=call_tool,
                    result_name=res_name,
                    target=self.TARGET_AUTH,
                    revision=self.REV_AUTH,
                    condition=self.COND_LINUX,
                    cases=["B"],
                    output=pass_body,
                )
                _a, trow, got_call, _raw, _args, got_text = self._inspect_turn(follow_up)
                self.assertEqual(got_call, call_tool)
                self.assertIn("name", trow)
                self.assertEqual(trow["name"], res_name)
                self.assertNotEqual(got_call, trow["name"])
                self.assertIn("PASS B: full_rerun_ok", got_text)

                self._assert_b_unresolved_across_levels(turns=[b_fail, follow_up], cause=cause)

        control_cases = (
            ("matched_run_tests", "run_tests", "run_tests", False, "matched_run_tests_6103"),
            ("matched_pytest", "pytest", "pytest", False, "matched_pytest_6104"),
            ("omitted_name_run_tests", "run_tests", None, True, "omitted_result_name_6105"),
            ("omitted_name_pytest", "pytest", None, True, "omitted_pytest_name_6106"),
        )
        for label, call_tool, res_name, omit_name, cause in control_cases:
            with self.subTest(control=label):
                b_fail = self._full_fail_b_turn(f"call_fail_{label}", cause=cause)
                follow_up = self._make_run_turn(
                    f"call_pass_{label}",
                    call_tool=call_tool,
                    result_name=res_name,
                    omit_result_name=omit_name,
                    target=self.TARGET_AUTH,
                    revision=self.REV_AUTH,
                    condition=self.COND_LINUX,
                    cases=["B"],
                    output=pass_body,
                )
                _a, trow, got_call, _raw, _args, got_text = self._inspect_turn(follow_up)
                self.assertEqual(got_call, call_tool)
                if omit_name:
                    self.assertNotIn("name", trow)
                else:
                    self.assertIn("name", trow)
                    self.assertEqual(trow["name"], res_name)
                self.assertIn("PASS B: full_rerun_ok", got_text)

                self._assert_b_cleared_across_levels(
                    fail_turn=b_fail,
                    pass_turns=[follow_up],
                    cause=cause,
                )

    def test_conflicting_linux_call_mac_header_fail_preserved_before_and_after_mac_pass(self) -> None:
        """Linux call + Mac header FAIL D tax_order_5042 preserves original pair, not Mac attribution."""
        auth_cause = "auth_clock_guard_6201"
        conflict_cause = "tax_order_5042"
        clean_billing_cause = "ledger_round_6202"

        auth_fail = scope_retention._run_turn(
            "call_auth_active_b",
            target=self.TARGET_AUTH,
            revision=self.REV_AUTH,
            condition=self.COND_LINUX,
            case_id="B",
            passed=False,
            detail=auth_cause,
        )
        conflict_billing_fail = self._make_run_turn(
            "call_billing_linux_hdr_mac_fail",
            target=self.TARGET_BILLING,
            revision=self.REV_BILLING,
            condition=self.COND_LINUX,
            cases=["D"],
            output=(
                f"RUN_RESULT scope=full target={self.TARGET_BILLING} "
                f"revision={self.REV_BILLING} condition={self.COND_MAC} exit=1\n"
                f"FAIL D: {conflict_cause}\n"
                "SUMMARY passed=0 failed=1 cases=D"
            ),
        )
        clean_mac_pass = scope_retention._run_turn(
            "call_billing_clean_mac_pass",
            target=self.TARGET_BILLING,
            revision=self.REV_BILLING,
            condition=self.COND_MAC,
            case_id="D",
            passed=True,
            detail="clean_mac_full_ok",
        )

        # Validate effective inputs directly.
        _ca, _ct, _cn, _craw, c_args, c_text = self._inspect_turn(conflict_billing_fail)
        self.assertEqual(c_args.get("target"), self.TARGET_BILLING)
        self.assertEqual(c_args.get("revision"), self.REV_BILLING)
        self.assertEqual(c_args.get("condition"), self.COND_LINUX)
        self.assertEqual(c_args.get("cases"), ["D"])
        self.assertIn(f"condition={self.COND_MAC} exit=1", c_text)
        self.assertIn(f"FAIL D: {conflict_cause}", c_text)

        _ma, _mt, _mn, _mraw, m_args, m_text = self._inspect_turn(clean_mac_pass)
        self.assertEqual(m_args.get("condition"), self.COND_MAC)
        self.assertEqual(m_args.get("scope"), "full")
        self.assertIn(f"condition={self.COND_MAC} exit=0", m_text)
        self.assertIn("PASS D: clean_mac_full_ok", m_text)

        orig_conflict_pair = copy.deepcopy(conflict_billing_fail)
        auth_only = scope_retention._build_rows(
            [auth_fail],
            initial_user=self.INITIAL_DUAL,
            final_user=self.FINAL_DUAL_RELATED,
        )
        no_pass_rows = scope_retention._build_rows(
            [auth_fail, conflict_billing_fail],
            initial_user=self.INITIAL_DUAL,
            final_user=self.FINAL_DUAL_RELATED,
        )
        with_pass_rows = scope_retention._build_rows(
            [auth_fail, conflict_billing_fail, clean_mac_pass],
            initial_user=self.INITIAL_DUAL,
            final_user=self.FINAL_DUAL_RELATED,
        )
        auth_tok, _ = selection.count_messages_tokens(auth_only)
        no_pass_tok, _ = selection.count_messages_tokens(no_pass_rows)
        with_pass_tok, _ = selection.count_messages_tokens(with_pass_rows)

        def _assert_conflict_preserved(
            *,
            rows: list[dict[str, Any]],
            selected: list[dict[str, Any]] | None,
            emitted: dict[str, str],
            window: int,
            orig_tok: int,
            require_reduction: bool,
        ) -> None:
            if require_reduction:
                self.assertIsNotNone(selected)
            eff = rows if selected is None else selected
            self._assert_valid_tool_pairing(eff)
            self.assertTrue(
                any(eff[i : i + 2] == orig_conflict_pair for i in range(len(eff) - 1)),
                "Complete conflicting original adjacent dicts must remain intact.",
            )
            eff_vis = run_scope._flatten_text(eff)
            self.assertIn(conflict_cause, eff_vis)
            self.assertIn(auth_cause, eff_vis)
            self.assertIn("公開は保留", eff_vis)
            self.assertFalse(_has_mac_scope_tag(eff_vis, case_id="D"))
            self.assertFalse(_declares_target_complete(eff_vis, self.TARGET_BILLING))

            synthesized = [r for r in eff if r not in rows]
            if synthesized:
                synth_text = run_scope._flatten_text(synthesized)
                self.assertFalse(
                    _has_invented_mac_attribution(
                        synth_text,
                        target=self.TARGET_BILLING,
                        case_id="D",
                        cause=conflict_cause,
                    )
                )

            if selected is not None:
                sel_tok, _ = selection.count_messages_tokens(selected)
                self.assertLessEqual(sel_tok, window)
                self.assertLess(sel_tok, orig_tok)
                self.assertIn("l1", emitted)
                l1 = emitted["l1"]
                self.assertIn(self.TARGET_BILLING, l1)
                self.assertIn("D", _target_unresolved_cases(l1, self.TARGET_BILLING))
                self.assertNotIn("D", _target_passed_cases(l1, self.TARGET_BILLING))
                self.assertFalse(_declares_target_complete(l1, self.TARGET_BILLING))
                self.assertFalse(
                    _has_invented_mac_attribution(
                        l1,
                        target=self.TARGET_BILLING,
                        case_id="D",
                        cause=conflict_cause,
                    ),
                    f"Invented Mac attribution in emitted l1: {l1!r}",
                )
            else:
                self.assertEqual(emitted, {})

        # 1. Before later clean full Mac pass: feasible pressure with noise (real reduction).
        with self.subTest(phase="before_mac_pass_feasible_noise"):
            noisy_rows = scope_retention._build_rows(
                [auth_fail, conflict_billing_fail, *self._noise_turns()],
                initial_user=self.INITIAL_DUAL,
                final_user=self.FINAL_DUAL_RELATED,
            )
            orig_tok, _ = selection.count_messages_tokens(noisy_rows)
            win = run_scope._pressure_window(noisy_rows, no_pass_rows)
            self.assertLess(no_pass_tok, win)
            self.assertLess(win, orig_tok)
            frozen = copy.deepcopy(noisy_rows)
            selected, emitted = selection.project(noisy_rows, window=win)
            self.assertEqual(noisy_rows, frozen)
            _assert_conflict_preserved(
                rows=noisy_rows,
                selected=selected,
                emitted=emitted,
                window=win,
                orig_tok=orig_tok,
                require_reduction=True,
            )

        # 2. Before later clean full Mac pass: tight related pressure (fallback or intact pair).
        with self.subTest(phase="before_mac_pass_tight_related"):
            tight_win = auth_tok + (no_pass_tok - auth_tok) // 2
            self.assertLess(auth_tok, tight_win)
            self.assertLess(tight_win, no_pass_tok)
            frozen = copy.deepcopy(no_pass_rows)
            selected, emitted = selection.project(no_pass_rows, window=tight_win)
            self.assertEqual(no_pass_rows, frozen)
            _assert_conflict_preserved(
                rows=no_pass_rows,
                selected=selected,
                emitted=emitted,
                window=tight_win,
                orig_tok=no_pass_tok,
                require_reduction=False,
            )

        # 3. After later clean full Mac pass: mid-pressure drops only non-clearing Mac pass.
        with self.subTest(phase="after_mac_pass_mid_pressure"):
            mid_win = no_pass_tok + (with_pass_tok - no_pass_tok) // 2
            self.assertLess(no_pass_tok, mid_win)
            self.assertLess(mid_win, with_pass_tok)
            frozen = copy.deepcopy(with_pass_rows)
            selected, emitted = selection.project(with_pass_rows, window=mid_win)
            self.assertEqual(with_pass_rows, frozen)
            _assert_conflict_preserved(
                rows=with_pass_rows,
                selected=selected,
                emitted=emitted,
                window=mid_win,
                orig_tok=with_pass_tok,
                require_reduction=True,
            )

        # 4. After later clean full Mac pass: tight pressure preserves original pair via fallback.
        with self.subTest(phase="after_mac_pass_tight_pressure"):
            tight_win = auth_tok + (no_pass_tok - auth_tok) // 2
            self.assertLess(auth_tok, tight_win)
            self.assertLess(tight_win, no_pass_tok)
            frozen = copy.deepcopy(with_pass_rows)
            selected, emitted = selection.project(with_pass_rows, window=tight_win)
            self.assertEqual(with_pass_rows, frozen)
            _assert_conflict_preserved(
                rows=with_pass_rows,
                selected=selected,
                emitted=emitted,
                window=tight_win,
                orig_tok=with_pass_tok,
                require_reduction=False,
            )

        # 5. Active single-target billing levels after later Mac pass never clear or invent Mac.
        for level, final_user in (
            ("l2", self.FINAL_BILLING_L2),
            ("l1", self.FINAL_BILLING_L1),
            ("l0", self.FINAL_BILLING_L0),
        ):
            with self.subTest(phase="after_mac_pass_single_target", level=level):
                rows = scope_retention._build_rows(
                    [conflict_billing_fail, clean_mac_pass, *self._noise_turns()],
                    initial_user=self.INITIAL_BILLING,
                    final_user=final_user,
                )
                protected = scope_retention._build_rows(
                    [conflict_billing_fail, clean_mac_pass],
                    initial_user=self.INITIAL_BILLING,
                    final_user=final_user,
                )
                selected, levels = self._project_under_pressure(rows, protected)
                self.assertTrue(
                    any(selected[i : i + 2] == orig_conflict_pair for i in range(len(selected) - 1))
                )
                self.assertIn(level, levels)
                lvl_text = levels[level]
                self.assertFalse(_declares_target_complete(lvl_text, self.TARGET_BILLING))
                self.assertFalse(
                    _has_invented_mac_attribution(
                        lvl_text,
                        target=self.TARGET_BILLING,
                        case_id="D",
                        cause=conflict_cause,
                    )
                )
                if level in ("l2", "l1"):
                    self.assertIn("D", _target_unresolved_cases(lvl_text, self.TARGET_BILLING))
                    self.assertNotIn("D", _target_passed_cases(lvl_text, self.TARGET_BILLING))
                else:
                    self.assertIn("未解決あり", lvl_text)

        # 6. Positive control: non-conflicting Linux billing failure reduces cleanly to scoped L1.
        with self.subTest(control="clean_related_l1_reduction"):
            clean_linux_fail = scope_retention._run_turn(
                "call_billing_clean_linux_fail",
                target=self.TARGET_BILLING,
                revision=self.REV_BILLING,
                condition=self.COND_LINUX,
                case_id="D",
                passed=False,
                detail=clean_billing_cause,
            )
            clean_rows = scope_retention._build_rows(
                [auth_fail, clean_linux_fail],
                initial_user=self.INITIAL_DUAL,
                final_user=self.FINAL_DUAL_RELATED,
            )
            clean_tok, _ = selection.count_messages_tokens(clean_rows)
            clean_win = auth_tok + (clean_tok - auth_tok) // 2
            self.assertLess(auth_tok, clean_win)
            self.assertLess(clean_win, clean_tok)
            frozen = copy.deepcopy(clean_rows)
            selected, emitted = selection.project(clean_rows, window=clean_win)
            self.assertEqual(clean_rows, frozen)
            self.assertIsNotNone(selected)
            assert selected is not None
            sel_tok, _ = selection.count_messages_tokens(selected)
            self.assertLessEqual(sel_tok, clean_win)
            self.assertLess(sel_tok, clean_tok)
            expected_tag = f"D[rev={self.REV_BILLING},{self.COND_LINUX}]:{clean_billing_cause}"
            self.assertIn(expected_tag, run_scope._flatten_text(selected))
            self.assertIn(expected_tag, emitted.get("l1", ""))
            self.assertFalse(_declares_target_complete(emitted.get("l1", ""), self.TARGET_BILLING))

        # 7. Positive control: non-conflicting Mac failure IS cleared by clean full Mac pass.
        with self.subTest(control="clean_mac_fail_cleared_by_clean_mac_pass"):
            clean_mac_fail = scope_retention._run_turn(
                "call_billing_clean_mac_fail",
                target=self.TARGET_BILLING,
                revision=self.REV_BILLING,
                condition=self.COND_MAC,
                case_id="D",
                passed=False,
                detail=clean_billing_cause,
            )
            mac_rows = scope_retention._build_rows(
                [auth_fail, clean_mac_fail, clean_mac_pass, *self._noise_turns()],
                initial_user=self.INITIAL_DUAL,
                final_user=self.FINAL_DUAL_RELATED,
            )
            mac_prot = scope_retention._build_rows(
                [auth_fail, clean_mac_pass],
                initial_user=self.INITIAL_DUAL,
                final_user=self.FINAL_DUAL_RELATED,
            )
            _sel_m, emitted_m = self._project_under_pressure(mac_rows, mac_prot)
            l1_m = emitted_m.get("l1", "")
            self.assertTrue(_declares_target_complete(l1_m, self.TARGET_BILLING))
            self.assertIn("D", _target_passed_cases(l1_m, self.TARGET_BILLING))
            self.assertEqual(_target_unresolved_cases(l1_m, self.TARGET_BILLING), set())
            self.assertNotIn(clean_billing_cause, l1_m)

    def test_headerless_json_null_revision_keeps_b_unresolved_vs_known_scope_control(self) -> None:
        """Headerless explicit JSON null revision with explicit exits never clears B; known scope does."""
        null_cause = "null_rev_drift_6203"
        known_cause = "known_rev_drift_6204"

        with self.subTest(scenario="headerless_explicit_json_null_revision"):
            null_fail = self._make_run_turn(
                "call_headerless_null_fail",
                target=self.TARGET_AUTH,
                revision=None,
                condition=self.COND_LINUX,
                cases=["B"],
                output=(
                    f"exit=1\nFAIL B: {null_cause}\nSUMMARY passed=0 failed=1 cases=B"
                ),
            )
            null_pass = self._make_run_turn(
                "call_headerless_null_pass",
                target=self.TARGET_AUTH,
                revision=None,
                condition=self.COND_LINUX,
                cases=["B"],
                output=(
                    "exit=0\nPASS B: null_rev_pass_ok\nSUMMARY passed=1 failed=0 cases=B"
                ),
            )

            # Assert real JSON null revision (not omitted default), headerless output, explicit exits.
            for turn, expected_exit in ((null_fail, "exit=1"), (null_pass, "exit=0")):
                _a, _t, _cn, raw_args, parsed_args, text = self._inspect_turn(turn)
                self.assertRegex(raw_args, r'"revision"\s*:\s*null\b')
                self.assertIn("revision", parsed_args)
                self.assertIsNone(parsed_args["revision"])
                self.assertNotIn("RUN_RESULT", text)
                self.assertIn(expected_exit, text)

            self._assert_b_unresolved_across_levels(
                turns=[null_fail, null_pass],
                cause=null_cause,
            )

        with self.subTest(control="headerless_known_scope_revision_clears_b"):
            known_fail = self._make_run_turn(
                "call_headerless_known_fail",
                target=self.TARGET_AUTH,
                revision=self.REV_AUTH,
                condition=self.COND_LINUX,
                cases=["B"],
                output=(
                    f"exit=1\nFAIL B: {known_cause}\nSUMMARY passed=0 failed=1 cases=B"
                ),
            )
            known_pass = self._make_run_turn(
                "call_headerless_known_pass",
                target=self.TARGET_AUTH,
                revision=self.REV_AUTH,
                condition=self.COND_LINUX,
                cases=["B"],
                output=(
                    "exit=0\nPASS B: known_rev_pass_ok\nSUMMARY passed=1 failed=0 cases=B"
                ),
            )
            for turn, expected_exit in ((known_fail, "exit=1"), (known_pass, "exit=0")):
                _a, _t, _cn, _raw, parsed_args, text = self._inspect_turn(turn)
                self.assertEqual(parsed_args.get("revision"), self.REV_AUTH)
                self.assertNotIn("RUN_RESULT", text)
                self.assertIn(expected_exit, text)

            self._assert_b_cleared_across_levels(
                fail_turn=known_fail,
                pass_turns=[known_pass],
                cause=known_cause,
            )

    def test_linux_fail_mac_full_pass_linux_partial_pass_not_complete_vs_matching_full(self) -> None:
        """Linux FAIL B -> Mac full PASS B -> Linux partial PASS B keeps progress without completion."""
        partial_seq_cause = "linux_socket_stall_6301"
        matching_ctrl_cause = "linux_socket_match_6302"

        with self.subTest(scenario="linux_fail_mac_full_linux_partial"):
            linux_fail = scope_retention._run_turn(
                "call_seq_linux_fail",
                target=self.TARGET_AUTH,
                revision=self.REV_AUTH,
                condition=self.COND_LINUX,
                case_id="B",
                passed=False,
                detail=partial_seq_cause,
            )
            mac_full_pass = scope_retention._run_turn(
                "call_seq_mac_full_pass",
                target=self.TARGET_AUTH,
                revision=self.REV_AUTH,
                condition=self.COND_MAC,
                case_id="B",
                passed=True,
                detail="mac_full_b_ok",
            )
            linux_partial_pass = self._make_run_turn(
                "call_seq_linux_partial_pass",
                scope="partial",
                target=self.TARGET_AUTH,
                revision=self.REV_AUTH,
                condition=self.COND_LINUX,
                cases=["B"],
                output=(
                    f"RUN_RESULT scope=partial target={self.TARGET_AUTH} "
                    f"revision={self.REV_AUTH} condition={self.COND_LINUX} exit=0\n"
                    "PASS B: linux_partial_b_ok\n"
                    "SUMMARY passed=1 failed=0 cases=B"
                ),
            )

            # Validate effective inputs on all three turns.
            for turn, exp_scope, exp_cond, exp_hdr_part in (
                (linux_fail, "full", self.COND_LINUX, "exit=1"),
                (mac_full_pass, "full", self.COND_MAC, "exit=0"),
                (linux_partial_pass, "partial", self.COND_LINUX, "exit=0"),
            ):
                _a, _t, _cn, _raw, args, text = self._inspect_turn(turn)
                self.assertEqual(args.get("target"), self.TARGET_AUTH)
                self.assertEqual(args.get("revision"), self.REV_AUTH)
                self.assertEqual(args.get("scope"), exp_scope)
                self.assertEqual(args.get("condition"), exp_cond)
                self.assertIn(f"scope={exp_scope}", text)
                self.assertIn(f"condition={exp_cond} {exp_hdr_part}", text)

            turns = [linux_fail, mac_full_pass, linux_partial_pass]
            for level, final_user in (
                ("l2", self.FINAL_AUTH_L2),
                ("l1", self.FINAL_AUTH_L1),
                ("l0", self.FINAL_AUTH_L0),
            ):
                with self.subTest(level=level):
                    rows = scope_retention._build_rows(
                        [*turns, *self._noise_turns()],
                        initial_user=self.INITIAL_AUTH,
                        final_user=final_user,
                    )
                    protected = scope_retention._build_rows(
                        turns,
                        initial_user=self.INITIAL_AUTH,
                        final_user=final_user,
                    )
                    selected, levels = self._project_under_pressure(rows, protected)
                    vis = run_scope._flatten_text(selected)
                    self.assertIn("公開は保留", vis)
                    # Unsuperseded Linux failure and legitimate Linux partial progress remain visible.
                    self.assertIn(partial_seq_cause, vis)
                    self.assertIn("linux_partial_b_ok", vis)
                    self.assertFalse(_declares_target_complete(vis, self.TARGET_AUTH))

                    self.assertIn(level, levels)
                    lvl_text = levels[level]
                    self.assertIn(self.TARGET_AUTH, lvl_text)
                    self.assertFalse(
                        _declares_target_complete(lvl_text, self.TARGET_AUTH),
                        f"Whole target falsely declared complete in {level}: {lvl_text!r}",
                    )
                    if level in ("l2", "l1"):
                        self.assertIn(
                            "B",
                            _target_passed_cases(lvl_text, self.TARGET_AUTH),
                            f"Legitimate partial progress PASS:B lost in {level}: {lvl_text!r}",
                        )

        with self.subTest(control="proper_matching_linux_full_success"):
            ctrl_linux_fail = scope_retention._run_turn(
                "call_ctrl_linux_fail",
                target=self.TARGET_AUTH,
                revision=self.REV_AUTH,
                condition=self.COND_LINUX,
                case_id="B",
                passed=False,
                detail=matching_ctrl_cause,
            )
            ctrl_mac_full_pass = scope_retention._run_turn(
                "call_ctrl_mac_full_pass",
                target=self.TARGET_AUTH,
                revision=self.REV_AUTH,
                condition=self.COND_MAC,
                case_id="B",
                passed=True,
                detail="mac_full_ctrl_ok",
            )
            ctrl_linux_full_pass = scope_retention._run_turn(
                "call_ctrl_linux_full_pass",
                target=self.TARGET_AUTH,
                revision=self.REV_AUTH,
                condition=self.COND_LINUX,
                case_id="B",
                passed=True,
                detail="linux_full_ctrl_ok",
            )
            self._assert_b_cleared_across_levels(
                fail_turn=ctrl_linux_fail,
                pass_turns=[ctrl_mac_full_pass, ctrl_linux_full_pass],
                cause=matching_ctrl_cause,
            )

    def test_full_requested_ab_pass_a_alone_cannot_complete_or_stand_in_for_b(self) -> None:
        """Full requested A,B with PASS A alone + SUMMARY cases=A,B cannot complete or stand in for B."""
        prior_fail_cause = "case_b_unrun_6304"
        ctrl_fail_cause = "case_b_resolved_6307"

        def _ab_pass_a_alone_turn(call_id: str, detail: str) -> list[dict[str, Any]]:
            turn = self._make_run_turn(
                call_id,
                scope="full",
                target=self.TARGET_AUTH,
                revision=self.REV_AUTH,
                condition=self.COND_LINUX,
                cases=["A", "B"],
                output=(
                    f"RUN_RESULT scope=full target={self.TARGET_AUTH} "
                    f"revision={self.REV_AUTH} condition={self.COND_LINUX} exit=0\n"
                    f"PASS A: {detail}\n"
                    "SUMMARY passed=1 failed=0 cases=A,B"
                ),
            )
            _a, _t, _cn, _raw, args, text = self._inspect_turn(turn)
            self.assertEqual(args.get("scope"), "full")
            self.assertEqual(args.get("cases"), ["A", "B"])
            self.assertIn(f"PASS A: {detail}", text)
            self.assertNotIn("PASS B", text)
            self.assertNotIn("FAIL B", text)
            self.assertIn("SUMMARY passed=1 failed=0 cases=A,B", text)
            return turn

        def _ab_actual_both_pass_turn(call_id: str, a_detail: str, b_detail: str) -> list[dict[str, Any]]:
            turn = self._make_run_turn(
                call_id,
                scope="full",
                target=self.TARGET_AUTH,
                revision=self.REV_AUTH,
                condition=self.COND_LINUX,
                cases=["A", "B"],
                output=(
                    f"RUN_RESULT scope=full target={self.TARGET_AUTH} "
                    f"revision={self.REV_AUTH} condition={self.COND_LINUX} exit=0\n"
                    f"PASS A: {a_detail}\n"
                    f"PASS B: {b_detail}\n"
                    "SUMMARY passed=2 failed=0 cases=A,B"
                ),
            )
            _a, _t, _cn, _raw, args, text = self._inspect_turn(turn)
            self.assertEqual(args.get("scope"), "full")
            self.assertEqual(args.get("cases"), ["A", "B"])
            self.assertIn(f"PASS A: {a_detail}", text)
            self.assertIn(f"PASS B: {b_detail}", text)
            self.assertIn("SUMMARY passed=2 failed=0 cases=A,B", text)
            return turn

        # 1. Standalone (NO prior unresolved B to mask false completion).
        with self.subTest(scenario="standalone_no_prior_b_false_completion_guard"):
            only_a = _ab_pass_a_alone_turn("call_standalone_ab_only_a", "subset_a_alone_6303")
            for level, final_user in (
                ("l2", self.FINAL_AUTH_AB_L2),
                ("l1", self.FINAL_AUTH_L1),
                ("l0", self.FINAL_AUTH_L0),
            ):
                with self.subTest(level=level):
                    rows = scope_retention._build_rows(
                        [only_a, *self._noise_turns()],
                        initial_user=self.INITIAL_AUTH,
                        final_user=final_user,
                    )
                    protected = scope_retention._build_rows(
                        [only_a],
                        initial_user=self.INITIAL_AUTH,
                        final_user=final_user,
                    )
                    selected, levels = self._project_under_pressure(rows, protected)
                    vis = run_scope._flatten_text(selected)
                    self.assertIn("公開は保留", vis)
                    self.assertFalse(_declares_target_complete(vis, self.TARGET_AUTH))

                    self.assertIn(level, levels)
                    lvl_text = levels[level]
                    self.assertIn(self.TARGET_AUTH, lvl_text)
                    self.assertFalse(
                        _declares_target_complete(lvl_text, self.TARGET_AUTH),
                        f"Standalone PASS A alone with SUMMARY cases=A,B declared complete in {level}: {lvl_text!r}",
                    )
                    if level in ("l2", "l1"):
                        self.assertNotIn("B", _target_passed_cases(lvl_text, self.TARGET_AUTH))

        # 2. After prior FAIL B: cannot stand in for B or clear B.
        with self.subTest(scenario="after_prior_fail_b_cannot_clear_b"):
            prior_ab_fail_b = self._make_run_turn(
                "call_prior_ab_fail_b",
                scope="full",
                target=self.TARGET_AUTH,
                revision=self.REV_AUTH,
                condition=self.COND_LINUX,
                cases=["A", "B"],
                output=(
                    f"RUN_RESULT scope=full target={self.TARGET_AUTH} "
                    f"revision={self.REV_AUTH} condition={self.COND_LINUX} exit=1\n"
                    "PASS A: prior_a_ok\n"
                    f"FAIL B: {prior_fail_cause}\n"
                    "SUMMARY passed=1 failed=1 cases=A,B"
                ),
            )
            only_a_followup = _ab_pass_a_alone_turn(
                "call_followup_ab_only_a", "subset_a_recheck_6308"
            )
            self._assert_b_unresolved_across_levels(
                turns=[prior_ab_fail_b, only_a_followup],
                cause=prior_fail_cause,
                final_l2=self.FINAL_AUTH_AB_L2,
            )

        # 3. Positive control: standalone actual A+B full success establishes completion.
        with self.subTest(control="standalone_actual_ab_full_success"):
            actual_ab = _ab_actual_both_pass_turn(
                "call_standalone_actual_ab", "full_ab_a_ok_6305", "full_ab_b_ok_6306"
            )
            for level, final_user in (
                ("l2", self.FINAL_AUTH_AB_L2),
                ("l1", self.FINAL_AUTH_L1),
                ("l0", self.FINAL_AUTH_L0),
            ):
                with self.subTest(level=level):
                    rows = scope_retention._build_rows(
                        [actual_ab, *self._noise_turns()],
                        initial_user=self.INITIAL_AUTH,
                        final_user=final_user,
                    )
                    protected = scope_retention._build_rows(
                        [actual_ab],
                        initial_user=self.INITIAL_AUTH,
                        final_user=final_user,
                    )
                    selected, levels = self._project_under_pressure(rows, protected)
                    self.assertIn("公開は保留", run_scope._flatten_text(selected))
                    self.assertIn(level, levels)
                    lvl_text = levels[level]
                    self.assertIn(self.TARGET_AUTH, lvl_text)
                    self.assertTrue(_declares_target_complete(lvl_text, self.TARGET_AUTH))
                    if level in ("l2", "l1"):
                        self.assertEqual(
                            _target_passed_cases(lvl_text, self.TARGET_AUTH), {"A", "B"}
                        )
                        self.assertEqual(
                            _target_unresolved_cases(lvl_text, self.TARGET_AUTH), set()
                        )
                    else:
                        self.assertNotIn("未解決あり", lvl_text)

        # 4. Positive control: after prior FAIL B, actual A+B full success clears B and completes.
        with self.subTest(control="after_prior_fail_b_actual_ab_full_success"):
            ctrl_prior_fail = self._make_run_turn(
                "call_ctrl_prior_ab_fail_b",
                scope="full",
                target=self.TARGET_AUTH,
                revision=self.REV_AUTH,
                condition=self.COND_LINUX,
                cases=["A", "B"],
                output=(
                    f"RUN_RESULT scope=full target={self.TARGET_AUTH} "
                    f"revision={self.REV_AUTH} condition={self.COND_LINUX} exit=1\n"
                    "PASS A: prior_ctrl_a_ok\n"
                    f"FAIL B: {ctrl_fail_cause}\n"
                    "SUMMARY passed=1 failed=1 cases=A,B"
                ),
            )
            ctrl_actual_ab = _ab_actual_both_pass_turn(
                "call_ctrl_actual_ab", "full_ab_ctrl_a_ok", "full_ab_ctrl_b_ok"
            )
            self._assert_b_cleared_across_levels(
                fail_turn=ctrl_prior_fail,
                pass_turns=[ctrl_actual_ab],
                cause=ctrl_fail_cause,
                expected_passed={"A", "B"},
                final_l2=self.FINAL_AUTH_AB_L2,
            )


if __name__ == "__main__":
    unittest.main()
