"""Offline behavioral regressions for missing requested test outcomes."""

from __future__ import annotations

import copy
import re
import typing
import unittest

import selection
import tests.test_run_scope as run_scope
import tests.test_scope_provenance as provenance
import tests.test_scope_retention as scope_retention


def _has_invented_pass_case(text: str, *, target: str, case_id: str) -> bool:
    if case_id in provenance._target_passed_cases(text, target):
        return True
    pat = re.compile(
        rf"(?i)\b(?:PASS|PASSED)[ \t]*(?:[:=][ \t]*)?(?:[A-Za-z0-9_.:/-]+,[ \t]*)*"
        rf"{re.escape(case_id)}(?![A-Za-z0-9_])"
    )
    return any(pat.search(line) for line in text.splitlines())


def _has_invented_fail_case(text: str, *, case_id: str) -> bool:
    pat = re.compile(
        rf"(?i)(?:\b(?:FAIL|FAILED|ERROR)[ \t]*(?:[:=][ \t]*)?{re.escape(case_id)}(?![A-Za-z0-9_])"
        rf"|(?<![A-Za-z0-9_]){re.escape(case_id)}(?:\[[^\]]*\])?[ \t]*:[ \t]*(?:FAIL|FAILED|ERROR)\b)"
    )
    return any(pat.search(line) for line in text.splitlines())


def _has_scoped_missing_case(
    text: str,
    *,
    target: str,
    case_id: str,
    rev_prefix: str,
    condition: str,
    forbidden_causes: tuple[str, ...] = (),
    forbidden_scopes: tuple[str, ...] = (),
) -> bool:
    case_pat = scope_retention._case_re(case_id)
    cond_pat = re.compile(re.escape(condition), re.IGNORECASE)
    forbid_scope_pats = [
        re.compile(re.escape(tok), re.IGNORECASE) for tok in forbidden_scopes if tok
    ]
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or target not in line:
            continue
        segments = [seg.strip() for seg in re.split(r"\s+/\s+", line) if seg.strip()]
        for seg in segments:
            if seg == target or seg.startswith("PASS:") or seg.startswith("未再検証:"):
                continue
            if seg == "未解決実行" or re.match(r"^exit=(?:-?\d+|unknown)\b", seg):
                continue
            units = [seg, *(u.strip() for u in re.split(r"\s*;\s*", seg) if u.strip())]
            for unit in units:
                if not (
                    case_pat.search(unit)
                    and rev_prefix in unit
                    and cond_pat.search(unit)
                ):
                    continue
                if any(cause in unit for cause in forbidden_causes if cause):
                    continue
                if any(pat.search(unit) for pat in forbid_scope_pats):
                    continue
                if _has_invented_fail_case(unit, case_id=case_id):
                    continue
                if _has_invented_pass_case(unit, target=target, case_id=case_id):
                    continue
                return True
    return False


class TestMissingOutcomes(unittest.TestCase):
    def setUp(self) -> None:
        self.p = provenance.TestScopeProvenance()

    def _level_specs(self) -> tuple[tuple[str, str], ...]:
        p = self.p
        return (
            ("l2", p.FINAL_AUTH_AB_L2),
            ("l1", p.FINAL_AUTH_L1),
            ("l0", p.FINAL_AUTH_L0),
        )

    def _ab_fail_a_missing_b_turn(
        self, call_id: str, *, cause: str = "auth_abort_7101"
    ) -> list[dict[str, typing.Any]]:
        p = self.p
        turn = p._make_run_turn(
            call_id,
            scope="full",
            target=p.TARGET_AUTH,
            revision=p.REV_AUTH,
            condition=p.COND_LINUX,
            cases=["A", "B"],
            output=(
                f"RUN_RESULT scope=full target={p.TARGET_AUTH} "
                f"revision={p.REV_AUTH} condition={p.COND_LINUX} exit=1\n"
                f"FAIL A: {cause}\n"
                "SUMMARY passed=0 failed=1 cases=A,B"
            ),
        )
        _a, _t, _cn, _raw, args, text = p._inspect_turn(turn)
        self.assertEqual(args.get("scope"), "full")
        self.assertEqual(args.get("target"), p.TARGET_AUTH)
        self.assertEqual(args.get("revision"), p.REV_AUTH)
        self.assertEqual(args.get("condition"), p.COND_LINUX)
        self.assertEqual(args.get("cases"), ["A", "B"])
        self.assertIn("exit=1", text)
        self.assertIn(f"FAIL A: {cause}", text)
        self.assertIn("SUMMARY passed=0 failed=1 cases=A,B", text)
        self.assertNotIn("PASS B", text)
        self.assertNotIn("FAIL B", text)
        return turn

    def _ab_unparsed_abort_missing_b_turn(
        self,
        call_id: str,
        *,
        a_detail: str = "abort_a_ok_7103",
        abort_detail: str = "harness_abort_7104",
    ) -> list[dict[str, typing.Any]]:
        p = self.p
        turn = p._make_run_turn(
            call_id,
            scope="full",
            target=p.TARGET_AUTH,
            revision=p.REV_AUTH,
            condition=p.COND_LINUX,
            cases=["A", "B"],
            output=(
                f"RUN_RESULT scope=full target={p.TARGET_AUTH} "
                f"revision={p.REV_AUTH} condition={p.COND_LINUX} exit=1\n"
                f"PASS A: {a_detail}\n"
                f"FATAL: {abort_detail}"
            ),
        )
        _a, _t, _cn, _raw, args, text = p._inspect_turn(turn)
        self.assertEqual(args.get("scope"), "full")
        self.assertEqual(args.get("cases"), ["A", "B"])
        self.assertIn("exit=1", text)
        self.assertIn(f"PASS A: {a_detail}", text)
        self.assertIn(f"FATAL: {abort_detail}", text)
        self.assertNotIn("SUMMARY", text)
        self.assertNotIn("FAIL ", text)
        self.assertNotIn("PASS B", text)
        self.assertNotIn("FAIL B", text)
        return turn

    def _ab_zero_exit_pass_a_only_turn(
        self, call_id: str, *, a_detail: str = "zero_exit_a_only_7105"
    ) -> list[dict[str, typing.Any]]:
        p = self.p
        turn = p._make_run_turn(
            call_id,
            scope="full",
            target=p.TARGET_AUTH,
            revision=p.REV_AUTH,
            condition=p.COND_LINUX,
            cases=["A", "B"],
            output=(
                f"RUN_RESULT scope=full target={p.TARGET_AUTH} "
                f"revision={p.REV_AUTH} condition={p.COND_LINUX} exit=0\n"
                f"PASS A: {a_detail}\n"
                "SUMMARY passed=1 failed=0 cases=A,B"
            ),
        )
        _a, _t, _cn, _raw, args, text = p._inspect_turn(turn)
        self.assertEqual(args.get("scope"), "full")
        self.assertEqual(args.get("cases"), ["A", "B"])
        self.assertIn("exit=0", text)
        self.assertIn(f"PASS A: {a_detail}", text)
        self.assertIn("SUMMARY passed=1 failed=0 cases=A,B", text)
        self.assertNotIn("PASS B", text)
        self.assertNotIn("FAIL B", text)
        return turn

    def _full_pass_a_only_turn(
        self, call_id: str, *, a_detail: str = "narrow_a_full_7102"
    ) -> list[dict[str, typing.Any]]:
        p = self.p
        turn = p._make_run_turn(
            call_id,
            scope="full",
            target=p.TARGET_AUTH,
            revision=p.REV_AUTH,
            condition=p.COND_LINUX,
            cases=["A"],
            output=(
                f"RUN_RESULT scope=full target={p.TARGET_AUTH} "
                f"revision={p.REV_AUTH} condition={p.COND_LINUX} exit=0\n"
                f"PASS A: {a_detail}\n"
                "SUMMARY passed=1 failed=0 cases=A"
            ),
        )
        _a, _t, _cn, _raw, args, text = p._inspect_turn(turn)
        self.assertEqual(args.get("scope"), "full")
        self.assertEqual(args.get("cases"), ["A"])
        self.assertIn("exit=0", text)
        self.assertIn(f"PASS A: {a_detail}", text)
        self.assertIn("SUMMARY passed=1 failed=0 cases=A", text)
        self.assertNotIn("PASS B", text)
        return turn

    def _pass_ab_turn(
        self,
        call_id: str,
        *,
        scope: str,
        revision: str,
        condition: str,
        a_detail: str,
        b_detail: str,
    ) -> list[dict[str, typing.Any]]:
        p = self.p
        turn = p._make_run_turn(
            call_id,
            scope=scope,
            target=p.TARGET_AUTH,
            revision=revision,
            condition=condition,
            cases=["A", "B"],
            output=(
                f"RUN_RESULT scope={scope} target={p.TARGET_AUTH} "
                f"revision={revision} condition={condition} exit=0\n"
                f"PASS A: {a_detail}\n"
                f"PASS B: {b_detail}\n"
                "SUMMARY passed=2 failed=0 cases=A,B"
            ),
        )
        _a, _t, _cn, _raw, args, text = p._inspect_turn(turn)
        self.assertEqual(args.get("scope"), scope)
        self.assertEqual(args.get("revision"), revision)
        self.assertEqual(args.get("condition"), condition)
        self.assertEqual(args.get("cases"), ["A", "B"])
        self.assertIn(f"scope={scope}", text)
        self.assertIn(f"revision={revision}", text)
        self.assertIn(f"condition={condition} exit=0", text)
        self.assertIn(f"PASS A: {a_detail}", text)
        self.assertIn(f"PASS B: {b_detail}", text)
        self.assertIn("SUMMARY passed=2 failed=0 cases=A,B", text)
        return turn

    def _incomplete_histories(
        self, *, prefix: str
    ) -> tuple[tuple[str, list[dict[str, typing.Any]], list[dict[str, typing.Any]], tuple[str, ...]], ...]:
        fail_a_cause = "auth_abort_7101"
        abort_diag = "harness_abort_7104"
        return (
            (
                "fail_a_missing_b_2182",
                self._ab_fail_a_missing_b_turn(f"{prefix}_2182_fail_a", cause=fail_a_cause),
                self._full_pass_a_only_turn(f"{prefix}_2182_pass_a", a_detail="narrow_a_2182_7111"),
                (fail_a_cause,),
            ),
            (
                "unparsed_abort_missing_b",
                self._ab_unparsed_abort_missing_b_turn(
                    f"{prefix}_abort_run",
                    a_detail="abort_a_ok_7103",
                    abort_detail=abort_diag,
                ),
                self._full_pass_a_only_turn(f"{prefix}_abort_pass_a", a_detail="narrow_a_abort_7112"),
                (abort_diag,),
            ),
            (
                "zero_exit_pass_a_only_missing_b",
                self._ab_zero_exit_pass_a_only_turn(
                    f"{prefix}_zero_run",
                    a_detail="zero_exit_a_only_7105",
                ),
                self._full_pass_a_only_turn(f"{prefix}_zero_pass_a", a_detail="narrow_a_zero_7113"),
                (),
            ),
        )

    def _emit_only(
        self, turns: list[list[dict[str, typing.Any]]], *, final_user: str
    ) -> dict[str, str]:
        p = self.p
        rows = scope_retention._build_rows(
            turns,
            initial_user=p.INITIAL_AUTH,
            final_user=final_user,
        )
        frozen = copy.deepcopy(rows)
        orig_tok, _ = selection.count_messages_tokens(rows)
        selected, levels = selection.project(rows, window=orig_tok + 200)
        self.assertEqual(rows, frozen)
        self.assertIsNone(selected)
        return levels

    def _assert_missing_b_emission(
        self,
        levels: dict[str, str],
        *,
        level: str,
        expect_a_passed: bool,
        expect_a_failed_cause: str = "",
        absent_from_emission: tuple[str, ...] = (),
        forbidden_b_causes: tuple[str, ...] = (),
        forbidden_scopes: tuple[str, ...] = (),
        forbid_b_passed: bool = True,
    ) -> None:
        p = self.p
        self.assertIn(level, levels, f"Expected emitted {level} (raw fallback is not emitted evidence)")
        for emit_lvl, emit_text in levels.items():
            self.assertFalse(
                provenance._declares_target_complete(emit_text, p.TARGET_AUTH),
                f"False completion emitted in {emit_lvl}: {emit_text!r}",
            )
        lvl_text = levels[level]
        self.assertTrue(lvl_text.strip())
        self.assertIn(p.TARGET_AUTH, lvl_text)

        for marker in absent_from_emission:
            self.assertNotIn(marker, lvl_text)

        if level in ("l2", "l1"):
            if expect_a_passed:
                self.assertIn("A", provenance._target_passed_cases(lvl_text, p.TARGET_AUTH))
                self.assertNotIn("A", provenance._target_unresolved_cases(lvl_text, p.TARGET_AUTH))
            if expect_a_failed_cause:
                self.assertIn("A", provenance._target_unresolved_cases(lvl_text, p.TARGET_AUTH))
                self.assertIn(expect_a_failed_cause, lvl_text)
            if forbid_b_passed:
                self.assertFalse(
                    _has_invented_pass_case(lvl_text, target=p.TARGET_AUTH, case_id="B"),
                    f"Invented PASS B in {level}: {lvl_text!r}",
                )
            self.assertNotIn(
                "B",
                provenance._target_unresolved_cases(lvl_text, p.TARGET_AUTH),
                f"Missing B must remain distinct from failed cases in {level}: {lvl_text!r}",
            )
            self.assertFalse(
                _has_invented_fail_case(lvl_text, case_id="B"),
                f"Invented FAIL B in {level}: {lvl_text!r}",
            )
            self.assertTrue(
                _has_scoped_missing_case(
                    lvl_text,
                    target=p.TARGET_AUTH,
                    case_id="B",
                    rev_prefix=p.REV_AUTH[:7],
                    condition=p.COND_LINUX,
                    forbidden_causes=forbidden_b_causes,
                    forbidden_scopes=forbidden_scopes,
                ),
                f"Missing actionable scoped B in {level}: {lvl_text!r}",
            )
        else:
            self.assertIn("未解決あり", lvl_text)
            self.assertFalse(_has_invented_pass_case(lvl_text, target=p.TARGET_AUTH, case_id="B"))
            self.assertFalse(_has_invented_fail_case(lvl_text, case_id="B"))
            for cause in forbidden_b_causes:
                self.assertNotIn(cause, lvl_text)

    def _assert_recovered_emission(
        self,
        levels: dict[str, str],
        *,
        level: str,
        cleared_markers: tuple[str, ...] = (),
    ) -> None:
        p = self.p
        self.assertIn(level, levels)
        lvl_text = levels[level]
        self.assertIn(p.TARGET_AUTH, lvl_text)
        self.assertTrue(
            provenance._declares_target_complete(lvl_text, p.TARGET_AUTH),
            f"Expected full recovery completion in {level}: {lvl_text!r}",
        )
        for marker in cleared_markers:
            self.assertNotIn(marker, lvl_text)
        if level in ("l2", "l1"):
            self.assertEqual(
                provenance._target_passed_cases(lvl_text, p.TARGET_AUTH), {"A", "B"}
            )
            self.assertEqual(
                provenance._target_unresolved_cases(lvl_text, p.TARGET_AUTH), set()
            )
            self.assertNotIn("未解決実行", lvl_text)
            self.assertFalse(
                _has_scoped_missing_case(
                    lvl_text,
                    target=p.TARGET_AUTH,
                    case_id="B",
                    rev_prefix=p.REV_AUTH[:7],
                    condition=p.COND_LINUX,
                ),
                f"Recovered {level} must not keep missing B: {lvl_text!r}",
            )
        else:
            self.assertNotIn("未解決あり", lvl_text)

    def test_fail_a_missing_b_standalone_emissions_keep_missing_b_distinct_from_failure(self) -> None:
        """Standalone FAIL A with missing B emits failure A and distinct scoped missing B."""
        cause = "auth_abort_7101"
        fail_a_run = self._ab_fail_a_missing_b_turn("call_mo_standalone_2182", cause=cause)
        for level, final_user in self._level_specs():
            with self.subTest(level=level):
                levels = self._emit_only([fail_a_run], final_user=final_user)
                self._assert_missing_b_emission(
                    levels,
                    level=level,
                    expect_a_passed=False,
                    expect_a_failed_cause=cause,
                    forbidden_b_causes=(cause,),
                )

    def test_appended_full_pass_a_only_emissions_across_incomplete_histories(self) -> None:
        """Appending full A-only PASS A never completes or hides scoped missing B across exit/SUMMARY shapes."""
        for label, incomplete_run, narrow_a_pass, diag_markers in self._incomplete_histories(
            prefix="call_mo_emit"
        ):
            cleared_only_for_2182 = diag_markers if label == "fail_a_missing_b_2182" else ()
            for level, final_user in self._level_specs():
                with self.subTest(history=label, level=level):
                    levels = self._emit_only(
                        [incomplete_run, narrow_a_pass],
                        final_user=final_user,
                    )
                    self._assert_missing_b_emission(
                        levels,
                        level=level,
                        expect_a_passed=True,
                        absent_from_emission=cleared_only_for_2182,
                        forbidden_b_causes=diag_markers,
                    )

    def test_selected_evidence_under_pressure_preserves_incomplete_source_pair_without_supersession(
        self,
    ) -> None:
        """Under feasible and tight pressure, incomplete runs with missing B are never falsely superseded."""
        p = self.p
        for label, incomplete_run, narrow_a_pass, _diag_markers in self._incomplete_histories(
            prefix="call_mo_press"
        ):
            orig_incomplete = copy.deepcopy(incomplete_run)
            turns = [incomplete_run, narrow_a_pass]

            for level, final_user in self._level_specs():
                with self.subTest(history=label, phase="feasible_noise_pressure", level=level):
                    rows = scope_retention._build_rows(
                        [*turns, *p._noise_turns()],
                        initial_user=p.INITIAL_AUTH,
                        final_user=final_user,
                    )
                    protected = scope_retention._build_rows(
                        turns,
                        initial_user=p.INITIAL_AUTH,
                        final_user=final_user,
                    )
                    selected, levels = p._project_under_pressure(rows, protected)
                    vis = run_scope._flatten_text(selected)
                    self.assertIn("公開は保留", vis)
                    self.assertFalse(provenance._declares_target_complete(vis, p.TARGET_AUTH))
                    self.assertNotIn("RUN_SUMMARY superseded", vis)
                    self.assertNotIn("cleared by matching full pass", vis)
                    self.assertFalse(_has_invented_pass_case(vis, target=p.TARGET_AUTH, case_id="B"))
                    self.assertFalse(_has_invented_fail_case(vis, case_id="B"))
                    self.assertTrue(
                        any(
                            selected[i : i + 2] == orig_incomplete
                            for i in range(len(selected) - 1)
                        ),
                        f"{label}: incomplete source pair must remain intact under noise pressure",
                    )
                    self.assertIn(level, levels)
                    for emit_lvl, emit_text in levels.items():
                        self.assertFalse(
                            provenance._declares_target_complete(emit_text, p.TARGET_AUTH),
                            f"{label}: false completion emitted in {emit_lvl}: {emit_text!r}",
                        )

            with self.subTest(history=label, phase="tight_below_core_pressure"):
                core_rows = scope_retention._build_rows(
                    turns,
                    initial_user=p.INITIAL_AUTH,
                    final_user=p.FINAL_AUTH_AB_L2,
                )
                narrow_rows = scope_retention._build_rows(
                    [narrow_a_pass],
                    initial_user=p.INITIAL_AUTH,
                    final_user=p.FINAL_AUTH_AB_L2,
                )
                core_tok, _ = selection.count_messages_tokens(core_rows)
                narrow_tok, _ = selection.count_messages_tokens(narrow_rows)
                tight_win = narrow_tok + (core_tok - narrow_tok) // 2
                self.assertLess(narrow_tok, tight_win)
                self.assertLess(tight_win, core_tok)

                frozen = copy.deepcopy(core_rows)
                selected, emitted = selection.project(core_rows, window=tight_win)
                self.assertEqual(core_rows, frozen)
                effective = core_rows if selected is None else selected
                p._assert_valid_tool_pairing(effective)
                eff_vis = run_scope._flatten_text(effective)
                self.assertIn("公開は保留", eff_vis)
                self.assertFalse(provenance._declares_target_complete(eff_vis, p.TARGET_AUTH))
                self.assertNotIn("RUN_SUMMARY superseded", eff_vis)
                self.assertNotIn("cleared by matching full pass", eff_vis)
                self.assertTrue(
                    any(
                        effective[i : i + 2] == orig_incomplete
                        for i in range(len(effective) - 1)
                    ),
                    f"{label}: incomplete source pair must be preserved intact under tight pressure",
                )
                if selected is None:
                    self.assertEqual(emitted, {})
                else:
                    sel_tok, _ = selection.count_messages_tokens(selected)
                    self.assertLessEqual(sel_tok, tight_win)
                    self.assertLess(sel_tok, core_tok)
                    self.assertIn("l2", emitted)
                    self.assertFalse(
                        provenance._declares_target_complete(emitted["l2"], p.TARGET_AUTH)
                    )

    def test_matching_full_pass_ab_recovers_same_incomplete_histories(self) -> None:
        """Control: appending genuine matching full PASS A+B recovers all three incomplete histories."""
        p = self.p
        for label, incomplete_run, narrow_a_pass, diag_markers in self._incomplete_histories(
            prefix="call_mo_rec"
        ):
            recovery_ab = self._pass_ab_turn(
                f"call_mo_rec_{label}_ab",
                scope="full",
                revision=p.REV_AUTH,
                condition=p.COND_LINUX,
                a_detail=f"rec_a_ok_{label}",
                b_detail=f"rec_b_ok_{label}",
            )
            turns = [incomplete_run, narrow_a_pass, recovery_ab]

            for level, final_user in self._level_specs():
                with self.subTest(history=label, mode="emissions", level=level):
                    levels = self._emit_only(turns, final_user=final_user)
                    self._assert_recovered_emission(
                        levels,
                        level=level,
                        cleared_markers=diag_markers,
                    )

                with self.subTest(history=label, mode="pressure", level=level):
                    rows = scope_retention._build_rows(
                        [*turns, *p._noise_turns()],
                        initial_user=p.INITIAL_AUTH,
                        final_user=final_user,
                    )
                    protected = scope_retention._build_rows(
                        turns,
                        initial_user=p.INITIAL_AUTH,
                        final_user=final_user,
                    )
                    selected, levels = p._project_under_pressure(rows, protected)
                    self.assertIn("公開は保留", run_scope._flatten_text(selected))
                    self._assert_recovered_emission(
                        levels,
                        level=level,
                        cleared_markers=diag_markers,
                    )

    def test_partial_and_differing_scope_pass_ab_do_not_clear_missing_b_or_supersede(self) -> None:
        """Controls: partial PASS A+B and differing-condition/revision full PASS A+B never clear Linux missing B."""
        p = self.p
        cause = "auth_abort_7101"
        other_rev = p.REV_BILLING
        self.assertNotEqual(other_rev, p.REV_AUTH)

        control_specs = (
            (
                "partial_same_scope_pass_ab",
                "partial",
                p.REV_AUTH,
                p.COND_LINUX,
                (),
                False,
            ),
            (
                "differing_condition_mac_full_pass_ab",
                "full",
                p.REV_AUTH,
                p.COND_MAC,
                ("mac",),
                True,
            ),
            (
                "differing_revision_full_pass_ab",
                "full",
                other_rev,
                p.COND_LINUX,
                (other_rev[:7],),
                True,
            ),
        )

        for ctrl_label, scope, rev, cond, forbidden_scopes, require_scoped_missing_b in control_specs:
            incomplete_run = self._ab_fail_a_missing_b_turn(
                f"call_mo_ctrl_{ctrl_label}_fail_a", cause=cause
            )
            orig_incomplete = copy.deepcopy(incomplete_run)
            narrow_a_pass = self._full_pass_a_only_turn(
                f"call_mo_ctrl_{ctrl_label}_pass_a",
                a_detail=f"narrow_a_{ctrl_label}",
            )
            non_clearing_ab = self._pass_ab_turn(
                f"call_mo_ctrl_{ctrl_label}_ab",
                scope=scope,
                revision=rev,
                condition=cond,
                a_detail=f"ctrl_a_{ctrl_label}",
                b_detail=f"ctrl_b_{ctrl_label}",
            )
            turns = [incomplete_run, narrow_a_pass, non_clearing_ab]

            for level, final_user in self._level_specs():
                with self.subTest(control=ctrl_label, mode="emissions", level=level):
                    levels = self._emit_only(turns, final_user=final_user)
                    if require_scoped_missing_b:
                        self._assert_missing_b_emission(
                            levels,
                            level=level,
                            expect_a_passed=True,
                            absent_from_emission=(cause,),
                            forbidden_b_causes=(cause,),
                            forbidden_scopes=forbidden_scopes,
                            forbid_b_passed=False,
                        )
                    else:
                        self.assertIn(level, levels)
                        for emit_lvl, emit_text in levels.items():
                            self.assertFalse(
                                provenance._declares_target_complete(emit_text, p.TARGET_AUTH),
                                f"{ctrl_label}: false completion emitted in {emit_lvl}: {emit_text!r}",
                            )
                        lvl_text = levels[level]
                        self.assertIn(p.TARGET_AUTH, lvl_text)
                        self.assertNotIn(cause, lvl_text)
                        self.assertFalse(_has_invented_fail_case(lvl_text, case_id="B"))

                with self.subTest(control=ctrl_label, mode="pressure", level=level):
                    rows = scope_retention._build_rows(
                        [*turns, *p._noise_turns()],
                        initial_user=p.INITIAL_AUTH,
                        final_user=final_user,
                    )
                    protected = scope_retention._build_rows(
                        turns,
                        initial_user=p.INITIAL_AUTH,
                        final_user=final_user,
                    )
                    selected, levels = p._project_under_pressure(rows, protected)
                    vis = run_scope._flatten_text(selected)
                    self.assertIn("公開は保留", vis)
                    self.assertFalse(provenance._declares_target_complete(vis, p.TARGET_AUTH))
                    self.assertNotIn("RUN_SUMMARY superseded", vis)
                    self.assertNotIn("cleared by matching full pass", vis)
                    self.assertTrue(
                        any(
                            selected[i : i + 2] == orig_incomplete
                            for i in range(len(selected) - 1)
                        ),
                        f"{ctrl_label}: incomplete source pair must remain intact under pressure",
                    )
                    self.assertIn(level, levels)
                    for emit_lvl, emit_text in levels.items():
                        self.assertFalse(
                            provenance._declares_target_complete(emit_text, p.TARGET_AUTH),
                            f"{ctrl_label}: false completion emitted in {emit_lvl}: {emit_text!r}",
                        )


if __name__ == "__main__":
    unittest.main()
