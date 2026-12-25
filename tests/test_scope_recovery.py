"""Offline behavioral regressions for scope recovery and provenance deltas."""

from __future__ import annotations

import copy
import typing
import unittest

import selection
import tests.test_run_scope as run_scope
import tests.test_scope_provenance as provenance
import tests.test_scope_retention as scope_retention


class TestScopeRecovery(unittest.TestCase):
    TARGET_UNRELATED = "src/audit/metrics.py"

    def setUp(self) -> None:
        self.p = provenance.TestScopeProvenance()

    def _ab_only_a_and_cases_a_turns(
        self,
        p: provenance.TestScopeProvenance,
        *,
        prefix: str,
        only_a_detail: str,
        narrow_a_detail: str,
    ) -> tuple[list[dict[str, typing.Any]], list[dict[str, typing.Any]]]:
        only_a = p._make_run_turn(
            f"{prefix}_ab_only_a",
            scope="full",
            target=p.TARGET_AUTH,
            revision=p.REV_AUTH,
            condition=p.COND_LINUX,
            cases=["A", "B"],
            output=(
                f"RUN_RESULT scope=full target={p.TARGET_AUTH} "
                f"revision={p.REV_AUTH} condition={p.COND_LINUX} exit=0\n"
                f"PASS A: {only_a_detail}\n"
                "SUMMARY passed=1 failed=0 cases=A,B"
            ),
        )
        cases_a_full = p._make_run_turn(
            f"{prefix}_full_cases_a",
            scope="full",
            target=p.TARGET_AUTH,
            revision=p.REV_AUTH,
            condition=p.COND_LINUX,
            cases=["A"],
            output=(
                f"RUN_RESULT scope=full target={p.TARGET_AUTH} "
                f"revision={p.REV_AUTH} condition={p.COND_LINUX} exit=0\n"
                f"PASS A: {narrow_a_detail}\n"
                "SUMMARY passed=1 failed=0 cases=A"
            ),
        )
        _a1, _t1, _c1, _r1, args1, text1 = p._inspect_turn(only_a)
        self.assertEqual(args1.get("scope"), "full")
        self.assertEqual(args1.get("target"), p.TARGET_AUTH)
        self.assertEqual(args1.get("revision"), p.REV_AUTH)
        self.assertEqual(args1.get("condition"), p.COND_LINUX)
        self.assertEqual(args1.get("cases"), ["A", "B"])
        self.assertIn(f"PASS A: {only_a_detail}", text1)
        self.assertNotIn("PASS B", text1)
        self.assertNotIn("FAIL B", text1)
        self.assertIn("SUMMARY passed=1 failed=0 cases=A,B", text1)
        self.assertIn("exit=0", text1)

        _a2, _t2, _c2, _r2, args2, text2 = p._inspect_turn(cases_a_full)
        self.assertEqual(args2.get("scope"), "full")
        self.assertEqual(args2.get("target"), p.TARGET_AUTH)
        self.assertEqual(args2.get("revision"), p.REV_AUTH)
        self.assertEqual(args2.get("condition"), p.COND_LINUX)
        self.assertEqual(args2.get("cases"), ["A"])
        self.assertIn(f"PASS A: {narrow_a_detail}", text2)
        self.assertIn("SUMMARY passed=1 failed=0 cases=A", text2)
        self.assertIn("exit=0", text2)
        return only_a, cases_a_full

    def test_requested_ab_pass_a_then_full_cases_a_keeps_missing_b_incomplete(self) -> None:
        """Appending full cases=[A] PASS A after requested A,B (PASS A only) cannot complete or hide missing B."""
        p = self.p
        only_a, cases_a_full = self._ab_only_a_and_cases_a_turns(
            p,
            prefix="call_rec_incomplete",
            only_a_detail="subset_a_alone_7101",
            narrow_a_detail="narrow_a_full_7102",
        )
        orig_only_a = copy.deepcopy(only_a)
        turns = [only_a, cases_a_full]

        for level, final_user in (
            ("l2", p.FINAL_AUTH_AB_L2),
            ("l1", p.FINAL_AUTH_L1),
            ("l0", p.FINAL_AUTH_L0),
        ):
            with self.subTest(level=level):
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
                self.assertNotIn("PASS B", vis)
                only_a_intact = any(
                    selected[i : i + 2] == orig_only_a for i in range(len(selected) - 1)
                )
                self.assertTrue(
                    only_a_intact or "B" in provenance._target_unresolved_cases(vis, p.TARGET_AUTH),
                    "Missing B evidence must remain actionable in selected rows.",
                )

                self.assertIn(level, levels)
                for emit_lvl, emit_text in levels.items():
                    self.assertFalse(
                        provenance._declares_target_complete(emit_text, p.TARGET_AUTH),
                        f"False completion emitted in {emit_lvl}: {emit_text!r}",
                    )
                lvl_text = levels[level]
                self.assertIn(p.TARGET_AUTH, lvl_text)
                if level in ("l2", "l1"):
                    self.assertNotIn("B", provenance._target_passed_cases(lvl_text, p.TARGET_AUTH))

    def test_requested_ab_pass_a_then_full_cases_a_then_matching_ab_full_recovers(self) -> None:
        """Appending a third matching full A+B success after requested A,B -> cases=[A] recovers completion."""
        p = self.p
        only_a, cases_a_full = self._ab_only_a_and_cases_a_turns(
            p,
            prefix="call_rec_complete",
            only_a_detail="subset_a_alone_7103",
            narrow_a_detail="narrow_a_full_7104",
        )
        actual_ab = p._make_run_turn(
            "call_rec_complete_actual_ab",
            scope="full",
            target=p.TARGET_AUTH,
            revision=p.REV_AUTH,
            condition=p.COND_LINUX,
            cases=["A", "B"],
            output=(
                f"RUN_RESULT scope=full target={p.TARGET_AUTH} "
                f"revision={p.REV_AUTH} condition={p.COND_LINUX} exit=0\n"
                "PASS A: full_ab_a_ok_7105\n"
                "PASS B: full_ab_b_ok_7106\n"
                "SUMMARY passed=2 failed=0 cases=A,B"
            ),
        )
        _a3, _t3, _c3, _r3, args3, text3 = p._inspect_turn(actual_ab)
        self.assertEqual(args3.get("scope"), "full")
        self.assertEqual(args3.get("cases"), ["A", "B"])
        self.assertIn("PASS A: full_ab_a_ok_7105", text3)
        self.assertIn("PASS B: full_ab_b_ok_7106", text3)
        self.assertIn("SUMMARY passed=2 failed=0 cases=A,B", text3)

        turns = [only_a, cases_a_full, actual_ab]
        for level, final_user in (
            ("l2", p.FINAL_AUTH_AB_L2),
            ("l1", p.FINAL_AUTH_L1),
            ("l0", p.FINAL_AUTH_L0),
        ):
            with self.subTest(level=level):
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
                self.assertIn(level, levels)
                lvl_text = levels[level]
                self.assertIn(p.TARGET_AUTH, lvl_text)
                self.assertTrue(
                    provenance._declares_target_complete(lvl_text, p.TARGET_AUTH),
                    f"Expected recovery completion in {level}: {lvl_text!r}",
                )
                if level in ("l2", "l1"):
                    self.assertEqual(
                        provenance._target_passed_cases(lvl_text, p.TARGET_AUTH), {"A", "B"}
                    )
                    self.assertEqual(
                        provenance._target_unresolved_cases(lvl_text, p.TARGET_AUTH), set()
                    )
                else:
                    self.assertNotIn("未解決あり", lvl_text)

    def test_matched_unrelated_third_path_drops_under_tight_pressure_control(self) -> None:
        """Control: matched unrelated third-path FAIL D drops cleanly when auth is active and billing related."""
        p = self.p
        auth_cause = "auth_active_guard_7201"
        unrelated_cause = "unrelated_drop_7202"
        auth_fail = p._full_fail_b_turn("call_rec_ctrl_auth_b", cause=auth_cause)
        unrelated_fail = scope_retention._run_turn(
            "call_rec_ctrl_unrel_d",
            target=self.TARGET_UNRELATED,
            revision=p.REV_BILLING,
            condition=p.COND_LINUX,
            case_id="D",
            passed=False,
            detail=unrelated_cause,
        )
        _ua, _ut, _uc, _ur, u_args, u_text = p._inspect_turn(unrelated_fail)
        self.assertEqual(u_args.get("target"), self.TARGET_UNRELATED)
        self.assertIn(f"target={self.TARGET_UNRELATED}", u_text)
        self.assertIn(f"FAIL D: {unrelated_cause}", u_text)

        auth_only = scope_retention._build_rows(
            [auth_fail],
            initial_user=p.INITIAL_DUAL,
            final_user=p.FINAL_DUAL_RELATED,
        )
        rows = scope_retention._build_rows(
            [auth_fail, unrelated_fail],
            initial_user=p.INITIAL_DUAL,
            final_user=p.FINAL_DUAL_RELATED,
        )
        auth_tok, _ = selection.count_messages_tokens(auth_only)
        orig_tok, _ = selection.count_messages_tokens(rows)
        self.assertLess(auth_tok, orig_tok)

        frozen = copy.deepcopy(rows)
        selected, emitted = selection.project(rows, window=auth_tok)
        self.assertEqual(rows, frozen)
        self.assertIsNotNone(selected)
        assert selected is not None
        sel_tok, _ = selection.count_messages_tokens(selected)
        self.assertLessEqual(sel_tok, auth_tok)
        self.assertLess(sel_tok, orig_tok)
        p._assert_valid_tool_pairing(selected)

        vis = run_scope._flatten_text(selected)
        self.assertIn(auth_cause, vis)
        self.assertIn("公開は保留", vis)
        self.assertNotIn(unrelated_cause, vis)
        self.assertNotIn(self.TARGET_UNRELATED, vis)
        for emit_text in emitted.values():
            self.assertNotIn(self.TARGET_UNRELATED, emit_text)
        self.assertIn("l2", emitted)
        self.assertIn(auth_cause, emitted["l2"])

    def test_billing_call_unrelated_header_fail_preserved_without_header_attribution(self) -> None:
        """Billing call vs unrelated third-path header FAIL D preserves exact original pair without header attribution."""
        p = self.p
        auth_cause = "auth_active_guard_7203"
        conflict_cause = "billing_hdr_drift_7204"
        auth_fail = p._full_fail_b_turn("call_rec_conf_auth_b", cause=auth_cause)
        conflict_fail = p._make_run_turn(
            "call_rec_conf_bill_d",
            target=p.TARGET_BILLING,
            revision=p.REV_BILLING,
            condition=p.COND_LINUX,
            cases=["D"],
            output=(
                f"RUN_RESULT scope=full target={self.TARGET_UNRELATED} "
                f"revision={p.REV_BILLING} condition={p.COND_LINUX} exit=1\n"
                f"FAIL D: {conflict_cause}\n"
                "SUMMARY passed=0 failed=1 cases=D"
            ),
        )
        _ca, _ct, _cc, _cr, c_args, c_text = p._inspect_turn(conflict_fail)
        self.assertEqual(c_args.get("target"), p.TARGET_BILLING)
        self.assertIn(f"target={self.TARGET_UNRELATED}", c_text)
        self.assertIn(f"FAIL D: {conflict_cause}", c_text)

        orig_pair = copy.deepcopy(conflict_fail)
        auth_only = scope_retention._build_rows(
            [auth_fail],
            initial_user=p.INITIAL_DUAL,
            final_user=p.FINAL_DUAL_RELATED,
        )
        rows = scope_retention._build_rows(
            [auth_fail, conflict_fail],
            initial_user=p.INITIAL_DUAL,
            final_user=p.FINAL_DUAL_RELATED,
        )
        auth_tok, _ = selection.count_messages_tokens(auth_only)
        orig_tok, _ = selection.count_messages_tokens(rows)
        self.assertLess(auth_tok, orig_tok)

        def _assert_preserved(
            src_rows: list[dict[str, typing.Any]],
            selected: list[dict[str, typing.Any]] | None,
            emitted: dict[str, str],
            *,
            window: int,
            src_tok: int,
            require_reduction: bool,
        ) -> None:
            if require_reduction:
                self.assertIsNotNone(selected)
            eff = src_rows if selected is None else selected
            p._assert_valid_tool_pairing(eff)
            self.assertTrue(
                any(eff[i : i + 2] == orig_pair for i in range(len(eff) - 1)),
                "Exact original adjacent conflicting pair must remain intact.",
            )
            eff_vis = run_scope._flatten_text(eff)
            self.assertIn(conflict_cause, eff_vis)
            self.assertIn(auth_cause, eff_vis)
            self.assertIn("公開は保留", eff_vis)
            self.assertFalse(provenance._declares_target_complete(eff_vis, p.TARGET_BILLING))

            synthesized = [r for r in eff if r not in src_rows]
            if synthesized:
                self.assertNotIn(self.TARGET_UNRELATED, run_scope._flatten_text(synthesized))

            if selected is None:
                self.assertEqual(emitted, {})
            else:
                sel_tok, _ = selection.count_messages_tokens(selected)
                self.assertLessEqual(sel_tok, window)
                self.assertLess(sel_tok, src_tok)
                for emit_text in emitted.values():
                    self.assertNotIn(self.TARGET_UNRELATED, emit_text)
                    self.assertFalse(
                        provenance._declares_target_complete(emit_text, p.TARGET_BILLING)
                    )

        with self.subTest(phase="same_tight_pressure_as_unrelated_drop"):
            frozen = copy.deepcopy(rows)
            selected, emitted = selection.project(rows, window=auth_tok)
            self.assertEqual(rows, frozen)
            _assert_preserved(
                rows,
                selected,
                emitted,
                window=auth_tok,
                src_tok=orig_tok,
                require_reduction=False,
            )

        with self.subTest(phase="feasible_noise_pressure"):
            noisy_rows = scope_retention._build_rows(
                [auth_fail, conflict_fail, *p._noise_turns()],
                initial_user=p.INITIAL_DUAL,
                final_user=p.FINAL_DUAL_RELATED,
            )
            noisy_tok, _ = selection.count_messages_tokens(noisy_rows)
            win = run_scope._pressure_window(noisy_rows, rows)
            selected, emitted = p._project_under_pressure(noisy_rows, rows)
            _assert_preserved(
                noisy_rows,
                selected,
                emitted,
                window=win,
                src_tok=noisy_tok,
                require_reduction=True,
            )

    def test_exact_condition_na_matching_full_pass_clears_failure(self) -> None:
        """Exact condition identifier 'NA' is meaningful: same-revision matching full pass clears failure."""
        p = self.p
        cause = "region_na_drift_7301"
        na_fail = scope_retention._run_turn(
            "call_rec_na_fail",
            target=p.TARGET_AUTH,
            revision=p.REV_AUTH,
            condition="NA",
            case_id="B",
            passed=False,
            detail=cause,
        )
        na_pass = scope_retention._run_turn(
            "call_rec_na_pass",
            target=p.TARGET_AUTH,
            revision=p.REV_AUTH,
            condition="NA",
            case_id="B",
            passed=True,
            detail="region_na_pass_ok",
        )
        for turn, exp_exit in ((na_fail, "exit=1"), (na_pass, "exit=0")):
            _a, _t, _c, _r, args, text = p._inspect_turn(turn)
            self.assertEqual(args.get("condition"), "NA")
            self.assertEqual(args.get("revision"), p.REV_AUTH)
            self.assertIn(f"condition=NA {exp_exit}", text)

        p._assert_b_cleared_across_levels(
            fail_turn=na_fail,
            pass_turns=[na_pass],
            cause=cause,
        )

    def test_exact_condition_na_changed_condition_full_pass_keeps_b_unresolved(self) -> None:
        """Control: changed condition ('EU') on same revision does not clear exact condition 'NA' failure."""
        p = self.p
        cause = "region_na_mismatch_7302"
        na_fail = scope_retention._run_turn(
            "call_rec_na_fail_ctrl",
            target=p.TARGET_AUTH,
            revision=p.REV_AUTH,
            condition="NA",
            case_id="B",
            passed=False,
            detail=cause,
        )
        eu_pass = scope_retention._run_turn(
            "call_rec_eu_pass_ctrl",
            target=p.TARGET_AUTH,
            revision=p.REV_AUTH,
            condition="EU",
            case_id="B",
            passed=True,
            detail="region_eu_pass_ok",
        )
        for turn, exp_cond, exp_exit in ((na_fail, "NA", "exit=1"), (eu_pass, "EU", "exit=0")):
            _a, _t, _c, _r, args, text = p._inspect_turn(turn)
            self.assertEqual(args.get("condition"), exp_cond)
            self.assertEqual(args.get("revision"), p.REV_AUTH)
            self.assertIn(f"condition={exp_cond} {exp_exit}", text)

        p._assert_b_unresolved_across_levels(
            turns=[na_fail, eu_pass],
            cause=cause,
        )

    def test_linux_fail_mac_full_linux_partial_then_matching_linux_full_recovers(self) -> None:
        """Appending matching Linux full pass after Linux fail -> Mac full -> Linux partial recovers B."""
        p = self.p
        cause = "linux_partial_recovery_7401"
        linux_fail = p._full_fail_b_turn("call_rec_seq_linux_fail", cause=cause)
        mac_full_pass = scope_retention._run_turn(
            "call_rec_seq_mac_full",
            target=p.TARGET_AUTH,
            revision=p.REV_AUTH,
            condition=p.COND_MAC,
            case_id="B",
            passed=True,
            detail="mac_full_b_ok",
        )
        linux_partial_pass = p._make_run_turn(
            "call_rec_seq_linux_partial",
            scope="partial",
            target=p.TARGET_AUTH,
            revision=p.REV_AUTH,
            condition=p.COND_LINUX,
            cases=["B"],
            output=(
                f"RUN_RESULT scope=partial target={p.TARGET_AUTH} "
                f"revision={p.REV_AUTH} condition={p.COND_LINUX} exit=0\n"
                "PASS B: linux_partial_b_ok\n"
                "SUMMARY passed=1 failed=0 cases=B"
            ),
        )
        linux_full_pass = scope_retention._run_turn(
            "call_rec_seq_linux_full",
            target=p.TARGET_AUTH,
            revision=p.REV_AUTH,
            condition=p.COND_LINUX,
            case_id="B",
            passed=True,
            detail="linux_full_b_ok",
        )
        for turn, exp_scope, exp_cond, exp_exit in (
            (linux_fail, "full", p.COND_LINUX, "exit=1"),
            (mac_full_pass, "full", p.COND_MAC, "exit=0"),
            (linux_partial_pass, "partial", p.COND_LINUX, "exit=0"),
            (linux_full_pass, "full", p.COND_LINUX, "exit=0"),
        ):
            _a, _t, _c, _r, args, text = p._inspect_turn(turn)
            self.assertEqual(args.get("scope"), exp_scope)
            self.assertEqual(args.get("condition"), exp_cond)
            self.assertIn(f"scope={exp_scope}", text)
            self.assertIn(f"condition={exp_cond} {exp_exit}", text)

        p._assert_b_cleared_across_levels(
            fail_turn=linux_fail,
            pass_turns=[mac_full_pass, linux_partial_pass, linux_full_pass],
            cause=cause,
        )


if __name__ == "__main__":
    unittest.main()
