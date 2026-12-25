"""Offline regressions for scope-bound failure retention, pressure, and restart."""

from __future__ import annotations

import copy
import os
import re
import tempfile
import unittest
from typing import Any

import selection
import session_files
import tests.test_run_evidence as run_evidence


def _case_re(case_id: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(case_id)}(?![A-Za-z0-9_])")


def _run_turn(
    call_id: str,
    *,
    target: str,
    revision: str,
    condition: str,
    case_id: str,
    passed: bool,
    detail: str,
) -> list[dict[str, Any]]:
    status, exit_code = ("PASS", 0) if passed else ("FAIL", 1)
    passed_n, failed_n = (1, 0) if passed else (0, 1)
    args = {
        "scope": "full",
        "target": target,
        "revision": revision,
        "condition": condition,
        "cases": [case_id],
    }
    output = (
        f"RUN_RESULT scope=full target={target} revision={revision} "
        f"condition={condition} exit={exit_code}\n"
        f"{status} {case_id}: {detail}\n"
        f"SUMMARY passed={passed_n} failed={failed_n} cases={case_id}"
    )
    return run_evidence._tool_turn(call_id, "run_tests", args, output)


def _build_rows(
    turns: list[list[dict[str, Any]]], *, initial_user: str, final_user: str
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [
        {"role": "system", "content": "未解決の根拠と制約を正確に保持すること。"},
        {"role": "user", "content": initial_user},
    ]
    for turn in turns:
        rows.extend(turn)
    rows.append({"role": "user", "content": final_user})
    return rows


def _has_exclusive_binding(
    text: str,
    *,
    case_id: str,
    scope_token: str,
    cause: str,
    other_scope: str,
    other_cause: str = "",
) -> bool:
    case_pat = _case_re(case_id)
    scope_pat = re.compile(re.escape(scope_token), re.IGNORECASE)
    other_pat = re.compile(re.escape(other_scope), re.IGNORECASE)
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        candidates = [line, *(p.strip() for p in re.split(r"\s+/\s+|[;|]", line) if p.strip())]
        for unit in candidates:
            if not (case_pat.search(unit) and scope_pat.search(unit) and cause in unit):
                continue
            if other_pat.search(unit) or (other_cause and other_cause in unit):
                continue
            return True
    return False


class TestScopeRetention(unittest.TestCase):
    TARGET_AUTH = "src/auth/session.py"
    TARGET_BILLING = "src/billing/ledger.py"
    REV_1 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    REV_2 = "f0e1d2c3b4a5968778695a4b3c2d1e0f11223344"
    LINUX_CAUSE = "clock_skew_401"
    BILLING_CAUSE = "queue_stall_504"

    def _two_target_rows(
        self, *, include_auth: bool = True, include_noise: bool = False
    ) -> list[dict[str, Any]]:
        turns: list[list[dict[str, Any]]] = []
        if include_auth:
            turns.append(
                _run_turn(
                    "call_auth_linux_fail",
                    target=self.TARGET_AUTH,
                    revision=self.REV_1,
                    condition="os=linux",
                    case_id="B",
                    passed=False,
                    detail=self.LINUX_CAUSE,
                )
            )
            turns.append(
                _run_turn(
                    "call_auth_mac_pass",
                    target=self.TARGET_AUTH,
                    revision=self.REV_1,
                    condition="os=mac",
                    case_id="B",
                    passed=True,
                    detail="ok_200",
                )
            )
        turns.append(
            _run_turn(
                "call_billing_fail",
                target=self.TARGET_BILLING,
                revision=self.REV_2,
                condition="os=linux",
                case_id="D",
                passed=False,
                detail=self.BILLING_CAUSE,
            )
        )
        if include_noise:
            turns.append(run_evidence._noise_turn("call_noise_scope", lines=60))
        return _build_rows(
            turns,
            initial_user=f"{self.TARGET_AUTH} と {self.TARGET_BILLING} のテスト結果を確認して。公開は保留。",
            final_user=(
                f"{self.TARGET_AUTH} の進捗状況だけ教えて。"
                f"{self.TARGET_BILLING} の D の原因を詳しく調査して。"
            ),
        )

    def _assert_scoped_failure_in_rows(
        self,
        rows: list[dict[str, Any]],
        *,
        target: str,
        case_id: str,
        scope_token: str,
        rev_prefix: str,
        cause: str,
        other_scope: str | None = None,
    ) -> None:
        case_pat = _case_re(case_id)
        scope_pat = re.compile(re.escape(scope_token), re.IGNORECASE)
        for row in rows:
            text = run_evidence._flatten_text([row])
            if not (
                target in text
                and case_pat.search(text)
                and scope_pat.search(text)
                and rev_prefix in text
                and cause in text
            ):
                continue
            if other_scope is None or not re.search(re.escape(other_scope), text, re.IGNORECASE):
                return
            if _has_exclusive_binding(
                text, case_id=case_id, scope_token=scope_token, cause=cause, other_scope=other_scope
            ):
                return
        self.fail(f"Missing scope-bound failure ({target}, {case_id}, {scope_token}, {rev_prefix}, {cause})")

    def test_same_case_distinct_scope_failures_bound_not_flattened(self) -> None:
        """Same case B under distinct conditions or revisions binds each failure to its own scope."""
        cases = (
            (
                "distinct_conditions",
                (self.REV_1, "os=linux", "clock_skew_401", "linux"),
                (self.REV_1, "os=mac", "socket_reset_503", "mac"),
            ),
            (
                "distinct_revisions",
                (self.REV_1, "os=linux", "header_drift_409", self.REV_1[:7]),
                (self.REV_2, "os=linux", "nonce_reject_422", self.REV_2[:7]),
            ),
        )
        for label, first, second in cases:
            with self.subTest(axis=label):
                rev_a, cond_a, cause_a, tok_a = first
                rev_b, cond_b, cause_b, tok_b = second
                rows = _build_rows(
                    [
                        _run_turn(f"call_{label}_1", target=self.TARGET_AUTH, revision=rev_a, condition=cond_a, case_id="B", passed=False, detail=cause_a),
                        _run_turn(f"call_{label}_2", target=self.TARGET_AUTH, revision=rev_b, condition=cond_b, case_id="B", passed=False, detail=cause_b),
                    ],
                    initial_user=f"{self.TARGET_AUTH} のテスト結果を確認して。公開は保留。",
                    final_user=f"{self.TARGET_AUTH} の B の原因を詳しく調査して。",
                )
                frozen = copy.deepcopy(rows)
                orig_tok, _ = selection.count_messages_tokens(rows)
                _selected, levels = selection.project(rows, window=orig_tok + 200)
                self.assertEqual(rows, frozen)
                self.assertIn("l2", levels)
                l2 = levels["l2"]
                self.assertIn(self.TARGET_AUTH, l2)
                self.assertRegex(l2, _case_re("B"))
                self.assertNotIn("完了", l2)
                for tok, cause, o_tok, o_cause in (
                    (tok_a, cause_a, tok_b, cause_b),
                    (tok_b, cause_b, tok_a, cause_a),
                ):
                    self.assertTrue(
                        _has_exclusive_binding(
                            l2, case_id="B", scope_token=tok, cause=cause, other_scope=o_tok, other_cause=o_cause
                        ),
                        f"{label}: failure ({tok}, {cause}) not bound exclusively in {l2!r}",
                    )

    def test_two_target_progress_and_investigation_budget_pressure(self) -> None:
        """Two active targets preserve scope-bound failures under feasible and tight budgets."""
        core_rows = self._two_target_rows(include_auth=True, include_noise=False)
        noisy_rows = self._two_target_rows(include_auth=True, include_noise=True)
        billing_only = self._two_target_rows(include_auth=False, include_noise=False)

        core_tok, _ = selection.count_messages_tokens(core_rows)
        billing_tok, _ = selection.count_messages_tokens(billing_only)
        feasible_win = run_evidence._pressure_window(noisy_rows, core_rows)
        tight_win = billing_tok + (core_tok - billing_tok) // 2
        self.assertLess(billing_tok, tight_win)
        self.assertLess(tight_win, core_tok)

        for label, rows, window, must_reduce in (
            ("feasible_reduction", noisy_rows, feasible_win, True),
            ("tight_below_core", core_rows, tight_win, False),
        ):
            with self.subTest(budget=label):
                frozen = copy.deepcopy(rows)
                orig_tok, _ = selection.count_messages_tokens(rows)
                selected, levels = selection.project(rows, window=window)
                self.assertEqual(rows, frozen)
                for text in levels.values():
                    self.assertNotIn("完了", text)
                if must_reduce:
                    self.assertIsNotNone(selected)
                if selected is None:
                    continue
                sel_tok, _ = selection.count_messages_tokens(selected)
                if must_reduce:
                    self.assertLessEqual(sel_tok, window)
                    self.assertLess(sel_tok, orig_tok)
                elif selected != frozen:
                    self.assertLessEqual(sel_tok, window)
                self._assert_scoped_failure_in_rows(
                    selected,
                    target=self.TARGET_AUTH,
                    case_id="B",
                    scope_token="linux",
                    rev_prefix=self.REV_1[:7],
                    cause=self.LINUX_CAUSE,
                    other_scope="mac",
                )
                self._assert_scoped_failure_in_rows(
                    selected,
                    target=self.TARGET_BILLING,
                    case_id="D",
                    scope_token="linux",
                    rev_prefix=self.REV_2[:7],
                    cause=self.BILLING_CAUSE,
                )

    def test_progress_scenario_fresh_restart_recovers_scoped_b_basis(self) -> None:
        """Fresh restart from progress emitted state recovers non-authoritative scoped B basis."""
        prior_rows = self._two_target_rows(include_auth=True, include_noise=False)
        frozen_prior = copy.deepcopy(prior_rows)
        prior_tok, _ = selection.count_messages_tokens(prior_rows)

        with tempfile.TemporaryDirectory(prefix="hcc_scope_restart_") as tmp:
            home = os.path.join(tmp, "home")
            os.makedirs(home, mode=0o700, exist_ok=True)
            scope: session_files.Scope = (home, "local:1000:scope", "sess_progress_b")
            scope_key = f"{os.path.realpath(scope[0])}|{scope[1]}|{scope[2]}"

            _sel_prior, emitted = selection.project(prior_rows, window=prior_tok + 200, scope_key=scope_key)
            self.assertEqual(prior_rows, frozen_prior)
            self.assertTrue(emitted)
            for text in emitted.values():
                self.assertNotIn("完了", text)

            session_files.save(scope, emitted)
            loaded = session_files.load(scope)
            self.assertEqual(loaded, emitted)
            hints = session_files.levels_to_hints(loaded, scope_id=scope[2])
            self.assertTrue(hints)
            self.assertTrue(all(h.source_span is None and not h.verified for h in hints))

            fresh_rows = [
                {"role": "system", "content": "未解決の根拠を正確に扱うこと。"},
                {"role": "user", "content": "Bを続けて"},
            ]
            frozen_fresh = copy.deepcopy(fresh_rows)
            selected, _meta = selection.project(
                fresh_rows, window=4000, hints=hints, cache=None, scope_key=scope_key
            )

        self.assertEqual(fresh_rows, frozen_fresh)
        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertLessEqual(selection.count_messages_tokens(selected)[0], 4000)
        self.assertEqual([r for r in selected if r.get("role") == "user"], [fresh_rows[1]])
        self.assertIn(fresh_rows[0], selected)

        injected_rows = [r for r in selected if r not in fresh_rows]
        self.assertTrue(injected_rows)
        self.assertTrue(all(r.get("role") != "user" for r in injected_rows))
        injected_text = run_evidence._flatten_text(injected_rows)
        self.assertRegex(injected_text, r"(?i)non[- ]?authoritative|非権威")
        self.assertIn(self.TARGET_AUTH, injected_text)
        self.assertRegex(injected_text, _case_re("B"))
        self.assertRegex(injected_text, r"(?i)linux")
        self.assertIn(self.REV_1[:7], injected_text)
        self.assertIn(self.LINUX_CAUSE, injected_text)
        self.assertNotIn("完了", injected_text)
        if re.search(r"(?i)\bmac\b", injected_text):
            self.assertTrue(
                _has_exclusive_binding(
                    injected_text,
                    case_id="B",
                    scope_token="linux",
                    cause=self.LINUX_CAUSE,
                    other_scope="mac",
                )
            )


if __name__ == "__main__":
    unittest.main()
