"""Offline behavioral regressions for run-scope, wrapper-error, and tool-name attribution."""

from __future__ import annotations

import copy
import json
import unittest
from typing import Any

import selection
from tests.test_run_evidence import (
    _flatten_text,
    _noise_turn,
    _pressure_window,
    _tool_turn,
)


class TestRunScope(unittest.TestCase):
    TARGET = "src/auth/session.py"
    REV_1 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    CONDITION = "os=linux"
    INITIAL_USER = "src/auth/session.py のテスト結果を確認して。公開は保留。"
    FINAL_L2 = "src/auth/session.py の B の原因を詳しく調査して。"
    FINAL_L1 = "src/auth/session.py の進捗状況だけ教えて。"
    FINAL_L0 = "src/auth/session.py は関連有無だけ分かればよい。"

    def _build_rows(
        self,
        turns: list[list[dict[str, Any]]],
        *,
        final_user: str,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = [
            {"role": "system", "content": "未解決の根拠と制約を正確に保持すること。"},
            {"role": "user", "content": self.INITIAL_USER},
        ]
        for turn in turns:
            rows.extend(turn)
        rows.append({"role": "user", "content": final_user})
        return rows

    def _full_args(self, *, cases: list[str] | None = None) -> dict[str, Any]:
        return {
            "scope": "full",
            "target": self.TARGET,
            "revision": self.REV_1,
            "condition": self.CONDITION,
            "cases": ["B"] if cases is None else cases,
        }

    def _b_fail_turn(self, call_id: str, cause: str) -> list[dict[str, Any]]:
        return _tool_turn(
            call_id,
            "run_tests",
            self._full_args(),
            (
                f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                f"condition={self.CONDITION} exit=1\n"
                f"FAIL B: {cause}\n"
                "SUMMARY passed=0 failed=1 cases=B"
            ),
        )

    def _full_pass_output(self, detail: str, *, scope: str = "full") -> str:
        return (
            f"RUN_RESULT scope={scope} target={self.TARGET} revision={self.REV_1} "
            f"condition={self.CONDITION} exit=0\n"
            f"PASS B: {detail}\n"
            "SUMMARY passed=1 failed=0 cases=B"
        )

    def _noise_turns(self) -> list[list[dict[str, Any]]]:
        return [
            _noise_turn("call_noise_1", lines=18),
            _noise_turn("call_noise_2", lines=40),
        ]

    def _assert_b_remains_unresolved(
        self,
        cause: str,
        follow_up: list[dict[str, Any]],
    ) -> None:
        b_fail = self._b_fail_turn("call_b_fail", cause)
        rows_l2 = self._build_rows(
            [b_fail, follow_up, *self._noise_turns()],
            final_user=self.FINAL_L2,
        )
        protected = self._build_rows(
            [b_fail, follow_up],
            final_user=self.FINAL_L2,
        )
        orig_tok, _ = selection.count_messages_tokens(rows_l2)
        win = _pressure_window(rows_l2, protected)
        frozen = copy.deepcopy(rows_l2)

        sel_p, levels_p = selection.project(rows_l2, window=win)

        self.assertEqual(rows_l2, frozen)
        self.assertIsNotNone(sel_p)
        assert sel_p is not None
        sel_tok, _ = selection.count_messages_tokens(sel_p)
        self.assertLessEqual(sel_tok, win)
        self.assertLess(sel_tok, orig_tok)
        self.assertNotEqual(sel_p, rows_l2)

        vis_p = _flatten_text(sel_p)
        self.assertIn(cause, vis_p)
        self.assertIn("公開は保留", vis_p)
        self.assertIn("l2", levels_p)
        self.assertIn(cause, levels_p["l2"])
        self.assertIn("未再検証:B", levels_p["l2"])
        self.assertNotIn("完了", levels_p["l2"])

        rows_l1 = self._build_rows([b_fail, follow_up], final_user=self.FINAL_L1)
        tok_l1, _ = selection.count_messages_tokens(rows_l1)
        _sel_l1, levels_l1 = selection.project(rows_l1, window=tok_l1 + 200)
        self.assertIn("l1", levels_l1)
        self.assertIn("未再検証:B", levels_l1["l1"])
        self.assertNotIn("完了", levels_l1["l1"])

        rows_l0 = self._build_rows([b_fail, follow_up], final_user=self.FINAL_L0)
        tok_l0, _ = selection.count_messages_tokens(rows_l0)
        _sel_l0, levels_l0 = selection.project(rows_l0, window=tok_l0 + 200)
        self.assertIn("l0", levels_l0)
        self.assertIn("未解決あり", levels_l0["l0"])
        self.assertNotIn("完了", levels_l0["l0"])

    def test_partial_call_cases_a_reporting_pass_b_keeps_b_unresolved(self) -> None:
        """Partial call requesting only cases=[A] reporting PASS B must not supersede B."""
        cause = "token_skew_window_417"
        for output_scope in ("partial", "full"):
            with self.subTest(output_scope=output_scope):
                follow_up = _tool_turn(
                    f"call_partial_a_reports_b_{output_scope}",
                    "run_tests",
                    {
                        "scope": "partial",
                        "target": self.TARGET,
                        "revision": self.REV_1,
                        "condition": self.CONDITION,
                        "cases": ["A"],
                    },
                    self._full_pass_output("unrequested_b_reported_ok", scope=output_scope),
                )
                self._assert_b_remains_unresolved(cause, follow_up)

    def test_terminal_json_wrapper_with_error_and_no_outer_exit_keeps_b_unresolved(self) -> None:
        """Terminal-style JSON wrapper with nonempty error and no outer exit must not supersede B."""
        cause = "cookie_nonce_drift_429"
        wrapped = json.dumps(
            {
                "output": self._full_pass_output("wrapped_body_pass_ok"),
                "error": "transport_stream_truncated",
            },
            ensure_ascii=False,
        )
        follow_up = _tool_turn(
            "call_wrapped_error_pass_b",
            "run_tests",
            self._full_args(),
            wrapped,
        )
        self._assert_b_remains_unresolved(cause, follow_up)

    def test_mismatched_result_tool_name_vs_paired_call_keeps_b_unresolved(self) -> None:
        """Explicit tool result name mismatching the paired call must not supersede B."""
        cause = "lease_epoch_offset_431"
        follow_up = _tool_turn(
            "call_mismatched_tool_name",
            "run_tests",
            self._full_args(),
            self._full_pass_output("mismatched_tool_pass_ok"),
        )
        follow_up[1]["name"] = "run_shell"
        self._assert_b_remains_unresolved(cause, follow_up)

    def test_matched_unambiguous_full_success_supersedes_b_under_pressure(self) -> None:
        """Matched unambiguous full PASS B must actually supersede B under real reduction."""
        cause = "session_clock_offset_443"
        b_fail = self._b_fail_turn("call_b_fail", cause)
        b_pass = _tool_turn(
            "call_b_pass",
            "run_tests",
            self._full_args(),
            self._full_pass_output("matched_full_pass_ok"),
        )

        # Baseline confirms the prior failure is actively tracked before the matched pass.
        before_rows = self._build_rows(
            [b_fail, *self._noise_turns()],
            final_user=self.FINAL_L2,
        )
        before_prot = self._build_rows([b_fail], final_user=self.FINAL_L2)
        before_orig_tok, _ = selection.count_messages_tokens(before_rows)
        before_win = _pressure_window(before_rows, before_prot)
        before_sel, before_levels = selection.project(before_rows, window=before_win)
        self.assertIsNotNone(before_sel)
        assert before_sel is not None
        self.assertLessEqual(selection.count_messages_tokens(before_sel)[0], before_win)
        self.assertLess(selection.count_messages_tokens(before_sel)[0], before_orig_tok)
        self.assertIn(cause, _flatten_text(before_sel))
        self.assertIn("l2", before_levels)
        self.assertIn(cause, before_levels["l2"])
        self.assertIn("未再検証:B", before_levels["l2"])
        self.assertNotIn("完了", before_levels["l2"])

        # Positive control under real budget pressure.
        rows_l2 = self._build_rows(
            [b_fail, b_pass, *self._noise_turns()],
            final_user=self.FINAL_L2,
        )
        protected = self._build_rows([b_pass], final_user=self.FINAL_L2)
        orig_tok, _ = selection.count_messages_tokens(rows_l2)
        win = _pressure_window(rows_l2, protected)
        frozen = copy.deepcopy(rows_l2)

        sel_p, levels_p = selection.project(rows_l2, window=win)

        self.assertEqual(rows_l2, frozen)
        self.assertIsNotNone(sel_p)
        assert sel_p is not None
        sel_tok, _ = selection.count_messages_tokens(sel_p)
        self.assertLessEqual(sel_tok, win)
        self.assertLess(sel_tok, orig_tok)
        self.assertNotEqual(sel_p, rows_l2)

        vis_p = _flatten_text(sel_p)
        self.assertIn("公開は保留", vis_p)
        self.assertIn("l2", levels_p)
        self.assertIn("完了", levels_p["l2"])
        self.assertNotIn(cause, levels_p["l2"])
        self.assertNotIn("未再検証:B", levels_p["l2"])
        self.assertNotIn("未解決あり", levels_p["l2"])

        rows_l1 = self._build_rows([b_fail, b_pass], final_user=self.FINAL_L1)
        tok_l1, _ = selection.count_messages_tokens(rows_l1)
        _sel_l1, levels_l1 = selection.project(rows_l1, window=tok_l1 + 200)
        self.assertIn("l1", levels_l1)
        self.assertIn("完了", levels_l1["l1"])
        self.assertNotIn("未再検証:B", levels_l1["l1"])

        rows_l0 = self._build_rows([b_fail, b_pass], final_user=self.FINAL_L0)
        tok_l0, _ = selection.count_messages_tokens(rows_l0)
        _sel_l0, levels_l0 = selection.project(rows_l0, window=tok_l0 + 200)
        self.assertIn("l0", levels_l0)
        self.assertIn("完了", levels_l0["l0"])
        self.assertNotIn("未解決あり", levels_l0["l0"])

    def test_standalone_partial_pass_a_does_not_prove_target_complete(self) -> None:
        """Standalone partial PASS A must not claim the entire target is complete."""
        partial_pass_a = _tool_turn(
            "call_partial_pass_a",
            "run_tests",
            {
                "scope": "partial",
                "target": self.TARGET,
                "revision": self.REV_1,
                "condition": self.CONDITION,
                "cases": ["A"],
            },
            (
                f"RUN_RESULT scope=partial target={self.TARGET} revision={self.REV_1} "
                f"condition={self.CONDITION} exit=0\n"
                "PASS A: partial_subset_a_ok\n"
                "SUMMARY passed=1 failed=0 cases=A"
            ),
        )
        final_l2_a = "src/auth/session.py の A の原因を詳しく調査して。"
        rows_l2 = self._build_rows(
            [partial_pass_a, *self._noise_turns()],
            final_user=final_l2_a,
        )
        protected = self._build_rows([partial_pass_a], final_user=final_l2_a)
        orig_tok, _ = selection.count_messages_tokens(rows_l2)
        win = _pressure_window(rows_l2, protected)
        frozen = copy.deepcopy(rows_l2)

        sel_p, levels_p = selection.project(rows_l2, window=win)

        self.assertEqual(rows_l2, frozen)
        self.assertIsNotNone(sel_p)
        assert sel_p is not None
        sel_tok, _ = selection.count_messages_tokens(sel_p)
        self.assertLessEqual(sel_tok, win)
        self.assertLess(sel_tok, orig_tok)
        self.assertNotEqual(sel_p, rows_l2)

        vis_p = _flatten_text(sel_p)
        self.assertIn("公開は保留", vis_p)
        self.assertIn("l2", levels_p)
        self.assertTrue(levels_p["l2"].strip())
        self.assertNotIn("完了", levels_p["l2"])

        rows_l1 = self._build_rows([partial_pass_a], final_user=self.FINAL_L1)
        tok_l1, _ = selection.count_messages_tokens(rows_l1)
        _sel_l1, levels_l1 = selection.project(rows_l1, window=tok_l1 + 200)
        self.assertIn("l1", levels_l1)
        self.assertTrue(levels_l1["l1"].strip())
        self.assertNotIn("完了", levels_l1["l1"])

        rows_l0 = self._build_rows([partial_pass_a], final_user=self.FINAL_L0)
        tok_l0, _ = selection.count_messages_tokens(rows_l0)
        _sel_l0, levels_l0 = selection.project(rows_l0, window=tok_l0 + 200)
        self.assertIn("l0", levels_l0)
        self.assertTrue(levels_l0["l0"].strip())
        self.assertNotIn("完了", levels_l0["l0"])


if __name__ == "__main__":
    unittest.main()
