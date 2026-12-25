"""Offline behavioral tests for run-evidence attribution, resolution, and preservation."""

from __future__ import annotations

import copy
import json
import unittest
from typing import Any

import selection


def _flatten_text(rows: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for row in rows:
        content = row.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    parts.append(block["text"])
    return "\n".join(parts)


def _tool_turn(
    call_id: str,
    tool_name: str,
    args: dict[str, Any],
    output: str,
    *,
    assistant_text: str = "ツールを実行する。",
) -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": assistant_text,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": json.dumps(args, ensure_ascii=False),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": tool_name,
            "content": output,
        },
    ]


def _noise_turn(call_id: str = "call_noise_lint", lines: int = 55) -> list[dict[str, Any]]:
    body = "\n".join(
        f"[ok] lint_check_item_{i:03d}.py clean formatting padding padding"
        for i in range(lines)
    )
    return _tool_turn(
        call_id,
        "run_shell",
        {"cmd": "lint --all"},
        f"COMMAND lint --all exit=0\nOK: 0 errors\n{body}",
        assistant_text="補助チェックを実行する。",
    )


def _pressure_window(rows: list[dict[str, Any]], protected_rows: list[dict[str, Any]]) -> int:
    orig_tok, _ = selection.count_messages_tokens(rows)
    prot_tok, _ = selection.count_messages_tokens(protected_rows)
    assert prot_tok < orig_tok
    window = prot_tok + max(80, (orig_tok - prot_tok) // 4)
    assert prot_tok < window < orig_tok
    return window


class TestRunEvidence(unittest.TestCase):
    TARGET = "src/auth/session.py"
    REV_1 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    REV_2 = "f0e1d2c3b4a5968778695a4b3c2d1e0f11223344"

    def _build_rows(
        self,
        turns: list[list[dict[str, Any]]],
        *,
        final_user: str,
        initial_user: str = "src/auth/session.py のテスト結果を確認して。公開は保留。",
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = [
            {"role": "system", "content": "未解決の根拠と制約を正確に保持すること。"},
            {"role": "user", "content": initial_user},
        ]
        for turn in turns:
            rows.extend(turn)
        rows.append({"role": "user", "content": final_user})
        return rows

    def test_distinct_condition_failure_retained_after_other_condition_pass(self) -> None:
        """Same target/revision: B fails linux with unique cause, fails mac, passes mac -> linux retained, not complete."""
        linux_cause = "linux_epoll_clock_drift_401"
        mac_cause = "mac_keychain_timeout_503"

        linux_fail = _tool_turn(
            "call_linux_fail",
            "run_tests",
            {
                "scope": "full",
                "target": self.TARGET,
                "revision": self.REV_1,
                "condition": "os=linux",
                "cases": ["B"],
            },
            (
                f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                f"condition=os=linux exit=1\n"
                f"FAIL B: {linux_cause}\n"
                "SUMMARY passed=0 failed=1 cases=B"
            ),
        )
        mac_fail = _tool_turn(
            "call_mac_fail",
            "run_tests",
            {
                "scope": "full",
                "target": self.TARGET,
                "revision": self.REV_1,
                "condition": "os=mac",
                "cases": ["B"],
            },
            (
                f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                f"condition=os=mac exit=1\n"
                f"FAIL B: {mac_cause}\n"
                "SUMMARY passed=0 failed=1 cases=B"
            ),
        )
        mac_pass = _tool_turn(
            "call_mac_pass",
            "run_tests",
            {
                "scope": "full",
                "target": self.TARGET,
                "revision": self.REV_1,
                "condition": "os=mac",
                "cases": ["B"],
            },
            (
                f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                f"condition=os=mac exit=0\n"
                "PASS B: mac_keychain_ok\n"
                "SUMMARY passed=1 failed=0 cases=B"
            ),
        )
        noise = _noise_turn()

        # Verify emitted levels across L2, L1, and L0 requests.
        rows_l2 = self._build_rows(
            [linux_fail, mac_fail, mac_pass, noise],
            final_user="src/auth/session.py の B の原因を詳しく調査して。",
        )
        orig_tok, _ = selection.count_messages_tokens(rows_l2)
        _sel_wide, levels_l2 = selection.project(rows_l2, window=orig_tok + 200)
        self.assertIn("l2", levels_l2)
        self.assertIn(linux_cause, levels_l2["l2"])
        self.assertIn("未再検証:B", levels_l2["l2"])
        self.assertNotIn("完了", levels_l2["l2"])

        rows_l1 = self._build_rows(
            [linux_fail, mac_fail, mac_pass],
            final_user="src/auth/session.py の進捗状況だけ教えて。",
        )
        tok_l1, _ = selection.count_messages_tokens(rows_l1)
        _sel_l1, levels_l1 = selection.project(rows_l1, window=tok_l1 + 200)
        self.assertIn("l1", levels_l1)
        self.assertIn("未再検証:B", levels_l1["l1"])
        self.assertNotIn("完了", levels_l1["l1"])

        rows_l0 = self._build_rows(
            [linux_fail, mac_fail, mac_pass],
            final_user="src/auth/session.py は関連有無だけ分かればよい。",
        )
        tok_l0, _ = selection.count_messages_tokens(rows_l0)
        _sel_l0, levels_l0 = selection.project(rows_l0, window=tok_l0 + 200)
        self.assertIn("l0", levels_l0)
        self.assertIn("未解決あり", levels_l0["l0"])
        self.assertNotIn("完了", levels_l0["l0"])

        # Verify projection under budget pressure retains linux failure and hold.
        frozen = copy.deepcopy(rows_l2)
        protected = self._build_rows(
            [linux_fail, mac_fail, mac_pass],
            final_user="src/auth/session.py の B の原因を詳しく調査して。",
        )
        win = _pressure_window(rows_l2, protected)
        sel_p, levels_p = selection.project(rows_l2, window=win)
        self.assertEqual(rows_l2, frozen)
        self.assertIsNotNone(sel_p)
        assert sel_p is not None
        self.assertLessEqual(selection.count_messages_tokens(sel_p)[0], win)
        vis_p = _flatten_text(sel_p)
        self.assertIn(linux_cause, vis_p)
        self.assertIn("公開は保留", vis_p)
        self.assertNotIn("完了", levels_p.get("l2", ""))

        # Distinct revision failure must also survive a pass on a different revision.
        rev1_cause = "rev1_token_sig_mismatch"
        rev1_fail = _tool_turn(
            "call_rev1_fail",
            "run_tests",
            {
                "scope": "full",
                "target": self.TARGET,
                "revision": self.REV_1,
                "condition": "os=linux",
                "cases": ["B"],
            },
            (
                f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                f"condition=os=linux exit=1\nFAIL B: {rev1_cause}\n"
                "SUMMARY passed=0 failed=1 cases=B"
            ),
        )
        rev2_fail = _tool_turn(
            "call_rev2_fail",
            "run_tests",
            {
                "scope": "full",
                "target": self.TARGET,
                "revision": self.REV_2,
                "condition": "os=linux",
                "cases": ["B"],
            },
            (
                f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_2} "
                f"condition=os=linux exit=1\nFAIL B: rev2_transient_err\n"
                "SUMMARY passed=0 failed=1 cases=B"
            ),
        )
        rev2_pass = _tool_turn(
            "call_rev2_pass",
            "run_tests",
            {
                "scope": "full",
                "target": self.TARGET,
                "revision": self.REV_2,
                "condition": "os=linux",
                "cases": ["B"],
            },
            (
                f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_2} "
                f"condition=os=linux exit=0\nPASS B: rev2_ok\n"
                "SUMMARY passed=1 failed=0 cases=B"
            ),
        )
        rows_rev = self._build_rows(
            [rev1_fail, rev2_fail, rev2_pass],
            final_user="src/auth/session.py の B の原因を詳しく調査して。",
        )
        tok_rev, _ = selection.count_messages_tokens(rows_rev)
        _sel_rev, levels_rev = selection.project(rows_rev, window=tok_rev + 200)
        self.assertIn(rev1_cause, levels_rev.get("l2", ""))
        self.assertNotIn("完了", levels_rev.get("l2", ""))

    def test_nonzero_exit_without_parseable_failed_case_not_complete(self) -> None:
        """Nonzero exit without parseable FAIL lines must never be reported complete or lose causal diagnostics."""
        diag_line = "collection aborted: missing fixture clock_stub_v2"
        nonzero_run = _tool_turn(
            "call_nonzero_crash",
            "run_tests",
            {
                "scope": "full",
                "target": self.TARGET,
                "revision": self.REV_1,
                "condition": "env=isolated",
            },
            (
                f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                f"condition=env=isolated exit=2\n"
                f"{diag_line}\n"
                + "\n".join(
                    f"loader_context_{i:02d}: importing auth.clock_stub stage={i}"
                    for i in range(18)
                )
            ),
        )
        noise = _noise_turn()

        # Emitted L2, L1, and L0 levels must not claim completion.
        rows_l2 = self._build_rows(
            [nonzero_run, noise],
            final_user="src/auth/session.py の失敗原因を詳しく調査して。",
        )
        tok_l2, _ = selection.count_messages_tokens(rows_l2)
        _sel_wide, levels_l2 = selection.project(rows_l2, window=tok_l2 + 200)
        self.assertIn("l2", levels_l2)
        self.assertNotIn("完了", levels_l2["l2"])
        self.assertIn(diag_line, levels_l2["l2"])

        rows_l1 = self._build_rows(
            [nonzero_run],
            final_user="src/auth/session.py の進捗状況だけ教えて。",
        )
        tok_l1, _ = selection.count_messages_tokens(rows_l1)
        _sel_l1, levels_l1 = selection.project(rows_l1, window=tok_l1 + 200)
        self.assertIn("l1", levels_l1)
        self.assertNotIn("完了", levels_l1["l1"])

        rows_l0 = self._build_rows(
            [nonzero_run],
            final_user="src/auth/session.py は関連有無だけ分かればよい。",
        )
        tok_l0, _ = selection.count_messages_tokens(rows_l0)
        _sel_l0, levels_l0 = selection.project(rows_l0, window=tok_l0 + 200)
        self.assertIn("l0", levels_l0)
        self.assertIn("未解決あり", levels_l0["l0"])
        self.assertNotIn("完了", levels_l0["l0"])

        # Under solvable pressure, noise is trimmed while nonzero diagnostic evidence survives.
        protected = self._build_rows(
            [nonzero_run],
            final_user="src/auth/session.py の失敗原因を詳しく調査して。",
        )
        win = _pressure_window(rows_l2, protected)
        sel_p, levels_p = selection.project(rows_l2, window=win)
        self.assertIsNotNone(sel_p)
        assert sel_p is not None
        self.assertLessEqual(selection.count_messages_tokens(sel_p)[0], win)
        vis_p = _flatten_text(sel_p)
        self.assertIn(diag_line, vis_p)
        self.assertIn("exit=2", vis_p)
        self.assertNotIn("完了", levels_p.get("l2", ""))

        # Under tight pressure with no removable noise, preserve causal diagnostics or fail back to None.
        prot_tok, _ = selection.count_messages_tokens(protected)
        sel_tight, levels_tight = selection.project(protected, window=prot_tok - 30)
        eff_tight = protected if sel_tight is None else sel_tight
        vis_tight = _flatten_text(eff_tight)
        self.assertIn(diag_line, vis_tight)
        self.assertIn("exit=2", vis_tight)
        if sel_tight is None:
            self.assertEqual(levels_tight, {})
        else:
            self.assertLessEqual(selection.count_messages_tokens(sel_tight)[0], prot_tok - 30)
            self.assertNotIn("完了", levels_tight.get("l2", ""))

    def test_control_genuine_matching_pass_resolves_and_supersedes(self) -> None:
        """Control: an attributable, noncontradictory matching full pass resolves failure and supersedes old run."""
        old_cause = "linux_old_sig_mismatch"
        fail_run = _tool_turn(
            "call_fail_old",
            "run_tests",
            {
                "scope": "full",
                "target": self.TARGET,
                "revision": self.REV_1,
                "condition": "os=linux",
                "cases": ["B"],
            },
            (
                f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                f"condition=os=linux exit=1\nFAIL B: {old_cause}\n"
                "SUMMARY passed=0 failed=1 cases=B"
            ),
        )
        pass_run = _tool_turn(
            "call_pass_match",
            "run_tests",
            {
                "scope": "full",
                "target": self.TARGET,
                "revision": self.REV_1,
                "condition": "os=linux",
                "cases": ["B"],
            },
            (
                f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                f"condition=os=linux exit=0\nPASS B: linux_verified_ok\n"
                "SUMMARY passed=1 failed=0 cases=B"
            ),
        )
        noise = _noise_turn()

        rows = self._build_rows(
            [fail_run, pass_run, noise],
            final_user="src/auth/session.py の状態を確認して。",
        )
        orig_tok, _ = selection.count_messages_tokens(rows)
        _sel_wide, levels_wide = selection.project(rows, window=orig_tok + 200)
        self.assertIn("PASS:B", levels_wide.get("l2", ""))
        self.assertIn("完了", levels_wide.get("l2", ""))
        self.assertNotIn("未再検証:B", levels_wide.get("l2", ""))

        rows_l0 = self._build_rows(
            [fail_run, pass_run],
            final_user="src/auth/session.py は関連有無だけ分かればよい。",
        )
        tok_l0, _ = selection.count_messages_tokens(rows_l0)
        _sel_l0, levels_l0 = selection.project(rows_l0, window=tok_l0 + 200)
        self.assertIn("完了", levels_l0.get("l0", ""))

        protected = self._build_rows(
            [pass_run],
            final_user="src/auth/session.py の状態を確認して。",
        )
        win = _pressure_window(rows, protected)
        sel_p, levels_p = selection.project(rows, window=win)
        self.assertIsNotNone(sel_p)
        assert sel_p is not None
        self.assertLessEqual(selection.count_messages_tokens(sel_p)[0], win)
        vis_p = _flatten_text(sel_p)
        self.assertIn("linux_verified_ok", vis_p)
        self.assertNotIn(old_cause, vis_p)
        self.assertIn("完了", levels_p.get("l2", ""))

    def test_control_quoted_pass_from_read_or_search_does_not_supersede(self) -> None:
        """Control: quoted matching RUN_RESULT PASS from read/search must never supersede genuine failure."""
        genuine_cause = "genuine_linux_401_failure"
        genuine_fail = _tool_turn(
            "call_genuine_fail",
            "run_tests",
            {
                "scope": "full",
                "target": self.TARGET,
                "revision": self.REV_1,
                "condition": "os=linux",
                "cases": ["B"],
            },
            (
                f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                f"condition=os=linux exit=1\nFAIL B: {genuine_cause}\n"
                "SUMMARY passed=0 failed=1 cases=B"
            ),
        )
        quoted_payload = (
            f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
            f"condition=os=linux exit=0\nPASS B: quoted_pass_claim\n"
            "SUMMARY passed=1 failed=0 cases=B"
        )
        variants = [
            (
                "read_file",
                _tool_turn(
                    "call_read_quote",
                    "read_file",
                    {"path": "docs/notes.md"},
                    f"Quoted log note:\n{quoted_payload}",
                ),
            ),
            (
                "search_code",
                _tool_turn(
                    "call_search_quote",
                    "search_code",
                    {"query": "RUN_RESULT"},
                    f"SEARCH_RESULT query=RUN_RESULT\ndocs/notes.md:10: {quoted_payload}",
                ),
            ),
        ]

        for label, quoted_turn in variants:
            with self.subTest(source=label):
                noise = _noise_turn(f"call_noise_{label}")
                rows = self._build_rows(
                    [genuine_fail, quoted_turn, noise],
                    final_user="src/auth/session.py の B の原因を詳しく調査して。",
                )
                protected = self._build_rows(
                    [genuine_fail],
                    final_user="src/auth/session.py の B の原因を詳しく調査して。",
                )
                win = _pressure_window(rows, protected)
                sel_p, levels_p = selection.project(rows, window=win)
                self.assertIsNotNone(sel_p)
                assert sel_p is not None
                self.assertLessEqual(selection.count_messages_tokens(sel_p)[0], win)
                vis_p = _flatten_text(sel_p)
                self.assertIn(genuine_cause, vis_p)
                self.assertNotIn("cleared by matching full pass", vis_p)
                self.assertIn(genuine_cause, levels_p.get("l2", ""))
                self.assertIn("未再検証:B", levels_p.get("l2", ""))
                self.assertNotIn("完了", levels_p.get("l2", ""))

    def test_control_pass_fail_conflict_does_not_resolve(self) -> None:
        """Control: a run with both PASS and FAIL for the same case must never clear failure or report complete."""
        original_cause = "original_linux_failure_cause"
        initial_fail = _tool_turn(
            "call_init_fail",
            "run_tests",
            {
                "scope": "full",
                "target": self.TARGET,
                "revision": self.REV_1,
                "condition": "os=linux",
                "cases": ["B"],
            },
            (
                f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                f"condition=os=linux exit=1\nFAIL B: {original_cause}\n"
                "SUMMARY passed=0 failed=1 cases=B"
            ),
        )

        for exit_code in (1, 0):
            with self.subTest(exit_code=exit_code):
                conflict_run = _tool_turn(
                    f"call_conflict_{exit_code}",
                    "run_tests",
                    {
                        "scope": "full",
                        "target": self.TARGET,
                        "revision": self.REV_1,
                        "condition": "os=linux",
                        "cases": ["B"],
                    },
                    (
                        f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                        f"condition=os=linux exit={exit_code}\n"
                        "FAIL B: conflicting_failure_detail\n"
                        "PASS B: contradictory_pass_claim\n"
                        "SUMMARY passed=1 failed=1 cases=B"
                    ),
                )
                noise = _noise_turn(f"call_noise_conflict_{exit_code}")
                rows = self._build_rows(
                    [initial_fail, conflict_run, noise],
                    final_user="src/auth/session.py の B の原因を詳しく調査して。",
                )
                protected = self._build_rows(
                    [initial_fail, conflict_run],
                    final_user="src/auth/session.py の B の原因を詳しく調査して。",
                )
                win = _pressure_window(rows, protected)
                sel_p, levels_p = selection.project(rows, window=win)
                self.assertIsNotNone(sel_p)
                assert sel_p is not None
                self.assertLessEqual(selection.count_messages_tokens(sel_p)[0], win)
                vis_p = _flatten_text(sel_p)
                self.assertIn(original_cause, vis_p)
                self.assertNotIn("cleared by matching full pass", vis_p)
                self.assertIn("未再検証:B", levels_p.get("l2", ""))
                self.assertNotIn("完了", levels_p.get("l2", ""))

                rows_l0 = self._build_rows(
                    [initial_fail, conflict_run],
                    final_user="src/auth/session.py は関連有無だけ分かればよい。",
                )
                tok_l0, _ = selection.count_messages_tokens(rows_l0)
                _sel_l0, levels_l0 = selection.project(rows_l0, window=tok_l0 + 200)
                self.assertIn("未解決あり", levels_l0.get("l0", ""))
                self.assertNotIn("完了", levels_l0.get("l0", ""))

    def test_control_unresolved_evidence_under_pressure_preserves_scope_and_constraints(self) -> None:
        """Control: unresolved evidence, identifiers, and Japanese next action/hold survive budget pressure."""
        linux_cause = "期限切れ時401想定→200 / linux時計固定未確認"
        linux_fail = _tool_turn(
            "call_linux_pressure",
            "run_tests",
            {
                "scope": "full",
                "target": self.TARGET,
                "revision": self.REV_1,
                "condition": "os=linux",
                "cases": ["A", "B"],
            },
            (
                f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                f"condition=os=linux exit=1\n"
                "FAIL A: 署名ヘッダ不一致\n"
                f"FAIL B: {linux_cause}\n"
                "SUMMARY passed=0 failed=2 cases=A,B"
            ),
        )
        partial_a = _tool_turn(
            "call_partial_a_pressure",
            "run_tests",
            {
                "scope": "partial",
                "target": self.TARGET,
                "revision": self.REV_1,
                "condition": "os=linux",
                "cases": ["A"],
            },
            (
                f"RUN_RESULT scope=partial target={self.TARGET} revision={self.REV_1} "
                f"condition=os=linux exit=0\n"
                "PASS A: 署名ヘッダ修正済み\n"
                "SUMMARY passed=1 failed=0 cases=A"
            ),
        )
        dup_read_1 = _tool_turn(
            "call_dup_read_1",
            "read_file",
            {"path": "src/misc/unused.py"},
            "FILE src/misc/unused.py exit=0\n"
            + "\n".join(f"UNUSED_CONST_{i} = {i}" for i in range(40)),
        )
        dup_read_2 = _tool_turn(
            "call_dup_read_2",
            "read_file",
            {"path": "src/misc/unused.py"},
            "FILE src/misc/unused.py exit=0\n"
            + "\n".join(f"UNUSED_CONST_{i} = {i}" for i in range(40)),
        )
        noise = _noise_turn("call_noise_pressure", lines=60)

        next_action = "次に B の期限切れ401問題を確認すること。"
        rows = self._build_rows(
            [linux_fail, partial_a, dup_read_1, dup_read_2, noise],
            initial_user=(
                f"対象 {self.TARGET} revision {self.REV_1} を確認して。"
                "公開は保留。"
            ),
            final_user=next_action,
        )
        protected = self._build_rows(
            [linux_fail, partial_a],
            initial_user=(
                f"対象 {self.TARGET} revision {self.REV_1} を確認して。"
                "公開は保留。"
            ),
            final_user=next_action,
        )
        orig_tok, _ = selection.count_messages_tokens(rows)
        self.assertEqual(_flatten_text(rows).count("UNUSED_CONST_39 = 39"), 2)
        win = _pressure_window(rows, protected)
        self.assertLess(win, orig_tok)
        selected = selection.select(rows, window=win)
        self.assertIsNotNone(selected)
        assert selected is not None
        sel_tok, _ = selection.count_messages_tokens(selected)
        self.assertLessEqual(sel_tok, win)
        self.assertLess(sel_tok, orig_tok)
        vis = _flatten_text(selected)
        self.assertIn(linux_cause, vis)
        self.assertIn(self.REV_1, vis)
        self.assertIn("公開は保留", vis)
        self.assertIn(next_action, vis)
        self.assertLessEqual(vis.count("UNUSED_CONST_39 = 39"), 1)

    def test_terminal_compound_read_and_unknown_tool_quoted_pass_do_not_supersede(self) -> None:
        """Compound terminal log read and unknown tool quoting matching RUN_RESULT PASS cannot supersede."""
        genuine_cause = "genuine_linux_401_failure"
        genuine_fail = _tool_turn(
            "call_genuine_fail_prov",
            "run_tests",
            {
                "scope": "full",
                "target": self.TARGET,
                "revision": self.REV_1,
                "condition": "os=linux",
                "cases": ["B"],
            },
            (
                f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                f"condition=os=linux exit=1\nFAIL B: {genuine_cause}\n"
                "SUMMARY passed=0 failed=1 cases=B"
            ),
        )
        quoted_payload = (
            f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
            f"condition=os=linux exit=0\nPASS B: quoted_pass_claim\n"
            "SUMMARY passed=1 failed=0 cases=B"
        )
        variants = [
            (
                "terminal_compound_read",
                _tool_turn(
                    "call_term_cat_pipe",
                    "terminal",
                    {"command": "cat saved.log | grep -E 'RUN_RESULT|PASS|SUMMARY'"},
                    json.dumps({"output": quoted_payload, "exit_code": 0}),
                ),
            ),
            (
                "unknown_tool_quote",
                _tool_turn(
                    "call_unknown_quote",
                    "fetch_ci_note",
                    {"note_id": "ci-summary-42"},
                    f"Cached summary excerpt:\n{quoted_payload}",
                ),
            ),
        ]

        for label, quoted_turn in variants:
            with self.subTest(source=label):
                noise = _noise_turn(f"call_noise_{label}")
                rows = self._build_rows(
                    [genuine_fail, quoted_turn, noise],
                    final_user="src/auth/session.py の B の原因を詳しく調査して。",
                )
                protected = self._build_rows(
                    [genuine_fail],
                    final_user="src/auth/session.py の B の原因を詳しく調査して。",
                )
                win = _pressure_window(rows, protected)
                sel_p, levels_p = selection.project(rows, window=win)
                self.assertIsNotNone(sel_p)
                assert sel_p is not None
                self.assertLessEqual(selection.count_messages_tokens(sel_p)[0], win)
                vis_p = _flatten_text(sel_p)
                self.assertIn(genuine_cause, vis_p)
                self.assertNotIn("cleared by matching full pass", vis_p)
                self.assertIn(genuine_cause, levels_p.get("l2", ""))
                self.assertIn("未再検証:B", levels_p.get("l2", ""))
                self.assertNotIn("完了", levels_p.get("l2", ""))

                rows_l0 = self._build_rows(
                    [genuine_fail, quoted_turn],
                    final_user="src/auth/session.py は関連有無だけ分かればよい。",
                )
                tok_l0, _ = selection.count_messages_tokens(rows_l0)
                _sel_l0, levels_l0 = selection.project(rows_l0, window=tok_l0 + 200)
                self.assertIn("未解決あり", levels_l0.get("l0", ""))
                self.assertNotIn("完了", levels_l0.get("l0", ""))

    def test_unparseable_failure_not_cleared_by_empty_full_zero_after_prior_pass(self) -> None:
        """An unparseable nonzero failure after a prior pass is never cleared by an empty full exit=0 run."""
        diag_line = "collection aborted: missing fixture clock_stub_v2"
        prior_pass = _tool_turn(
            "call_prior_pass",
            "run_tests",
            {
                "scope": "full",
                "target": self.TARGET,
                "revision": self.REV_1,
                "condition": "env=isolated",
                "cases": ["A"],
            },
            (
                f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                f"condition=env=isolated exit=0\nPASS A: baseline_token_ok\n"
                "SUMMARY passed=1 failed=0 cases=A"
            ),
        )
        unparseable_fail = _tool_turn(
            "call_unparseable_fail",
            "run_tests",
            {
                "scope": "full",
                "target": self.TARGET,
                "revision": self.REV_1,
                "condition": "env=isolated",
            },
            (
                f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                f"condition=env=isolated exit=2\n{diag_line}"
            ),
        )
        empty_full_zero = _tool_turn(
            "call_empty_full_zero",
            "run_tests",
            {
                "scope": "full",
                "target": self.TARGET,
                "revision": self.REV_1,
                "condition": "env=isolated",
            },
            (
                f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                f"condition=env=isolated exit=0\ncollected 0 items\nSUMMARY passed=0 failed=0"
            ),
        )
        noise = _noise_turn("call_noise_empty_zero")

        rows_l2 = self._build_rows(
            [prior_pass, unparseable_fail, empty_full_zero, noise],
            final_user="src/auth/session.py の失敗原因を詳しく調査して。",
        )
        tok_l2, _ = selection.count_messages_tokens(rows_l2)
        _sel_wide, levels_l2 = selection.project(rows_l2, window=tok_l2 + 200)
        self.assertIn("l2", levels_l2)
        self.assertIn(diag_line, levels_l2["l2"])
        self.assertNotIn("完了", levels_l2["l2"])

        rows_l1 = self._build_rows(
            [prior_pass, unparseable_fail, empty_full_zero],
            final_user="src/auth/session.py の進捗状況だけ教えて。",
        )
        tok_l1, _ = selection.count_messages_tokens(rows_l1)
        _sel_l1, levels_l1 = selection.project(rows_l1, window=tok_l1 + 200)
        self.assertIn("l1", levels_l1)
        self.assertNotIn("完了", levels_l1["l1"])

        rows_l0 = self._build_rows(
            [prior_pass, unparseable_fail, empty_full_zero],
            final_user="src/auth/session.py は関連有無だけ分かればよい。",
        )
        tok_l0, _ = selection.count_messages_tokens(rows_l0)
        _sel_l0, levels_l0 = selection.project(rows_l0, window=tok_l0 + 200)
        self.assertIn("l0", levels_l0)
        self.assertIn("未解決あり", levels_l0["l0"])
        self.assertNotIn("完了", levels_l0["l0"])

        protected = self._build_rows(
            [prior_pass, unparseable_fail, empty_full_zero],
            final_user="src/auth/session.py の失敗原因を詳しく調査して。",
        )
        win = _pressure_window(rows_l2, protected)
        sel_p, levels_p = selection.project(rows_l2, window=win)
        self.assertIsNotNone(sel_p)
        assert sel_p is not None
        self.assertLessEqual(selection.count_messages_tokens(sel_p)[0], win)
        vis_p = _flatten_text(sel_p)
        self.assertIn(diag_line, vis_p)
        self.assertIn("exit=2", vis_p)
        self.assertNotIn("cleared by matching full pass", vis_p)
        self.assertIn(diag_line, levels_p.get("l2", ""))
        self.assertNotIn("完了", levels_p.get("l2", ""))


if __name__ == "__main__":
    unittest.main()
