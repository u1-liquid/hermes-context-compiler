"""Offline regression tests for prefix-cache reuse invariants."""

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


def _build_multi_topic_rows(
    final_user_prompt: str,
    *,
    filler_assistant: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "あなたは複数タスクを管理するエージェント。制約と未解決の根拠を保持する。",
        },
        {
            "role": "user",
            "content": "認証と課金の2件を順に確認する。認証の公開は保留。",
        },
        *_tool_turn(
            "call_auth_full",
            "run_tests",
            {
                "target": "src/auth/session.py",
                "revision": "aaaa1111bbbb2222cccc3333dddd4444eeee5555",
                "condition": "env=isolated tz=UTC",
                "scope": "full",
                "cases": ["A", "B"],
            },
            (
                "RUN_RESULT scope=full target=src/auth/session.py "
                "revision=aaaa1111bbbb2222cccc3333dddd4444eeee5555 "
                "condition=env=isolated tz=UTC exit=1\n"
                "FAIL A: 署名検証のヘッダ不一致\n"
                "FAIL B: 期限切れ時401想定→200 / 時計の固定が原因かは未確認\n"
                "DETAIL_TRACE_LINE_01: monotonic_clock offset=0ms expected_status=401 actual_status=200\n"
                "DETAIL_TRACE_LINE_02: token_exp=1700000000 now=1700000300 skew_window=60\n"
                "SUMMARY passed=0 failed=2 cases=A,B"
            ),
            assistant_text="認証モジュールの全件テストを実行する。",
        ),
        *_tool_turn(
            "call_auth_partial",
            "run_tests",
            {
                "target": "src/auth/session.py",
                "revision": "aaaa1111bbbb2222cccc3333dddd4444eeee5555",
                "condition": "env=isolated tz=UTC",
                "scope": "partial",
                "cases": ["A"],
            },
            (
                "RUN_RESULT scope=partial target=src/auth/session.py "
                "revision=aaaa1111bbbb2222cccc3333dddd4444eeee5555 "
                "condition=env=isolated tz=UTC exit=0\n"
                "PASS A: 署名検証通過\n"
                "SUMMARY passed=1 failed=0 cases=A"
            ),
            assistant_text="Aのみ再実行する。",
        ),
        *_tool_turn(
            "call_billing_full",
            "run_tests",
            {
                "target": "src/billing/ledger.py",
                "revision": "9999888877776666555544443333222211110000",
                "condition": "currency=JPY",
                "scope": "full",
                "cases": ["C", "D"],
            },
            (
                "RUN_RESULT scope=full target=src/billing/ledger.py "
                "revision=9999888877776666555544443333222211110000 "
                "condition=currency=JPY exit=1\n"
                "FAIL C: 端数切り捨ての不一致\n"
                "FAIL D: 割引適用順序の逆転 / クーポン併用時の税計算が未確認\n"
                "BILLING_TRACE_01: subtotal=1000 discount=150 tax_rate=0.10 expected=935 actual=950\n"
                "BILLING_TRACE_02: coupon_code=SYNTH_CPN_01 stack_order=tax_before_discount\n"
                "SUMMARY passed=0 failed=2 cases=C,D"
            ),
            assistant_text="課金モジュールの調査も行う。",
        ),
        *_tool_turn(
            "call_billing_partial",
            "run_tests",
            {
                "target": "src/billing/ledger.py",
                "revision": "9999888877776666555544443333222211110000",
                "condition": "currency=JPY",
                "scope": "partial",
                "cases": ["C"],
            },
            (
                "RUN_RESULT scope=partial target=src/billing/ledger.py "
                "revision=9999888877776666555544443333222211110000 "
                "condition=currency=JPY exit=0\n"
                "PASS C: 端数切り捨て修正済み\n"
                "SUMMARY passed=1 failed=0 cases=C"
            ),
            assistant_text="課金のCだけ再実行した。",
        ),
    ]
    if filler_assistant is not None:
        rows.append(copy.deepcopy(filler_assistant))
    rows.append({"role": "user", "content": final_user_prompt})
    return rows


class TestPrefixReuse(unittest.TestCase):
    TARGET = "src/auth/session.py"
    REV_1 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"

    def _assert_valid_tool_pairs(self, rows: list[dict[str, Any]]) -> None:
        i = 0
        while i < len(rows):
            row = rows[i]
            role = row.get("role")
            self.assertIn(role, ("system", "user", "assistant", "tool"))
            tool_calls = row.get("tool_calls")
            if role == "assistant" and isinstance(tool_calls, list) and tool_calls:
                expected_ids = [tc["id"] for tc in tool_calls]
                found_ids: list[str] = []
                j = i + 1
                while j < len(rows) and rows[j].get("role") == "tool":
                    found_ids.append(rows[j].get("tool_call_id"))
                    j += 1
                self.assertEqual(found_ids, expected_ids)
                i = j
            else:
                self.assertNotEqual(role, "tool", "orphan tool message in projected output")
                i += 1

    def _assert_role_subsequence(
        self,
        original: list[dict[str, Any]],
        selected: list[dict[str, Any]],
    ) -> None:
        orig_roles = [r["role"] for r in original]
        sel_roles = [r["role"] for r in selected]
        it = iter(orig_roles)
        for role in sel_roles:
            self.assertTrue(
                any(orig_role == role for orig_role in it),
                f"role order violated at {role}",
            )

    def test_three_turn_dropped_billing_neutral_suffix_then_refocus_recovers_evidence(self) -> None:
        """Dropped billing -> neutral suffix (reused) -> refocus billing must recover evidence or fall back safely."""
        filler_assistant = {
            "role": "assistant",
            "content": "作業ログを順番に整理しています。" + (" 確認メモを記録しました。" * 20),
        }
        rows_turn1 = _build_multi_topic_rows(
            "認証 src/auth/session.py の B の時計固定の原因調査に集中して。",
            filler_assistant=filler_assistant,
        )
        neutral_suffix = [
            {"role": "assistant", "content": "時計固定の候補箇所を確認しました。"},
            {"role": "user", "content": "了解。時計固定の調査を続けてください。"},
        ]
        refocus_suffix = [
            {"role": "assistant", "content": "認証の時計固定を確認した。"},
            {
                "role": "user",
                "content": "次に src/billing/ledger.py の D の割引適用順序の失敗原因を詳しく調査して。",
            },
        ]

        auth_only = [rows_turn1[i] for i in (0, 1, 2, 3, 4, 5, 11)]
        auth_tok, _ = selection.count_messages_tokens(auth_only)
        suffix2_tok, _ = selection.count_messages_tokens(neutral_suffix)
        filler_tok, _ = selection.count_messages_tokens([filler_assistant])
        orig_tok_1, _ = selection.count_messages_tokens(rows_turn1)

        # Tight enough to drop unrelated billing and filler on Turn 1, while leaving
        # exact room for the neutral Turn 2 suffix under the same window.
        window_1_2 = auth_tok + suffix2_tok + 20
        self.assertLess(window_1_2, auth_tok + filler_tok)
        self.assertLess(window_1_2, orig_tok_1)

        rows_turn2 = copy.deepcopy(rows_turn1) + copy.deepcopy(neutral_suffix)
        rows_turn3 = copy.deepcopy(rows_turn2) + copy.deepcopy(refocus_suffix)
        orig_tok_3, _ = selection.count_messages_tokens(rows_turn3)

        for label, window3 in (
            ("sufficient_full_window", orig_tok_3 + 100),
            ("sufficient_pressured_window", orig_tok_3 - 20),
        ):
            with self.subTest(turn3_window=label):
                cache = selection.ProjectionCache()
                scope_key = f"s_refocus_3turn_{label}"

                # Turn 1: prove reduction under pressure drops unrelated billing while keeping auth evidence.
                frozen1 = copy.deepcopy(rows_turn1)
                sel1, _levels1 = selection.project(
                    rows_turn1, window=window_1_2, cache=cache, scope_key=scope_key
                )
                self.assertEqual(rows_turn1, frozen1)
                self.assertIsNotNone(sel1)
                assert sel1 is not None
                sel1_tok, _ = selection.count_messages_tokens(sel1)
                self.assertLessEqual(sel1_tok, window_1_2)
                self.assertLess(sel1_tok, orig_tok_1)
                self._assert_valid_tool_pairs(sel1)
                self._assert_role_subsequence(rows_turn1, sel1)
                vis1 = _flatten_text(sel1)
                self.assertNotIn("src/billing/ledger.py", vis1)
                self.assertNotIn("クーポン併用時の税計算が未確認", vis1)
                self.assertNotIn("BILLING_TRACE_01", vis1)
                self.assertIn("期限切れ時401想定→200", vis1)
                self.assertIn("認証の公開は保留", vis1)

                # Turn 2: neutral suffix reuses the cached reduced prefix cleanly.
                frozen2 = copy.deepcopy(rows_turn2)
                sel2, _levels2 = selection.project(
                    rows_turn2, window=window_1_2, cache=cache, scope_key=scope_key
                )
                self.assertEqual(rows_turn2, frozen2)
                self.assertIsNotNone(sel2)
                assert sel2 is not None
                self.assertLessEqual(selection.count_messages_tokens(sel2)[0], window_1_2)
                self._assert_valid_tool_pairs(sel2)
                self._assert_role_subsequence(rows_turn2, sel2)
                self.assertEqual(sel2[: len(sel1)], sel1)
                self.assertEqual(sel2[len(sel1) :], neutral_suffix)

                # Turn 3: refocusing on billing with sufficient window must recover original
                # billing evidence (or fall back safely to None pass-through).
                frozen3 = copy.deepcopy(rows_turn3)
                sel3, levels3 = selection.project(
                    rows_turn3, window=window3, cache=cache, scope_key=scope_key
                )
                self.assertEqual(rows_turn3, frozen3)
                if sel3 is not None:
                    self.assertLessEqual(selection.count_messages_tokens(sel3)[0], window3)
                    self._assert_valid_tool_pairs(sel3)
                    self._assert_role_subsequence(rows_turn3, sel3)

                eff3 = rows_turn3 if sel3 is None else sel3
                vis3 = _flatten_text(eff3)
                self.assertIn("src/billing/ledger.py", vis3)
                self.assertIn("割引適用順序の逆転", vis3)
                self.assertIn("クーポン併用時の税計算が未確認", vis3)
                self.assertIn("BILLING_TRACE_01", vis3)
                self.assertIn("認証の公開は保留", vis3)
                if levels3:
                    self.assertNotIn("完了", levels3.get("l2", ""))

    def test_small_suffix_genuine_failure_after_completion_persists_unresolved_state_and_cause(
        self,
    ) -> None:
        """A small suffix introducing a genuine failure after completion must not keep stale completed state."""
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
                "condition=os=linux exit=1\n"
                "FAIL B: initial_clock_skew_401\n"
                "SUMMARY passed=0 failed=1 cases=B"
            ),
        )
        matching_pass = _tool_turn(
            "call_match_pass",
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
                "condition=os=linux exit=0\n"
                "PASS B: initial_clock_skew_fixed\n"
                "SUMMARY passed=1 failed=0 cases=B"
            ),
        )
        noise = _noise_turn("call_noise_post_complete", lines=55)

        rows_turn1: list[dict[str, Any]] = [
            {"role": "system", "content": "未解決の根拠と制約を正確に保持すること。"},
            {"role": "user", "content": f"{self.TARGET} のテスト結果を確認して。公開は保留。"},
            *initial_fail,
            *matching_pass,
            *noise,
            {"role": "user", "content": f"{self.TARGET} の状態を確認して。"},
        ]
        protected_1: list[dict[str, Any]] = [
            rows_turn1[0],
            rows_turn1[1],
            *matching_pass,
            rows_turn1[-1],
        ]

        variants = (
            (
                "parsed_case_failure",
                "post_completion_token_replay_401",
                "未再検証:B",
                _tool_turn(
                    "call_post_complete_case_fail",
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
                        "condition=os=linux exit=1\n"
                        "FAIL B: post_completion_token_replay_401\n"
                        "SUMMARY passed=0 failed=1 cases=B"
                    ),
                ),
            ),
            (
                "unparseable_nonzero_failure",
                "collection aborted: post_complete_fixture_missing",
                "未解決実行",
                _tool_turn(
                    "call_post_complete_crash",
                    "run_tests",
                    {
                        "scope": "full",
                        "target": self.TARGET,
                        "revision": self.REV_1,
                        "condition": "os=linux",
                    },
                    (
                        f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                        "condition=os=linux exit=2\n"
                        "collection aborted: post_complete_fixture_missing"
                    ),
                ),
            ),
        )

        neutral_turn3_suffix = [
            {"role": "assistant", "content": "新しい失敗の再現手順を整理した。"},
            {"role": "user", "content": "了解。引き続き確認して。"},
        ]
        orig_tok_1, _ = selection.count_messages_tokens(rows_turn1)
        prot_tok_1, _ = selection.count_messages_tokens(protected_1)
        suffix3_tok, _ = selection.count_messages_tokens(neutral_turn3_suffix)

        for label, expected_cause, expected_state_marker, new_fail_turn in variants:
            with self.subTest(failure_kind=label):
                suffix2 = new_fail_turn + [
                    {
                        "role": "user",
                        "content": f"{self.TARGET} の新しい失敗原因を詳しく調査して。",
                    }
                ]
                suffix2_tok, _ = selection.count_messages_tokens(suffix2)
                window = prot_tok_1 + suffix2_tok + suffix3_tok + 160
                self.assertLess(window, orig_tok_1)

                cache = selection.ProjectionCache()
                scope_key = f"s_post_complete_{label}"

                # Turn 1: reduced completed state cached under pressure.
                frozen1 = copy.deepcopy(rows_turn1)
                sel1, levels1 = selection.project(
                    rows_turn1, window=window, cache=cache, scope_key=scope_key
                )
                self.assertEqual(rows_turn1, frozen1)
                self.assertIsNotNone(sel1)
                assert sel1 is not None
                self.assertLessEqual(selection.count_messages_tokens(sel1)[0], window)
                self._assert_valid_tool_pairs(sel1)
                self.assertIn("完了", levels1.get("l2", ""))
                self.assertNotIn("未再検証", levels1.get("l2", ""))

                # Turn 2: small suffix introduces a new genuine failure after completion.
                rows_turn2 = copy.deepcopy(rows_turn1) + copy.deepcopy(suffix2)
                frozen2 = copy.deepcopy(rows_turn2)
                sel2, levels2 = selection.project(
                    rows_turn2, window=window, cache=cache, scope_key=scope_key
                )
                self.assertEqual(rows_turn2, frozen2)
                if sel2 is not None:
                    self.assertLessEqual(selection.count_messages_tokens(sel2)[0], window)
                    self._assert_valid_tool_pairs(sel2)
                    self._assert_role_subsequence(rows_turn2, sel2)
                eff2 = rows_turn2 if sel2 is None else sel2
                vis2 = _flatten_text(eff2)
                self.assertIn(expected_cause, vis2)
                self.assertIn("公開は保留", vis2)
                self.assertIn("l2", levels2)
                self.assertIn(expected_state_marker, levels2["l2"])
                self.assertIn(expected_cause, levels2["l2"])
                self.assertNotIn("完了", levels2["l2"])

                # Turn 3: subsequent neutral turn must persist the unresolved state and cause.
                rows_turn3 = copy.deepcopy(rows_turn2) + copy.deepcopy(neutral_turn3_suffix)
                frozen3 = copy.deepcopy(rows_turn3)
                sel3, levels3 = selection.project(
                    rows_turn3, window=window, cache=cache, scope_key=scope_key
                )
                self.assertEqual(rows_turn3, frozen3)
                if sel3 is not None:
                    self.assertLessEqual(selection.count_messages_tokens(sel3)[0], window)
                    self._assert_valid_tool_pairs(sel3)
                    self._assert_role_subsequence(rows_turn3, sel3)
                eff3 = rows_turn3 if sel3 is None else sel3
                vis3 = _flatten_text(eff3)
                self.assertIn(expected_cause, vis3)
                self.assertIn("公開は保留", vis3)
                self.assertIn("l2", levels3)
                self.assertIn(expected_state_marker, levels3["l2"])
                self.assertIn(expected_cause, levels3["l2"])
                self.assertNotIn("完了", levels3["l2"])

    def test_orphan_or_mismatched_tool_suffix_never_returns_invalid_projected_pair(self) -> None:
        """A malformed tool suffix appended after a cached reduced prefix must not return an invalid pair."""
        auth_fail = _tool_turn(
            "call_auth_valid_fail",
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
                "condition=os=linux exit=1\n"
                "FAIL B: 期限切れ時401想定→200\n"
                "SUMMARY passed=0 failed=1 cases=B"
            ),
        )
        noise = _noise_turn("call_noise_orphan", lines=55)
        rows_turn1: list[dict[str, Any]] = [
            {"role": "system", "content": "制約と根拠を保持すること。"},
            {"role": "user", "content": f"{self.TARGET} の失敗を確認して。公開は保留。"},
            *auth_fail,
            *noise,
            {"role": "user", "content": "失敗原因を確認して。"},
        ]
        protected_1: list[dict[str, Any]] = [
            rows_turn1[0],
            rows_turn1[1],
            *auth_fail,
            rows_turn1[-1],
        ]
        orig_tok_1, _ = selection.count_messages_tokens(rows_turn1)
        prot_tok_1, _ = selection.count_messages_tokens(protected_1)
        window = prot_tok_1 + 220
        self.assertLess(window, orig_tok_1)

        malformed_suffixes = (
            (
                "orphan_tool_message",
                [
                    {
                        "role": "tool",
                        "tool_call_id": "call_orphan_suffix_1",
                        "name": "run_shell",
                        "content": "COMMAND echo orphan exit=0\nok",
                    },
                    {"role": "user", "content": "次の手順を教えて。"},
                ],
            ),
            (
                "mismatched_tool_call_id",
                [
                    {
                        "role": "assistant",
                        "content": "追加チェックを実行する。",
                        "tool_calls": [
                            {
                                "id": "call_expected_suffix_2",
                                "type": "function",
                                "function": {
                                    "name": "run_shell",
                                    "arguments": '{"cmd":"check"}',
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_wrong_suffix_2",
                        "name": "run_shell",
                        "content": "COMMAND check exit=0\nok",
                    },
                    {"role": "user", "content": "次の手順を教えて。"},
                ],
            ),
        )

        for label, bad_suffix in malformed_suffixes:
            with self.subTest(malformed=label):
                cache = selection.ProjectionCache()
                scope_key = f"s_orphan_{label}"

                # Turn 1: valid reduced prefix enters the cache.
                frozen1 = copy.deepcopy(rows_turn1)
                sel1, _levels1 = selection.project(
                    rows_turn1, window=window, cache=cache, scope_key=scope_key
                )
                self.assertEqual(rows_turn1, frozen1)
                self.assertIsNotNone(sel1)
                assert sel1 is not None
                self.assertLessEqual(selection.count_messages_tokens(sel1)[0], window)
                self._assert_valid_tool_pairs(sel1)

                # Turn 2: malformed tool suffix must fail closed to (None, {}), never emitting invalid pairs.
                rows_turn2 = copy.deepcopy(rows_turn1) + copy.deepcopy(bad_suffix)
                frozen2 = copy.deepcopy(rows_turn2)
                sel2, levels2 = selection.project(
                    rows_turn2, window=window, cache=cache, scope_key=scope_key
                )
                self.assertEqual(rows_turn2, frozen2)
                self.assertIsNone(sel2)
                self.assertEqual(levels2, {})

                # Repeat call via select() confirms no invalid projection was cached.
                sel2_repeat = selection.select(
                    rows_turn2, window=window, cache=cache, scope_key=scope_key
                )
                self.assertIsNone(sel2_repeat)

    def test_cached_completed_prefix_with_fitting_short_failure_suffix_updates_unresolved_state(
        self,
    ) -> None:
        """A reduced cached completed prefix + fitting short failure suffix without refocus must surface the new failure."""
        matching_pass = _tool_turn(
            "call_match_pass_clean",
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
                "condition=os=linux exit=0\n"
                "PASS B: initial_clock_skew_fixed\n"
                "SUMMARY passed=1 failed=0 cases=B"
            ),
        )
        noise = _noise_turn("call_noise_clean_complete", lines=65)
        rows_turn1: list[dict[str, Any]] = [
            {"role": "system", "content": "未解決の根拠と制約を正確に保持すること。"},
            {"role": "user", "content": f"{self.TARGET} のテスト結果を確認して。公開は保留。"},
            *matching_pass,
            *noise,
            {"role": "user", "content": f"{self.TARGET} の状態を確認して。"},
        ]
        protected_1: list[dict[str, Any]] = [
            rows_turn1[0],
            rows_turn1[1],
            *matching_pass,
            rows_turn1[-1],
        ]

        variants = (
            (
                "parsed_case_failure",
                "post_completion_token_replay_401",
                "未再検証:B",
                _tool_turn(
                    "call_clean_post_complete_case_fail",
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
                        "condition=os=linux exit=1\n"
                        "FAIL B: post_completion_token_replay_401\n"
                        "SUMMARY passed=0 failed=1 cases=B"
                    ),
                ),
            ),
            (
                "unparseable_nonzero_failure",
                "collection aborted: post_complete_fixture_missing",
                "未解決実行",
                _tool_turn(
                    "call_clean_post_complete_crash",
                    "run_tests",
                    {
                        "scope": "full",
                        "target": self.TARGET,
                        "revision": self.REV_1,
                        "condition": "os=linux",
                    },
                    (
                        f"RUN_RESULT scope=full target={self.TARGET} revision={self.REV_1} "
                        "condition=os=linux exit=2\n"
                        "collection aborted: post_complete_fixture_missing"
                    ),
                ),
            ),
        )

        neutral_turn3_suffix = [
            {"role": "assistant", "content": "新しい失敗の再現手順を整理した。"},
            {"role": "user", "content": "了解。引き続き確認して。"},
        ]
        orig_tok_1, _ = selection.count_messages_tokens(rows_turn1)
        prot_tok_1, _ = selection.count_messages_tokens(protected_1)
        suffix3_tok, _ = selection.count_messages_tokens(neutral_turn3_suffix)

        for label, expected_cause, expected_state_marker, new_fail_turn in variants:
            with self.subTest(failure_kind=label):
                suffix2 = new_fail_turn + [
                    {"role": "user", "content": "直前の失敗原因を詳しく調査して。"}
                ]
                suffix2_tok, _ = selection.count_messages_tokens(suffix2)
                window = prot_tok_1 + suffix2_tok + suffix3_tok + 120
                self.assertLess(window, orig_tok_1)
                self.assertLess(
                    selection.estimate_tokens_rough(new_fail_turn[1]["content"]),
                    350,
                )
                self.assertNotIn(self.TARGET, suffix2[-1]["content"])

                cache = selection.ProjectionCache()
                scope_key = f"s_clean_post_complete_{label}"

                # Turn 1: real reduced completed prefix cached with only unrelated noise compacted.
                frozen1 = copy.deepcopy(rows_turn1)
                sel1, levels1 = selection.project(
                    rows_turn1, window=window, cache=cache, scope_key=scope_key
                )
                self.assertEqual(rows_turn1, frozen1)
                self.assertIsNotNone(sel1)
                assert sel1 is not None
                sel1_tok, _ = selection.count_messages_tokens(sel1)
                self.assertLessEqual(sel1_tok, window)
                self.assertLess(sel1_tok, orig_tok_1)
                self._assert_valid_tool_pairs(sel1)
                self._assert_role_subsequence(rows_turn1, sel1)
                vis1 = _flatten_text(sel1)
                self.assertNotIn("lint_check_item_000.py", vis1)
                self.assertIn(self.TARGET, vis1)
                self.assertIn("PASS B: initial_clock_skew_fixed", vis1)
                self.assertIn("完了", levels1.get("l2", ""))
                self.assertNotIn("未再検証", levels1.get("l2", ""))
                self.assertNotIn("未解決実行", levels1.get("l2", ""))

                # Precondition: cached prefix + short failure suffix (+ neutral Turn 3) fit window.
                self.assertLessEqual(
                    selection.count_messages_tokens(sel1 + suffix2)[0],
                    window,
                )
                self.assertLessEqual(
                    selection.count_messages_tokens(sel1 + suffix2 + neutral_turn3_suffix)[0],
                    window,
                )

                # Turn 2: fitting short failure suffix without accidental refocus must not keep stale completed state.
                rows_turn2 = copy.deepcopy(rows_turn1) + copy.deepcopy(suffix2)
                frozen2 = copy.deepcopy(rows_turn2)
                sel2, levels2 = selection.project(
                    rows_turn2, window=window, cache=cache, scope_key=scope_key
                )
                self.assertEqual(rows_turn2, frozen2)
                if sel2 is not None:
                    self.assertLessEqual(selection.count_messages_tokens(sel2)[0], window)
                    self._assert_valid_tool_pairs(sel2)
                    self._assert_role_subsequence(rows_turn2, sel2)
                eff2 = rows_turn2 if sel2 is None else sel2
                vis2 = _flatten_text(eff2)
                self.assertIn(expected_cause, vis2)
                self.assertIn("公開は保留", vis2)
                self.assertIn("l2", levels2)
                self.assertIn(expected_state_marker, levels2["l2"])
                self.assertIn(expected_cause, levels2["l2"])
                self.assertNotIn("完了", levels2["l2"])

                # Turn 3: subsequent neutral turn must keep the new unresolved state and cause.
                rows_turn3 = copy.deepcopy(rows_turn2) + copy.deepcopy(neutral_turn3_suffix)
                frozen3 = copy.deepcopy(rows_turn3)
                sel3, levels3 = selection.project(
                    rows_turn3, window=window, cache=cache, scope_key=scope_key
                )
                self.assertEqual(rows_turn3, frozen3)
                if sel3 is not None:
                    self.assertLessEqual(selection.count_messages_tokens(sel3)[0], window)
                    self._assert_valid_tool_pairs(sel3)
                    self._assert_role_subsequence(rows_turn3, sel3)
                eff3 = rows_turn3 if sel3 is None else sel3
                vis3 = _flatten_text(eff3)
                self.assertIn(expected_cause, vis3)
                self.assertIn("公開は保留", vis3)
                self.assertIn("l2", levels3)
                self.assertIn(expected_state_marker, levels3["l2"])
                self.assertIn(expected_cause, levels3["l2"])
                self.assertNotIn("完了", levels3["l2"])


if __name__ == "__main__":
    unittest.main()
