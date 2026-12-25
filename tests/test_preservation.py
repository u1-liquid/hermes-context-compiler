"""Behavioral tests for model-only detail levels, preservation, and cache stability."""

from __future__ import annotations

import copy
import json
import unittest
from typing import Any

import selection


def _flatten_text(rows: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for r in rows:
        c = r.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            for block in c:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    parts.append(block["text"])
    return "\n".join(parts)


def _classify_observed_detail(
    rows: list[dict[str, Any]],
    *,
    l2_fact: str,
    l1_fact: str,
    l0_fact: str,
) -> str | None:
    """Classify visible detail purely from distinct visible facts, never internal labels."""
    text = _flatten_text(rows)
    if l2_fact in text:
        return "l2"
    if l1_fact in text:
        return "l1"
    if l0_fact in text:
        return "l0"
    return None


def _build_multi_topic_conversation(
    final_user_prompt: str,
    *,
    billing_condition: str = "currency=JPY",
    billing_fail_d: str = "割引適用順序の逆転 / クーポン併用時の税計算が未確認",
) -> list[dict[str, Any]]:
    """Build a conversation with an auth task (with L2/L1/L0 facts) and a separate billing task."""
    return [
        {
            "role": "system",
            "content": "あなたは複数タスクを管理するエージェント。制約と未解決の根拠を保持する。",
        },
        {
            "role": "user",
            "content": "認証と課金の2件を順に確認する。認証の公開は保留。",
        },
        {
            "role": "assistant",
            "content": "認証モジュールの全件テストを実行する。",
            "tool_calls": [
                {
                    "id": "call_auth_full",
                    "type": "function",
                    "function": {
                        "name": "run_tests",
                        "arguments": json.dumps(
                            {
                                "target": "src/auth/session.py",
                                "revision": "aaaa1111bbbb2222cccc3333dddd4444eeee5555",
                                "condition": "env=isolated tz=UTC",
                                "scope": "full",
                                "cases": ["A", "B"],
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_auth_full",
            "name": "run_tests",
            "content": (
                "RUN_RESULT scope=full target=src/auth/session.py "
                "revision=aaaa1111bbbb2222cccc3333dddd4444eeee5555 "
                "condition=env=isolated tz=UTC exit=1\n"
                "FAIL A: 署名検証のヘッダ不一致\n"
                "FAIL B: 期限切れ時401想定→200 / 時計の固定が原因かは未確認\n"
                "DETAIL_TRACE_LINE_01: monotonic_clock offset=0ms expected_status=401 actual_status=200\n"
                "DETAIL_TRACE_LINE_02: token_exp=1700000000 now=1700000300 skew_window=60\n"
                "SUMMARY passed=0 failed=2 cases=A,B"
            ),
        },
        {
            "role": "assistant",
            "content": "Aのみ再実行する。",
            "tool_calls": [
                {
                    "id": "call_auth_partial",
                    "type": "function",
                    "function": {
                        "name": "run_tests",
                        "arguments": json.dumps(
                            {
                                "target": "src/auth/session.py",
                                "revision": "aaaa1111bbbb2222cccc3333dddd4444eeee5555",
                                "condition": "env=isolated tz=UTC",
                                "scope": "partial",
                                "cases": ["A"],
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_auth_partial",
            "name": "run_tests",
            "content": (
                "RUN_RESULT scope=partial target=src/auth/session.py "
                "revision=aaaa1111bbbb2222cccc3333dddd4444eeee5555 "
                "condition=env=isolated tz=UTC exit=0\n"
                "PASS A: 署名検証通過\n"
                "SUMMARY passed=1 failed=0 cases=A"
            ),
        },
        {
            "role": "assistant",
            "content": "課金モジュールの調査も行う。",
            "tool_calls": [
                {
                    "id": "call_billing_full",
                    "type": "function",
                    "function": {
                        "name": "run_tests",
                        "arguments": json.dumps(
                            {
                                "target": "src/billing/ledger.py",
                                "revision": "9999888877776666555544443333222211110000",
                                "condition": billing_condition,
                                "scope": "full",
                                "cases": ["C", "D"],
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_billing_full",
            "name": "run_tests",
            "content": (
                "RUN_RESULT scope=full target=src/billing/ledger.py "
                "revision=9999888877776666555544443333222211110000 "
                f"condition={billing_condition} exit=1\n"
                "FAIL C: 端数切り捨ての不一致\n"
                f"FAIL D: {billing_fail_d}\n"
                "BILLING_TRACE_01: subtotal=1000 discount=150 tax_rate=0.10 expected=935 actual=950\n"
                "BILLING_TRACE_02: coupon_code=SYNTH_CPN_01 stack_order=tax_before_discount\n"
                "SUMMARY passed=0 failed=2 cases=C,D"
            ),
        },
        {
            "role": "assistant",
            "content": "課金のCだけ再実行した。",
            "tool_calls": [
                {
                    "id": "call_billing_partial",
                    "type": "function",
                    "function": {
                        "name": "run_tests",
                        "arguments": json.dumps(
                            {
                                "target": "src/billing/ledger.py",
                                "revision": "9999888877776666555544443333222211110000",
                                "condition": billing_condition,
                                "scope": "partial",
                                "cases": ["C"],
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_billing_partial",
            "name": "run_tests",
            "content": (
                "RUN_RESULT scope=partial target=src/billing/ledger.py "
                "revision=9999888877776666555544443333222211110000 "
                f"condition={billing_condition} exit=0\n"
                "PASS C: 端数切り捨て修正済み\n"
                "SUMMARY passed=1 failed=0 cases=C"
            ),
        },
        {"role": "user", "content": final_user_prompt},
    ]


class TestPreservation(unittest.TestCase):
    def test_detail_by_need(self) -> None:
        """Vary only relevance and window on a representable billing task: levels == ('l2', 'l1', 'l0', None)."""
        # Observe the representable structured billing task across 4 (relevance, window) regimes,
        # while auth (B evidence + publish hold) stays independently protected when active.
        billing_rev = "9999888877776666555544443333222211110000"
        billing_cond = "os=linux"
        billing_cause = "tax_order_5042"
        l2_fact = "BILLING_TRACE_01: subtotal=1000 discount=150 tax_rate=0.10 expected=935 actual=950"
        l1_fact = f"D[rev={billing_rev},{billing_cond}]:{billing_cause}"
        l0_fact = "src/billing/ledger.py"

        # 1. Active investigation on billing (ample/normal window) -> L2 (original trace intact)
        rows_active = _build_multi_topic_conversation(
            "src/billing/ledger.py の D の割引適用順序の失敗原因を詳しく調査して。",
            billing_condition=billing_cond,
            billing_fail_d=billing_cause,
        )
        orig_active_tok, _ = selection.count_messages_tokens(rows_active)
        sel_l2, emitted_l2 = selection.project(rows_active, window=orig_active_tok - 20)
        eff_l2 = rows_active if sel_l2 is None else sel_l2
        lvl_active = _classify_observed_detail(
            eff_l2, l2_fact=l2_fact, l1_fact=l1_fact, l0_fact=l0_fact
        )
        vis_l2 = _flatten_text(eff_l2)
        self.assertIn(l2_fact, vis_l2)
        self.assertNotIn(l1_fact, vis_l2)
        # Never force-generate all 3 levels when only L2 is needed
        self.assertLessEqual(len(emitted_l2), 1)
        if emitted_l2:
            self.assertEqual(set(emitted_l2.keys()), {"l2"})

        # 2. Related progress check (focus on auth + overall progress of billing, tighter window) -> L1
        rows_related = _build_multi_topic_conversation(
            "認証 src/auth/session.py の B を調査しつつ、課金 src/billing/ledger.py の進捗状況だけ把握したい。",
            billing_condition=billing_cond,
            billing_fail_d=billing_cause,
        )
        # Squeeze enough that lower-priority billing degrades from L2 to compact scoped L1 while auth stays intact
        auth_only_rows = [rows_related[i] for i in (0, 1, 2, 3, 4, 5, 10)]
        auth_tok, _ = selection.count_messages_tokens(auth_only_rows)
        window_l1 = auth_tok + 145
        sel_l1, emitted_l1 = selection.project(rows_related, window=window_l1)
        self.assertIsNotNone(sel_l1)
        assert sel_l1 is not None
        self.assertLessEqual(selection.count_messages_tokens(sel_l1)[0], window_l1)
        lvl_related = _classify_observed_detail(
            sel_l1, l2_fact=l2_fact, l1_fact=l1_fact, l0_fact=l0_fact
        )
        # Compact scoped L1 carries target/revision/condition/cause without original trace
        vis_l1 = _flatten_text(sel_l1)
        self.assertNotIn(l2_fact, vis_l1)
        self.assertIn(l0_fact, vis_l1)
        self.assertIn("未再検証:D", vis_l1)
        self.assertIn(l1_fact, vis_l1)
        self.assertNotIn("完了", vis_l1)
        self.assertIn(l0_fact, emitted_l1.get("l1", ""))
        self.assertIn("未再検証:D", emitted_l1.get("l1", ""))
        self.assertIn(l1_fact, emitted_l1.get("l1", ""))
        self.assertNotIn("完了", emitted_l1.get("l1", ""))
        # Auth B evidence and hold remain protected
        self.assertIn("期限切れ時401想定→200", vis_l1)
        self.assertIn("認証の公開は保留", vis_l1)
        # No duplicated fact
        self.assertEqual(vis_l1.count("期限切れ時401想定→200"), 1)

        # 3. Relevance-only check (focus on auth, tighter window needing only billing relevance) -> L0
        rows_rel_only = _build_multi_topic_conversation(
            "認証 src/auth/session.py の B の期限切れ401問題を調査する。他の作業は関連有無だけ分かればよい。",
            billing_condition=billing_cond,
            billing_fail_d=billing_cause,
        )
        auth_only_rel = [rows_rel_only[i] for i in (0, 1, 2, 3, 4, 5, 10)]
        auth_rel_tok, _ = selection.count_messages_tokens(auth_only_rel)
        window_l0 = auth_rel_tok + 75
        sel_l0, emitted_l0 = selection.project(rows_rel_only, window=window_l0)
        self.assertIsNotNone(sel_l0)
        assert sel_l0 is not None
        self.assertLessEqual(selection.count_messages_tokens(sel_l0)[0], window_l0)
        lvl_rel_only = _classify_observed_detail(
            sel_l0, l2_fact=l2_fact, l1_fact=l1_fact, l0_fact=l0_fact
        )
        vis_l0 = _flatten_text(sel_l0)
        self.assertNotIn("未再検証:D", vis_l0)
        self.assertIn("未解決あり", vis_l0)
        self.assertNotIn("完了", vis_l0)
        self.assertIn("未解決あり", emitted_l0.get("l0", ""))
        self.assertNotIn("完了", emitted_l0.get("l0", ""))
        self.assertIn("期限切れ時401想定→200", vis_l0)
        self.assertIn("認証の公開は保留", vis_l0)

        # 4. Unrelated work (focus strictly on auth B under tight window) -> None for billing
        rows_unrelated = _build_multi_topic_conversation(
            "認証 src/auth/session.py の B の時計固定の原因調査に集中して。",
            billing_condition=billing_cond,
            billing_fail_d=billing_cause,
        )
        auth_only_unrel = [rows_unrelated[i] for i in (0, 1, 2, 3, 4, 5, 10)]
        auth_unrel_tok, _ = selection.count_messages_tokens(auth_only_unrel)
        window_none = auth_unrel_tok + 15
        sel_none, _emitted_none = selection.project(rows_unrelated, window=window_none)
        self.assertIsNotNone(sel_none)
        assert sel_none is not None
        self.assertLessEqual(selection.count_messages_tokens(sel_none)[0], window_none)
        lvl_unrelated = _classify_observed_detail(
            sel_none, l2_fact=l2_fact, l1_fact=l1_fact, l0_fact=l0_fact
        )
        vis_none = _flatten_text(sel_none)
        self.assertIn("期限切れ時401想定→200", vis_none)
        self.assertIn("認証の公開は保留", vis_none)

        levels = (lvl_active, lvl_related, lvl_rel_only, lvl_unrelated)
        self.assertEqual(levels, ("l2", "l1", "l0", None))

        # Widening window back on the same rows restores L2 original trace detail
        wide_window = selection.count_messages_tokens(rows_unrelated)[0] + 100
        sel_wide, _ = selection.project(rows_unrelated, window=wide_window)
        eff_wide = rows_unrelated if sel_wide is None else sel_wide
        self.assertEqual(
            _classify_observed_detail(eff_wide, l2_fact=l2_fact, l1_fact=l1_fact, l0_fact=l0_fact),
            "l2",
        )
        self.assertIn(l2_fact, _flatten_text(eff_wide))

    def test_unrepresentable_related_billing_preserves_original_failure_pair(self) -> None:
        """Original currency=JPY + prose related billing must keep the exact pre-projection failure pair."""
        rows_related = _build_multi_topic_conversation(
            "認証 src/auth/session.py の B を調査しつつ、課金 src/billing/ledger.py の進捗状況だけ把握したい。"
        )
        frozen = copy.deepcopy(rows_related)
        orig_pair = copy.deepcopy(rows_related[6:8])
        auth_only_rows = [rows_related[i] for i in (0, 1, 2, 3, 4, 5, 10)]
        auth_tok, _ = selection.count_messages_tokens(auth_only_rows)
        window_l1 = auth_tok + 145

        sel, emitted = selection.project(rows_related, window=window_l1)
        self.assertEqual(rows_related, frozen)
        eff = rows_related if sel is None else sel
        self.assertTrue(
            any(eff[i : i + 2] == orig_pair for i in range(len(eff) - 1)),
            "Expected adjacent original billing failure call and full result dicts intact.",
        )
        if sel is not None:
            self.assertLessEqual(selection.count_messages_tokens(sel)[0], window_l1)
            self.assertIn("未再検証:D", emitted.get("l1", ""))
            self.assertNotIn("src/billing/ledger.py / PASS:C,D / 完了", emitted.get("l1", ""))
            self.assertNotIn("完了", emitted.get("l1", ""))
            self.assertNotIn("currency=JPY", emitted.get("l1", ""))
        else:
            self.assertEqual(emitted, {})
        vis = _flatten_text(eff)
        self.assertIn("FAIL D: 割引適用順序の逆転 / クーポン併用時の税計算が未確認", vis)
        self.assertNotIn("src/billing/ledger.py / PASS:C,D / 完了", vis)
        self.assertNotIn("完了", vis)
        self.assertIn("期限切れ時401想定→200", vis)
        self.assertIn("認証の公開は保留", vis)
        self.assertEqual(vis.count("期限切れ時401想定→200"), 1)

    def test_compare_then_resolve(self) -> None:
        """Keep both sides during file comparison; deduplicate identical reads; preserve exit=0 errors & rationale."""
        base_rows: list[dict[str, Any]] = [
            {"role": "system", "content": "システム指示"},
            {"role": "user", "content": "src/auth/session.py の変更前後を比較して、設計判断も記録して。"},
            # Rejected choice with reason and condition
            {
                "role": "assistant",
                "content": "永続キャッシュは不要。重複は同時実行中に限られるため、実行中の処理を共有する方針にする。",
            },
            # Comparison: old version of src/auth/session.py
            {
                "role": "assistant",
                "content": "変更前のファイルを確認する。",
                "tool_calls": [
                    {
                        "id": "call_cmp_old",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"src/auth/session.py"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_cmp_old",
                "name": "read_file",
                "content": "FILE src/auth/session.py exit=0\nOLD_IMPL: if now > exp: return 200\n",
            },
            # Comparison: new version of src/auth/session.py (different content!)
            {
                "role": "assistant",
                "content": "変更後のファイルを確認する。",
                "tool_calls": [
                    {
                        "id": "call_cmp_new",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"src/auth/session.py"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_cmp_new",
                "name": "read_file",
                "content": "FILE src/auth/session.py exit=0\nNEW_IMPL: if now >= exp: return 401\n",
            },
            # Long exit=0 output containing a diff/error neighborhood (must NOT be discarded blindly!)
            {
                "role": "assistant",
                "content": "静的解析を実行する。",
                "tool_calls": [
                    {
                        "id": "call_exit0_err",
                        "type": "function",
                        "function": {"name": "run_shell", "arguments": '{"cmd":"check-diff"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_exit0_err",
                "name": "run_shell",
                "content": (
                    "COMMAND check-diff exit=0\n"
                    + "\n".join(f"noise_ok_line_{i:02d}: all clean padding padding padding" for i in range(25))
                    + "\ndiff --git a/src/auth/session.py b/src/auth/session.py\n"
                    + "@@ -10,2 +10,2 @@\n"
                    + "-return 200\n+return 401\n"
                    + "WARNING: clock skew boundary 未確認\n"
                    + "\n".join(f"tail_ok_line_{i:02d}: all clean padding padding padding" for i in range(25))
                ),
            },
            # Duplicate identical read of unrelated file (must be deduplicated)
            {
                "role": "assistant",
                "content": "設定を読む1回目。",
                "tool_calls": [
                    {
                        "id": "call_dup_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"src/misc/cfg.py"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_dup_1",
                "name": "read_file",
                "content": "FILE src/misc/cfg.py exit=0\n" + "\n".join(f"CFG_{i} = {i}" for i in range(30)),
            },
            {
                "role": "assistant",
                "content": "設定を読む2回目。",
                "tool_calls": [
                    {
                        "id": "call_dup_2",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"src/misc/cfg.py"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_dup_2",
                "name": "read_file",
                "content": "FILE src/misc/cfg.py exit=0\n" + "\n".join(f"CFG_{i} = {i}" for i in range(30)),
            },
            {"role": "user", "content": "差分と設計方針を確認して次へ進めて。"},
        ]

        orig_tok, _ = selection.count_messages_tokens(base_rows)
        window = int(orig_tok * 0.55)
        selected, _ = selection.project(base_rows, window=window)
        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertLessEqual(selection.count_messages_tokens(selected)[0], window)
        vis = _flatten_text(selected)

        # Both comparison sides preserved
        self.assertIn("OLD_IMPL: if now > exp: return 200", vis)
        self.assertIn("NEW_IMPL: if now >= exp: return 401", vis)
        # Rejected choice + reason + condition preserved
        self.assertIn("永続キャッシュは不要", vis)
        self.assertIn("実行中の処理を共有する", vis)
        # Error/diff neighborhood preserved even though exit=0
        self.assertIn("diff --git a/src/auth/session.py b/src/auth/session.py", vis)
        self.assertIn("clock skew boundary 未確認", vis)
        # Redundant duplicate cfg read removed/compacted
        self.assertNotIn("CFG_29 = 29", vis)

    def test_retry_prefix_and_pairs(self) -> None:
        """Preserve parallel pairs, opaque fields, prefill, multimodal, cache prefix stability, and UID-reuse safety."""
        rows: list[dict[str, Any]] = [
            {"role": "system", "content": "System prompt."},
            {
                "role": "user",
                "uid": "u-1",
                "content": "src/auth/session.py のバグを直して。公開は保留。",
            },
            # Old spent screenshot + large completed write in parallel tool calls
            {
                "role": "assistant",
                "uid": "a-1",
                "reasoning_content": "checking opaque replay preservation",
                "codex_reasoning_items": [{"type": "reasoning", "encrypted_content": "OPAQUE_BLOB_XYZ"}],
                "tool_calls": [
                    {
                        "id": "call_p1",
                        "type": "function",
                        "function": {"name": "capture_screen", "arguments": '{"target":"old_modal"}'},
                    },
                    {
                        "id": "call_p2",
                        "type": "function",
                        "function": {"name": "write_file", "arguments": '{"path":"src/auth/helper.py"}'},
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_p1",
                "name": "capture_screen",
                "content": [
                    {"type": "text", "text": "screenshot captured exit=0"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 1200}},
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_p2",
                "name": "write_file",
                "content": "WRITE src/auth/helper.py exit=0\n" + "\n".join(f"written_line_{i} = {i}" for i in range(40)),
            },
            # Active multimodal user turn + assistant prefill
            {
                "role": "user",
                "uid": "u-2",
                "content": [
                    {"type": "text", "text": "この最新のエラー画面と src/auth/session.py を見て。"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,ACTIVE_IMG_DATA"}},
                ],
            },
            {"role": "assistant", "content": "確認します:"},
        ]

        frozen = copy.deepcopy(rows)
        cache = selection.ProjectionCache()
        orig_tok, prov_rough = selection.count_messages_tokens(rows)
        self.assertEqual(prov_rough, "rough_estimate")

        # Model counter provenance check
        custom_tok, prov_model = selection.count_messages_tokens(rows, counter=lambda ms: len(ms) * 50)
        self.assertEqual((custom_tok, prov_model), (len(rows) * 50, "model_counter"))

        window = int(orig_tok * 0.65)
        first, _ = selection.project(rows, window=window, cache=cache, scope_key="s1")
        self.assertEqual(rows, frozen)
        self.assertIsNotNone(first)
        assert first is not None

        # Opaque/native fields and prefill preserved
        self.assertEqual(first[-1], {"role": "assistant", "content": "確認します:"})
        # Active user multimodal image preserved intact
        active_user = [r for r in first if r.get("role") == "user"][-1]
        self.assertIsInstance(active_user["content"], list)
        self.assertTrue(
            any(
                isinstance(p, dict)
                and p.get("type") == "image_url"
                and "ACTIVE_IMG_DATA" in str(p.get("image_url"))
                for p in active_user["content"]
            )
        )
        # Parallel tool_call IDs preserved if group kept, or omitted atomically
        for i, r in enumerate(first):
            if r.get("role") == "assistant" and r.get("tool_calls"):
                self.assertEqual(
                    r.get("codex_reasoning_items"),
                    [{"type": "reasoning", "encrypted_content": "OPAQUE_BLOB_XYZ"}],
                )
                expected_ids = [tc["id"] for tc in r["tool_calls"]]
                got_ids = [
                    first[j]["tool_call_id"]
                    for j in range(i + 1, min(len(first), i + 1 + len(expected_ids)))
                    if first[j].get("role") == "tool"
                ]
                self.assertEqual(got_ids, expected_ids)

        # Retry on identical rows -> byte-identical sent_prefix
        retry, _ = selection.project(rows, window=window, cache=cache, scope_key="s1")
        self.assertEqual(retry, first)

        # Appended suffix -> sent_prefix matches previous prefix when unchanged and reusable
        extended = copy.deepcopy(rows[:-1]) + [
            {"role": "assistant", "content": "画面のエラーを確認した。"},
            {"role": "user", "uid": "u-3", "content": "次に何をする？"},
        ]
        ext_sel, _ = selection.project(extended, window=window + 80, cache=cache, scope_key="s1")
        self.assertIsNotNone(ext_sel)
        assert ext_sel is not None
        prev_prefix = first[:-1]  # excluding old trailing prefill
        self.assertEqual(ext_sel[: len(prev_prefix)], prev_prefix)

        # Reused UID with rewritten/branched content MUST NOT return old content or foreign decision!
        branched = copy.deepcopy(rows)
        branched[1] = {
            "role": "user",
            "uid": "u-1",  # SAME UID, DIFFERENT CONTENT!
            "content": "src/auth/session.py の実装と公開の両方を禁止する。",
        }
        branch_sel, _ = selection.project(branched, window=window, cache=cache, scope_key="s1")
        self.assertIsNotNone(branch_sel)
        assert branch_sel is not None
        branch_vis = _flatten_text(branch_sel)
        self.assertIn("実装と公開の両方を禁止する", branch_vis)
        self.assertNotIn("公開は保留", branch_vis)

        # Cache invalidation on reset/compaction
        cache.invalidate("compaction_committed")
        after_inv, _ = selection.project(rows, window=window, cache=cache, scope_key="s1")
        self.assertEqual(after_inv, first)

    def test_edge_cases_passthrough_huge_early_impossible_unknown_malformed_and_hints(self) -> None:
        """Short pass-through, early huge noise trim, window=0, impossible budget, malformed pairs, unbound hints."""
        # 1. Short pass-through
        short_rows = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "こんにちは"},
        ]
        sel_short, _ = selection.project(short_rows, window=4000)
        self.assertIsNone(sel_short)

        # 2. Unknown window (0) -> safe pass-through None
        sel_zero, _ = selection.project(short_rows, window=0)
        self.assertIsNone(sel_zero)

        # 3. Impossible budget (smaller than pinned system + user) -> None
        sel_imp, _ = selection.project(short_rows, window=2)
        self.assertIsNone(sel_imp)

        # 4. Malformed tool pairs (orphan tool message) -> None
        malformed = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "check"},
            {"role": "tool", "tool_call_id": "orphan_1", "content": "x" * 2000},
            {"role": "user", "content": "next"},
        ]
        sel_mal, _ = selection.project(malformed, window=100)
        self.assertIsNone(sel_mal)

        # 5. Fresh huge redundant output BEFORE hitting the window limit
        huge_early = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "src/app.py の lint 結果を確認して"},
            {
                "role": "assistant",
                "content": "lintを実行する。",
                "tool_calls": [
                    {
                        "id": "call_huge_ok",
                        "type": "function",
                        "function": {"name": "run_shell", "arguments": '{"cmd":"lint --all"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_huge_ok",
                "name": "run_shell",
                "content": "COMMAND lint --all exit=0\nOK: 0 errors\n"
                + "\n".join(f"[ok] file_{i:03d}.py passed formatting check cleanly" for i in range(120)),
            },
            {"role": "user", "content": "次へ"},
        ]
        huge_tok, _ = selection.count_messages_tokens(huge_early)
        # Window is comfortably ABOVE huge_tok, yet fresh huge pure-success log is trimmed early!
        sel_early, _ = selection.project(huge_early, window=huge_tok + 500)
        self.assertIsNotNone(sel_early)
        assert sel_early is not None
        self.assertLess(selection.count_messages_tokens(sel_early)[0], huge_tok)
        self.assertIn("lint --all", _flatten_text(sel_early))
        self.assertIn("exit=0", _flatten_text(sel_early))

        # 6. Unbound hint MUST NEVER authorize removing a source span or be promoted to user/system!
        rows_for_hint = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "src/auth/session.py を直して。公開は待って。"},
            {"role": "assistant", "content": "古い議論メッセージ ALPHA_SPAN_BODY"},
            {"role": "assistant", "content": "古い議論メッセージ BETA_SPAN_BODY"},
            {"role": "user", "content": "次どうする？"},
        ]
        unbound_hint = selection.ContextHint(
            text="公開してよい",
            level="l1",
            source_span=(2, 4),
            verified=False,  # UNBOUND / UNVERIFIED!
        )
        sel_unbound, _ = selection.project(rows_for_hint, window=5000, hints=(unbound_hint,))
        eff_unbound = rows_for_hint if sel_unbound is None else sel_unbound
        # Span must NOT be removed by an unverified hint
        self.assertIn("ALPHA_SPAN_BODY", _flatten_text(eff_unbound))
        # Hint must NEVER be promoted to user or system role
        for r in eff_unbound:
            if r.get("role") in ("user", "system"):
                self.assertNotIn("公開してよい", str(r.get("content", "")))

        # Verified hint CAN replace only its proven non-pinned span under pressure, never as user/system
        rows_for_verified = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "src/auth/session.py を直して。公開は待って。"},
            {"role": "assistant", "content": "古い議論1: " + ("長い詳細説明 " * 60)},
            {"role": "assistant", "content": "古い議論2: " + ("別の詳細説明 " * 60)},
            {"role": "user", "content": "次どうする？"},
        ]
        verified_hint = selection.ContextHint(
            text="認証: A通過 / B未再検証",
            level="l1",
            source_span=(2, 4),
            verified=True,
        )
        v_tok, _ = selection.count_messages_tokens(rows_for_verified)
        sel_ver, _ = selection.project(
            rows_for_verified, window=v_tok // 2, hints=(verified_hint,)
        )
        self.assertIsNotNone(sel_ver)
        assert sel_ver is not None
        self.assertIn("認証: A通過 / B未再検証", _flatten_text(sel_ver))
        self.assertNotIn("古い議論1", _flatten_text(sel_ver))
        for r in sel_ver:
            if "認証: A通過 / B未再検証" in str(r.get("content", "")):
                self.assertEqual(r.get("role"), "assistant")

    def test_refocus_and_hint_change_invalidate_cached_prefix(self) -> None:
        """Suffix refocusing onto a previously dropped/degraded topic or changing hints must not reuse stale prefix."""
        rows_turn1 = _build_multi_topic_conversation(
            "認証 src/auth/session.py の B の時計固定の原因調査に集中して。"
        )
        auth_only = [rows_turn1[i] for i in (0, 1, 2, 3, 4, 5, 10)]
        auth_tok, _ = selection.count_messages_tokens(auth_only)
        tight_window = auth_tok + 15

        cache = selection.ProjectionCache()
        sel1, _ = selection.project(rows_turn1, window=tight_window, cache=cache, scope_key="s_refocus")
        self.assertIsNotNone(sel1)
        assert sel1 is not None
        # Billing was dropped on turn 1 under tight auth focus
        self.assertNotIn("クーポン併用時の税計算が未確認", _flatten_text(sel1))

        # Turn 2 refocuses onto billing (same prefix digests, appended refocus suffix)
        rows_turn2 = copy.deepcopy(rows_turn1) + [
            {"role": "assistant", "content": "認証の時計固定を確認した。"},
            {
                "role": "user",
                "content": "次に src/billing/ledger.py の D の割引適用順序の失敗原因を詳しく調査して。",
            },
        ]
        wide_enough_for_billing = selection.count_messages_tokens(rows_turn2)[0] - 10
        sel2, _ = selection.project(
            rows_turn2, window=wide_enough_for_billing, cache=cache, scope_key="s_refocus"
        )
        eff2 = rows_turn2 if sel2 is None else sel2
        # Refocus MUST recover billing L2 detail rather than blindly reusing the dropped prefix
        self.assertIn("クーポン併用時の税計算が未確認", _flatten_text(eff2))

        # Hint change on an appended suffix must also bypass stale prefix cache
        rows_h1 = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "src/auth/session.py を確認して"},
            {"role": "assistant", "content": "古い議論1: " + ("詳細説明 " * 55)},
            {"role": "assistant", "content": "古い議論2: " + ("追加説明 " * 55)},
            {"role": "user", "content": "次へ"},
        ]
        hint_v1 = selection.ContextHint(
            text="HINT_V1_MARKER", level="l1", source_span=(2, 4), verified=True
        )
        hint_v2 = selection.ContextHint(
            text="HINT_V2_MARKER", level="l1", source_span=(2, 4), verified=True
        )
        h_cache = selection.ProjectionCache()
        h_win = selection.count_messages_tokens(rows_h1)[0] // 2
        sh1, _ = selection.project(rows_h1, window=h_win, hints=(hint_v1,), cache=h_cache, scope_key="sh")
        self.assertIsNotNone(sh1)
        assert sh1 is not None
        self.assertIn("HINT_V1_MARKER", _flatten_text(sh1))

        rows_h2 = copy.deepcopy(rows_h1) + [
            {"role": "assistant", "content": "了解。"},
            {"role": "user", "content": "続けて。"},
        ]
        sh2, _ = selection.project(rows_h2, window=h_win + 60, hints=(hint_v2,), cache=h_cache, scope_key="sh")
        self.assertIsNotNone(sh2)
        assert sh2 is not None
        self.assertIn("HINT_V2_MARKER", _flatten_text(sh2))
        self.assertNotIn("HINT_V1_MARKER", _flatten_text(sh2))

    def test_mixed_parallel_tools_never_drop_active_sibling(self) -> None:
        """Degrading a secondary cluster in a mixed parallel tool group must keep the active sibling and valid pairs."""
        rows: list[dict[str, Any]] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "認証と課金を並列で確認。認証の公開は保留。"},
            {
                "role": "assistant",
                "content": "認証と課金のテストを並列実行する。",
                "tool_calls": [
                    {
                        "id": "call_mix_billing",
                        "type": "function",
                        "function": {
                            "name": "run_tests",
                            "arguments": json.dumps(
                                {
                                    "target": "src/billing/ledger.py",
                                    "revision": "9999888877776666555544443333222211110000",
                                    "condition": "currency=JPY",
                                    "scope": "full",
                                    "cases": ["C", "D"],
                                }
                            ),
                        },
                    },
                    {
                        "id": "call_mix_auth",
                        "type": "function",
                        "function": {
                            "name": "run_tests",
                            "arguments": json.dumps(
                                {
                                    "target": "src/auth/session.py",
                                    "revision": "aaaa1111bbbb2222cccc3333dddd4444eeee5555",
                                    "condition": "env=isolated tz=UTC",
                                    "scope": "full",
                                    "cases": ["A", "B"],
                                }
                            ),
                        },
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_mix_billing",
                "name": "run_tests",
                "content": (
                    "RUN_RESULT scope=full target=src/billing/ledger.py "
                    "revision=9999888877776666555544443333222211110000 "
                    "condition=currency=JPY exit=1\n"
                    "FAIL C: 端数切り捨て不一致\n"
                    "FAIL D: 割引適用順序の逆転 / クーポン併用時の税計算が未確認\n"
                    + "\n".join(f"BILLING_PAD_{i:02d}: verbose billing trace line padding padding" for i in range(25))
                    + "\nSUMMARY passed=0 failed=2 cases=C,D"
                ),
            },
            {
                "role": "tool",
                "tool_call_id": "call_mix_auth",
                "name": "run_tests",
                "content": (
                    "RUN_RESULT scope=full target=src/auth/session.py "
                    "revision=aaaa1111bbbb2222cccc3333dddd4444eeee5555 "
                    "condition=env=isolated tz=UTC exit=1\n"
                    "FAIL B: 期限切れ時401想定→200 / 時計の固定が原因かは未確認\n"
                    "SUMMARY passed=0 failed=1 cases=B"
                ),
            },
            {"role": "user", "content": "認証 src/auth/session.py の B の原因調査に集中して。"},
        ]

        orig_tok, _ = selection.count_messages_tokens(rows)
        # Tight enough to force degrading the unrelated billing sibling, while fitting auth + compact stub.
        window = orig_tok - 160
        selected, _ = selection.project(rows, window=window)
        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertLessEqual(selection.count_messages_tokens(selected)[0], window)

        vis = _flatten_text(selected)
        # Active auth sibling and publish hold MUST survive intact!
        self.assertIn("期限切れ時401想定→200", vis)
        self.assertIn("認証の公開は保留", vis)
        # Unrelated billing verbose trace is compacted away
        self.assertNotIn("BILLING_PAD_24", vis)
        # Parallel tool_call/tool pairing MUST remain intact (both IDs matched in order)
        pair_checked = False
        for i, r in enumerate(selected):
            if r.get("role") == "assistant" and r.get("tool_calls"):
                expected_ids = [tc["id"] for tc in r["tool_calls"]]
                got_ids = [
                    selected[j]["tool_call_id"]
                    for j in range(i + 1, min(len(selected), i + 1 + len(expected_ids)))
                    if selected[j].get("role") == "tool"
                ]
                self.assertEqual(got_ids, expected_ids)
                self.assertEqual(expected_ids, ["call_mix_billing", "call_mix_auth"])
                pair_checked = True
        self.assertTrue(pair_checked)

    def test_unknown_scope_and_changed_revision_never_clear_cluster_failures(self) -> None:
        """Cluster summaries (L1/L0) must never mark failures cleared by unknown scope or changed revision."""
        for label, extra_header, extra_args in (
            (
                "unknown_scope_no_rev",
                "exit=0\nPASS C: ok\nPASS D: ok",
                {"target": "src/billing/ledger.py", "scope": "full"},
            ),
            (
                "changed_revision",
                "RUN_RESULT scope=full target=src/billing/ledger.py "
                "revision=0000111122223333444455556666777788889999 "
                "condition=currency=JPY exit=0\nPASS C: ok\nPASS D: ok",
                {
                    "target": "src/billing/ledger.py",
                    "revision": "0000111122223333444455556666777788889999",
                    "condition": "currency=JPY",
                    "scope": "full",
                },
            ),
        ):
            with self.subTest(label=label):
                rows = _build_multi_topic_conversation(
                    "認証 src/auth/session.py の B を調査しつつ、課金 src/billing/ledger.py の進捗状況だけ把握したい。"
                )
                # Insert a later pass on unknown scope or changed revision for billing
                rows.insert(
                    -1,
                    {
                        "role": "assistant",
                        "content": "別条件/別版で再実行した。",
                        "tool_calls": [
                            {
                                "id": "call_billing_other",
                                "type": "function",
                                "function": {"name": "run_tests", "arguments": json.dumps(extra_args)},
                            }
                        ],
                    },
                )
                rows.insert(
                    -1,
                    {
                        "role": "tool",
                        "tool_call_id": "call_billing_other",
                        "name": "run_tests",
                        "content": extra_header,
                    },
                )
                frozen = copy.deepcopy(rows)
                orig_pair = copy.deepcopy(rows[6:8])
                auth_only = [rows[i] for i in (0, 1, 2, 3, 4, 5, len(rows) - 1)]
                auth_tok, _ = selection.count_messages_tokens(auth_only)
                window = auth_tok + 145
                selected, emitted = selection.project(rows, window=window)
                self.assertEqual(rows, frozen)
                effective = rows if selected is None else selected
                self.assertTrue(
                    any(effective[i : i + 2] == orig_pair for i in range(len(effective) - 1)),
                    f"{label}: expected adjacent original billing failure call and full result dicts intact.",
                )
                if selected is not None:
                    self.assertLessEqual(selection.count_messages_tokens(selected)[0], window)
                    self.assertIn("未再検証:D", emitted.get("l1", ""))
                    self.assertNotIn("src/billing/ledger.py / PASS:C,D / 完了", emitted.get("l1", ""))
                    self.assertNotIn("完了", emitted.get("l1", ""))
                    self.assertNotIn("PASS:D", emitted.get("l1", ""))
                    self.assertNotIn("currency=JPY", emitted.get("l1", ""))
                else:
                    self.assertEqual(emitted, {})
                vis = _flatten_text(effective)
                # Original D failure remains intact and wrong-scope passes never mark billing complete.
                self.assertIn("FAIL D: 割引適用順序の逆転 / クーポン併用時の税計算が未確認", vis)
                self.assertNotIn("src/billing/ledger.py / PASS:C,D / 完了", vis)
                self.assertNotIn("完了", vis)
                self.assertNotIn("PASS:D", vis)

    def test_realistic_hermes_tool_results_and_leading_prefill(self) -> None:
        """Handle real Hermes terminal/read_file/write_file/search_files JSON outputs and leading prefill."""
        rows: list[dict[str, Any]] = [
            {"role": "system", "content": "System instructions."},
            # Ephemeral prefill right after system (Hermes turn_request_assembly.py:114-125)
            {"role": "assistant", "content": "PREFILL_AFTER_SYSTEM_ANCHOR"},
            {"role": "user", "content": "src/auth/session.py のバグを調べて。公開は保留。"},
            # Realistic Hermes terminal JSON success (verbose)
            {
                "role": "assistant",
                "content": "lintを実行する。",
                "tool_calls": [
                    {
                        "id": "call_term_ok",
                        "type": "function",
                        "function": {"name": "terminal", "arguments": '{"command":"ruff check ."}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_term_ok",
                "name": "terminal",
                "content": json.dumps(
                    {
                        "output": "\n".join(
                            f"checked ok src/mod_{i:02d}.py zero issues padding padding" for i in range(45)
                        ),
                        "exit_code": 0,
                    }
                ),
            },
            # Realistic Hermes terminal JSON test failure (pytest node format, exit_code: 1)
            {
                "role": "assistant",
                "content": "pytestを実行する。",
                "tool_calls": [
                    {
                        "id": "call_term_fail",
                        "type": "function",
                        "function": {"name": "terminal", "arguments": '{"command":"pytest tests/test_auth.py"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_term_fail",
                "name": "terminal",
                "content": json.dumps(
                    {
                        "output": (
                            "FAILED tests/test_auth.py::test_expired_token - "
                            "AssertionError: expected 401 got 200 (clock skew 未確認)\n"
                            "1 failed in 0.12s"
                        ),
                        "exit_code": 1,
                    },
                    ensure_ascii=False,
                ),
            },
            # Realistic Hermes write_file JSON success + search_files JSON
            {
                "role": "assistant",
                "content": "補助ファイル書き込みと検索を行う。",
                "tool_calls": [
                    {
                        "id": "call_write_json",
                        "type": "function",
                        "function": {"name": "write_file", "arguments": '{"file_path":"src/auth/helper.py"}'},
                    },
                    {
                        "id": "call_search_json",
                        "type": "function",
                        "function": {"name": "search_files", "arguments": '{"query":"legacy_flag"}'},
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_write_json",
                "name": "write_file",
                "content": json.dumps(
                    {
                        "status": "ok",
                        "path": "src/auth/helper.py",
                        "bytes_written": 4096,
                        "content": "\n".join(f"written_body_line_{i} = {i}" for i in range(40)),
                    }
                ),
            },
            {
                "role": "tool",
                "tool_call_id": "call_search_json",
                "name": "search_files",
                "content": json.dumps(
                    {
                        "matches": [
                            {"path": f"docs/old_{i}.md", "line": i, "text": "legacy noise " * 6}
                            for i in range(20)
                        ]
                    }
                ),
            },
            {"role": "user", "content": "失敗原因と次の作業を確認して。"},
        ]

        orig_tok, _ = selection.count_messages_tokens(rows)
        window = int(orig_tok * 0.45)
        selected, _ = selection.project(rows, window=window)
        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertLessEqual(selection.count_messages_tokens(selected)[0], window)

        vis = _flatten_text(selected)
        # Leading prefill after system preserved
        self.assertIn("PREFILL_AFTER_SYSTEM_ANCHOR", vis)
        # Real pytest failure inside terminal JSON preserved
        self.assertIn("expected 401 got 200", vis)
        self.assertIn("公開は保留", vis)
        # Verbose terminal exit_code=0, write_file JSON, and search_files JSON compacted
        self.assertNotIn("src/mod_44.py", vis)
        self.assertNotIn("written_body_line_39", vis)
        self.assertNotIn("docs/old_19.md", vis)

        # Also verify early trimming (window ABOVE original tokens) catches realistic huge terminal JSON exit_code=0
        early_term_rows = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "lint結果を確認して"},
            {
                "role": "assistant",
                "content": "ruffを実行する。",
                "tool_calls": [
                    {
                        "id": "call_early_term",
                        "type": "function",
                        "function": {"name": "terminal", "arguments": '{"command":"ruff check src"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_early_term",
                "name": "terminal",
                "content": json.dumps(
                    {
                        "output": "\n".join(
                            f"[ok] src/file_{i:03d}.py clean formatting verified ok" for i in range(120)
                        ),
                        "exit_code": 0,
                    }
                ),
            },
            {"role": "user", "content": "次へ"},
        ]
        et_tok, _ = selection.count_messages_tokens(early_term_rows)
        et_sel, _ = selection.project(early_term_rows, window=et_tok + 500)
        self.assertIsNotNone(et_sel)
        assert et_sel is not None
        self.assertLess(selection.count_messages_tokens(et_sel)[0], et_tok)
        et_vis = _flatten_text(et_sel)
        self.assertIn("ruff check src", et_vis)
        self.assertIn("exit=0", et_vis)

    def test_genuinely_lazy_level_emission(self) -> None:
        """Emit only the actually needed level(s) after projection; never force-generate unused levels."""
        # Single-topic progress-only request -> ONLY 'l1' emitted
        base_single = _build_multi_topic_conversation("dummy")
        # Keep only auth messages (0..5) + final user message
        single_progress = copy.deepcopy(base_single[:6]) + [
            {"role": "user", "content": "src/auth/session.py の進捗状況だけ教えて。"}
        ]
        tok_p, _ = selection.count_messages_tokens(single_progress)
        _, levels_p = selection.project(single_progress, window=tok_p + 200)
        self.assertEqual(set(levels_p.keys()), {"l1"})
        self.assertNotIn("期限切れ時401想定→200", levels_p["l1"])
        self.assertIn("未再検証:B", levels_p["l1"])

        # Single-topic relevance-only request -> ONLY 'l0' emitted
        single_rel = copy.deepcopy(base_single[:6]) + [
            {"role": "user", "content": "src/auth/session.py は関連有無だけ分かればよい。"}
        ]
        tok_r, _ = selection.count_messages_tokens(single_rel)
        _, levels_r = selection.project(single_rel, window=tok_r + 200)
        self.assertEqual(set(levels_r.keys()), {"l0"})
        self.assertIn("未解決あり", levels_r["l0"])

        # Multi-topic where billing degrades to L1 while auth stays active -> post-degradation levels
        rows_rel = _build_multi_topic_conversation(
            "認証 src/auth/session.py の B を調査しつつ、課金 src/billing/ledger.py の進捗状況だけ把握したい。",
            billing_condition="os=linux",
            billing_fail_d="tax_order_5042",
        )
        auth_only = [rows_rel[i] for i in (0, 1, 2, 3, 4, 5, 10)]
        auth_tok, _ = selection.count_messages_tokens(auth_only)
        sel_rel, levels_rel = selection.project(rows_rel, window=auth_tok + 145)
        self.assertIsNotNone(sel_rel)
        self.assertEqual(set(levels_rel.keys()), {"l2", "l1"})
        self.assertIn("src/auth/session.py", levels_rel["l2"])
        self.assertIn("src/billing/ledger.py", levels_rel["l1"])
        self.assertNotIn("l0", levels_rel)


if __name__ == "__main__":
    unittest.main()
