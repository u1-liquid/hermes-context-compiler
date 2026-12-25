"""Behavioral regression tests for current tool evidence and native-bearing units."""

from __future__ import annotations

import copy
import json
import unittest
from typing import Any

import selection


def _flatten_visible_text(rows: list[dict[str, Any]]) -> str:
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


def _all_image_urls(rows: list[dict[str, Any]]) -> list[str]:
    urls: list[str] = []
    for row in rows:
        content = row.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype in ("image", "image_url", "input_image"):
                urls.append(json.dumps(block, sort_keys=True, ensure_ascii=False))
    return urls


def _all_native_items(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for row in rows:
        cri = row.get("codex_reasoning_items")
        if isinstance(cri, list):
            for it in cri:
                if isinstance(it, dict):
                    items.append(it)
    return items


def _spent_redundant_turns() -> list[dict[str, Any]]:
    """Build earlier completed turns with proven spent/redundant material for real pressure."""
    dup_body = "FILE src/misc/old_cfg.py exit=0\n" + "\n".join(
        f"SPENT_DUP_CFG_LINE_{i:02d} = {i} padding padding" for i in range(65)
    )
    write_body = json.dumps(
        {
            "status": "ok",
            "path": "src/misc/old_scratch.py",
            "content": "\n".join(
                f"SPENT_WRITE_LINE_{i:02d} = {i} padding padding" for i in range(55)
            ),
        }
    )
    return [
        {
            "role": "assistant",
            "content": "古い設定を確認する1回目。",
            "tool_calls": [
                {
                    "id": "call_spent_dup_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"src/misc/old_cfg.py"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_spent_dup_1",
            "name": "read_file",
            "content": dup_body,
        },
        {
            "role": "assistant",
            "content": "古い設定を確認する2回目。",
            "tool_calls": [
                {
                    "id": "call_spent_dup_2",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"src/misc/old_cfg.py"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_spent_dup_2",
            "name": "read_file",
            "content": dup_body,
        },
        {
            "role": "assistant",
            "content": "補助メモを書き込む。",
            "tool_calls": [
                {
                    "id": "call_spent_write",
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "arguments": '{"file_path":"src/misc/old_scratch.py"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_spent_write",
            "name": "write_file",
            "content": write_body,
        },
        {
            "role": "assistant",
            "content": "事前の設定確認と補助ファイルの保存を完了した。",
        },
    ]


class TestCurrentEvidence(unittest.TestCase):
    def _assert_structural_invariants(
        self,
        original: list[dict[str, Any]],
        selected: list[dict[str, Any]],
        *,
        window: int,
    ) -> None:
        self.assertLessEqual(selection.count_messages_tokens(selected)[0], window)

        i = 0
        while i < len(selected):
            row = selected[i]
            role = row.get("role")
            self.assertIn(role, ("system", "user", "assistant", "tool"))
            if role == "assistant" and row.get("tool_calls"):
                expected_ids = [tc["id"] for tc in row["tool_calls"]]
                found_ids: list[str] = []
                j = i + 1
                while j < len(selected) and selected[j].get("role") == "tool":
                    found_ids.append(selected[j]["tool_call_id"])
                    j += 1
                self.assertEqual(found_ids, expected_ids)
                i = j
            else:
                self.assertNotEqual(role, "tool", "orphan tool message without assistant tool_calls")
                i += 1

        orig_roles = [r["role"] for r in original]
        sel_roles = [r["role"] for r in selected]
        it = iter(orig_roles)
        for sr in sel_roles:
            self.assertTrue(any(orole == sr for orole in it), f"role order violated at {sr}")

    def test_current_large_fresh_mcp_and_exit_zero_query_values_preserved(self) -> None:
        """Current large fresh MCP results and exit=0 query values survive early trim and pressure."""
        mcp_lines = ["snapshot_head=MCP_HEAD_QUOTA_7149"]
        for i in range(45):
            if i == 22:
                mcp_lines.append(f"row_{i:02d}: ledger_checksum=MCP_MID_LEDGER_CHECKSUM_8832 status=active")
            else:
                mcp_lines.append(f"row_{i:02d}: partition_metric_{i:02d} count={1000 + i} region=ap-east")
        mcp_lines.append("snapshot_tail=MCP_TAIL_SETTLEMENT_9406")
        mcp_content = json.dumps({"output": "\n".join(mcp_lines), "exit_code": 0})

        query_lines = ["shard_head=QUERY_HEAD_SHARD_ALPHA_3182"]
        for i in range(45):
            if i == 22:
                query_lines.append(f"shard_{i:02d} | balance=48210 | marker=QUERY_MID_SHARD_KAPPA_6509")
            else:
                query_lines.append(f"shard_{i:02d} | balance={2000 + i * 7} | state=synced")
        query_lines.append("watermark_tail=QUERY_TAIL_WATERMARK_9921")
        query_content = json.dumps({"output": "\n".join(query_lines), "exit_code": 0})

        current_turn: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": "現在のスナップショットと残高クエリの正確な値をそのまま報告して。",
            },
            {
                "role": "assistant",
                "content": "最新のスナップショットをMCPで取得する。",
                "tool_calls": [
                    {
                        "id": "call_cur_mcp",
                        "type": "function",
                        "function": {
                            "name": "mcp__inventory__get_snapshot",
                            "arguments": '{"dataset":"active_orders"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_cur_mcp",
                "name": "mcp__inventory__get_snapshot",
                "content": mcp_content,
            },
            {
                "role": "assistant",
                "content": "最新の残高クエリを実行する。",
                "tool_calls": [
                    {
                        "id": "call_cur_query",
                        "type": "function",
                        "function": {
                            "name": "terminal",
                            "arguments": '{"command":"sqlite3 data/orders.db \\"SELECT shard, balance FROM balances\\""}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_cur_query",
                "name": "terminal",
                "content": query_content,
            },
        ]

        head_rows: list[dict[str, Any]] = [
            {"role": "system", "content": "Report exact observed tool values accurately."},
            {"role": "user", "content": "先に補助設定を整理して。"},
        ]
        rows = head_rows + _spent_redundant_turns() + current_turn
        protected_rows = head_rows + current_turn

        orig_tok, _ = selection.count_messages_tokens(rows)
        prot_tok, _ = selection.count_messages_tokens(protected_rows)
        self.assertLess(prot_tok, orig_tok)

        required_values = (
            "MCP_HEAD_QUOTA_7149",
            "MCP_MID_LEDGER_CHECKSUM_8832",
            "MCP_TAIL_SETTLEMENT_9406",
            "QUERY_HEAD_SHARD_ALPHA_3182",
            "QUERY_MID_SHARD_KAPPA_6509",
            "QUERY_TAIL_WATERMARK_9921",
        )

        # 1. Under real project pressure (force pruning spent redundant material)
        pressure_window = prot_tok + max(240, (orig_tok - prot_tok) // 3)
        self.assertGreater(pressure_window, prot_tok)
        self.assertLess(pressure_window, orig_tok)

        frozen = copy.deepcopy(rows)
        selected, _ = selection.project(rows, window=pressure_window)
        self.assertEqual(rows, frozen)
        if selected is not None:
            self._assert_structural_invariants(rows, selected, window=pressure_window)
        effective = rows if selected is None else selected
        vis = _flatten_visible_text(effective)
        for val in required_values:
            self.assertIn(val, vis)

        # 2. Under ample window (early trim must not destroy fresh current MCP or query values)
        ample_window = orig_tok + 500
        sel_early, _ = selection.project(rows, window=ample_window)
        self.assertEqual(rows, frozen)
        if sel_early is not None:
            self._assert_structural_invariants(rows, sel_early, window=ample_window)
        eff_early = rows if sel_early is None else sel_early
        vis_early = _flatten_visible_text(eff_early)
        for val in required_values:
            self.assertIn(val, vis_early)

        # 3. Under tight window smaller than current evidence -> preserve full evidence or safe None
        tight_window = max(20, prot_tok - 120)
        self.assertLess(tight_window, prot_tok)
        sel_tight, _ = selection.project(rows, window=tight_window)
        self.assertEqual(rows, frozen)
        if sel_tight is not None:
            self._assert_structural_invariants(rows, sel_tight, window=tight_window)
        eff_tight = rows if sel_tight is None else sel_tight
        vis_tight = _flatten_visible_text(eff_tight)
        for val in required_values:
            self.assertIn(val, vis_tight)

    def test_latest_tool_screenshot_preserved_vs_proven_spent_screenshot(self) -> None:
        """Latest current tool screenshot stays intact while earlier proven-spent screenshot may be pruned."""
        spent_shot_payload = "S" * 1600
        spent_shot_turns: list[dict[str, Any]] = [
            {
                "role": "assistant",
                "content": "古いログイン画面を撮影する。",
                "tool_calls": [
                    {
                        "id": "call_old_shot",
                        "type": "function",
                        "function": {"name": "capture_screen", "arguments": '{"target":"login_modal"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_old_shot",
                "name": "capture_screen",
                "content": [
                    {"type": "text", "text": "screenshot captured login_modal exit=0"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{spent_shot_payload}"},
                    },
                ],
            },
            {
                "role": "assistant",
                "content": "古いログイン画面の確認を完了した。",
            },
        ]

        current_shot_turn: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": "最新のチェックアウト画面のスクリーンショットを見て表示崩れを確認して。",
            },
            {
                "role": "assistant",
                "content": "最新のチェックアウト画面を撮影する。",
                "tool_calls": [
                    {
                        "id": "call_latest_shot",
                        "type": "function",
                        "function": {"name": "capture_screen", "arguments": '{"target":"checkout_view"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_latest_shot",
                "name": "capture_screen",
                "content": [
                    {"type": "text", "text": "screenshot captured checkout_view exit=0"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,LATEST_CHECKOUT_SHOT_8421"},
                    },
                ],
            },
        ]

        head_rows: list[dict[str, Any]] = [
            {"role": "system", "content": "Inspect the latest screenshot carefully."},
            {"role": "user", "content": "先に古いログイン画面と設定を整理して。"},
        ]
        rows = head_rows + spent_shot_turns + _spent_redundant_turns() + current_shot_turn
        protected_rows = head_rows + current_shot_turn

        orig_tok, _ = selection.count_messages_tokens(rows)
        prot_tok, _ = selection.count_messages_tokens(protected_rows)
        self.assertLess(prot_tok, orig_tok)

        # 1. Moderate pressure: force pruning spent material + old spent screenshot while preserving latest screenshot
        pressure_window = prot_tok + max(260, (orig_tok - prot_tok) // 3)
        self.assertGreater(pressure_window, prot_tok)
        self.assertLess(pressure_window, orig_tok)

        frozen = copy.deepcopy(rows)
        selected, _ = selection.project(rows, window=pressure_window)
        self.assertEqual(rows, frozen)
        if selected is not None:
            self._assert_structural_invariants(rows, selected, window=pressure_window)
            sel_imgs = "\n".join(_all_image_urls(selected))
            self.assertNotIn("S" * 200, sel_imgs)
        effective = rows if selected is None else selected
        eff_imgs = "\n".join(_all_image_urls(effective))
        self.assertIn("LATEST_CHECKOUT_SHOT_8421", eff_imgs)

        # 2. Tight window smaller than pinned + latest screenshot -> preserve latest screenshot or safe None
        without_latest_shot = head_rows + [current_shot_turn[0]]
        no_shot_tok, _ = selection.count_messages_tokens(without_latest_shot)
        self.assertLess(no_shot_tok, prot_tok)
        tight_window = no_shot_tok + (prot_tok - no_shot_tok) // 2
        self.assertGreater(tight_window, no_shot_tok)
        self.assertLess(tight_window, prot_tok)

        sel_tight, _ = selection.project(rows, window=tight_window)
        self.assertEqual(rows, frozen)
        if sel_tight is not None:
            self._assert_structural_invariants(rows, sel_tight, window=tight_window)
        eff_tight = rows if sel_tight is None else sel_tight
        self.assertIn("LATEST_CHECKOUT_SHOT_8421", "\n".join(_all_image_urls(eff_tight)))

    def test_long_lowercase_stderr_tail_with_nonzero_outer_json_exit_preserved(self) -> None:
        """Nonzero outer JSON exit with long lowercase stderr tail must not lose tail or exit status."""
        mig_payload = json.dumps(
            {
                "stdout": "\n".join(
                    f"step {i:02d}: prepared batch chunk {i:02d} cleanly without notices"
                    for i in range(40)
                ),
                "stderr": (
                    "\n".join(
                        f"diag note {i:02d}: inspecting table partition {i:02d} metadata"
                        for i in range(25)
                    )
                    + "\nmigration halted at tail: duplicate key value violates unique constraint idx_ledger_nonce_7319\n"
                    + "aborted transaction on shard_beta_4402 after rollback cleanup"
                ),
                "exit_code": 2,
            }
        )

        current_turn: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": "マイグレーションを実行して失敗していれば原因を確認して。",
            },
            {
                "role": "assistant",
                "content": "マイグレーションスクリプトを実行する。",
                "tool_calls": [
                    {
                        "id": "call_mig_run",
                        "type": "function",
                        "function": {
                            "name": "terminal",
                            "arguments": '{"command":"python scripts/apply_migration.py --env staging"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_mig_run",
                "name": "terminal",
                "content": mig_payload,
            },
        ]

        head_rows: list[dict[str, Any]] = [
            {"role": "system", "content": "Diagnose nonzero command exits from full stderr evidence."},
            {"role": "user", "content": "先に補助設定を整理して。"},
        ]
        rows = head_rows + _spent_redundant_turns() + current_turn
        protected_rows = head_rows + current_turn

        orig_tok, _ = selection.count_messages_tokens(rows)
        prot_tok, _ = selection.count_messages_tokens(protected_rows)
        self.assertLess(prot_tok, orig_tok)

        # Tight enough that Stage 1 alone (leaving spent non-active read intact) does NOT fit,
        # forcing Stage 2 pruning pressure while still fitting protected_rows + compacted stubs.
        window = prot_tok + 320
        self.assertGreater(window, prot_tok)
        self.assertLess(window, orig_tok)

        frozen = copy.deepcopy(rows)
        selected, _ = selection.project(rows, window=window)
        self.assertEqual(rows, frozen)
        if selected is not None:
            self._assert_structural_invariants(rows, selected, window=window)

        effective = rows if selected is None else selected
        vis = _flatten_visible_text(effective)
        self.assertIn("idx_ledger_nonce_7319", vis)
        self.assertIn("shard_beta_4402", vis)

        mig_msgs = [
            r for r in effective if r.get("role") == "tool" and r.get("tool_call_id") == "call_mig_run"
        ]
        self.assertEqual(len(mig_msgs), 1)
        mig_content = mig_msgs[0].get("content")
        self.assertIsInstance(mig_content, str)
        assert isinstance(mig_content, str)
        has_nonzero_exit = False
        try:
            parsed = json.loads(mig_content)
            if isinstance(parsed, dict) and parsed.get("exit_code") == 2:
                has_nonzero_exit = True
        except (ValueError, TypeError):
            pass
        if not has_nonzero_exit:
            has_nonzero_exit = "exit=2" in mig_content or '"exit_code": 2' in mig_content
        self.assertTrue(has_nonzero_exit, "nonzero outer JSON exit_code=2 was lost")

    def test_long_active_diff_body_preserved(self) -> None:
        """Long active diff hunk body must not be truncated beyond the hunk header neighborhood."""
        diff_text = (
            "diff --git a/src/auth/validator.py b/src/auth/validator.py\n"
            "index 1111aaa..2222bbb 100644\n"
            "--- a/src/auth/validator.py\n"
            "+++ b/src/auth/validator.py\n"
            "@@ -42,18 +42,20 @@ def validate_session_record(payload, now_ts):\n"
            "     issuer = payload.get('iss')\n"
            "     audience = payload.get('aud')\n"
            "     leeway = 30\n"
            "-    old_branch_01 = payload.get('exp_v1')\n"
            "-    old_branch_02 = now_ts - leeway\n"
            "-    old_branch_03 = check_legacy_flag(issuer)\n"
            "-    old_branch_04 = old_branch_01 > old_branch_02\n"
            "-    old_branch_05 = fallback_allow_expired_7011\n"
            "+    new_branch_01 = payload.get('exp')\n"
            "+    new_branch_02 = int(now_ts)\n"
            "+    new_branch_03 = enforce_strict_clock_8842\n"
            "+    new_branch_04 = new_branch_01 <= new_branch_02\n"
            "+    new_branch_05 = reject_stale_nonce_9517\n"
            "+    new_branch_06 = audit_clock_boundary_6204\n"
            "     return build_verdict(issuer, audience, new_branch_04)\n"
        )
        diff_payload = json.dumps({"output": diff_text, "exit_code": 0})

        current_turn: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": "src/auth/validator.py の最新の差分を確認して問題点を挙げて。",
            },
            {
                "role": "assistant",
                "content": "対象ファイルの差分を取得する。",
                "tool_calls": [
                    {
                        "id": "call_active_diff",
                        "type": "function",
                        "function": {
                            "name": "terminal",
                            "arguments": '{"command":"git diff src/auth/validator.py"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_active_diff",
                "name": "terminal",
                "content": diff_payload,
            },
        ]

        head_rows: list[dict[str, Any]] = [
            {"role": "system", "content": "Review the full active diff body accurately."},
            {"role": "user", "content": "先に補助設定を整理して。"},
        ]
        rows = head_rows + _spent_redundant_turns() + current_turn
        protected_rows = head_rows + current_turn

        orig_tok, _ = selection.count_messages_tokens(rows)
        prot_tok, _ = selection.count_messages_tokens(protected_rows)
        self.assertLess(prot_tok, orig_tok)

        # Forces Stage 2 pruning pressure (Stage 1 leaves spent_dup_2 intact) while fitting protected_rows + stubs.
        window = prot_tok + 320
        self.assertGreater(window, prot_tok)
        self.assertLess(window, orig_tok)

        frozen = copy.deepcopy(rows)
        selected, _ = selection.project(rows, window=window)
        self.assertEqual(rows, frozen)
        if selected is not None:
            self._assert_structural_invariants(rows, selected, window=window)

        effective = rows if selected is None else selected
        vis = _flatten_visible_text(effective)
        for marker in (
            "diff --git a/src/auth/validator.py b/src/auth/validator.py",
            "fallback_allow_expired_7011",
            "enforce_strict_clock_8842",
            "reject_stale_nonce_9517",
            "audit_clock_boundary_6204",
            "build_verdict(issuer, audience, new_branch_04)",
        ):
            self.assertIn(marker, vis)

    def test_middle_native_compaction_checkpoint_and_encrypted_content_in_tight_window(self) -> None:
        """Middle native compaction checkpoints and encrypted_content paired units survive tight windows."""
        with self.subTest(case="middle_compaction_checkpoint_assistant"):
            checkpoint_item = {
                "type": "compaction",
                "encrypted_content": "OPAQUE_NATIVE_CHECKPOINT_BLOB_7741",
                "_issuer_kind": "openai_direct",
                "_issuer_model": "gpt-5.6",
            }
            head_rows: list[dict[str, Any]] = [
                {"role": "system", "content": "System instructions."},
                {"role": "user", "content": "認証モジュールの調査を開始して。公開は保留。"},
            ]
            middle_checkpoint: dict[str, Any] = {
                "role": "assistant",
                "content": "ここまでの履歴を整理した。" + ("補助メモを保持する。" * 35),
                "codex_reasoning_items": [checkpoint_item],
            }
            tail_user: dict[str, Any] = {
                "role": "user",
                "content": "次の確認へ進んで。",
            }
            rows = head_rows + _spent_redundant_turns() + [middle_checkpoint, tail_user]

            pinned_only = head_rows + [tail_user]
            pinned_plus_ckpt = head_rows + [middle_checkpoint, tail_user]
            orig_tok, _ = selection.count_messages_tokens(rows)
            pinned_tok, _ = selection.count_messages_tokens(pinned_only)
            ckpt_tok, _ = selection.count_messages_tokens(pinned_plus_ckpt)
            self.assertLess(pinned_tok, ckpt_tok)
            self.assertLess(ckpt_tok, orig_tok)

            # Tight window: cannot fit middle_checkpoint even after dropping all spent turns
            tight_window = pinned_tok + (ckpt_tok - pinned_tok) // 2
            self.assertGreater(tight_window, pinned_tok)
            self.assertLess(tight_window, ckpt_tok)

            frozen = copy.deepcopy(rows)
            sel_tight, _ = selection.project(rows, window=tight_window)
            self.assertEqual(rows, frozen)
            if sel_tight is not None:
                self._assert_structural_invariants(rows, sel_tight, window=tight_window)
            eff_tight = rows if sel_tight is None else sel_tight
            native_items = _all_native_items(eff_tight)
            self.assertTrue(
                any(
                    it.get("type") == "compaction"
                    and it.get("encrypted_content") == "OPAQUE_NATIVE_CHECKPOINT_BLOB_7741"
                    for it in native_items
                )
            )

            # Moderate pressure: spent turns pruned while middle checkpoint survives
            mod_window = ckpt_tok + 320
            self.assertLess(mod_window, orig_tok)
            sel_mod, _ = selection.project(rows, window=mod_window)
            self.assertEqual(rows, frozen)
            if sel_mod is not None:
                self._assert_structural_invariants(rows, sel_mod, window=mod_window)
            eff_mod = rows if sel_mod is None else sel_mod
            self.assertTrue(
                any(
                    it.get("type") == "compaction"
                    and it.get("encrypted_content") == "OPAQUE_NATIVE_CHECKPOINT_BLOB_7741"
                    for it in _all_native_items(eff_mod)
                )
            )

        with self.subTest(case="old_encrypted_reasoning_drops_while_current_turn_survives"):
            head_rows = [
                {"role": "system", "content": "System instructions."},
                {"role": "user", "content": "設定と履歴を確認して。公開は保留。"},
            ]
            old_pair_asst: dict[str, Any] = {
                "role": "assistant",
                "content": "検索結果を確認した。" + ("補助記録を残す。" * 35),
                "codex_reasoning_items": [
                    {
                        "type": "reasoning",
                        "encrypted_content": "OPAQUE_ENCRYPTED_REASONING_BLOB_8825",
                    }
                ],
                "tool_calls": [
                    {
                        "id": "call_native_pair",
                        "type": "function",
                        "function": {"name": "search_files", "arguments": '{"query":"old_symbol"}'},
                    }
                ],
            }
            old_pair_tool: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": "call_native_pair",
                "name": "search_files",
                "content": json.dumps({"matches": [{"path": "docs/notes.md", "line": 3, "text": "hit"}]}),
            }
            tail_user = {"role": "user", "content": "次へ進めて。"}
            cur_pair_asst: dict[str, Any] = {
                "role": "assistant",
                "content": "現在の手順を実行中。",
                "codex_reasoning_items": [
                    {
                        "type": "reasoning",
                        "encrypted_content": "CURRENT_TURN_ENCRYPTED_REASONING_BLOB_9901",
                    }
                ],
                "tool_calls": [
                    {
                        "id": "call_cur_pair",
                        "type": "function",
                        "function": {"name": "search_files", "arguments": '{"query":"cur_symbol"}'},
                    }
                ],
            }
            cur_pair_tool: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": "call_cur_pair",
                "name": "search_files",
                "content": json.dumps({"matches": [{"path": "docs/cur.md", "line": 1, "text": "cur"}]}),
            }
            rows = (
                head_rows
                + _spent_redundant_turns()
                + [old_pair_asst, old_pair_tool, tail_user, cur_pair_asst, cur_pair_tool]
            )

            pinned_with_current = head_rows + [tail_user, cur_pair_asst, cur_pair_tool]
            pinned_plus_old = head_rows + [old_pair_asst, old_pair_tool, tail_user, cur_pair_asst, cur_pair_tool]
            orig_tok, _ = selection.count_messages_tokens(rows)
            cur_tok, _ = selection.count_messages_tokens(pinned_with_current)
            old_tok, _ = selection.count_messages_tokens(pinned_plus_old)
            self.assertLess(cur_tok, old_tok)
            self.assertLess(old_tok, orig_tok)

            # Tight window fits pinned + current-turn encrypted chain once old middle encrypted reasoning is dropped.
            tight_window = cur_tok + (old_tok - cur_tok) // 2
            self.assertGreater(tight_window, cur_tok)
            self.assertLess(tight_window, old_tok)

            frozen = copy.deepcopy(rows)
            sel_tight, _ = selection.project(rows, window=tight_window)
            self.assertEqual(rows, frozen)
            self.assertIsNotNone(sel_tight)
            assert sel_tight is not None
            self._assert_structural_invariants(rows, sel_tight, window=tight_window)
            kept_items = _all_native_items(sel_tight)
            self.assertFalse(
                any(
                    it.get("encrypted_content") == "OPAQUE_ENCRYPTED_REASONING_BLOB_8825"
                    for it in kept_items
                )
            )
            self.assertTrue(
                any(
                    it.get("encrypted_content") == "CURRENT_TURN_ENCRYPTED_REASONING_BLOB_9901"
                    for it in kept_items
                )
            )

    def test_positive_spent_only_reduction_reduces_without_always_none(self) -> None:
        """Spent-only redundant history must genuinely reduce under pressure rather than returning None."""
        spent_shot_payload = "P" * 1600
        rows: list[dict[str, Any]] = [
            {"role": "system", "content": "System instructions."},
            {"role": "user", "content": "作業手順を確認して。公開は保留。"},
            *_spent_redundant_turns(),
            {
                "role": "assistant",
                "content": "古いダイアログを撮影する。",
                "tool_calls": [
                    {
                        "id": "call_spent_shot",
                        "type": "function",
                        "function": {"name": "capture_screen", "arguments": '{"target":"old_dialog"}'},
                    },
                    {
                        "id": "call_spent_lint",
                        "type": "function",
                        "function": {"name": "run_shell", "arguments": '{"cmd":"lint --all"}'},
                    },
                    {
                        "id": "call_spent_search",
                        "type": "function",
                        "function": {"name": "search_files", "arguments": '{"query":"deprecated_helper"}'},
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_spent_shot",
                "name": "capture_screen",
                "content": [
                    {"type": "text", "text": "screenshot captured old_dialog exit=0"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{spent_shot_payload}"},
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_spent_lint",
                "name": "run_shell",
                "content": "COMMAND lint --all exit=0\nOK: 0 errors\n"
                + "\n".join(
                    f"[ok] src/mod_{i:02d}.py SPENT_LINT_SENTINEL_{i:02d} passed cleanly"
                    for i in range(50)
                ),
            },
            {
                "role": "tool",
                "tool_call_id": "call_spent_search",
                "name": "search_files",
                "content": json.dumps(
                    {
                        "matches": [
                            {
                                "path": f"docs/old_{i:02d}.md",
                                "line": i + 1,
                                "text": f"SPENT_SEARCH_SENTINEL_{i:02d} padding padding",
                            }
                            for i in range(25)
                        ]
                    }
                ),
            },
            {"role": "assistant", "content": "前回の補助確認と整形チェックを完了した。"},
            {"role": "user", "content": "次の作業方針を教えて。"},
        ]

        pinned_only = [rows[0], rows[1], rows[-1]]
        orig_tok, _ = selection.count_messages_tokens(rows)
        pinned_tok, _ = selection.count_messages_tokens(pinned_only)
        self.assertLess(pinned_tok, orig_tok)

        window = pinned_tok + max(350, (orig_tok - pinned_tok) // 4)
        self.assertGreater(window, pinned_tok)
        self.assertLess(window, orig_tok)

        frozen = copy.deepcopy(rows)
        selected, _ = selection.project(rows, window=window)
        self.assertEqual(rows, frozen)
        self.assertIsNotNone(selected)
        assert selected is not None
        self._assert_structural_invariants(rows, selected, window=window)
        self.assertLess(selection.count_messages_tokens(selected)[0], orig_tok)

        vis = _flatten_visible_text(selected)
        self.assertIn("公開は保留", vis)
        self.assertIn("次の作業方針を教えて。", vis)
        self.assertNotIn("SPENT_DUP_CFG_LINE_64", vis)
        self.assertNotIn("SPENT_WRITE_LINE_54", vis)
        self.assertNotIn("SPENT_LINT_SENTINEL_49", vis)
        self.assertNotIn("SPENT_SEARCH_SENTINEL_24", vis)
        self.assertNotIn("P" * 200, "\n".join(_all_image_urls(selected)))


if __name__ == "__main__":
    unittest.main()
