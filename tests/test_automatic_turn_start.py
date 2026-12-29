"""Isolated integration test for real automatic turn-start compaction dispatch.

Scope label: dispatcher-level integration test ONLY (NOT a full live turn).
Exercises pinned Hermes ``agent.turn_context_compaction.run_turn_start_compaction``
against a real isolated ``AIAgent`` (``context_length >= 64000``), real
``_preflight_compression``, real ``hermes-context-compiler`` ``Compiler.compress``
and ``select_context`` (observed strictly via ``unittest.mock.patch.object(..., wraps=...)``
without substitutes or patched gating), real host request assembly and payload build
on an in-memory synthetic transport, and a genuine temporary ``hermes_state.SessionDB``
reopened independently.

Explicit scope limitations (not covered by this dispatcher-level test):
- Does not execute a full live ``run_conversation`` loop, model inference request,
  network I/O, tool execution loop, or post-turn assistant/user DB commit path.
- Verifies both the over-window committed-progress path (where compiled fit rows
  commit without stock compression while the original SessionDB transcript remains
  retrievable via ``include_compacted=True``) and the in-window deferred-fit control
  path (where canonical history and default SessionDB view stay unmodified).
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import inspect
import json
import logging
import os
import pathlib
import tempfile
import time
import types
import unittest
from typing import Any
from unittest import mock

# Import helper functions/classes ONLY (never import unittest.TestCase subclasses
# into this module namespace so unittest does not replay prior test suites).
from tests.test_host import (
    OfflineNetworkGuard,
    _SyntheticChatCompletionsTransport,
    _admit_agent_turn,
    _assemble_and_capture_chat_messages,
    _assert_hermes_module_identity,
    _build_isolated_agent,
    _install_candidate_plugin,
    _isolated_roots_env,
    _require_isolated_offline_host_env,
    _write_config,
)
from tests.test_selection import _oracle_decode_visible

_HERMES_SRC = _require_isolated_offline_host_env()
_LOGGER = logging.getLogger(__name__)

_SYSTEM_PROMPT = "あなたは認証修正エージェント。"
_USER_MESSAGE = "src/auth/session.py の B を調査して次に何をする？"
_REMOVABLE_SENTINEL = "REMOVABLE_SUCCESS_SENTINEL_9911"
_AGENTS_RULE = "AGENTS_ORIGINAL_RULE_MARKER: Never skip compiler before stock compression."
_PROTECTED_SPEC = "PROTECTED_USER_SPEC_MARKER"
_REVOCATION_TEXT = "公開は待って"
_FAILURE_EVIDENCE = "期限切れ時401想定→200"
_REQUIRED_TOOL_CALL_IDS = frozenset({"call_agents_1", "call_verbose_ok", "call_evidence"})


def _flatten_rows(rows: list[dict[str, Any]]) -> str:
    return json.dumps(rows, ensure_ascii=False, sort_keys=True, default=str)


def _estimate_rough_tokens(rows: list[dict[str, Any]]) -> int:
    total_chars = 0
    for row in rows:
        content = row.get("content")
        if isinstance(content, str):
            total_chars += len(content)
        elif content is not None:
            total_chars += len(str(content))
    return total_chars // 4


def _build_seed_history(
    *,
    removable_repeats: int,
    preamble_turns: int,
    tail_turns: int,
) -> list[dict[str, Any]]:
    """Build synthetic persisted history with removable success, retained failure/revocation, AGENTS, and tail."""
    removable_block = (
        "exit_code=0\n"
        + (f"{_REMOVABLE_SENTINEL} verbose ok build step log line\n" * removable_repeats)
    )
    rows: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": (
                "実装と公開を許可。対象は src/auth/session.py。\n"
                f"{_PROTECTED_SPEC} must keep invariant clause for auth session."
            ),
        },
        {"role": "assistant", "content": "方針を確認した。"},
        {"role": "user", "content": _REVOCATION_TEXT},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_agents_1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path": "AGENTS.md"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_agents_1",
            "name": "read_file",
            "content": _AGENTS_RULE,
        },
        {"role": "assistant", "content": "AGENTS.md の規約を確認した。"},
        {"role": "user", "content": "ビルドログと認証テストを確認して。"},
    ]
    for i in range(preamble_turns):
        rows.append({"role": "assistant", "content": f"前提確認 {i:02d}: 実行準備完了。"})
        rows.append({"role": "user", "content": f"前提メモ {i:02d}: そのまま進めて。"})

    rows.extend(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_verbose_ok",
                        "type": "function",
                        "function": {
                            "name": "terminal",
                            "arguments": '{"command": "echo build_ok"}',
                        },
                    },
                    {
                        "id": "call_evidence",
                        "type": "function",
                        "function": {
                            "name": "terminal",
                            "arguments": '{"command": "pytest tests/test_session.py"}',
                        },
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_verbose_ok",
                "name": "terminal",
                "content": removable_block,
            },
            {
                "role": "tool",
                "tool_call_id": "call_evidence",
                "name": "terminal",
                "content": (
                    "RUN_RESULT scope=full target=src/auth/session.py "
                    "revision=abc1234 condition=os=linux exit=1\n"
                    "PASS A: ok\n"
                    f"FAIL B: {_FAILURE_EVIDENCE}\n"
                    "SUMMARY passed=1 failed=1"
                ),
            },
            {
                "role": "assistant",
                "content": f"未解決: FAIL B: {_FAILURE_EVIDENCE}。時計固定は未確認。",
            },
        ]
    )
    for i in range(tail_turns):
        rows.append({"role": "user", "content": f"確認メモ {i:02d}: 調査を続けて。"})
        rows.append(
            {
                "role": "assistant",
                "content": f"中間確認ステップ {i:02d}: 認証セッションの関連箇所を確認中。",
            }
        )
    return rows


def _persist_seed_history(db: Any, session_id: str, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        role = str(row["role"])
        content = str(row.get("content", ""))
        if role == "tool":
            db.append_message(
                session_id,
                role,
                content,
                tool_name=row.get("name"),
                tool_call_id=row.get("tool_call_id"),
            )
        elif role == "assistant" and row.get("tool_calls"):
            db.append_message(
                session_id,
                role,
                content,
                tool_calls=row["tool_calls"],
            )
        else:
            db.append_message(session_id, role, content)


def _strip_row_id(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in row.items() if k != "_row_id"} for row in rows]


def _canonical_conversation_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = {
            "role": row.get("role"),
            "content": row.get("content"),
        }
        if row.get("tool_calls"):
            item["tool_calls"] = row["tool_calls"]
        if row.get("tool_call_id") is not None:
            item["tool_call_id"] = row["tool_call_id"]
        if row.get("name") is not None:
            item["name"] = row["name"]
        out.append(item)
    return out


_PERSISTENCE_IDENTITY_KEYS = ("message_uid", "_db_persisted", "_row_id")
_NEW_EVENT_CAS_KEYS = frozenset({"_db_row_snapshot"})
_NEW_EVENT_ROW_ANNOTATION_KEYS = frozenset({"_db_persisted", "_row_id"})
_NEW_EVENT_ALLOWED_GETTER_KEYS: dict[str, frozenset[str]] = {
    "tool": frozenset(
        {"role", "content", "tool_call_id", "tool_name", "timestamp", "_tool_call_uid", "message_uid"}
    ),
    "summary": frozenset({"role", "content", "timestamp", "message_uid"}),
    "user": frozenset({"role", "content", "timestamp", "message_uid"}),
}
_EXPECTED_VERBOSE_TOOL_NAME = "terminal"
_EXPECTED_VERBOSE_TOOL_ARGS: dict[str, Any] = {"command": "echo build_ok"}
_EXPECTED_VERBOSE_TOOL_STUB = "[tool:terminal] command=echo build_ok status=unknown"


def _row_content_key(row: dict[str, Any]) -> str:
    stripped = {
        k: v
        for k, v in row.items()
        if k not in _PERSISTENCE_IDENTITY_KEYS
    }
    return json.dumps(
        stripped,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )


def _classify_originals_by_content(
    orig_rows: list[dict[str, Any]],
    *,
    reopened_active: list[dict[str, Any]],
    reopened_full: list[dict[str, Any]],
    reopened_inactive: list[dict[str, Any]],
) -> dict[str, Any]:
    """Classify each original persisted row by byte-identical content across DB views and detect changed-under-uid indices."""
    orig_keys = [_row_content_key(r) for r in orig_rows]

    def _build_view_index(
        view_rows: list[dict[str, Any]],
    ) -> tuple[dict[str, int], dict[Any, str], dict[Any, list[str]]]:
        counts: dict[str, int] = {}
        by_rid: dict[Any, str] = {}
        by_uid: dict[Any, list[str]] = {}
        for r in view_rows:
            k = _row_content_key(r)
            counts[k] = counts.get(k, 0) + 1
            rid = r.get("_row_id")
            if rid is not None:
                by_rid[rid] = k
            uid = r.get("message_uid")
            if uid is not None:
                by_uid.setdefault(uid, []).append(k)
        return counts, by_rid, by_uid

    active_counts, active_by_rid, active_by_uid = _build_view_index(reopened_active)
    full_counts, full_by_rid, full_by_uid = _build_view_index(reopened_full)
    inactive_counts, inactive_by_rid, inactive_by_uid = _build_view_index(reopened_inactive)

    assigned: list[str | None] = [None] * len(orig_rows)

    def _assign_tier(
        tier_name: str,
        counts: dict[str, int],
        by_rid: dict[Any, str],
        by_uid: dict[Any, list[str]],
        downstream_counts: tuple[dict[str, int], ...],
    ) -> None:
        for idx, orig_row in enumerate(orig_rows):
            if assigned[idx] is not None:
                continue
            key = orig_keys[idx]
            if counts.get(key, 0) <= 0:
                continue
            rid = orig_row.get("_row_id")
            uid = orig_row.get("message_uid")
            rid_match = rid is not None and by_rid.get(rid) == key
            uid_match = uid is not None and key in by_uid.get(uid, ())
            if rid_match or uid_match:
                assigned[idx] = tier_name
                counts[key] -= 1
                for dc in downstream_counts:
                    if dc.get(key, 0) > 0:
                        dc[key] -= 1
        for idx in range(len(orig_rows)):
            if assigned[idx] is not None:
                continue
            key = orig_keys[idx]
            if counts.get(key, 0) > 0:
                assigned[idx] = tier_name
                counts[key] -= 1
                for dc in downstream_counts:
                    if dc.get(key, 0) > 0:
                        dc[key] -= 1

    _assign_tier(
        "active",
        active_counts,
        active_by_rid,
        active_by_uid,
        (full_counts, inactive_counts),
    )
    _assign_tier(
        "compaction_archived",
        full_counts,
        full_by_rid,
        full_by_uid,
        (inactive_counts,),
    )
    _assign_tier(
        "rewound",
        inactive_counts,
        inactive_by_rid,
        inactive_by_uid,
        (),
    )

    classes = [c if c is not None else "missing" for c in assigned]
    row_class_counts = {
        "active": 0,
        "compaction_archived": 0,
        "rewound": 0,
        "missing": 0,
    }
    for c in classes:
        row_class_counts[c] += 1

    reopened_all_by_row_id: dict[Any, dict[str, Any]] = {}
    reopened_all_no_row_id: list[dict[str, Any]] = []
    seen_no_rid: set[tuple[Any, str]] = set()
    for view_rows in (reopened_active, reopened_full, reopened_inactive):
        for row in view_rows:
            rid = row.get("_row_id")
            if rid is not None:
                reopened_all_by_row_id[rid] = row
            else:
                dedup_key = (row.get("message_uid"), _row_content_key(row))
                if dedup_key not in seen_no_rid:
                    seen_no_rid.add(dedup_key)
                    reopened_all_no_row_id.append(row)
    reopened_all_rows = list(reopened_all_by_row_id.values()) + reopened_all_no_row_id

    reopened_rows_by_uid: dict[Any, list[dict[str, Any]]] = {}
    for row in reopened_all_rows:
        uid = row.get("message_uid")
        if uid is not None:
            reopened_rows_by_uid.setdefault(uid, []).append(row)

    original_row_classes: list[dict[str, Any]] = []
    changed_uid_idx: list[int] = []
    changed_uid_details: list[dict[str, Any]] = []
    for orig_idx, orig_row in enumerate(orig_rows):
        rid = orig_row.get("_row_id")
        uid = orig_row.get("message_uid")
        orig_key = orig_keys[orig_idx]
        content_changed = False
        if uid is not None:
            for observed_row in reopened_rows_by_uid.get(uid, ()):
                if _row_content_key(observed_row) != orig_key:
                    content_changed = True
                    changed_uid_details.append(
                        {
                            "orig_index": orig_idx,
                            "orig_row_id": rid,
                            "observed_row_id": observed_row.get("_row_id"),
                            "message_uid": uid,
                            "role": observed_row.get("role"),
                            "orig_content_len": len(str(orig_row.get("content", ""))),
                            "new_content_len": len(str(observed_row.get("content", ""))),
                        }
                    )
        if content_changed:
            changed_uid_idx.append(orig_idx)
        original_row_classes.append(
            {
                "orig_index": orig_idx,
                "row_id": rid,
                "message_uid": uid,
                "role": orig_row.get("role"),
                "class": classes[orig_idx],
                "content_changed_under_uid": content_changed,
            }
        )

    return {
        "classes": classes,
        "changed_uid_idx": changed_uid_idx,
        "row_class_counts": row_class_counts,
        "original_row_classes": original_row_classes,
        "changed_uid_details": changed_uid_details,
    }


def _compact_row_meta(row: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return compact non-sensitive structural metadata for one conversation row."""
    if not isinstance(row, dict):
        return None
    content = row.get("content")
    content_serial = (
        content
        if isinstance(content, str)
        else json.dumps(content, sort_keys=True, ensure_ascii=False, default=str)
    )
    tool_calls = row.get("tool_calls")
    tc_ids = (
        [tc.get("id") for tc in tool_calls if isinstance(tc, dict)]
        if isinstance(tool_calls, list)
        else []
    )
    return {
        "role": row.get("role"),
        "message_uid": row.get("message_uid"),
        "row_id": row.get("_row_id"),
        "tool_call_id": row.get("tool_call_id"),
        "tool_name": row.get("tool_name"),
        "tool_call_uid": row.get("_tool_call_uid"),
        "timestamp": row.get("timestamp"),
        "tool_call_ids": tc_ids,
        "content_len": len(content_serial),
        "content_sha12": hashlib.sha256(content_serial.encode("utf-8", "replace")).hexdigest()[:12],
        "has_summary_marker": "[HCC COMPACTED SUMMARY]" in content_serial,
        "keys": sorted(str(k) for k in row.keys()),
    }


def _collect_db_originals_diagnostics(
    frozen_originals: list[dict[str, Any]],
    *,
    active_rows: list[dict[str, Any]],
    full_rows: list[dict[str, Any]],
    inactive_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build compact non-sensitive diagnostics comparing frozen originals against real SessionDB views."""
    n_orig = len(frozen_originals)
    orig_keys = [_row_content_key(r) for r in frozen_originals]
    orig_uids = [r.get("message_uid") for r in frozen_originals]
    non_null_orig_uids = [u for u in orig_uids if u is not None]
    orig_uid_set = set(non_null_orig_uids)

    def _diagnose_view(view_rows: list[dict[str, Any]]) -> dict[str, Any]:
        prefix_exact = len(view_rows) >= n_orig and view_rows[:n_orig] == frozen_originals
        first_diff: dict[str, Any] | None = None
        if not prefix_exact:
            for idx in range(n_orig):
                if idx >= len(view_rows):
                    first_diff = {
                        "index": idx,
                        "expected": _compact_row_meta(frozen_originals[idx]),
                        "actual": None,
                        "differing_keys": ["<missing_row>"],
                    }
                    break
                if view_rows[idx] != frozen_originals[idx]:
                    all_keys = sorted(
                        set(frozen_originals[idx].keys()) | set(view_rows[idx].keys())
                    )
                    diff_keys = [
                        str(k)
                        for k in all_keys
                        if frozen_originals[idx].get(k) != view_rows[idx].get(k)
                    ]
                    first_diff = {
                        "index": idx,
                        "expected": _compact_row_meta(frozen_originals[idx]),
                        "actual": _compact_row_meta(view_rows[idx]),
                        "differing_keys": diff_keys,
                    }
                    break

        view_keys = [_row_content_key(r) for r in view_rows]
        positions_by_content: dict[str, list[int]] = {}
        positions_by_uid: dict[Any, list[int]] = {}
        for pos, (vr, vk) in enumerate(zip(view_rows, view_keys)):
            positions_by_content.setdefault(vk, []).append(pos)
            vuid = vr.get("message_uid")
            if vuid is not None:
                positions_by_uid.setdefault(vuid, []).append(pos)

        exact_missing: list[int] = []
        exact_duplicated: list[int] = []
        exact_moved: list[list[int]] = []
        content_missing: list[int] = []
        uid_missing: list[int] = []
        uid_changed_dict: list[int] = []
        uid_changed_content: list[int] = []
        uid_dup_counts: dict[str, int] = {}
        present_uid_first_pos: list[int] = []
        matched_view_positions: set[int] = set()

        for orig_idx, (orig_row, orig_key, orig_uid) in enumerate(
            zip(frozen_originals, orig_keys, orig_uids)
        ):
            cand_positions = positions_by_content.get(orig_key, [])
            if not cand_positions:
                content_missing.append(orig_idx)
            exact_pos = [p for p in cand_positions if view_rows[p] == orig_row]
            if not exact_pos:
                exact_missing.append(orig_idx)
            else:
                matched_view_positions.update(exact_pos)
                if len(exact_pos) > 1:
                    exact_duplicated.append(orig_idx)
                if orig_idx not in exact_pos:
                    exact_moved.append([orig_idx, exact_pos[0]])
            if orig_uid is not None:
                upos = positions_by_uid.get(orig_uid, [])
                if not upos:
                    uid_missing.append(orig_idx)
                else:
                    matched_view_positions.update(upos)
                    present_uid_first_pos.append(upos[0])
                    if len(upos) > 1:
                        uid_dup_counts[str(orig_uid)] = len(upos)
                    if any(view_rows[p] != orig_row for p in upos):
                        uid_changed_dict.append(orig_idx)
                    if any(view_keys[p] != orig_key for p in upos):
                        uid_changed_content.append(orig_idx)

        uid_order_increasing = all(
            present_uid_first_pos[i] < present_uid_first_pos[i + 1]
            for i in range(len(present_uid_first_pos) - 1)
        )
        extra_positions = [
            p
            for p, vr in enumerate(view_rows)
            if p not in matched_view_positions
            and (vr.get("message_uid") is None or vr.get("message_uid") not in orig_uid_set)
        ]
        return {
            "row_count": len(view_rows),
            "prefix_exact_equal": prefix_exact,
            "first_prefix_diff": first_diff,
            "exact_missing_count": len(exact_missing),
            "exact_missing_sample": exact_missing[:12],
            "exact_duplicated_count": len(exact_duplicated),
            "exact_duplicated_sample": exact_duplicated[:12],
            "exact_moved_count": len(exact_moved),
            "exact_moved_sample": exact_moved[:12],
            "content_missing_count": len(content_missing),
            "content_missing_sample": content_missing[:12],
            "uid_missing_count": len(uid_missing),
            "uid_missing_sample": uid_missing[:12],
            "uid_duplicate_counts": uid_dup_counts,
            "uid_changed_dict_sample": uid_changed_dict[:12],
            "uid_changed_content_sample": uid_changed_content[:12],
            "uid_order_increasing": uid_order_increasing,
            "extra_count": len(extra_positions),
            "extras_sample": [
                {"view_idx": p, "meta": _compact_row_meta(view_rows[p])}
                for p in extra_positions[:12]
            ],
        }

    cross_view = _classify_originals_by_content(
        frozen_originals,
        reopened_active=active_rows,
        reopened_full=full_rows,
        reopened_inactive=inactive_rows,
    )
    return {
        "frozen_count": n_orig,
        "frozen_uid_count": len(non_null_orig_uids),
        "frozen_unique_uid_count": len(orig_uid_set),
        "cross_view_row_class_counts": cross_view["row_class_counts"],
        "cross_view_changed_uid_idx": cross_view["changed_uid_idx"],
        "active": _diagnose_view(active_rows),
        "full": _diagnose_view(full_rows),
        "inactive": _diagnose_view(inactive_rows),
    }


def _read_session_db_views(
    db: Any,
    session_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Read (active, include_compacted, include_inactive) views from an open SessionDB."""
    return (
        db.get_messages_as_conversation(session_id),
        db.get_messages_as_conversation(session_id, include_compacted=True),
        db.get_messages_as_conversation(session_id, include_inactive=True),
    )


def _reopen_session_db_views(
    hermes_state_mod: Any,
    db_path: pathlib.Path,
    session_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Reopen SessionDB independently and read (active, include_compacted, include_inactive) views."""
    reopened_db = hermes_state_mod.SessionDB(db_path)
    try:
        return _read_session_db_views(reopened_db, session_id)
    finally:
        reopened_db.close()


def _reopen_session_db_raw_messages(
    hermes_state_mod: Any,
    db_path: pathlib.Path,
    session_id: str,
) -> list[dict[str, Any]]:
    """Reopen SessionDB independently and read raw rows via get_messages(include_compacted=True)."""
    reopened_db = hermes_state_mod.SessionDB(db_path)
    try:
        return reopened_db.get_messages(session_id, include_compacted=True)
    finally:
        reopened_db.close()


_X1_SYSTEM_OVERHEAD_MARKER = "HCC_X1_SYSTEM_OVERHEAD_MARKER"


def _build_synthetic_overhead_system_prompt(base_prompt: str, repeat_blocks: int) -> str:
    if repeat_blocks <= 0:
        return base_prompt
    block = (
        f"\n[synthetic_system_policy_block {_X1_SYSTEM_OVERHEAD_MARKER}] "
        + ("verify deterministic auth invariants without external calls; " * 16)
    )
    return base_prompt + (block * repeat_blocks)


def _build_x1_seed_history(
    *,
    removable_repeats: int,
    preamble_turns: int,
    tail_turns: int,
    retained_turns: int,
    retained_words_per_turn: int,
    pad_user_rows: bool = True,
) -> list[dict[str, Any]]:
    """Build automatic turn-start over-window seed history plus non-removable neutral turns so compiled rows fit budget while leaving headroom below context_length."""
    rows = _build_seed_history(
        removable_repeats=removable_repeats,
        preamble_turns=preamble_turns,
        tail_turns=tail_turns,
    )
    for i in range(max(0, retained_turns)):
        pad = f"session_audit_note_{i:02d} " * max(1, retained_words_per_turn)
        user_content = (
            f"確認記録 {i:02d}: 認証セッション仕様の補助メモ。 {pad}"
            if pad_user_rows
            else f"確認記録 {i:02d}: 認証セッション仕様の補助メモ。"
        )
        rows.append(
            {
                "role": "user",
                "content": user_content,
            }
        )
        rows.append(
            {
                "role": "assistant",
                "content": f"確認応答 {i:02d}: 仕様メモを受領しました。 {pad}",
            }
        )
    return rows


class _SyntheticOverflowError(Exception):
    """Synthetic offline provider context-overflow error."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _construct_turn_retry_state(turn_retry_mod: Any) -> Any:
    """Instantiate Hermes TurnRetryState by inspecting its runtime signature without guessing positional args."""
    cls = getattr(turn_retry_mod, "TurnRetryState")
    sig = inspect.signature(cls)
    kwargs: dict[str, Any] = {}
    for name, param in sig.parameters.items():
        if name == "self" or param.default is not inspect.Parameter.empty:
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        lname = name.lower()
        if "max" in lname:
            kwargs[name] = 2
        elif lname.startswith(("is_", "has_", "should_", "did_")) or "flag" in lname:
            kwargs[name] = False
        elif any(k in lname for k in ("count", "attempt", "retry", "token", "budget")):
            kwargs[name] = 0
        elif any(k in lname for k in ("msg", "error", "reason", "id", "name")):
            kwargs[name] = ""
        else:
            kwargs[name] = None
    return cls(**kwargs)


def _classify_overflow_error(
    error_classifier_mod: Any,
    api_error: Exception,
    *,
    status_code: int,
) -> tuple[Any, bool]:
    """Classify synthetic overflow error via host classify_api_error (signature-inspected) with safe fallback."""
    overflow_reason = error_classifier_mod.FailoverReason.context_overflow
    classify_fn = getattr(error_classifier_mod, "classify_api_error", None)
    if callable(classify_fn):
        sig = inspect.signature(classify_fn)
        known: dict[str, Any] = {
            "error": api_error,
            "exc": api_error,
            "exception": api_error,
            "api_error": api_error,
            "err": api_error,
            "status_code": status_code,
            "provider": "openai",
            "api_mode": "chat_completions",
            "model": "gpt-4.1",
        }
        pos_args: list[Any] = []
        kw_args: dict[str, Any] = {}
        first_required_bound = False
        for name, param in sig.parameters.items():
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            if name in known:
                if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                    pos_args.append(known[name])
                else:
                    kw_args[name] = known[name]
                first_required_bound = True
            elif param.default is inspect.Parameter.empty and not first_required_bound:
                if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                    pos_args.append(api_error)
                else:
                    kw_args[name] = api_error
                first_required_bound = True
        try:
            classified = classify_fn(*pos_args, **kw_args)
            if getattr(classified, "reason", None) == overflow_reason:
                return classified, True
        except Exception:
            pass
    return (
        types.SimpleNamespace(
            reason=overflow_reason,
            retryable=True,
            should_compress=True,
            status_code=status_code,
            message=str(api_error),
        ),
        False,
    )


def _detect_compression_in_place(agent: Any, eng: Any) -> tuple[bool | None, str]:
    """Read effective compression_in_place flag from host agent, engine, or read-only config."""
    candidates: list[tuple[str, Any]] = [
        ("agent.compression_in_place", getattr(agent, "compression_in_place", None)),
        ("agent._compression_in_place", getattr(agent, "_compression_in_place", None)),
        ("engine.compression_in_place", getattr(eng, "compression_in_place", None)),
    ]
    stock = getattr(eng, "_stock", None)
    if stock is not None:
        candidates.append(
            ("stock.compression_in_place", getattr(stock, "compression_in_place", None))
        )
    bound_db = getattr(agent, "_session_db", None)
    if bound_db is None:
        bound_db = getattr(agent, "session_db", None)
    if bound_db is not None:
        candidates.append(
            ("session_db.compression_in_place", getattr(bound_db, "compression_in_place", None))
        )
    for src, val in candidates:
        if isinstance(val, bool):
            return val, src
    try:
        from hermes_cli import config as hcfg

        cfg = hcfg.load_config_readonly()
        if isinstance(cfg, dict):
            comp_cfg = cfg.get("compression")
            if isinstance(comp_cfg, dict):
                for key in ("in_place", "compression_in_place"):
                    val = comp_cfg.get(key)
                    if isinstance(val, bool):
                        return val, f"config.compression.{key}"
            top_val = cfg.get("compression_in_place")
            if isinstance(top_val, bool):
                return top_val, "config.compression_in_place"
    except Exception:
        pass
    return None, "unset"


def _make_compress_observer(
    orig_compress: Any,
    compress_calls: list[dict[str, Any]],
) -> Any:
    """Wrap bound Compiler.compress with its exact parameter signature for host kwarg filtering."""

    def _observe_compress(
        messages: list[dict[str, Any]],
        current_tokens: int | None = None,
        focus_topic: str | None = None,
        force: bool = False,
        memory_context: str = "",
    ) -> list[dict[str, Any]]:
        res = orig_compress(
            messages,
            current_tokens=current_tokens,
            focus_topic=focus_topic,
            force=force,
            memory_context=memory_context,
        )
        compress_calls.append(
            {
                "returned_new_list": res is not messages,
                "in_len": len(messages) if isinstance(messages, list) else -1,
                "out_len": len(res) if isinstance(res, list) else -1,
                "current_tokens": current_tokens,
                "force": bool(force),
            }
        )
        return res

    return _observe_compress


def _make_compress_signal_observer(
    orig_compress: Any,
    compress_calls: list[dict[str, Any]],
) -> Any:
    """Wrap bound Compiler.compress with exact params plus bypass_cooldown/fresh_summary to observe host kwarg delivery."""

    def _observe_compress_signal(
        messages: list[dict[str, Any]],
        current_tokens: int | None = None,
        focus_topic: str | None = None,
        force: bool = False,
        memory_context: str = "",
        bypass_cooldown: bool = False,
        fresh_summary: bool = False,
    ) -> list[dict[str, Any]]:
        res = orig_compress(
            messages,
            current_tokens=current_tokens,
            focus_topic=focus_topic,
            force=force,
            memory_context=memory_context,
        )
        compress_calls.append(
            {
                "returned_new_list": res is not messages,
                "in_len": len(messages) if isinstance(messages, list) else -1,
                "out_len": len(res) if isinstance(res, list) else -1,
                "current_tokens": current_tokens,
                "force": bool(force),
                "bypass_cooldown": bypass_cooldown,
                "fresh_summary": fresh_summary,
            }
        )
        return res

    return _observe_compress_signal


def _make_aux_llm_stub(
    summary_text: str = (
        "作業要約: src/auth/session.py の実装は許可継続、公開は保留(停止中)。"
        "FAIL B: 期限切れ時401想定→200 / 未再検証:B。"
    ),
) -> tuple[list[dict[str, Any]], Any]:
    aux_calls: list[dict[str, Any]] = []

    def _stub_call_llm(*args: Any, **kwargs: Any) -> Any:
        aux_calls.append(
            {
                "args": copy.deepcopy(args),
                "task": kwargs.get("task"),
                "messages": copy.deepcopy(kwargs.get("messages")),
                "max_tokens": kwargs.get("max_tokens"),
                "timeout": kwargs.get("timeout"),
            }
        )
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(
                        content=summary_text,
                        reasoning_content=None,
                    )
                )
            ]
        )

    return aux_calls, _stub_call_llm


def _make_failing_aux_llm_stub(
    exc: Exception | None = None,
) -> tuple[list[dict[str, Any]], Any]:
    aux_calls: list[dict[str, Any]] = []
    err = exc if exc is not None else RuntimeError("auxiliary.compression provider not configured")

    def _failing_call_llm(*args: Any, **kwargs: Any) -> Any:
        aux_calls.append(
            {
                "args": copy.deepcopy(args),
                "task": kwargs.get("task"),
                "messages": copy.deepcopy(kwargs.get("messages")),
                "max_tokens": kwargs.get("max_tokens"),
                "timeout": kwargs.get("timeout"),
            }
        )
        raise err

    return aux_calls, _failing_call_llm


def _invoke_compress_now(
    compress_now_fn: Any,
    *,
    agent: Any,
    conversation_history: list[dict[str, Any]],
    request: Any,
    task_id: str,
    system_message: str | None = None,
) -> Any:
    """Invoke pinned agent.conversation_compression_manual.compress_now by runtime signature inspection."""
    sig = inspect.signature(compress_now_fn)
    known: dict[str, Any] = {
        "agent": agent,
        "history": conversation_history,
        "request": request,
        "system_message": system_message,
        "task_id": task_id,
    }

    pos_args: list[Any] = []
    kw_args: dict[str, Any] = {}
    for name, param in sig.parameters.items():
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if name in known:
            val = known[name]
            if val is None and param.default is not inspect.Parameter.empty:
                continue
            if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                pos_args.append(val)
            else:
                kw_args[name] = val
        elif param.default is inspect.Parameter.empty:
            raise AssertionError(
                f"Unmapped required compress_now parameter {name!r}; "
                f"full signature={list(sig.parameters.keys())!r}"
            )
    return compress_now_fn(*pos_args, **kw_args)


def _apply_manual_compress_result(
    *,
    agent: Any,
    result: Any,
    prev_session_id: str | None,
    conv_comp_mod: Any,
) -> list[dict[str, Any]] | None:
    """Mirror hermes_cli.cli_session_mixin._manual_compress install/flush/finalize."""
    if getattr(result, "status", None) != "compressed":
        return None
    installed_history = result.after_messages
    if agent.session_id != prev_session_id:
        agent._flush_messages_to_session_db(installed_history, None)
    conv_comp_mod.finalize_context_engine_compression_notification(
        agent,
        committed=True,
    )
    return installed_history


def _extract_compress_now_messages(
    result: Any,
    fallback_history: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Extract resulting message list from compress_now return value or mutated history."""
    if isinstance(result, list) and all(isinstance(r, dict) for r in result):
        return result
    if isinstance(result, tuple):
        for item in result:
            if isinstance(item, list) and all(isinstance(r, dict) for r in item):
                return item
    if isinstance(result, dict):
        for key in (
            "after_messages",
            "messages",
            "conversation_history",
            "history",
            "compressed_messages",
        ):
            val = result.get(key)
            if isinstance(val, list) and all(isinstance(r, dict) for r in val):
                return val
    for attr in (
        "after_messages",
        "messages",
        "conversation_history",
        "history",
        "compressed_messages",
    ):
        val = getattr(result, attr, None)
        if isinstance(val, list) and all(isinstance(r, dict) for r in val):
            return val
    return fallback_history


def _make_signature_preserving_compress_observer(
    orig_compress: Any,
    compress_calls: list[dict[str, Any]],
) -> Any:
    """Wrap bound Compiler.compress while preserving its exact runtime signature for host kwarg filtering."""
    orig_sig = inspect.signature(orig_compress)

    def _observe_compress(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        bound = orig_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        messages = bound.arguments.get("messages")
        bypass_cooldown = (
            bound.arguments["bypass_cooldown"]
            if "bypass_cooldown" in bound.arguments
            else kwargs.get("bypass_cooldown")
        )
        res = orig_compress(*args, **kwargs)
        compress_calls.append(
            {
                "returned_new_list": res is not messages,
                "in_len": len(messages) if isinstance(messages, list) else -1,
                "out_len": len(res) if isinstance(res, list) else -1,
                "current_tokens": bound.arguments.get("current_tokens"),
                "force": bool(bound.arguments.get("force", False)),
                "bypass_cooldown": bypass_cooldown,
            }
        )
        return res

    _observe_compress.__signature__ = orig_sig  # type: ignore[attr-defined]
    _observe_compress.__wrapped__ = orig_compress  # type: ignore[attr-defined]
    return _observe_compress


class TestAutomaticTurnStartCompaction(unittest.TestCase):
    """Dispatcher-level automatic turn-start compaction integration tests (not full live turn)."""

    def setUp(self) -> None:
        # Install offline guard first so addCleanup tears it down last.
        self._net_guard = OfflineNetworkGuard(allow_loopback=False)
        self._net_guard.start()
        self.addCleanup(self._net_guard.stop)

        self._orig_cwd = os.getcwd()
        self.addCleanup(os.chdir, self._orig_cwd)

        self._orig_tempdir = tempfile.tempdir
        _require_isolated_offline_host_env()
        isolated_tmpdir = os.path.realpath(os.environ["TMPDIR"])
        self._tmp = tempfile.TemporaryDirectory(prefix="hcc_bj_auto_turn_", dir=isolated_tmpdir)
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(setattr, tempfile, "tempdir", self._orig_tempdir)
        tempfile.tempdir = None

        self.root = pathlib.Path(os.path.realpath(self._tmp.name))
        self.hermes_home = self.root / "hermes_home"
        self.work_cwd = self.root / "fixture_cwd"
        self.hermes_home.mkdir(mode=0o700, exist_ok=True)
        self.work_cwd.mkdir(mode=0o700, exist_ok=True)
        os.chdir(str(self.work_cwd))
        _install_candidate_plugin(self.hermes_home)

    def _isolated_env(
        self,
        hermes_home: pathlib.Path | None = None,
    ) -> dict[str, str]:
        return _isolated_roots_env(
            self.root,
            self.hermes_home if hermes_home is None else hermes_home,
        )

    def _assert_valid_tool_pairs(
        self,
        rows: list[dict[str, Any]],
        *,
        required_call_ids: frozenset[str],
    ) -> None:
        seen_ids: set[str] = set()
        idx = 0
        n = len(rows)
        while idx < n:
            row = rows[idx]
            role = row.get("role")
            tool_calls = row.get("tool_calls")
            if role == "tool":
                self.fail(f"gate:wire_tool_pairs_orphan_tool index={idx}")
            if role == "assistant" and isinstance(tool_calls, list) and tool_calls:
                declared: list[str] = []
                for tc in tool_calls:
                    self.assertIsInstance(tc, dict, "gate:tool_call_shape")
                    tc_id = tc.get("id")
                    self.assertIsInstance(tc_id, str, "gate:tool_call_id_type")
                    self.assertTrue(tc_id, "gate:tool_call_id_nonempty")
                    self.assertNotIn(tc_id, declared, "gate:tool_call_id_unique")
                    declared.append(tc_id)
                j = idx + 1
                matched: list[str] = []
                while j < n and rows[j].get("role") == "tool":
                    tid = rows[j].get("tool_call_id")
                    self.assertIsInstance(tid, str, "gate:tool_result_id_type")
                    self.assertIn(tid, declared, "gate:tool_result_id_declared")
                    self.assertNotIn(tid, matched, "gate:tool_result_id_unique")
                    matched.append(tid)
                    j += 1
                self.assertEqual(set(matched), set(declared), "gate:tool_pair_complete")
                seen_ids.update(declared)
                idx = j
                continue
            idx += 1
        self.assertTrue(required_call_ids.issubset(seen_ids), "gate:required_tool_pairs_present")

    def _size_seed_history_for_automatic_trigger(
        self,
        eng: Any,
        *,
        preamble_turns: int,
        tail_turns: int,
    ) -> list[dict[str, Any]]:
        import selection

        user_row = {"role": "user", "content": _USER_MESSAGE}
        system_row = {"role": "system", "content": _SYSTEM_PROMPT}

        base_seed = _build_seed_history(
            removable_repeats=1,
            preamble_turns=preamble_turns,
            tail_turns=tail_turns,
        )
        probe_seed = _build_seed_history(
            removable_repeats=11,
            preamble_turns=preamble_turns,
            tail_turns=tail_turns,
        )
        base_tokens, _ = selection.count_messages_tokens(base_seed + [user_row])
        probe_tokens, _ = selection.count_messages_tokens(probe_seed + [user_row])
        delta_10 = probe_tokens - base_tokens
        self.assertGreater(delta_10, 0, "gate:fixture_token_delta_positive")

        target_raw = max(eng.context_length + 8000, int(eng.context_length * 1.15))
        removable_repeats = max(50, ((target_raw - base_tokens) * 10) // delta_10 + 16)

        for _ in range(5):
            seed = _build_seed_history(
                removable_repeats=removable_repeats,
                preamble_turns=preamble_turns,
                tail_turns=tail_turns,
            )
            turn_probe = seed + [user_row]
            with_sys_probe = [system_row] + turn_probe
            raw_tok, _ = selection.count_messages_tokens(turn_probe)
            rough_tok = _estimate_rough_tokens(turn_probe)
            preflight_ok = (
                eng.should_compress_preflight(turn_probe)
                and eng.should_compress_preflight(with_sys_probe)
            )
            defer_raw = eng.should_defer_preflight_to_real_usage(raw_tok)
            defer_rough = eng.should_defer_preflight_to_real_usage(rough_tok)
            content_ok = (
                eng.has_content_to_compress(turn_probe)
                and eng.has_content_to_compress(with_sys_probe)
            )
            if raw_tok > eng.context_length and preflight_ok and content_ok and not defer_raw and not defer_rough:
                return seed
            removable_repeats = int(removable_repeats * 1.4) + 64

        return _build_seed_history(
            removable_repeats=removable_repeats,
            preamble_turns=preamble_turns,
            tail_turns=tail_turns,
        )

    def _size_seed_history_for_in_window_trigger(
        self,
        eng: Any,
        agent: Any,
        request_token_fn: Any,
        *,
        preamble_turns: int,
        tail_turns: int,
    ) -> list[dict[str, Any]]:
        import selection

        user_row = {"role": "user", "content": _USER_MESSAGE}
        system_row = {"role": "system", "content": _SYSTEM_PROMPT}
        effective_budget = min(eng.threshold_tokens, eng.context_length)
        self.assertLess(
            effective_budget,
            eng.context_length,
            "gate:in_window_budget_below_context_length",
        )

        base_seed = _build_seed_history(
            removable_repeats=1,
            preamble_turns=preamble_turns,
            tail_turns=tail_turns,
        )
        probe_seed = _build_seed_history(
            removable_repeats=11,
            preamble_turns=preamble_turns,
            tail_turns=tail_turns,
        )
        base_req = request_token_fn(agent, base_seed + [user_row], _SYSTEM_PROMPT)
        probe_req = request_token_fn(agent, probe_seed + [user_row], _SYSTEM_PROMPT)
        delta_10 = probe_req - base_req
        self.assertGreater(delta_10, 0, "gate:in_window_fixture_token_delta_positive")

        target_req = (effective_budget + eng.context_length) // 2
        removable_repeats = max(10, ((target_req - base_req) * 10) // delta_10)

        for _ in range(8):
            seed = _build_seed_history(
                removable_repeats=removable_repeats,
                preamble_turns=preamble_turns,
                tail_turns=tail_turns,
            )
            turn_probe = seed + [user_row]
            with_sys_probe = [system_row] + turn_probe
            raw_tok, _ = selection.count_messages_tokens(turn_probe)
            rough_tok = _estimate_rough_tokens(turn_probe)
            req_tok = request_token_fn(agent, turn_probe, _SYSTEM_PROMPT)
            preflight_ok = (
                eng.should_compress_preflight(turn_probe)
                and eng.should_compress_preflight(with_sys_probe)
            )
            defer_raw = eng.should_defer_preflight_to_real_usage(raw_tok)
            defer_rough = eng.should_defer_preflight_to_real_usage(rough_tok)
            defer_req = eng.should_defer_preflight_to_real_usage(req_tok)
            content_ok = (
                eng.has_content_to_compress(turn_probe)
                and eng.has_content_to_compress(with_sys_probe)
            )
            if (
                effective_budget < raw_tok <= eng.context_length
                and effective_budget < req_tok <= eng.context_length
                and preflight_ok
                and content_ok
                and not defer_raw
                and not defer_rough
                and not defer_req
            ):
                return seed
            if max(req_tok, raw_tok) > eng.context_length:
                overshoot = max(req_tok, raw_tok)
                removable_repeats = max(
                    1,
                    int(removable_repeats * target_req / max(1, overshoot)),
                )
            else:
                undershoot = min(req_tok, raw_tok)
                step = max(16, ((target_req - undershoot) * 10) // delta_10)
                removable_repeats += step

        return _build_seed_history(
            removable_repeats=removable_repeats,
            preamble_turns=preamble_turns,
            tail_turns=tail_turns,
        )

    def test_automatic_turn_start_dispatcher_skips_stock_on_fit_and_preserves_session_db(
        self,
    ) -> None:
        """Over-window run_turn_start_compaction triggers real engine.compress before select_context, commits compiled progress without stock, projects wire, and preserves retrievable SessionDB original."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import context_engine as agent_context_engine
            from agent import turn_context as agent_turn_context
            from agent import turn_context_compaction as agent_turn_context_compaction

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "bj_auto_turn_start_session_1"
            db = hermes_state.SessionDB(db_path)
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                self.assertEqual(eng.name, "hermes-context-compiler", "gate:compiler_engine_loaded")
                self.assertIsNotNone(eng._stock, "gate:stock_delegate_bound")
                initial_stock = eng._stock
                self.assertGreaterEqual(eng.context_length, 64000, "gate:context_length_ge_64000")
                self.assertGreater(eng.threshold_tokens, 0, "gate:threshold_tokens_positive")
                self.assertLess(
                    eng.threshold_tokens,
                    eng.context_length,
                    "gate:threshold_below_context_length",
                )
                effective_budget = min(eng.threshold_tokens, eng.context_length)

                self.assertEqual(agent.session_id, session_id, "gate:host_session_id_bound")
                bound_db = getattr(agent, "_session_db", None)
                if bound_db is None:
                    bound_db = getattr(agent, "session_db", None)
                self.assertIs(bound_db, db, "gate:host_session_db_bound")
                self.assertEqual(eng._current_session_id(), session_id, "gate:engine_session_id_bound")

                protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
                protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
                preamble_turns = max(0, (protect_first - 5 + 1) // 2)
                tail_turns = max(12, protect_first + protect_last + 6)

                seed_rows = self._size_seed_history_for_automatic_trigger(
                    eng,
                    preamble_turns=preamble_turns,
                    tail_turns=tail_turns,
                )
                _persist_seed_history(db, session_id, seed_rows)

                persisted_history = db.get_messages_as_conversation(session_id)
                self.assertEqual(
                    len(persisted_history),
                    len(seed_rows),
                    "gate:session_db_roundtrip_count",
                )
                frozen_persisted = copy.deepcopy(persisted_history)
                self.assertIn(
                    _REMOVABLE_SENTINEL,
                    _flatten_rows(persisted_history),
                    "gate:persisted_contains_removable_sentinel",
                )
                self._assert_valid_tool_pairs(
                    persisted_history,
                    required_call_ids=_REQUIRED_TOOL_CALL_IDS,
                )

                turn_messages = copy.deepcopy(persisted_history) + [
                    {"role": "user", "content": _USER_MESSAGE}
                ]
                current_turn_user_idx = len(turn_messages) - 1
                frozen_turn_messages = copy.deepcopy(turn_messages)

                raw_tokens, _ = selection.count_messages_tokens(turn_messages)
                rough_tokens = _estimate_rough_tokens(turn_messages)
                with_sys_messages = [{"role": "system", "content": _SYSTEM_PROMPT}] + turn_messages
                self.assertGreater(raw_tokens, eng.context_length, "gate:raw_exceeds_context_length")
                self.assertGreater(raw_tokens, effective_budget, "gate:raw_exceeds_threshold")
                self.assertTrue(
                    eng.should_compress_preflight(turn_messages),
                    "gate:preflight_threshold_exceeded",
                )
                self.assertTrue(
                    eng.has_content_to_compress(turn_messages),
                    "gate:has_content_to_compress",
                )
                self.assertTrue(
                    eng.has_content_to_compress(with_sys_messages),
                    "gate:has_content_to_compress_with_system",
                )
                self.assertFalse(
                    eng.should_defer_preflight_to_real_usage(raw_tokens),
                    "gate:preflight_not_deferred_raw",
                )
                self.assertFalse(
                    eng.should_defer_preflight_to_real_usage(rough_tokens),
                    "gate:preflight_not_deferred_rough",
                )
                self.assertEqual(eng.compression_count, 0, "gate:initial_compression_count_zero")
                self.assertEqual(eng.last_prompt_tokens, 0, "gate:no_synthetic_usage_injected")

                # Real turn prologue once before turn-start compaction and request assembly.
                _admit_agent_turn(agent, admission_ts=time.time())
                pre_commit_request_tokens = agent_turn_context._preflight_request_tokens(
                    agent,
                    frozen_turn_messages,
                    _SYSTEM_PROMPT,
                )

                transport = _SyntheticChatCompletionsTransport()
                order_tracker = mock.Mock()
                with (
                    mock.patch.object(
                        agent_turn_context_compaction,
                        "_preflight_compression",
                        wraps=agent_turn_context_compaction._preflight_compression,
                    ) as preflight_spy,
                    mock.patch.object(eng, "compress", wraps=eng.compress) as compress_spy,
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as stock_compress_spy,
                    mock.patch.object(
                        eng,
                        "select_context",
                        wraps=eng.select_context,
                    ) as select_spy,
                ):
                    order_tracker.attach_mock(preflight_spy, "preflight_compression")
                    order_tracker.attach_mock(compress_spy, "engine_compress")
                    order_tracker.attach_mock(stock_compress_spy, "stock_compress")
                    order_tracker.attach_mock(select_spy, "select_context")

                    outcome = agent_turn_context_compaction.run_turn_start_compaction(
                        agent,
                        messages=turn_messages,
                        system_message=_SYSTEM_PROMPT,
                        active_system_prompt=_SYSTEM_PROMPT,
                        conversation_history=persisted_history,
                        current_turn_user_idx=current_turn_user_idx,
                        user_message=_USER_MESSAGE,
                        effective_task_id="bj_auto_turn_start_task_1",
                    )

                    self.assertTrue(hasattr(outcome, "messages"), "gate:outcome_has_messages")
                    self.assertTrue(
                        hasattr(outcome, "active_system_prompt"),
                        "gate:outcome_has_active_system_prompt",
                    )
                    self.assertIsInstance(outcome.messages, list, "gate:outcome_messages_list")
                    self.assertTrue(outcome.messages, "gate:outcome_messages_nonempty")
                    self.assertIsInstance(
                        outcome.active_system_prompt,
                        str,
                        "gate:outcome_active_system_prompt_str",
                    )
                    self.assertTrue(
                        outcome.active_system_prompt.strip(),
                        "gate:outcome_active_system_prompt_nonempty",
                    )

                    # Gate: automatic preflight invoked real engine.compress BEFORE any send selection,
                    # without force=True, and skipped stock compression because compiled output fits.
                    self.assertEqual(
                        preflight_spy.call_count,
                        1,
                        "gate:preflight_compression_invoked_once",
                    )
                    self.assertEqual(
                        compress_spy.call_count,
                        1,
                        "gate:engine_compress_invoked_once",
                    )
                    self.assertEqual(
                        stock_compress_spy.call_count,
                        0,
                        "gate:stock_compress_skipped_on_fit",
                    )
                    self.assertEqual(
                        select_spy.call_count,
                        0,
                        "gate:no_select_context_before_assembly",
                    )
                    self.assertIs(eng._stock, initial_stock, "gate:stock_delegate_stable")
                    self.assertEqual(eng.compression_count, 0, "gate:compression_count_zero_on_fit")

                    call_args = compress_spy.call_args
                    self.assertIsNotNone(call_args, "gate:engine_compress_call_args_present")
                    assert call_args is not None
                    if "force" in call_args.kwargs:
                        compress_force = bool(call_args.kwargs["force"])
                    elif len(call_args.args) >= 4:
                        compress_force = bool(call_args.args[3])
                    else:
                        compress_force = False
                    self.assertFalse(compress_force, "gate:engine_compress_unforced")

                    self.assertFalse(
                        outcome.blocked,
                        "gate:outcome_not_blocked_on_over_window_commit",
                    )
                    post_commit_request_tokens = agent_turn_context._preflight_request_tokens(
                        agent,
                        outcome.messages,
                        outcome.active_system_prompt or "",
                    )
                    self.assertLessEqual(
                        post_commit_request_tokens,
                        eng.context_length,
                        "gate:post_commit_request_within_context_length",
                    )
                    self.assertEqual(
                        persisted_history,
                        frozen_persisted,
                        "gate:conversation_history_unmutated",
                    )
                    self.assertTrue(
                        agent_turn_context.compression_made_progress(
                            len(frozen_turn_messages),
                            len(outcome.messages),
                            pre_commit_request_tokens,
                            post_commit_request_tokens,
                        ),
                        "gate:committed_progress_recognized_by_host",
                    )
                    frozen_committed_outcome_messages = copy.deepcopy(outcome.messages)

                    # Feed actual CompactionOutcome into real host request assembly + payload build.
                    post_user_idx = len(outcome.messages) - 1
                    self.assertEqual(
                        outcome.messages[post_user_idx].get("role"),
                        "user",
                        "gate:post_outcome_tail_is_user",
                    )
                    self.assertEqual(
                        outcome.messages[post_user_idx].get("content"),
                        _USER_MESSAGE,
                        "gate:post_outcome_tail_matches_user_message",
                    )

                    wire_api, _, _ = _assemble_and_capture_chat_messages(
                        agent,
                        outcome.messages,
                        current_turn_user_idx=post_user_idx,
                        active_system_prompt=outcome.active_system_prompt,
                        transport=transport,
                        api_request_id="bj_auto_turn_start_req_1",
                        effective_task_id="bj_auto_turn_start_task_1",
                        turn_id="bj_auto_turn_start_turn_1",
                    )

                    self.assertGreaterEqual(
                        select_spy.call_count,
                        1,
                        "gate:select_context_invoked_on_assembly",
                    )
                    self.assertEqual(
                        stock_compress_spy.call_count,
                        0,
                        "gate:stock_compress_still_zero_after_assembly",
                    )
                    call_names = [call[0] for call in order_tracker.mock_calls]
                    self.assertIn("preflight_compression", call_names, "gate:order_has_preflight")
                    self.assertIn("engine_compress", call_names, "gate:order_has_engine_compress")
                    self.assertIn("select_context", call_names, "gate:order_has_select_context")
                    self.assertNotIn("stock_compress", call_names, "gate:order_no_stock_compress")
                    preflight_idx = call_names.index("preflight_compression")
                    compress_idx = call_names.index("engine_compress")
                    select_idx = call_names.index("select_context")
                    self.assertLess(
                        preflight_idx,
                        compress_idx,
                        "gate:preflight_before_engine_compress",
                    )
                    self.assertLess(
                        compress_idx,
                        select_idx,
                        "gate:engine_compress_before_select_context",
                    )

                # Wire capture assertions (parity: exclusions, tool pairs, protected evidence, original-only guidance).
                self.assertEqual(len(transport.captured_messages), 1, "gate:single_wire_capture")
                self.assertEqual(
                    outcome.messages,
                    frozen_committed_outcome_messages,
                    "gate:outcome_messages_unmutated_by_assembly",
                )
                wire_tokens, _ = selection.count_messages_tokens(wire_api)
                self.assertLessEqual(wire_tokens, effective_budget, "gate:wire_within_budget")
                self.assertLess(wire_tokens, raw_tokens, "gate:wire_strictly_smaller_than_raw")

                wire_flat = _flatten_rows(wire_api)
                self.assertNotIn(_REMOVABLE_SENTINEL, wire_flat, "gate:wire_removable_excluded")
                self.assertNotIn("synthetic-local-test-key", wire_flat, "gate:wire_no_key_leak")
                for msg in wire_api:
                    self.assertNotIn("message_uid", msg, "gate:wire_no_message_uid")
                    self.assertNotIn("_row_id", msg, "gate:wire_no_row_id")

                self._assert_valid_tool_pairs(
                    wire_api,
                    required_call_ids=_REQUIRED_TOOL_CALL_IDS,
                )

                verbose_wire_rows = [
                    r
                    for r in wire_api
                    if r.get("role") == "tool" and r.get("tool_call_id") == "call_verbose_ok"
                ]
                self.assertEqual(len(verbose_wire_rows), 1, "gate:wire_verbose_pair_retained")
                verbose_raw_rows = [
                    r
                    for r in frozen_persisted
                    if r.get("role") == "tool" and r.get("tool_call_id") == "call_verbose_ok"
                ]
                self.assertEqual(len(verbose_raw_rows), 1, "gate:raw_verbose_row_present")
                self.assertNotIn(
                    _REMOVABLE_SENTINEL,
                    str(verbose_wire_rows[0].get("content", "")),
                    "gate:wire_verbose_sentinel_dropped",
                )
                self.assertLess(
                    len(str(verbose_wire_rows[0].get("content", ""))),
                    len(str(verbose_raw_rows[0].get("content", ""))),
                    "gate:wire_verbose_content_compacted",
                )

                for marker in (
                    _PROTECTED_SPEC,
                    _REVOCATION_TEXT,
                    _FAILURE_EVIDENCE,
                    "AGENTS_ORIGINAL_RULE_MARKER",
                    _USER_MESSAGE,
                ):
                    self.assertIn(marker, wire_flat, "gate:wire_protected_marker_present")

                agents_wire_rows = [
                    r
                    for r in wire_api
                    if r.get("role") == "tool" and r.get("tool_call_id") == "call_agents_1"
                ]
                self.assertEqual(len(agents_wire_rows), 1, "gate:wire_agents_row_present")
                self.assertEqual(
                    agents_wire_rows[0].get("content"),
                    _AGENTS_RULE,
                    "gate:wire_original_only_guidance_verbatim",
                )

                _w, _n, _nxt, _comp, impl, pub, b_ev = _oracle_decode_visible(
                    wire_api,
                    window=max(100_000, eng.context_length),
                    noise_sentinels=[],
                )
                self.assertTrue(impl, "gate:oracle_impl_preserved")
                self.assertFalse(pub, "gate:oracle_revocation_preserved")
                self.assertEqual(b_ev, _FAILURE_EVIDENCE, "gate:oracle_failure_evidence_preserved")

                pending_flat = json.dumps(eng._pending_levels, ensure_ascii=False, sort_keys=True)
                for forbidden in ("AGENTS_ORIGINAL_RULE_MARKER", "AGENTS.md", "SKILL.md"):
                    self.assertNotIn(forbidden, pending_flat, "gate:pending_no_guidance_text")

                # Close the agent-bound DB before reopening independently from disk.
                db_closed = True
                db.close()
            finally:
                if not locals().get("db_closed", False):
                    db.close()

            # Reopen SessionDB independently (no direct sqlite) to prove in-place archive kept original retrievable.
            reopened_db = hermes_state.SessionDB(db_path)
            try:
                reopened_active = reopened_db.get_messages_as_conversation(session_id)
                reopened_full = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_compacted=True,
                )
            finally:
                reopened_db.close()

            self.assertEqual(agent.session_id, session_id, "gate:session_id_unchanged")
            self.assertGreaterEqual(
                len(reopened_full),
                len(frozen_persisted),
                "gate:session_db_row_count_preserved",
            )
            reopened_original_prefix = reopened_full[: len(frozen_persisted)]
            self.assertEqual(
                reopened_original_prefix,
                frozen_persisted,
                "gate:session_db_original_transcript_retrievable",
            )
            self.assertIn(
                _REMOVABLE_SENTINEL,
                _flatten_rows(reopened_original_prefix),
                "gate:session_db_still_has_original_removable_output",
            )
            self._assert_valid_tool_pairs(
                reopened_original_prefix,
                required_call_ids=_REQUIRED_TOOL_CALL_IDS,
            )
            self.assertTrue(reopened_active, "gate:session_db_active_view_nonempty")
            reopened_active_tokens, _ = selection.count_messages_tokens(reopened_active)
            persisted_tokens, _ = selection.count_messages_tokens(frozen_persisted)
            self.assertLess(
                reopened_active_tokens,
                persisted_tokens,
                "gate:session_db_active_view_shorter_than_original",
            )
            self.assertNotIn(
                _REMOVABLE_SENTINEL,
                _flatten_rows(reopened_active),
                "gate:session_db_active_view_removable_excluded",
            )

            # Original-only guidance must not be persisted into compiler sidecar storage in HERMES_HOME.
            plugins_dir = (self.hermes_home / "plugins").resolve()
            db_parent = db_path.parent.resolve()
            db_prefix = db_path.name
            for path in self.hermes_home.rglob("*"):
                if not path.is_file():
                    continue
                resolved = path.resolve()
                if plugins_dir in resolved.parents:
                    continue
                if resolved.parent == db_parent and resolved.name.startswith(db_prefix):
                    continue
                text = resolved.read_text(encoding="utf-8", errors="ignore")
                self.assertNotIn(
                    "AGENTS_ORIGINAL_RULE_MARKER",
                    text,
                    "gate:hermes_home_sidecar_no_guidance_text",
                )

            # Terse counts/flags telemetry only (never log message content).
            summary = {
                "scope": "dispatcher_not_full_live_turn",
                "context_length": eng.context_length,
                "threshold_tokens": eng.threshold_tokens,
                "effective_budget": effective_budget,
                "raw_tokens": raw_tokens,
                "wire_tokens": wire_tokens,
                "persisted_rows": len(frozen_persisted),
                "original_rows": len(reopened_original_prefix),
                "active_rows": len(reopened_active),
                "reopened_full_rows": len(reopened_full),
                "wire_rows": len(wire_api),
                "preflight_calls": preflight_spy.call_count,
                "engine_compress_calls": compress_spy.call_count,
                "stock_compress_calls": stock_compress_spy.call_count,
                "select_context_calls": select_spy.call_count,
                "compress_forced": compress_force,
                "compression_count": eng.compression_count,
                "session_id_unchanged": agent.session_id == session_id,
                "original_transcript_retrievable": reopened_original_prefix == frozen_persisted,
            }
            _LOGGER.info("bj_auto_turn_start_summary=%s", json.dumps(summary, sort_keys=True))

    def test_automatic_turn_start_in_window_defers_compaction_and_preserves_session_db(
        self,
    ) -> None:
        """In-window run_turn_start_compaction (threshold < request <= context_length) defers compaction, keeps SessionDB default view unchanged, projects wire, and verifies engine window boundary."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import context_engine as agent_context_engine
            from agent import turn_context as agent_turn_context
            from agent import turn_context_compaction as agent_turn_context_compaction

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "bj_in_window_turn_start_session_1"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                self.assertEqual(eng.name, "hermes-context-compiler", "gate:in_window_compiler_loaded")
                self.assertIsNotNone(eng._stock, "gate:in_window_stock_delegate_bound")
                self.assertGreaterEqual(eng.context_length, 64000, "gate:in_window_context_length_ge_64000")
                self.assertGreater(eng.threshold_tokens, 0, "gate:in_window_threshold_positive")
                self.assertLess(
                    eng.threshold_tokens,
                    eng.context_length,
                    "gate:in_window_threshold_below_context_length",
                )
                effective_budget = min(eng.threshold_tokens, eng.context_length)

                protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
                protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
                preamble_turns = max(0, (protect_first - 5 + 1) // 2)
                tail_turns = max(12, protect_first + protect_last + 6)

                seed_rows = self._size_seed_history_for_in_window_trigger(
                    eng,
                    agent,
                    agent_turn_context._preflight_request_tokens,
                    preamble_turns=preamble_turns,
                    tail_turns=tail_turns,
                )
                _persist_seed_history(db, session_id, seed_rows)

                persisted_history = db.get_messages_as_conversation(session_id)
                self.assertEqual(
                    len(persisted_history),
                    len(seed_rows),
                    "gate:in_window_session_db_roundtrip_count",
                )
                frozen_persisted = copy.deepcopy(persisted_history)
                turn_messages = copy.deepcopy(persisted_history) + [
                    {"role": "user", "content": _USER_MESSAGE}
                ]
                current_turn_user_idx = len(turn_messages) - 1
                frozen_turn_messages = copy.deepcopy(turn_messages)

                raw_tokens, _ = selection.count_messages_tokens(turn_messages)
                rough_tokens = _estimate_rough_tokens(turn_messages)
                _admit_agent_turn(agent, admission_ts=time.time())
                pre_request_tokens = agent_turn_context._preflight_request_tokens(
                    agent,
                    turn_messages,
                    _SYSTEM_PROMPT,
                )
                self.assertGreater(raw_tokens, effective_budget, "gate:in_window_raw_exceeds_threshold")
                self.assertLessEqual(raw_tokens, eng.context_length, "gate:in_window_raw_within_context_length")
                self.assertGreater(
                    pre_request_tokens,
                    eng.threshold_tokens,
                    "gate:in_window_request_exceeds_threshold",
                )
                self.assertLessEqual(
                    pre_request_tokens,
                    eng.context_length,
                    "gate:in_window_request_within_context_length",
                )
                self.assertTrue(
                    eng.should_compress_preflight(turn_messages),
                    "gate:in_window_preflight_threshold_exceeded",
                )
                self.assertTrue(
                    eng.has_content_to_compress(turn_messages),
                    "gate:in_window_has_content_to_compress",
                )
                self.assertFalse(
                    eng.should_defer_preflight_to_real_usage(raw_tokens),
                    "gate:in_window_preflight_not_deferred_raw",
                )
                self.assertFalse(
                    eng.should_defer_preflight_to_real_usage(rough_tokens),
                    "gate:in_window_preflight_not_deferred_rough",
                )
                self.assertEqual(eng.compression_count, 0, "gate:in_window_initial_compression_count_zero")

                transport = _SyntheticChatCompletionsTransport()
                order_tracker = mock.Mock()
                with (
                    mock.patch.object(
                        agent_turn_context_compaction,
                        "_preflight_compression",
                        wraps=agent_turn_context_compaction._preflight_compression,
                    ) as preflight_spy,
                    mock.patch.object(eng, "compress", wraps=eng.compress) as compress_spy,
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as stock_compress_spy,
                    mock.patch.object(
                        eng,
                        "select_context",
                        wraps=eng.select_context,
                    ) as select_spy,
                ):
                    order_tracker.attach_mock(preflight_spy, "preflight_compression")
                    order_tracker.attach_mock(compress_spy, "engine_compress")
                    order_tracker.attach_mock(stock_compress_spy, "stock_compress")
                    order_tracker.attach_mock(select_spy, "select_context")

                    outcome = agent_turn_context_compaction.run_turn_start_compaction(
                        agent,
                        messages=turn_messages,
                        system_message=_SYSTEM_PROMPT,
                        active_system_prompt=_SYSTEM_PROMPT,
                        conversation_history=persisted_history,
                        current_turn_user_idx=current_turn_user_idx,
                        user_message=_USER_MESSAGE,
                        effective_task_id="bj_in_window_turn_start_task_1",
                    )

                    self.assertIsNotNone(outcome, "gate:in_window_turn_not_stopped")
                    print(
                        "bj_in_window_turn_start_summary="
                        + json.dumps(
                            {
                                "scope": "dispatcher_not_full_live_turn",
                                "context_length": eng.context_length,
                                "threshold_tokens": eng.threshold_tokens,
                                "effective_budget": effective_budget,
                                "raw_tokens": raw_tokens,
                                "pre_request_tokens": pre_request_tokens,
                                "outcome_blocked": bool(outcome.blocked),
                                "preflight_calls": preflight_spy.call_count,
                                "engine_compress_calls": compress_spy.call_count,
                                "stock_compress_calls": stock_compress_spy.call_count,
                                "compression_count": eng.compression_count,
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                    self.assertEqual(preflight_spy.call_count, 1, "gate:in_window_preflight_invoked_once")
                    self.assertEqual(compress_spy.call_count, 1, "gate:in_window_engine_compress_invoked_once")
                    self.assertEqual(stock_compress_spy.call_count, 0, "gate:in_window_stock_compress_skipped")
                    self.assertEqual(select_spy.call_count, 0, "gate:in_window_no_select_before_assembly")
                    self.assertEqual(eng.compression_count, 0, "gate:in_window_compression_count_zero")

                    call_args = compress_spy.call_args
                    self.assertIsNotNone(call_args, "gate:in_window_compress_call_args_present")
                    assert call_args is not None
                    if "force" in call_args.kwargs:
                        compress_force = bool(call_args.kwargs["force"])
                    elif len(call_args.args) >= 4:
                        compress_force = bool(call_args.args[3])
                    else:
                        compress_force = False
                    self.assertFalse(compress_force, "gate:in_window_engine_compress_unforced")

                    self.assertEqual(
                        eng._deferred_compaction_budget,
                        effective_budget,
                        "gate:in_window_deferred_compaction_budget_recorded",
                    )
                    self.assertEqual(
                        persisted_history,
                        frozen_persisted,
                        "gate:in_window_conversation_history_unmutated",
                    )
                    self.assertEqual(
                        outcome.messages,
                        frozen_turn_messages,
                        "gate:in_window_canonical_turn_messages_unmodified_on_deferred_fit",
                    )

                    wire_api, _, _ = _assemble_and_capture_chat_messages(
                        agent,
                        outcome.messages,
                        current_turn_user_idx=len(outcome.messages) - 1,
                        active_system_prompt=outcome.active_system_prompt,
                        transport=transport,
                        api_request_id="bj_in_window_req_1",
                        effective_task_id="bj_in_window_turn_start_task_1",
                        turn_id="bj_in_window_turn_1",
                    )

                    self.assertGreaterEqual(select_spy.call_count, 1, "gate:in_window_select_invoked_on_assembly")
                    self.assertEqual(stock_compress_spy.call_count, 0, "gate:in_window_stock_still_zero")
                    call_names = [call[0] for call in order_tracker.mock_calls]
                    self.assertLess(
                        call_names.index("preflight_compression"),
                        call_names.index("engine_compress"),
                        "gate:in_window_preflight_before_compress",
                    )
                    self.assertLess(
                        call_names.index("engine_compress"),
                        call_names.index("select_context"),
                        "gate:in_window_compress_before_select",
                    )
                    self.assertNotIn("stock_compress", call_names, "gate:in_window_order_no_stock")

                self.assertEqual(len(transport.captured_messages), 1, "gate:in_window_single_wire_capture")
                self.assertEqual(
                    outcome.messages,
                    frozen_turn_messages,
                    "gate:in_window_outcome_messages_unmutated_by_assembly",
                )
                wire_tokens, _ = selection.count_messages_tokens(wire_api)
                self.assertLessEqual(wire_tokens, effective_budget, "gate:in_window_wire_within_budget")
                self.assertLess(wire_tokens, raw_tokens, "gate:in_window_wire_strictly_smaller_than_raw")
                wire_flat = _flatten_rows(wire_api)
                self.assertNotIn(_REMOVABLE_SENTINEL, wire_flat, "gate:in_window_wire_removable_excluded")
                self._assert_valid_tool_pairs(wire_api, required_call_ids=_REQUIRED_TOOL_CALL_IDS)
                for marker in (
                    _PROTECTED_SPEC,
                    _REVOCATION_TEXT,
                    _FAILURE_EVIDENCE,
                    "AGENTS_ORIGINAL_RULE_MARKER",
                    _USER_MESSAGE,
                ):
                    self.assertIn(marker, wire_flat, "gate:in_window_wire_protected_marker_present")

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

            reopened_db = hermes_state.SessionDB(db_path)
            try:
                reopened_history = reopened_db.get_messages_as_conversation(session_id)
            finally:
                reopened_db.close()

            self.assertEqual(agent.session_id, session_id, "gate:in_window_session_id_unchanged")
            self.assertEqual(
                len(reopened_history),
                len(frozen_persisted),
                "gate:in_window_session_db_row_count_unchanged",
            )
            self.assertEqual(
                reopened_history,
                frozen_persisted,
                "gate:in_window_session_db_default_view_unchanged",
            )
            self.assertIn(
                _REMOVABLE_SENTINEL,
                _flatten_rows(reopened_history),
                "gate:in_window_session_db_still_has_original_removable_output",
            )
            self._assert_valid_tool_pairs(
                reopened_history,
                required_call_ids=_REQUIRED_TOOL_CALL_IDS,
            )

            # Engine-level window boundary check on the same compiled fixture.
            boundary_input = copy.deepcopy(frozen_turn_messages)
            boundary_frozen = copy.deepcopy(boundary_input)
            with mock.patch.object(
                eng._stock,
                "compress",
                wraps=eng._stock.compress,
            ) as boundary_stock_spy:
                deferred_result = eng.compress(
                    boundary_input,
                    current_tokens=eng.context_length,
                    force=False,
                )
                self.assertIs(
                    deferred_result,
                    boundary_input,
                    "gate:boundary_at_window_returns_same_list_object",
                )
                self.assertEqual(
                    deferred_result,
                    boundary_frozen,
                    "gate:boundary_at_window_unmutated",
                )
                self.assertEqual(
                    eng._deferred_compaction_budget,
                    effective_budget,
                    "gate:boundary_at_window_records_deferred_budget",
                )
                self.assertEqual(
                    boundary_stock_spy.call_count,
                    0,
                    "gate:boundary_at_window_stock_not_called",
                )

                committed_result = eng.compress(
                    boundary_input,
                    current_tokens=eng.context_length + 1,
                    force=False,
                )
                self.assertIsNot(
                    committed_result,
                    boundary_input,
                    "gate:boundary_over_window_returns_new_committed_list",
                )
                self.assertEqual(
                    boundary_input,
                    boundary_frozen,
                    "gate:boundary_over_window_input_unmutated",
                )
                self.assertIsNone(
                    eng._deferred_compaction_budget,
                    "gate:boundary_over_window_clears_deferred_budget",
                )
                committed_tokens, _ = selection.count_messages_tokens(committed_result)
                self.assertLessEqual(
                    committed_tokens,
                    effective_budget,
                    "gate:boundary_over_window_within_budget",
                )
                self.assertTrue(
                    agent_turn_context.compression_made_progress(
                        len(boundary_frozen),
                        len(committed_result),
                        raw_tokens,
                        committed_tokens,
                    ),
                    "gate:boundary_over_window_visible_progress",
                )
                self.assertNotIn(
                    _REMOVABLE_SENTINEL,
                    _flatten_rows(committed_result),
                    "gate:boundary_over_window_removable_excluded",
                )
                self.assertEqual(
                    boundary_stock_spy.call_count,
                    0,
                    "gate:boundary_over_window_stock_not_called",
                )
                self.assertEqual(
                    eng.compression_count,
                    0,
                    "gate:boundary_compression_count_zero",
                )

    def _size_x1_seed_history_and_overhead(
        self,
        eng: Any,
        agent: Any,
        request_token_fn: Any,
        *,
        preamble_turns: int,
        tail_turns: int,
        pad_user_rows: bool = True,
    ) -> tuple[list[dict[str, Any]], str, str, dict[str, int]]:
        """Calibrate over-window overhead seed history plus synthetic system-prompt overhead against the real host estimator."""
        import selection

        effective_budget = min(eng.threshold_tokens, eng.context_length)
        user_row = {"role": "user", "content": _USER_MESSAGE}
        retained_turns = 12
        target_compiled = min(int(effective_budget * 0.65), int(eng.context_length * 0.40))
        min_compiled = max(4000, min(8000, effective_budget // 3))
        max_compiled = max(min_compiled + 512, effective_budget - 1024)

        probe_low = (
            _build_x1_seed_history(
                removable_repeats=1,
                preamble_turns=preamble_turns,
                tail_turns=tail_turns,
                retained_turns=retained_turns,
                retained_words_per_turn=10,
                pad_user_rows=pad_user_rows,
            )
            + [user_row]
        )
        probe_high = (
            _build_x1_seed_history(
                removable_repeats=1,
                preamble_turns=preamble_turns,
                tail_turns=tail_turns,
                retained_turns=retained_turns,
                retained_words_per_turn=110,
                pad_user_rows=pad_user_rows,
            )
            + [user_row]
        )
        tok_low, _ = selection.count_messages_tokens(probe_low)
        tok_high, _ = selection.count_messages_tokens(probe_high)
        delta_100_words = tok_high - tok_low
        self.assertGreater(delta_100_words, 0, "gate:x1_retained_token_delta_positive")

        retained_words = max(
            10,
            10 + ((target_compiled - tok_low) * 100) // delta_100_words,
        )
        for _ in range(5):
            cand = (
                _build_x1_seed_history(
                    removable_repeats=1,
                    preamble_turns=preamble_turns,
                    tail_turns=tail_turns,
                    retained_turns=retained_turns,
                    retained_words_per_turn=retained_words,
                    pad_user_rows=pad_user_rows,
                )
                + [user_row]
            )
            cand_tok, _ = selection.count_messages_tokens(cand)
            if min_compiled <= cand_tok <= max_compiled:
                break
            if cand_tok > max_compiled:
                retained_words = max(
                    1,
                    int(retained_words * target_compiled / max(1, cand_tok)),
                )
            else:
                step = max(10, ((target_compiled - cand_tok) * 100) // delta_100_words)
                retained_words += step

        rem_low = (
            _build_x1_seed_history(
                removable_repeats=1,
                preamble_turns=preamble_turns,
                tail_turns=tail_turns,
                retained_turns=retained_turns,
                retained_words_per_turn=retained_words,
                pad_user_rows=pad_user_rows,
            )
            + [user_row]
        )
        rem_high = (
            _build_x1_seed_history(
                removable_repeats=11,
                preamble_turns=preamble_turns,
                tail_turns=tail_turns,
                retained_turns=retained_turns,
                retained_words_per_turn=retained_words,
                pad_user_rows=pad_user_rows,
            )
            + [user_row]
        )
        rem_tok_low, _ = selection.count_messages_tokens(rem_low)
        rem_tok_high, _ = selection.count_messages_tokens(rem_high)
        delta_10_rem = rem_tok_high - rem_tok_low
        self.assertGreater(delta_10_rem, 0, "gate:x1_removable_token_delta_positive")

        target_raw = max(eng.context_length + 8000, int(eng.context_length * 1.15))
        removable_repeats = max(50, ((target_raw - rem_tok_low) * 10) // delta_10_rem + 16)
        seed_rows: list[dict[str, Any]] = []
        for _ in range(5):
            seed_rows = _build_x1_seed_history(
                removable_repeats=removable_repeats,
                preamble_turns=preamble_turns,
                tail_turns=tail_turns,
                retained_turns=retained_turns,
                retained_words_per_turn=retained_words,
                pad_user_rows=pad_user_rows,
            )
            turn_probe = seed_rows + [user_row]
            raw_tok, _ = selection.count_messages_tokens(turn_probe)
            rough_tok = _estimate_rough_tokens(turn_probe)
            if (
                raw_tok > eng.context_length
                and eng.should_compress_preflight(turn_probe)
                and eng.has_content_to_compress(turn_probe)
                and not eng.should_defer_preflight_to_real_usage(raw_tok)
                and not eng.should_defer_preflight_to_real_usage(rough_tok)
            ):
                break
            removable_repeats = int(removable_repeats * 1.4) + 64

        pre_compile = selection.compile_for_budget(
            seed_rows + [user_row],
            window=effective_budget,
            allow_restart_hint=False,
        )
        self.assertEqual(pre_compile.status, "fit_changed", "gate:x1_calibration_fit_changed")
        self.assertIsNotNone(pre_compile.rows, "gate:x1_calibration_compiled_rows_present")
        assert pre_compile.rows is not None
        compiled_msg_tokens, _ = selection.count_messages_tokens(pre_compile.rows)
        self.assertLessEqual(
            compiled_msg_tokens,
            effective_budget,
            "gate:x1_calibration_compiled_fits_budget",
        )

        margin = max(1500, min(6000, compiled_msg_tokens // 3))
        target_compiled_req = eng.context_length + margin

        base_active = agent._build_system_prompt(_SYSTEM_PROMPT)
        base_req = request_token_fn(agent, pre_compile.rows, base_active)

        sp_10 = _build_synthetic_overhead_system_prompt(_SYSTEM_PROMPT, 10)
        active_10 = agent._build_system_prompt(sp_10)
        req_10_sp = request_token_fn(agent, pre_compile.rows, active_10)
        delta_10_sp = req_10_sp - base_req
        self.assertGreater(delta_10_sp, 0, "gate:x1_system_overhead_delta_positive")

        sp_blocks = max(
            1,
            ((target_compiled_req - base_req) * 10) // delta_10_sp,
        )
        system_message = _build_synthetic_overhead_system_prompt(
            _SYSTEM_PROMPT,
            sp_blocks,
        )
        active_system_prompt = agent._build_system_prompt(system_message)
        for _ in range(8):
            req_tok = request_token_fn(agent, pre_compile.rows, active_system_prompt)
            cur_overhead = req_tok - compiled_msg_tokens
            if req_tok > eng.context_length and cur_overhead < eng.context_length:
                break
            if cur_overhead >= eng.context_length:
                sp_blocks = max(
                    1,
                    int(
                        sp_blocks
                        * max(1, target_compiled_req - base_req)
                        / max(1, req_tok - base_req)
                    ),
                )
            else:
                sp_blocks += max(
                    5,
                    ((target_compiled_req - req_tok) * 10) // delta_10_sp,
                )
            system_message = _build_synthetic_overhead_system_prompt(
                _SYSTEM_PROMPT,
                sp_blocks,
            )
            active_system_prompt = agent._build_system_prompt(system_message)

        final_req = request_token_fn(agent, pre_compile.rows, active_system_prompt)
        calibration = {
            "compiled_msg_tokens": compiled_msg_tokens,
            "compiled_request_tokens": final_req,
            "overhead_tokens": final_req - compiled_msg_tokens,
            "system_overhead_tokens": max(0, final_req - base_req),
        }
        return seed_rows, system_message, active_system_prompt, calibration

    def test_detector_x1_large_overhead_post_commit_over_window(self) -> None:
        """Large system-prompt overhead causes compiled fit + overhead > context_length; summarizes non-protected compiled rows via aux (stock 0), fits context_length, and preserves retrievable originals."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import context_engine as agent_context_engine
            from agent import turn_context as agent_turn_context
            from agent import turn_context_compaction as agent_turn_context_compaction

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "bz_detector_x1_session_1"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            outcome: Any = None
            raised_preflight_timeout = False
            post_commit_request_tokens: int | None = None
            compress_calls: list[dict[str, Any]] = []
            host_preflight_calls: list[dict[str, Any]] = []
            host_first_estimate: int | None = None
            host_marker_seen_all = False
            post_commit_marker_seen: bool | None = None
            preflight_calls = 0
            stock_compress_calls = 0
            stock_inputs: list[list[dict[str, Any]]] = []
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                self.assertEqual(eng.name, "hermes-context-compiler", "gate:x1_compiler_loaded")
                self.assertIsNotNone(eng._stock, "gate:x1_stock_delegate_bound")
                self.assertGreaterEqual(eng.context_length, 64000, "gate:x1_context_length_ge_64000")
                effective_budget = min(eng.threshold_tokens, eng.context_length)
                self.assertLess(
                    effective_budget,
                    eng.context_length,
                    "gate:x1_effective_budget_below_context_length",
                )

                protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
                protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
                preamble_turns = max(0, (protect_first - 5 + 1) // 2)
                tail_turns = max(12, protect_first + protect_last + 6)

                seed_rows, system_message, _, _cal = (
                    self._size_x1_seed_history_and_overhead(
                        eng,
                        agent,
                        agent_turn_context._preflight_request_tokens,
                        preamble_turns=preamble_turns,
                        tail_turns=tail_turns,
                        pad_user_rows=False,
                    )
                )
                _persist_seed_history(db, session_id, seed_rows)
                persisted_history = db.get_messages_as_conversation(session_id)
                self.assertEqual(
                    len(persisted_history),
                    len(seed_rows),
                    "gate:x1_session_db_roundtrip_count",
                )
                frozen_persisted = copy.deepcopy(persisted_history)
                turn_messages = copy.deepcopy(persisted_history) + [
                    {"role": "user", "content": _USER_MESSAGE}
                ]
                frozen_turn_messages = copy.deepcopy(turn_messages)
                current_turn_user_idx = len(turn_messages) - 1

                _admit_agent_turn(agent, admission_ts=time.time())
                active_system_prompt = agent._build_system_prompt(system_message)
                base_active_system_prompt = agent._build_system_prompt(_SYSTEM_PROMPT)

                # Assert large-overhead over-window precondition explicitly using the real host estimator before running.
                self.assertIn(
                    _X1_SYSTEM_OVERHEAD_MARKER,
                    system_message,
                    "gate:x1_precondition_marker_in_system_message",
                )
                self.assertIn(
                    _X1_SYSTEM_OVERHEAD_MARKER,
                    active_system_prompt,
                    "gate:x1_precondition_marker_in_active_system_prompt",
                )
                raw_tokens, _ = selection.count_messages_tokens(turn_messages)
                pre_commit_request_tokens = agent_turn_context._preflight_request_tokens(
                    agent,
                    turn_messages,
                    active_system_prompt,
                )
                independent_user_floor_tokens = agent_turn_context._preflight_request_tokens(
                    agent,
                    [r for r in frozen_turn_messages if r.get("role") == "user"],
                    active_system_prompt,
                )
                self.assertLessEqual(
                    independent_user_floor_tokens,
                    eng.context_length,
                    "gate:x1_precondition_independent_user_floor_fits_window",
                )
                pre_compile = selection.compile_for_budget(
                    turn_messages,
                    window=effective_budget,
                    allow_restart_hint=False,
                )
                self.assertEqual(
                    pre_compile.status,
                    "fit_changed",
                    "gate:x1_precondition_compile_fit_changed",
                )
                self.assertIsNotNone(
                    pre_compile.rows,
                    "gate:x1_precondition_compiled_rows_present",
                )
                assert pre_compile.rows is not None
                compiled_msg_tokens, _ = selection.count_messages_tokens(pre_compile.rows)
                base_compiled_request_tokens = agent_turn_context._preflight_request_tokens(
                    agent,
                    pre_compile.rows,
                    base_active_system_prompt,
                )
                compiled_request_tokens = agent_turn_context._preflight_request_tokens(
                    agent,
                    pre_compile.rows,
                    active_system_prompt,
                )
                overhead_tokens = compiled_request_tokens - compiled_msg_tokens
                system_overhead_tokens = max(
                    0,
                    compiled_request_tokens - base_compiled_request_tokens,
                )

                self.assertGreater(
                    raw_tokens,
                    eng.context_length,
                    "gate:x1_precondition_raw_exceeds_context_length",
                )
                self.assertGreater(
                    pre_commit_request_tokens,
                    eng.context_length,
                    "gate:x1_precondition_pre_request_exceeds_context_length",
                )
                self.assertLessEqual(
                    compiled_msg_tokens,
                    effective_budget,
                    "gate:x1_precondition_compiled_fits_effective_budget",
                )
                self.assertGreater(
                    overhead_tokens,
                    0,
                    "gate:x1_precondition_overhead_positive",
                )
                self.assertGreater(
                    system_overhead_tokens,
                    0,
                    "gate:x1_precondition_system_overhead_positive",
                )
                self.assertLess(
                    overhead_tokens,
                    eng.context_length,
                    "gate:x1_precondition_overhead_below_context_length",
                )
                self.assertGreater(
                    compiled_request_tokens,
                    eng.context_length,
                    "gate:x1_precondition_compiled_plus_overhead_exceeds_context_length",
                )
                self.assertTrue(
                    eng.should_compress_preflight(turn_messages),
                    "gate:x1_precondition_preflight_triggered",
                )
                self.assertTrue(
                    eng.has_content_to_compress(turn_messages),
                    "gate:x1_precondition_has_content",
                )
                self.assertFalse(
                    eng.should_defer_preflight_to_real_usage(raw_tokens),
                    "gate:x1_precondition_not_deferred",
                )

                observe_compress = _make_compress_observer(eng.compress, compress_calls)
                orig_preflight_request_tokens = agent_turn_context._preflight_request_tokens
                preflight_sig = inspect.signature(orig_preflight_request_tokens)
                preflight_param_names = list(preflight_sig.parameters.keys())

                def _observe_preflight_request_tokens(*args: Any, **kwargs: Any) -> Any:
                    sys_prompt_val: Any = None
                    try:
                        bound = preflight_sig.bind(*args, **kwargs)
                        bound.apply_defaults()
                        if len(preflight_param_names) >= 3:
                            sys_prompt_val = bound.arguments.get(preflight_param_names[2])
                    except Exception:
                        if len(args) >= 3:
                            sys_prompt_val = args[2]
                        else:
                            for key in ("active_system_prompt", "system_prompt", "system_message"):
                                if key in kwargs:
                                    sys_prompt_val = kwargs[key]
                                    break
                    sys_prompt_str = sys_prompt_val if isinstance(sys_prompt_val, str) else ""
                    tokens = orig_preflight_request_tokens(*args, **kwargs)
                    host_preflight_calls.append(
                        {
                            "sys_len": len(sys_prompt_str),
                            "marker_seen": _X1_SYSTEM_OVERHEAD_MARKER in sys_prompt_str,
                            "tokens": tokens,
                        }
                    )
                    return tokens

                orig_x1_stock_compress = eng._stock.compress
                x1_stock_sig = inspect.signature(orig_x1_stock_compress)

                def _observe_x1_stock_compress(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
                    bound = x1_stock_sig.bind(*args, **kwargs)
                    bound.apply_defaults()
                    msgs = bound.arguments.get("messages")
                    if isinstance(msgs, list):
                        stock_inputs.append(copy.deepcopy(msgs))
                    return orig_x1_stock_compress(*args, **kwargs)

                _observe_x1_stock_compress.__signature__ = x1_stock_sig  # type: ignore[attr-defined]
                _observe_x1_stock_compress.__wrapped__ = orig_x1_stock_compress  # type: ignore[attr-defined]

                aux_calls, stub_aux = _make_aux_llm_stub(
                    "X1補助要約: 認証セッション仕様の補助メモと中間確認を要約済み。"
                )

                with (
                    mock.patch.object(
                        agent_turn_context_compaction,
                        "_preflight_compression",
                        wraps=agent_turn_context_compaction._preflight_compression,
                    ) as preflight_spy,
                    mock.patch.object(
                        agent_turn_context,
                        "_preflight_request_tokens",
                        new=_observe_preflight_request_tokens,
                    ),
                    mock.patch.object(eng, "compress", new=observe_compress),
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        new=_observe_x1_stock_compress,
                    ),
                    mock.patch.object(
                        agent_auxiliary_client,
                        "call_llm",
                        side_effect=stub_aux,
                    ),
                ):
                    try:
                        outcome = agent_turn_context_compaction.run_turn_start_compaction(
                            agent,
                            messages=turn_messages,
                            system_message=system_message,
                            active_system_prompt=active_system_prompt,
                            conversation_history=persisted_history,
                            current_turn_user_idx=current_turn_user_idx,
                            user_message=_USER_MESSAGE,
                            effective_task_id="bz_detector_x1_task_1",
                        )
                    except agent_turn_context.PreflightCompressionTimedOut:
                        raised_preflight_timeout = True

                    preflight_calls = preflight_spy.call_count
                    stock_compress_calls = len(stock_inputs)

                host_first_estimate = (
                    host_preflight_calls[0]["tokens"] if host_preflight_calls else None
                )
                host_marker_seen_all = bool(host_preflight_calls) and all(
                    c["marker_seen"] for c in host_preflight_calls
                )
                if outcome is not None:
                    post_commit_active_prompt = getattr(outcome, "active_system_prompt", None)
                    post_commit_marker_seen = isinstance(post_commit_active_prompt, str) and (
                        _X1_SYSTEM_OVERHEAD_MARKER in post_commit_active_prompt
                    )

                if outcome is not None and isinstance(getattr(outcome, "messages", None), list):
                    post_commit_request_tokens = agent_turn_context._preflight_request_tokens(
                        agent,
                        outcome.messages,
                        outcome.active_system_prompt or "",
                    )

                commit_active, commit_full, commit_inactive = _read_session_db_views(
                    db, session_id
                )

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

            reopened_db = hermes_state.SessionDB(db_path)
            try:
                reopened_active = reopened_db.get_messages_as_conversation(session_id)
                reopened_full = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_compacted=True,
                )
                reopened_inactive = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_inactive=True,
                )
            finally:
                reopened_db.close()

            x1_diag = {
                "scope": "dispatcher_x1_originals_diagnostics",
                "at_commit": _collect_db_originals_diagnostics(
                    frozen_persisted,
                    active_rows=commit_active,
                    full_rows=commit_full,
                    inactive_rows=commit_inactive,
                ),
                "at_reopen": _collect_db_originals_diagnostics(
                    frozen_persisted,
                    active_rows=reopened_active,
                    full_rows=reopened_full,
                    inactive_rows=reopened_inactive,
                ),
            }
            print("hcc_diag_x1=" + json.dumps(x1_diag, sort_keys=True), flush=True)

            candidate_orig_status = _classify_originals_by_content(
                frozen_persisted,
                reopened_active=reopened_active,
                reopened_full=reopened_full,
                reopened_inactive=reopened_inactive,
            )
            compiled_content_keys = {_row_content_key(r) for r in pre_compile.rows}
            compiler_modified_indices = {
                idx
                for idx, row in enumerate(frozen_persisted)
                if _row_content_key(row) not in compiled_content_keys
            }
            x1_baseline = self._run_stock_only_baseline(
                seed_rows=seed_rows,
                system_message=system_message,
                session_id="ch_x1_inline_baseline_session_1",
                task_id="ch_x1_inline_baseline_task_1",
                build_active_system_prompt=True,
                include_row_ids=False,
                context_length=eng.context_length,
                observe_overhead_marker=_X1_SYSTEM_OVERHEAD_MARKER,
                gate_prefix="x1_baseline_stock",
                compacted_gate="gate:x1_baseline_stock_compacted",
            )

            engine_returned_new_list = any(c["returned_new_list"] for c in compress_calls)
            db_compacted = len(reopened_full) > len(reopened_active)
            originals_retrievable = (
                len(reopened_full) >= len(frozen_persisted)
                and reopened_full[: len(frozen_persisted)] == frozen_persisted
            )

            telemetry = {
                "scope": "dispatcher_x1_large_overhead_gate",
                "context_length": eng.context_length,
                "threshold_tokens": eng.threshold_tokens,
                "effective_budget": effective_budget,
                "raw_tokens": raw_tokens,
                "pre_commit_request_tokens": pre_commit_request_tokens,
                "compiled_msg_tokens": compiled_msg_tokens,
                "compiled_request_tokens": compiled_request_tokens,
                "overhead_tokens": overhead_tokens,
                "system_overhead_tokens": system_overhead_tokens,
                "host_first_estimate": host_first_estimate,
                "host_marker_seen_all": host_marker_seen_all,
                "post_commit_marker_seen": post_commit_marker_seen,
                "host_preflight_calls": host_preflight_calls,
                "preflight_calls": preflight_calls,
                "engine_compress_calls": len(compress_calls),
                "engine_returned_new_list": engine_returned_new_list,
                "stock_compress_calls": stock_compress_calls,
                "raised_preflight_timeout": raised_preflight_timeout,
                "outcome_present": outcome is not None,
                "outcome_blocked": bool(getattr(outcome, "blocked", False)) if outcome is not None else None,
                "post_commit_request_tokens": post_commit_request_tokens,
                "persisted_rows": len(frozen_persisted),
                "active_rows": len(reopened_active),
                "reopened_full_rows": len(reopened_full),
                "reopened_inactive_rows": len(reopened_inactive),
                "db_compacted": db_compacted,
                "originals_retrievable": originals_retrievable,
                "baseline_row_class_counts": x1_baseline["row_class_counts"],
                "candidate_row_class_counts": candidate_orig_status["row_class_counts"],
                "baseline_changed_uid_idx": x1_baseline["changed_uid_idx"],
                "candidate_changed_uid_idx": candidate_orig_status["changed_uid_idx"],
                "session_id_unchanged": agent.session_id == session_id,
                "compression_count": eng.compression_count,
            }
            print("hcc_detector_x1=" + json.dumps(telemetry, sort_keys=True), flush=True)

            # Detector validity checks (evaluated BEFORE large-overhead outcome assertions; never allow a silent pass
            # if the host dropped or did not observe the injected synthetic system-prompt overhead).
            self.assertGreater(
                len(host_preflight_calls),
                0,
                "gate:x1_detector_invalid_overhead_not_seen_by_host",
            )
            self.assertTrue(
                host_marker_seen_all,
                "gate:x1_detector_invalid_overhead_not_seen_by_host",
            )
            self.assertIsNotNone(
                host_first_estimate,
                "gate:x1_detector_invalid_overhead_not_seen_by_host",
            )
            assert host_first_estimate is not None
            self.assertGreater(
                host_first_estimate,
                eng.context_length,
                "gate:x1_detector_invalid_overhead_not_seen_by_host",
            )
            if outcome is not None:
                self.assertTrue(
                    post_commit_marker_seen,
                    "gate:x1_detector_invalid_overhead_not_seen_by_host",
                )
            self.assertLessEqual(
                compiled_msg_tokens,
                effective_budget,
                "gate:x1_detector_invalid_compiled_exceeds_budget",
            )
            self.assertGreater(
                compiled_request_tokens,
                eng.context_length,
                "gate:x1_detector_invalid_compiled_plus_overhead_not_over_window",
            )

            # Outcome assertions: large-overhead over-window path ends in aux summarization (stock 0), fits context_length, preserves originals & tail.
            self.assertFalse(
                raised_preflight_timeout,
                "gate:x1_no_preflight_compression_timed_out",
            )
            self.assertIsNotNone(outcome, "gate:x1_outcome_present")
            assert outcome is not None
            self.assertFalse(outcome.blocked, "gate:x1_outcome_not_blocked")
            self.assertEqual(
                stock_compress_calls,
                0,
                "gate:x1_stock_compress_zero",
            )
            self.assertEqual(
                len(aux_calls),
                1,
                "gate:x1_aux_called_once",
            )
            self.assertEqual(
                aux_calls[0]["task"],
                "compression",
                "gate:x1_aux_task_compression",
            )
            x1_aux_flat = _flatten_rows(aux_calls[0]["messages"])
            for forbidden in (
                _REMOVABLE_SENTINEL,
                "AGENTS_ORIGINAL_RULE_MARKER",
                _PROTECTED_SPEC,
                _REVOCATION_TEXT,
                _FAILURE_EVIDENCE,
            ):
                self.assertNotIn(
                    forbidden,
                    x1_aux_flat,
                    f"gate:x1_aux_excludes_{forbidden}",
                )
            self.assertIsNotNone(
                post_commit_request_tokens,
                "gate:x1_post_commit_request_tokens_measured",
            )
            assert post_commit_request_tokens is not None
            self.assertLessEqual(
                post_commit_request_tokens,
                eng.context_length,
                "gate:x1_durable_commit_fits_context_length",
            )
            self.assertIn(
                "[HCC COMPACTED SUMMARY]",
                _flatten_rows(outcome.messages),
                "gate:x1_summary_marker_present",
            )
            self.assertEqual(
                outcome.messages[-1].get("content"),
                _USER_MESSAGE,
                "gate:x1_current_turn_user_tail",
            )
            self.assertGreaterEqual(
                len(reopened_full),
                len(frozen_persisted),
                "gate:x1_originals_count_preserved",
            )
            self.assertEqual(
                candidate_orig_status["row_class_counts"]["missing"],
                0,
                "gate:x1_originals_retrievable_via_include_compacted",
            )
            self.assertEqual(
                candidate_orig_status["changed_uid_idx"],
                [],
                "gate:x1_originals_no_uid_mutation",
            )
            self.assertEqual(
                reopened_full[: len(frozen_persisted)],
                frozen_persisted,
                "gate:x1_originals_prefix_exact_equal",
            )

    def _emit_originals_diagnostics(
        self,
        tag: str,
        scope: str,
        frozen_originals: list[dict[str, Any]],
        *,
        sampled_views: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]],
        extra: dict[str, Any] | None = None,
    ) -> None:
        diag: dict[str, Any] = {"scope": scope}
        if extra:
            diag.update(extra)
        for label, (active_rows, full_rows, inactive_rows) in sampled_views.items():
            diag[label] = _collect_db_originals_diagnostics(
                frozen_originals,
                active_rows=active_rows,
                full_rows=full_rows,
                inactive_rows=inactive_rows,
            )
        print(f"{tag}=" + json.dumps(diag, sort_keys=True), flush=True)

    def _project_new_event_getter_view(
        self,
        row: Any,
        *,
        event_kind: str,
        allow_cas_metadata: bool,
        gate_prefix: str,
    ) -> dict[str, Any]:
        """Project one NEW event row to its default DB getter shape, keeping timestamp/_tool_call_uid/message_uid and rejecting unexpected fields."""
        self.assertIsInstance(row, dict, f"gate:{gate_prefix}_{event_kind}_is_dict")
        assert isinstance(row, dict)
        allowed_getter = _NEW_EVENT_ALLOWED_GETTER_KEYS[event_kind]
        allowed_keys = set(allowed_getter) | set(_NEW_EVENT_ROW_ANNOTATION_KEYS)
        if allow_cas_metadata:
            allowed_keys |= set(_NEW_EVENT_CAS_KEYS)
        unexpected = sorted(str(k) for k in set(row.keys()) - allowed_keys)
        self.assertEqual(
            unexpected,
            [],
            f"gate:{gate_prefix}_{event_kind}_no_unexpected_fields",
        )
        if "_db_persisted" in row:
            self.assertIs(
                row["_db_persisted"],
                True,
                f"gate:{gate_prefix}_{event_kind}_db_persisted_true",
            )
        if "_row_id" in row:
            rid = row["_row_id"]
            self.assertTrue(
                isinstance(rid, int) and not isinstance(rid, bool),
                f"gate:{gate_prefix}_{event_kind}_row_id_int",
            )
        return {k: copy.deepcopy(v) for k, v in row.items() if k in allowed_getter}

    def _assert_valid_event_timestamp(self, value: Any, gate_name: str) -> None:
        is_valid_num = isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0
        is_valid_str = isinstance(value, str) and bool(value.strip())
        self.assertTrue(is_valid_num or is_valid_str, gate_name)

    def _locate_active_new_events(
        self,
        rows: list[dict[str, Any]],
        *,
        expected_current_turn_user_content: str,
        gate_prefix: str,
    ) -> tuple[int, dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Locate the 3 expected new compaction events (tool, summary, user) in an outcome/active view."""
        self.assertTrue(rows, f"gate:{gate_prefix}_nonempty_rows")
        tool_matches = [
            (idx, r)
            for idx, r in enumerate(rows)
            if r.get("role") == "tool" and r.get("tool_call_id") == "call_verbose_ok"
        ]
        self.assertEqual(len(tool_matches), 1, f"gate:{gate_prefix}_single_verbose_tool_event")
        tool_idx, tool_row = tool_matches[0]

        summary_matches = [
            r
            for r in rows
            if r.get("role") == "assistant"
            and not r.get("tool_calls")
            and isinstance(r.get("content"), str)
            and "[HCC COMPACTED SUMMARY]" in r["content"]
        ]
        self.assertEqual(len(summary_matches), 1, f"gate:{gate_prefix}_single_summary_event")
        summary_row = summary_matches[0]

        user_row = rows[-1]
        self.assertEqual(user_row.get("role"), "user", f"gate:{gate_prefix}_tail_is_user")
        self.assertFalse(user_row.get("tool_calls"), f"gate:{gate_prefix}_user_no_tool_calls")
        self.assertEqual(
            user_row.get("content"),
            expected_current_turn_user_content,
            f"gate:{gate_prefix}_user_exact_content",
        )
        return tool_idx, tool_row, summary_row, user_row

    def _assert_verbose_tool_call_linkage(
        self,
        rows: list[dict[str, Any]],
        *,
        tool_row_idx: int,
        expected_tool_name: str,
        expected_tool_args: dict[str, Any] | None = None,
        expected_owner_uid: str | None = None,
        gate_prefix: str,
    ) -> str:
        """Verify call_verbose_ok tool row links to one preceding assistant tool call by ID, name/args, and owner UID map."""
        tool_row = rows[tool_row_idx]
        target_args = _EXPECTED_VERBOSE_TOOL_ARGS if expected_tool_args is None else expected_tool_args
        self.assertEqual(
            expected_tool_name,
            _EXPECTED_VERBOSE_TOOL_NAME,
            f"gate:{gate_prefix}_expected_tool_name_terminal",
        )
        self.assertEqual(tool_row.get("role"), "tool", f"gate:{gate_prefix}_tool_role")
        self.assertEqual(
            tool_row.get("tool_call_id"),
            "call_verbose_ok",
            f"gate:{gate_prefix}_tool_call_id",
        )
        self.assertEqual(
            tool_row.get("tool_name"),
            expected_tool_name,
            f"gate:{gate_prefix}_tool_name",
        )

        # Count individual tool_calls entries by ID (never collapse duplicates within one assistant row).
        matched_calls: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
        for idx in range(tool_row_idx):
            cand = rows[idx]
            if cand.get("role") != "assistant":
                continue
            tcs = cand.get("tool_calls")
            if not isinstance(tcs, list):
                continue
            for call_pos, tc in enumerate(tcs):
                if isinstance(tc, dict) and tc.get("id") == "call_verbose_ok":
                    matched_calls.append((call_pos, cand, tc))

        self.assertEqual(
            len(matched_calls),
            1,
            f"gate:{gate_prefix}_single_preceding_assistant_call_linkage",
        )
        call_pos, owner_row, matched_tc = matched_calls[0]
        fn = matched_tc.get("function")
        self.assertIsInstance(fn, dict, f"gate:{gate_prefix}_owner_call_function_dict")
        assert isinstance(fn, dict)
        self.assertEqual(
            fn.get("name"),
            expected_tool_name,
            f"gate:{gate_prefix}_owner_call_function_name",
        )
        raw_args = fn.get("arguments")
        self.assertIsInstance(raw_args, str, f"gate:{gate_prefix}_owner_call_arguments_str")
        assert isinstance(raw_args, str)
        self.assertEqual(
            json.loads(raw_args),
            target_args,
            f"gate:{gate_prefix}_owner_call_arguments_exact",
        )

        actual_call_uid = tool_row.get("_tool_call_uid")
        self.assertIsInstance(
            actual_call_uid,
            str,
            f"gate:{gate_prefix}_tool_call_uid_str",
        )
        assert isinstance(actual_call_uid, str)
        self.assertTrue(
            bool(actual_call_uid.strip()),
            f"gate:{gate_prefix}_tool_call_uid_nonempty",
        )
        raw_owner_uids = owner_row.get("_tool_call_uids")
        self.assertIsInstance(
            raw_owner_uids,
            dict,
            f"gate:{gate_prefix}_owner_tool_call_uids_dict",
        )
        assert isinstance(raw_owner_uids, dict)
        self.assertIn(
            "call_verbose_ok",
            raw_owner_uids,
            f"gate:{gate_prefix}_owner_tool_call_uids_has_call",
        )
        owner_uid = raw_owner_uids["call_verbose_ok"]

        self.assertIsInstance(owner_uid, str, f"gate:{gate_prefix}_owner_map_uid_str")
        assert isinstance(owner_uid, str)
        self.assertTrue(bool(owner_uid.strip()), f"gate:{gate_prefix}_owner_map_uid_nonempty")
        self.assertEqual(
            actual_call_uid,
            owner_uid,
            f"gate:{gate_prefix}_tool_call_uid_matches_owner_map",
        )
        if expected_owner_uid is not None:
            self.assertEqual(
                actual_call_uid,
                expected_owner_uid,
                f"gate:{gate_prefix}_tool_call_uid_matches_frozen_owner",
            )
        return actual_call_uid

    def _assert_expected_new_event_projection(
        self,
        row: Any,
        *,
        event_kind: str,
        expected_events: dict[str, Any],
        gate_prefix: str,
    ) -> None:
        """Verify one DB-read new event row matches its frozen getter projection and exact UID."""
        proj = self._project_new_event_getter_view(
            row,
            event_kind=event_kind,
            allow_cas_metadata=False,
            gate_prefix=gate_prefix,
        )
        self.assertEqual(
            proj.get("message_uid"),
            expected_events["uids"][event_kind],
            f"gate:{gate_prefix}_{event_kind}_uid_exact",
        )
        self.assertEqual(
            proj,
            expected_events["getter"][event_kind],
            f"gate:{gate_prefix}_{event_kind}_getter_projection_exact",
        )

    def _freeze_committed_compaction_events(
        self,
        frozen_originals: list[dict[str, Any]],
        *,
        committed_outcome: list[dict[str, Any]],
        commit_active: list[dict[str, Any]],
        expected_summary_text: str,
        expected_current_turn_user_content: str,
        expected_getter_user_content: str | None = None,
        gate_prefix: str,
    ) -> dict[str, Any]:
        """Freeze and independently verify the 3 committed compaction events against contract expectations and commit_active, deriving full-view positions independently of full_rows."""
        import summarizer

        getter_user_content = (
            expected_current_turn_user_content
            if expected_getter_user_content is None
            else expected_getter_user_content
        )
        outcome_snap = copy.deepcopy(committed_outcome)
        active_snap = copy.deepcopy(commit_active)
        n_orig = len(frozen_originals)
        self.assertGreater(n_orig, 0, f"gate:{gate_prefix}_nonempty_originals")

        orig_uids = [r.get("message_uid") for r in frozen_originals]
        self.assertTrue(all(u is not None for u in orig_uids), f"gate:{gate_prefix}_originals_have_uids")
        orig_uid_set = set(orig_uids)
        self.assertEqual(len(orig_uid_set), n_orig, f"gate:{gate_prefix}_originals_unique_uids")
        self.assertEqual(
            frozen_originals[-1].get("role"),
            "assistant",
            f"gate:{gate_prefix}_final_original_is_assistant",
        )
        self.assertTrue(
            any(r.get("message_uid") == frozen_originals[-1].get("message_uid") for r in outcome_snap),
            f"gate:{gate_prefix}_final_original_active_in_outcome",
        )

        orig_verbose_matches = [
            (idx, r)
            for idx, r in enumerate(frozen_originals)
            if r.get("role") == "tool" and r.get("tool_call_id") == "call_verbose_ok"
        ]
        self.assertEqual(len(orig_verbose_matches), 1, f"gate:{gate_prefix}_single_orig_verbose_tool")
        orig_verbose_idx, orig_verbose_row = orig_verbose_matches[0]
        orig_verbose_name = orig_verbose_row.get("tool_name")
        self.assertEqual(
            orig_verbose_name,
            _EXPECTED_VERBOSE_TOOL_NAME,
            f"gate:{gate_prefix}_orig_verbose_tool_name_terminal",
        )
        orig_owner_uid = self._assert_verbose_tool_call_linkage(
            frozen_originals,
            tool_row_idx=orig_verbose_idx,
            expected_tool_name=_EXPECTED_VERBOSE_TOOL_NAME,
            expected_tool_args=_EXPECTED_VERBOSE_TOOL_ARGS,
            gate_prefix=f"{gate_prefix}_orig",
        )
        self.assertIn(
            _REMOVABLE_SENTINEL,
            str(orig_verbose_row.get("content", "")),
            f"gate:{gate_prefix}_orig_verbose_has_sentinel",
        )

        expected_summary_row = summarizer.make_summary_row(expected_summary_text)
        expected_summary_content = str(expected_summary_row.get("content", ""))
        self.assertEqual(
            expected_summary_row.get("role"),
            "assistant",
            f"gate:{gate_prefix}_contract_summary_role",
        )
        self.assertEqual(
            expected_summary_content.count("[HCC COMPACTED SUMMARY]"),
            1,
            f"gate:{gate_prefix}_contract_summary_single_marker",
        )
        self.assertEqual(
            expected_summary_content.count(expected_summary_text),
            1,
            f"gate:{gate_prefix}_contract_summary_single_text",
        )

        out_tool_idx, out_tool, out_summary, out_user = self._locate_active_new_events(
            outcome_snap,
            expected_current_turn_user_content=expected_current_turn_user_content,
            gate_prefix=f"{gate_prefix}_outcome",
        )
        self._assert_verbose_tool_call_linkage(
            outcome_snap,
            tool_row_idx=out_tool_idx,
            expected_tool_name=_EXPECTED_VERBOSE_TOOL_NAME,
            expected_tool_args=_EXPECTED_VERBOSE_TOOL_ARGS,
            expected_owner_uid=orig_owner_uid,
            gate_prefix=f"{gate_prefix}_outcome",
        )
        self.assertNotIn(
            _REMOVABLE_SENTINEL,
            str(out_tool.get("content", "")),
            f"gate:{gate_prefix}_compacted_verbose_removed_sentinel",
        )
        self.assertLess(
            len(str(out_tool.get("content", ""))),
            len(str(orig_verbose_row.get("content", ""))),
            f"gate:{gate_prefix}_compacted_verbose_strictly_shorter",
        )
        self.assertNotEqual(
            _row_content_key(out_tool),
            _row_content_key(orig_verbose_row),
            f"gate:{gate_prefix}_compacted_verbose_content_changed",
        )
        self.assertEqual(
            out_tool.get("content"),
            _EXPECTED_VERBOSE_TOOL_STUB,
            f"gate:{gate_prefix}_compacted_verbose_exact_stub",
        )

        out_summary_text = str(out_summary.get("content", ""))
        self.assertEqual(
            out_summary_text.count("[HCC COMPACTED SUMMARY]"),
            1,
            f"gate:{gate_prefix}_committed_summary_single_marker",
        )
        self.assertEqual(
            out_summary_text.count(expected_summary_text),
            1,
            f"gate:{gate_prefix}_committed_summary_single_stub_text",
        )
        self.assertEqual(
            out_summary_text,
            expected_summary_content,
            f"gate:{gate_prefix}_committed_summary_exact_framed_output",
        )

        act_tool_idx, act_tool, act_summary, act_user = self._locate_active_new_events(
            active_snap,
            expected_current_turn_user_content=getter_user_content,
            gate_prefix=f"{gate_prefix}_commit_active",
        )
        self._assert_verbose_tool_call_linkage(
            active_snap,
            tool_row_idx=act_tool_idx,
            expected_tool_name=_EXPECTED_VERBOSE_TOOL_NAME,
            expected_tool_args=_EXPECTED_VERBOSE_TOOL_ARGS,
            expected_owner_uid=orig_owner_uid,
            gate_prefix=f"{gate_prefix}_commit_active",
        )

        shared_contract_fields: dict[str, dict[str, Any]] = {
            "tool": {
                "role": "tool",
                "tool_call_id": "call_verbose_ok",
                "tool_name": _EXPECTED_VERBOSE_TOOL_NAME,
                "_tool_call_uid": orig_owner_uid,
                "content": _EXPECTED_VERBOSE_TOOL_STUB,
            },
            "summary": {
                "role": "assistant",
                "content": expected_summary_content,
            },
        }
        expected_live_fields: dict[str, dict[str, Any]] = {
            **shared_contract_fields,
            "user": {
                "role": "user",
                "content": expected_current_turn_user_content,
            },
        }
        expected_getter_fields: dict[str, dict[str, Any]] = {
            **shared_contract_fields,
            "user": {
                "role": "user",
                "content": getter_user_content,
            },
        }
        frozen_getter: dict[str, dict[str, Any]] = {}
        frozen_uids: dict[str, Any] = {}
        for kind, live_row, active_row in (
            ("tool", out_tool, act_tool),
            ("summary", out_summary, act_summary),
            ("user", out_user, act_user),
        ):
            live_proj = self._project_new_event_getter_view(
                live_row,
                event_kind=kind,
                allow_cas_metadata=True,
                gate_prefix=f"{gate_prefix}_outcome",
            )
            active_proj = self._project_new_event_getter_view(
                active_row,
                event_kind=kind,
                allow_cas_metadata=False,
                gate_prefix=f"{gate_prefix}_commit_active",
            )
            self._assert_valid_event_timestamp(
                active_proj.get("timestamp"),
                f"gate:{gate_prefix}_{kind}_active_timestamp_valid",
            )
            for field_name, field_val in expected_live_fields[kind].items():
                self.assertEqual(
                    live_proj.get(field_name),
                    field_val,
                    f"gate:{gate_prefix}_{kind}_outcome_{field_name}_exact",
                )
            for field_name, field_val in expected_getter_fields[kind].items():
                self.assertEqual(
                    active_proj.get(field_name),
                    field_val,
                    f"gate:{gate_prefix}_{kind}_active_{field_name}_exact",
                )

            expected_active_as_live = dict(active_proj)
            if kind == "user":
                expected_active_as_live["content"] = expected_current_turn_user_content

            if kind == "tool":
                self.assertIn(
                    "timestamp",
                    live_proj,
                    f"gate:{gate_prefix}_tool_outcome_timestamp_present",
                )
            if "timestamp" in live_proj:
                self._assert_valid_event_timestamp(
                    live_proj.get("timestamp"),
                    f"gate:{gate_prefix}_{kind}_outcome_timestamp_valid",
                )
                self.assertEqual(
                    live_proj,
                    expected_active_as_live,
                    f"gate:{gate_prefix}_{kind}_outcome_matches_active_getter",
                )
            else:
                self.assertEqual(
                    live_proj,
                    {k: v for k, v in expected_active_as_live.items() if k != "timestamp"},
                    f"gate:{gate_prefix}_{kind}_outcome_matches_active_getter_fields",
                )

            uid = live_proj.get("message_uid")
            self.assertIsNotNone(uid, f"gate:{gate_prefix}_{kind}_outcome_uid_present")
            self.assertNotIn(uid, orig_uid_set, f"gate:{gate_prefix}_{kind}_uid_fresh")
            self.assertEqual(
                active_proj.get("message_uid"),
                uid,
                f"gate:{gate_prefix}_{kind}_active_uid_matches_outcome",
            )
            frozen_getter[kind] = copy.deepcopy(active_proj)
            frozen_uids[kind] = uid

        self.assertEqual(
            len(set(frozen_uids.values())),
            3,
            f"gate:{gate_prefix}_new_events_distinct_uids",
        )

        # Derive exact full-view positions independently of full_rows (never inspect full_rows as oracle):
        # compacted replacement tool & summary precede the surviving final historical assistant row,
        # followed by the current-turn user row.
        return {
            "n_orig": n_orig,
            "tool_name": _EXPECTED_VERBOSE_TOOL_NAME,
            "owner_uid": orig_owner_uid,
            "expected_raw_user_content": expected_current_turn_user_content,
            "expected_getter_user_content": getter_user_content,
            "getter": frozen_getter,
            "uids": frozen_uids,
            "full_positions": {
                "tool": n_orig - 1,
                "summary": n_orig,
                "final_original": n_orig + 1,
                "user": n_orig + 2,
            },
        }

    def _assert_sampled_db_states_preserve_originals_and_events(
        self,
        frozen_originals: list[dict[str, Any]],
        *,
        sampled_states: list[
            tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]
        ],
        expected_events: dict[str, Any],
        gate_prefix: str,
    ) -> None:
        """Verify split active/full new-event getter projections, raw untrimmed user storage by UID, per-event UIDs, positions, and exact original sequence across sampled DB states."""
        n_orig = expected_events["n_orig"]
        pos = expected_events["full_positions"]
        new_pos_set = {pos["tool"], pos["summary"], pos["user"]}

        for state_label, active_rows, full_rows, raw_rows in sampled_states:
            prefix = f"{gate_prefix}_{state_label}"

            with self.subTest(state=prefix, check="active_new_events"):
                act_tool_idx, act_tool, act_summary, act_user = self._locate_active_new_events(
                    active_rows,
                    expected_current_turn_user_content=expected_events["expected_getter_user_content"],
                    gate_prefix=f"{prefix}_active",
                )
                self._assert_verbose_tool_call_linkage(
                    active_rows,
                    tool_row_idx=act_tool_idx,
                    expected_tool_name=expected_events["tool_name"],
                    expected_tool_args=_EXPECTED_VERBOSE_TOOL_ARGS,
                    expected_owner_uid=expected_events["owner_uid"],
                    gate_prefix=f"{prefix}_active",
                )
                for kind, row in (("tool", act_tool), ("summary", act_summary), ("user", act_user)):
                    self._assert_expected_new_event_projection(
                        row,
                        event_kind=kind,
                        expected_events=expected_events,
                        gate_prefix=f"{prefix}_active",
                    )

            with self.subTest(state=prefix, check="full_count_and_linkage"):
                self.assertEqual(
                    len(full_rows),
                    n_orig + 3,
                    f"gate:{prefix}_exact_full_row_count_plus_3_expected_events",
                )
                self._assert_verbose_tool_call_linkage(
                    full_rows,
                    tool_row_idx=pos["tool"],
                    expected_tool_name=expected_events["tool_name"],
                    expected_tool_args=_EXPECTED_VERBOSE_TOOL_ARGS,
                    expected_owner_uid=expected_events["owner_uid"],
                    gate_prefix=f"{prefix}_full",
                )

            for kind in ("tool", "summary", "user"):
                with self.subTest(state=prefix, check=f"full_event_{kind}"):
                    self._assert_expected_new_event_projection(
                        full_rows[pos[kind]],
                        event_kind=kind,
                        expected_events=expected_events,
                        gate_prefix=f"{prefix}_full",
                    )

            with self.subTest(state=prefix, check="raw_user_storage_exact"):
                user_uid = expected_events["uids"]["user"]
                raw_user_matches = [
                    row
                    for row in raw_rows
                    if isinstance(row, dict) and row.get("message_uid") == user_uid
                ]
                self.assertEqual(
                    len(raw_user_matches),
                    1,
                    f"gate:{prefix}_raw_user_unique_message_uid",
                )
                raw_user_row = raw_user_matches[0]
                self.assertEqual(
                    raw_user_row.get("role"),
                    "user",
                    f"gate:{prefix}_raw_user_role",
                )
                self.assertEqual(
                    raw_user_row.get("content"),
                    expected_events["expected_raw_user_content"],
                    f"gate:{prefix}_raw_user_exact_untrimmed_content",
                )

            with self.subTest(state=prefix, check="originals_exact_sequence"):
                self.assertEqual(
                    full_rows[: n_orig - 1],
                    frozen_originals[: n_orig - 1],
                    f"gate:{prefix}_originals_prefix_before_compaction_boundary",
                )
                self.assertEqual(
                    full_rows[pos["final_original"]],
                    frozen_originals[n_orig - 1],
                    f"gate:{prefix}_final_original_exact_at_expected_position",
                )
                remaining_originals = [
                    row for idx, row in enumerate(full_rows) if idx not in new_pos_set
                ]
                self.assertEqual(
                    remaining_originals,
                    frozen_originals,
                    f"gate:{prefix}_exact_originals_sequence_preserved",
                )

    def test_detector_x1_user_floor_window_fit_above_threshold_control(self) -> None:
        """Explicit D1 control: when independently measured protected user rows + overhead sit between threshold_tokens and context_length, host commits window-fitting output, marks blocked=True on the follow-up pass, and preserves exact originals and UIDs."""
        home_x1_floor = self.root / "hermes_home_x1_user_floor_ctrl"
        with mock.patch.dict(os.environ, self._isolated_env(home_x1_floor)):
            home_x1_floor.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_x1_floor)
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import turn_context as agent_turn_context
            from agent import turn_context_compaction as agent_turn_context_compaction

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)
            _write_config(
                home_x1_floor,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            fl_db_path = home_x1_floor / "state.db"
            fl_sid = "bz_detector_x1_user_floor_ctrl_1"
            fl_db = hermes_state.SessionDB(fl_db_path)
            try:
                fl_db.create_session(fl_sid, "cli")
                fl_agent = _build_isolated_agent(
                    home_x1_floor,
                    self.work_cwd,
                    session_db=fl_db,
                    session_id=fl_sid,
                )
                fl_eng = fl_agent.context_compressor
                self.assertGreaterEqual(
                    fl_eng.context_length,
                    64000,
                    "gate:x1_floor_context_length_ge_64000",
                )
                pf = int(getattr(fl_eng, "protect_first_n", 3) or 3)
                pl = int(getattr(fl_eng, "protect_last_n", 6) or 6)
                fl_seed, fl_sys, _, _ = self._size_x1_seed_history_and_overhead(
                    fl_eng,
                    fl_agent,
                    agent_turn_context._preflight_request_tokens,
                    preamble_turns=max(0, (pf - 5 + 1) // 2),
                    tail_turns=max(12, pf + pl + 6),
                    pad_user_rows=True,
                )
                _persist_seed_history(fl_db, fl_sid, fl_seed)
                fl_persisted = fl_db.get_messages_as_conversation(fl_sid)
                fl_frozen = copy.deepcopy(fl_persisted)
                fl_turn = copy.deepcopy(fl_persisted) + [{"role": "user", "content": _USER_MESSAGE}]
                fl_frozen_turn = copy.deepcopy(fl_turn)
                _admit_agent_turn(fl_agent, admission_ts=time.time())
                fl_active_sys = fl_agent._build_system_prompt(fl_sys)
                fl_independent_floor_tok = agent_turn_context._preflight_request_tokens(
                    fl_agent,
                    [r for r in fl_frozen_turn if r.get("role") == "user"],
                    fl_active_sys,
                )
                self.assertGreater(
                    fl_independent_floor_tok,
                    fl_eng.threshold_tokens,
                    "gate:x1_floor_independent_user_floor_above_threshold",
                )
                self.assertLessEqual(
                    fl_independent_floor_tok,
                    fl_eng.context_length,
                    "gate:x1_floor_independent_user_floor_fits_window",
                )
                fl_stub_summary_text = "X1 floor control summary."
                fl_aux_calls, fl_stub_aux = _make_aux_llm_stub(fl_stub_summary_text)
                with (
                    mock.patch.object(fl_eng._stock, "compress", wraps=fl_eng._stock.compress) as fl_stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=fl_stub_aux),
                ):
                    fl_outcome = agent_turn_context_compaction.run_turn_start_compaction(
                        fl_agent,
                        messages=fl_turn,
                        system_message=fl_sys,
                        active_system_prompt=fl_active_sys,
                        conversation_history=fl_persisted,
                        current_turn_user_idx=len(fl_turn) - 1,
                        user_message=_USER_MESSAGE,
                        effective_task_id="bz_detector_x1_floor_task_1",
                    )
                    fl_stock_calls = fl_stock_spy.call_count
                fl_committed_outcome = copy.deepcopy(fl_outcome.messages)
                fl_post_tok = agent_turn_context._preflight_request_tokens(
                    fl_agent,
                    fl_outcome.messages,
                    fl_outcome.active_system_prompt or fl_active_sys,
                )
                fl_commit_active, fl_commit_full, fl_commit_inactive = _read_session_db_views(
                    fl_db, fl_sid
                )
                fl_commit_raw = copy.deepcopy(fl_db.get_messages(fl_sid, include_compacted=True))
                fl_frozen_commit_active = copy.deepcopy(fl_commit_active)
            finally:
                fl_db.close()

            fl_reopened_active, fl_reopened_full, fl_reopened_inactive = _reopen_session_db_views(
                hermes_state, fl_db_path, fl_sid
            )
            fl_reopened_raw = _reopen_session_db_raw_messages(hermes_state, fl_db_path, fl_sid)
            fl_status = _classify_originals_by_content(
                fl_frozen,
                reopened_active=fl_reopened_active,
                reopened_full=fl_reopened_full,
                reopened_inactive=fl_reopened_inactive,
            )
            self._emit_originals_diagnostics(
                "hcc_diag_x1_floor",
                "dispatcher_x1_floor_control_diagnostics",
                fl_frozen,
                sampled_views={
                    "at_commit": (fl_commit_active, fl_commit_full, fl_commit_inactive),
                    "at_reopen": (fl_reopened_active, fl_reopened_full, fl_reopened_inactive),
                },
                extra={"independent_user_floor_tokens": fl_independent_floor_tok},
            )
            self.assertEqual(fl_stock_calls, 0, "gate:x1_floor_stock_zero")
            self.assertGreaterEqual(len(fl_aux_calls), 1, "gate:x1_floor_aux_called")
            self.assertLessEqual(fl_post_tok, fl_eng.context_length, "gate:x1_floor_fits_window")
            self.assertGreater(fl_post_tok, fl_eng.threshold_tokens, "gate:x1_floor_above_threshold")
            self.assertIs(fl_outcome.blocked, True, "gate:x1_floor_host_blocked_after_window_fit")
            self.assertEqual(fl_status["row_class_counts"]["missing"], 0, "gate:x1_floor_zero_missing_originals")
            self.assertEqual(fl_status["changed_uid_idx"], [], "gate:x1_floor_zero_uid_mutations")
            fl_expected_events = self._freeze_committed_compaction_events(
                fl_frozen,
                committed_outcome=fl_committed_outcome,
                commit_active=fl_frozen_commit_active,
                expected_summary_text=fl_stub_summary_text,
                expected_current_turn_user_content=_USER_MESSAGE,
                gate_prefix="x1_floor",
            )
            self._assert_sampled_db_states_preserve_originals_and_events(
                fl_frozen,
                sampled_states=[
                    ("commit", fl_commit_active, fl_commit_full, fl_commit_raw),
                    ("reopen", fl_reopened_active, fl_reopened_full, fl_reopened_raw),
                ],
                expected_events=fl_expected_events,
                gate_prefix="x1_floor",
            )

    def _bind_recover_from_overflow_args(
        self,
        recover_fn: Any,
        available_args: dict[str, Any],
        *,
        gate_prefix: str,
    ) -> tuple[list[Any], dict[str, Any]]:
        """Bind arguments to host recover_from_overflow by inspecting its runtime signature."""
        recover_sig = inspect.signature(recover_fn)
        pos_args: list[Any] = []
        kw_args: dict[str, Any] = {}
        for param_name, param in recover_sig.parameters.items():
            if param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            if param_name == "wrapped_output_cap_budget" and (
                param.default is not inspect.Parameter.empty
            ):
                kw_args[param_name] = param.default
                continue
            if param_name in available_args:
                if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                    pos_args.append(available_args[param_name])
                else:
                    kw_args[param_name] = available_args[param_name]
            elif param.default is inspect.Parameter.empty:
                self.fail(
                    f"gate:{gate_prefix}_unmapped_required_recover_param name={param_name!r}"
                )
        return pos_args, kw_args

    def test_detector_x2_signal_observation_bypass_cooldown(self) -> None:
        """Provider-overflow signal reliability: host delivers bypass_cooldown=True on recover_from_overflow and not on automatic turn-start over-window preflight."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import context_engine as agent_context_engine
            from agent import error_classifier as agent_error_classifier
            from agent import turn_context as agent_turn_context
            from agent import turn_context_compaction as agent_turn_context_compaction
            from agent import turn_overflow as agent_turn_overflow
            from agent import turn_retry_state as agent_turn_retry_state

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_error_classifier, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)
            _assert_hermes_module_identity(agent_turn_overflow, hermes_src)
            _assert_hermes_module_identity(agent_turn_retry_state, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )

            # Path 1: provider-overflow recover_from_overflow path with signal observer accepting bypass_cooldown/fresh_summary.
            db_path = self.hermes_home / "state.db"
            overflow_session_id = "ce_detector_x2_signal_overflow_1"
            overflow_compress_calls: list[dict[str, Any]] = []
            overflow_recover_calls = 0
            overflow_verdict_action: Any = None
            overflow_db = hermes_state.SessionDB(db_path)
            overflow_db_closed = False
            try:
                overflow_db.create_session(overflow_session_id, "cli")
                overflow_agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=overflow_db,
                    session_id=overflow_session_id,
                )
                overflow_eng = overflow_agent.context_compressor
                self.assertEqual(
                    overflow_eng.name,
                    "hermes-context-compiler",
                    "gate:x2_signal_overflow_compiler_loaded",
                )
                self.assertIsNotNone(
                    overflow_eng._stock,
                    "gate:x2_signal_overflow_stock_delegate_bound",
                )
                overflow_effective_budget = min(
                    overflow_eng.threshold_tokens,
                    overflow_eng.context_length,
                )
                protect_first = int(getattr(overflow_eng, "protect_first_n", 3) or 3)
                protect_last = int(getattr(overflow_eng, "protect_last_n", 6) or 6)
                preamble_turns = max(0, (protect_first - 5 + 1) // 2)
                tail_turns = max(12, protect_first + protect_last + 6)

                overflow_seed = self._size_seed_history_for_in_window_trigger(
                    overflow_eng,
                    overflow_agent,
                    agent_turn_context._preflight_request_tokens,
                    preamble_turns=preamble_turns,
                    tail_turns=tail_turns,
                )
                _persist_seed_history(overflow_db, overflow_session_id, overflow_seed)
                overflow_persisted = overflow_db.get_messages_as_conversation(overflow_session_id)
                overflow_turn_messages = copy.deepcopy(overflow_persisted) + [
                    {"role": "user", "content": _USER_MESSAGE}
                ]
                overflow_raw_tokens, _ = selection.count_messages_tokens(overflow_turn_messages)

                _admit_agent_turn(overflow_agent, admission_ts=time.time())
                overflow_approx_tokens = agent_turn_context._preflight_request_tokens(
                    overflow_agent,
                    overflow_turn_messages,
                    _SYSTEM_PROMPT,
                )
                self.assertGreater(
                    overflow_raw_tokens,
                    overflow_effective_budget,
                    "gate:x2_signal_overflow_precondition_over_threshold",
                )
                self.assertLessEqual(
                    overflow_approx_tokens,
                    overflow_eng.context_length,
                    "gate:x2_signal_overflow_precondition_approx_within_context_length",
                )

                overflow_transport = _SyntheticChatCompletionsTransport()
                _, overflow_assembled, _ = _assemble_and_capture_chat_messages(
                    overflow_agent,
                    overflow_turn_messages,
                    current_turn_user_idx=len(overflow_turn_messages) - 1,
                    active_system_prompt=_SYSTEM_PROMPT,
                    transport=overflow_transport,
                    api_request_id="ce_detector_x2_signal_req_1",
                    effective_task_id="ce_detector_x2_signal_task_1",
                    turn_id="ce_detector_x2_signal_turn_1",
                )
                overflow_api_messages = copy.deepcopy(overflow_assembled.api_messages)

                error_msg = (
                    f"This model's maximum context length is {overflow_eng.context_length} tokens. "
                    f"However, your messages resulted in {overflow_eng.context_length + 4096} tokens."
                )
                api_error = _SyntheticOverflowError(error_msg, status_code=400)
                classified, _ = _classify_overflow_error(
                    agent_error_classifier,
                    api_error,
                    status_code=400,
                )
                retry_state = _construct_turn_retry_state(agent_turn_retry_state)
                pos_args, kw_args = self._bind_recover_from_overflow_args(
                    agent_turn_overflow.recover_from_overflow,
                    {
                        "agent": overflow_agent,
                        "api_error": api_error,
                        "classified": classified,
                        "_retry": retry_state,
                        "retry": retry_state,
                        "status_code": 400,
                        "error_msg": error_msg,
                        "wrapped_output_cap_budget": 0,
                        "messages": overflow_turn_messages,
                        "api_messages": overflow_api_messages,
                        "system_message": _SYSTEM_PROMPT,
                        "active_system_prompt": _SYSTEM_PROMPT,
                        "conversation_history": overflow_persisted,
                        "approx_tokens": overflow_approx_tokens,
                        "compression_attempts": 0,
                        "max_compression_attempts": 2,
                        "api_call_count": 1,
                        "effective_task_id": "ce_detector_x2_signal_task_1",
                    },
                    gate_prefix="x2_signal",
                )

                observe_overflow_compress = _make_compress_signal_observer(
                    overflow_eng.compress,
                    overflow_compress_calls,
                )
                with (
                    mock.patch.object(
                        agent_turn_overflow,
                        "recover_from_overflow",
                        wraps=agent_turn_overflow.recover_from_overflow,
                    ) as recover_spy,
                    mock.patch.object(
                        overflow_eng,
                        "compress",
                        new=observe_overflow_compress,
                    ),
                ):
                    overflow_verdict = agent_turn_overflow.recover_from_overflow(
                        *pos_args,
                        **kw_args,
                    )
                    overflow_recover_calls = recover_spy.call_count
                    overflow_verdict_action = getattr(overflow_verdict, "action", None)

                overflow_db.close()
                overflow_db_closed = True
            finally:
                if not overflow_db_closed:
                    overflow_db.close()

            # Path 2: automatic turn-start over-window dispatcher path with the same signal observer.
            ts_session_id = "ce_detector_x2_signal_turn_start_1"
            turn_start_compress_calls: list[dict[str, Any]] = []
            turn_start_preflight_calls = 0
            turn_start_outcome_blocked: bool | None = None
            ts_db = hermes_state.SessionDB(db_path)
            ts_db_closed = False
            try:
                ts_db.create_session(ts_session_id, "cli")
                ts_agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=ts_db,
                    session_id=ts_session_id,
                )
                ts_eng = ts_agent.context_compressor
                self.assertEqual(
                    ts_eng.name,
                    "hermes-context-compiler",
                    "gate:x2_signal_turn_start_compiler_loaded",
                )
                self.assertIsNotNone(
                    ts_eng._stock,
                    "gate:x2_signal_turn_start_stock_delegate_bound",
                )
                ts_protect_first = int(getattr(ts_eng, "protect_first_n", 3) or 3)
                ts_protect_last = int(getattr(ts_eng, "protect_last_n", 6) or 6)
                ts_preamble_turns = max(0, (ts_protect_first - 5 + 1) // 2)
                ts_tail_turns = max(12, ts_protect_first + ts_protect_last + 6)

                ts_seed = self._size_seed_history_for_automatic_trigger(
                    ts_eng,
                    preamble_turns=ts_preamble_turns,
                    tail_turns=ts_tail_turns,
                )
                _persist_seed_history(ts_db, ts_session_id, ts_seed)
                ts_persisted = ts_db.get_messages_as_conversation(ts_session_id)
                ts_turn_messages = copy.deepcopy(ts_persisted) + [
                    {"role": "user", "content": _USER_MESSAGE}
                ]
                ts_raw_tokens, _ = selection.count_messages_tokens(ts_turn_messages)
                self.assertGreater(
                    ts_raw_tokens,
                    ts_eng.context_length,
                    "gate:x2_signal_turn_start_raw_exceeds_context_length",
                )
                self.assertTrue(
                    ts_eng.should_compress_preflight(ts_turn_messages),
                    "gate:x2_signal_turn_start_preflight_triggered",
                )
                self.assertTrue(
                    ts_eng.has_content_to_compress(ts_turn_messages),
                    "gate:x2_signal_turn_start_has_content",
                )

                _admit_agent_turn(ts_agent, admission_ts=time.time())
                observe_ts_compress = _make_compress_signal_observer(
                    ts_eng.compress,
                    turn_start_compress_calls,
                )
                with (
                    mock.patch.object(
                        agent_turn_context_compaction,
                        "_preflight_compression",
                        wraps=agent_turn_context_compaction._preflight_compression,
                    ) as preflight_spy,
                    mock.patch.object(
                        ts_eng,
                        "compress",
                        new=observe_ts_compress,
                    ),
                ):
                    ts_outcome = agent_turn_context_compaction.run_turn_start_compaction(
                        ts_agent,
                        messages=ts_turn_messages,
                        system_message=_SYSTEM_PROMPT,
                        active_system_prompt=_SYSTEM_PROMPT,
                        conversation_history=ts_persisted,
                        current_turn_user_idx=len(ts_turn_messages) - 1,
                        user_message=_USER_MESSAGE,
                        effective_task_id="ce_detector_x2_signal_turn_start_task_1",
                    )
                    turn_start_preflight_calls = preflight_spy.call_count
                    turn_start_outcome_blocked = bool(getattr(ts_outcome, "blocked", False))

                ts_db.close()
                ts_db_closed = True
            finally:
                if not ts_db_closed:
                    ts_db.close()

            overflow_received_bypass_cooldown = any(
                c["bypass_cooldown"] is True for c in overflow_compress_calls
            )
            turn_start_received_bypass_cooldown = any(
                c["bypass_cooldown"] is True or bool(c["bypass_cooldown"])
                for c in turn_start_compress_calls
            )

            signal_telemetry = {
                "scope": "dispatcher_x2_signal_observation",
                "overflow_recover_calls": overflow_recover_calls,
                "overflow_verdict_action": overflow_verdict_action,
                "overflow_compress_calls": len(overflow_compress_calls),
                "overflow_bypass_cooldown_values": [
                    c["bypass_cooldown"] for c in overflow_compress_calls
                ],
                "overflow_bypass_cooldown_true_count": sum(
                    1 for c in overflow_compress_calls if c["bypass_cooldown"] is True
                ),
                "overflow_fresh_summary_values": [
                    c["fresh_summary"] for c in overflow_compress_calls
                ],
                "overflow_fresh_summary_true_count": sum(
                    1 for c in overflow_compress_calls if c["fresh_summary"] is True
                ),
                "overflow_current_tokens_seen": [
                    c["current_tokens"] for c in overflow_compress_calls
                ],
                "overflow_received_bypass_cooldown": overflow_received_bypass_cooldown,
                "turn_start_preflight_calls": turn_start_preflight_calls,
                "turn_start_outcome_blocked": turn_start_outcome_blocked,
                "turn_start_compress_calls": len(turn_start_compress_calls),
                "turn_start_bypass_cooldown_values": [
                    c["bypass_cooldown"] for c in turn_start_compress_calls
                ],
                "turn_start_bypass_cooldown_true_count": sum(
                    1 for c in turn_start_compress_calls if c["bypass_cooldown"] is True
                ),
                "turn_start_fresh_summary_values": [
                    c["fresh_summary"] for c in turn_start_compress_calls
                ],
                "turn_start_fresh_summary_true_count": sum(
                    1 for c in turn_start_compress_calls if c["fresh_summary"] is True
                ),
                "turn_start_current_tokens_seen": [
                    c["current_tokens"] for c in turn_start_compress_calls
                ],
                "turn_start_received_bypass_cooldown": turn_start_received_bypass_cooldown,
                "signal_reliable": bool(
                    overflow_received_bypass_cooldown
                    and len(turn_start_compress_calls) >= 1
                    and not turn_start_received_bypass_cooldown
                ),
            }
            print(
                "hcc_detector_x2_signal="
                + json.dumps(signal_telemetry, sort_keys=True, default=str),
                flush=True,
            )

            # Signal reliability gates (STOP condition if host does not deliver bypass_cooldown=True).
            self.assertEqual(
                overflow_recover_calls,
                1,
                "gate:x2_signal_recover_from_overflow_invoked_once",
            )
            self.assertGreaterEqual(
                len(overflow_compress_calls),
                1,
                "gate:x2_signal_overflow_compress_invoked",
            )
            self.assertTrue(
                overflow_received_bypass_cooldown,
                "gate:x2_no_reliable_host_signal",
            )
            self.assertEqual(
                turn_start_preflight_calls,
                1,
                "gate:x2_signal_turn_start_preflight_invoked_once",
            )
            self.assertGreaterEqual(
                len(turn_start_compress_calls),
                1,
                "gate:x2_signal_turn_start_compress_invoked",
            )
            self.assertFalse(
                turn_start_received_bypass_cooldown,
                "gate:x2_signal_turn_start_no_bypass_cooldown",
            )

    def test_detector_x2_recover_from_overflow_in_window_observe(self) -> None:
        """Provider-proven context_overflow (bypass_cooldown=True) with approx_tokens <= context_length on shrinkable conversation must not end the turn and must shrink while preserving tail user row and retrievable SessionDB originals."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import context_engine as agent_context_engine
            from agent import error_classifier as agent_error_classifier
            from agent import turn_context as agent_turn_context
            from agent import turn_overflow as agent_turn_overflow
            from agent import turn_retry_state as agent_turn_retry_state

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_error_classifier, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_overflow, hermes_src)
            _assert_hermes_module_identity(agent_turn_retry_state, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "bz_detector_x2_session_1"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                self.assertEqual(eng.name, "hermes-context-compiler", "gate:x2_compiler_loaded")
                self.assertIsNotNone(eng._stock, "gate:x2_stock_delegate_bound")
                effective_budget = min(eng.threshold_tokens, eng.context_length)

                protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
                protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
                preamble_turns = max(0, (protect_first - 5 + 1) // 2)
                tail_turns = max(12, protect_first + protect_last + 6)

                seed_rows = self._size_seed_history_for_in_window_trigger(
                    eng,
                    agent,
                    agent_turn_context._preflight_request_tokens,
                    preamble_turns=preamble_turns,
                    tail_turns=tail_turns,
                )
                _persist_seed_history(db, session_id, seed_rows)
                persisted_history = db.get_messages_as_conversation(session_id)
                self.assertEqual(
                    len(persisted_history),
                    len(seed_rows),
                    "gate:x2_session_db_roundtrip_count",
                )
                frozen_persisted_stripped = _strip_row_id(copy.deepcopy(persisted_history))
                turn_messages = copy.deepcopy(persisted_history) + [
                    {"role": "user", "content": _USER_MESSAGE}
                ]
                rows_before = len(turn_messages)
                raw_tokens_before, _ = selection.count_messages_tokens(turn_messages)

                _admit_agent_turn(agent, admission_ts=time.time())
                approx_tokens_before = agent_turn_context._preflight_request_tokens(
                    agent,
                    turn_messages,
                    _SYSTEM_PROMPT,
                )
                self.assertGreater(
                    raw_tokens_before,
                    effective_budget,
                    "gate:x2_precondition_over_threshold",
                )
                self.assertLessEqual(
                    approx_tokens_before,
                    eng.context_length,
                    "gate:x2_precondition_approx_within_context_length",
                )

                transport = _SyntheticChatCompletionsTransport()
                wire_api, assembled, _ = _assemble_and_capture_chat_messages(
                    agent,
                    turn_messages,
                    current_turn_user_idx=len(turn_messages) - 1,
                    active_system_prompt=_SYSTEM_PROMPT,
                    transport=transport,
                    api_request_id="bz_detector_x2_req_1",
                    effective_task_id="bz_detector_x2_task_1",
                    turn_id="bz_detector_x2_turn_1",
                )
                api_messages = copy.deepcopy(assembled.api_messages)
                wire_tokens_before, _ = selection.count_messages_tokens(wire_api)

                error_msg = (
                    f"This model's maximum context length is {eng.context_length} tokens. "
                    f"However, your messages resulted in {eng.context_length + 4096} tokens."
                )
                api_error = _SyntheticOverflowError(error_msg, status_code=400)
                classified, used_host_classifier = _classify_overflow_error(
                    agent_error_classifier,
                    api_error,
                    status_code=400,
                )
                self.assertEqual(
                    getattr(classified, "reason", None),
                    agent_error_classifier.FailoverReason.context_overflow,
                    "gate:x2_precondition_overflow_classified",
                )
                retry_state = _construct_turn_retry_state(agent_turn_retry_state)

                pos_args, kw_args = self._bind_recover_from_overflow_args(
                    agent_turn_overflow.recover_from_overflow,
                    {
                        "agent": agent,
                        "api_error": api_error,
                        "classified": classified,
                        "_retry": retry_state,
                        "retry": retry_state,
                        "status_code": 400,
                        "error_msg": error_msg,
                        "wrapped_output_cap_budget": 0,
                        "messages": turn_messages,
                        "api_messages": api_messages,
                        "system_message": _SYSTEM_PROMPT,
                        "active_system_prompt": _SYSTEM_PROMPT,
                        "conversation_history": persisted_history,
                        "approx_tokens": approx_tokens_before,
                        "compression_attempts": 0,
                        "max_compression_attempts": 2,
                        "api_call_count": 1,
                        "effective_task_id": "bz_detector_x2_task_1",
                    },
                    gate_prefix="x2",
                )

                compress_calls: list[dict[str, Any]] = []
                observe_compress = _make_signature_preserving_compress_observer(
                    eng.compress,
                    compress_calls,
                )

                with (
                    mock.patch.object(
                        agent_turn_overflow,
                        "recover_from_overflow",
                        wraps=agent_turn_overflow.recover_from_overflow,
                    ) as recover_spy,
                    mock.patch.object(eng, "compress", new=observe_compress),
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as stock_compress_spy,
                ):
                    verdict = agent_turn_overflow.recover_from_overflow(*pos_args, **kw_args)
                    recover_calls = recover_spy.call_count
                    stock_compress_calls = stock_compress_spy.call_count

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

            reopened_db = hermes_state.SessionDB(db_path)
            try:
                reopened_full = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_compacted=True,
                )
            finally:
                reopened_db.close()

            verdict_action = getattr(verdict, "action", None)
            verdict_messages = getattr(verdict, "messages", None)
            rows_after = len(verdict_messages) if isinstance(verdict_messages, list) else None
            raw_tokens_after = (
                selection.count_messages_tokens(verdict_messages)[0]
                if isinstance(verdict_messages, list) and verdict_messages
                else None
            )
            verdict_result = getattr(verdict, "result", None)
            result_present = verdict_result is not None
            result_has_failure_text = False
            if isinstance(verdict_result, str):
                result_has_failure_text = bool(verdict_result.strip())
            elif isinstance(verdict_result, dict):
                for key in ("final_response", "error", "message", "content"):
                    val = verdict_result.get(key)
                    if isinstance(val, str) and val.strip():
                        result_has_failure_text = True
                        break
            elif verdict_result is not None:
                for key in ("final_response", "error", "message", "content"):
                    val = getattr(verdict_result, key, None)
                    if isinstance(val, str) and val.strip():
                        result_has_failure_text = True
                        break

            conversation_shrank = bool(
                isinstance(verdict_messages, list)
                and verdict_messages
                and rows_after is not None
                and raw_tokens_after is not None
                and agent_turn_context.compression_made_progress(
                    rows_before,
                    rows_after,
                    raw_tokens_before,
                    raw_tokens_after,
                )
            )
            user_rows_in_verdict = (
                [
                    r
                    for r in verdict_messages
                    if isinstance(r, dict)
                    and r.get("role") == "user"
                    and r.get("content") == _USER_MESSAGE
                ]
                if isinstance(verdict_messages, list)
                else []
            )
            current_turn_user_is_tail = bool(
                isinstance(verdict_messages, list)
                and verdict_messages
                and isinstance(verdict_messages[-1], dict)
                and verdict_messages[-1].get("role") == "user"
                and verdict_messages[-1].get("content") == _USER_MESSAGE
            )
            originals_prefix = reopened_full[: len(frozen_persisted_stripped)]
            originals_retrievable = (
                len(reopened_full) >= len(frozen_persisted_stripped)
                and _strip_row_id(originals_prefix) == frozen_persisted_stripped
            )

            telemetry = {
                "scope": "dispatcher_x2_recover_from_overflow_gate",
                "context_length": eng.context_length,
                "threshold_tokens": eng.threshold_tokens,
                "effective_budget": effective_budget,
                "used_host_classifier": used_host_classifier,
                "recover_calls": recover_calls,
                "verdict_type": type(verdict).__name__,
                "action": verdict_action,
                "is_context_length_error": bool(
                    getattr(verdict, "is_context_length_error", False)
                ),
                "provider_overflow_recovery_pending": bool(
                    getattr(verdict, "provider_overflow_recovery_pending", False)
                ),
                "rows_before": rows_before,
                "rows_after": rows_after,
                "raw_tokens_before": raw_tokens_before,
                "raw_tokens_after": raw_tokens_after,
                "wire_tokens_before": wire_tokens_before,
                "approx_tokens_before": approx_tokens_before,
                "approx_tokens_after": getattr(verdict, "approx_tokens", None),
                "compression_attempts_before": 0,
                "compression_attempts_after": getattr(verdict, "compression_attempts", None),
                "engine_compress_calls": len(compress_calls),
                "engine_compress_returned_new_list": any(
                    c["returned_new_list"] for c in compress_calls
                ),
                "engine_compress_forced_calls": sum(1 for c in compress_calls if c["force"]),
                "engine_compress_current_tokens_seen": [
                    c["current_tokens"] for c in compress_calls
                ],
                "engine_compress_bypass_cooldown_seen": [
                    c["bypass_cooldown"] for c in compress_calls
                ],
                "stock_compress_calls": stock_compress_calls,
                "compression_count": eng.compression_count,
                "result_present": result_present,
                "result_has_failure_text": result_has_failure_text,
                "conversation_shrank": conversation_shrank,
                "current_turn_user_rows_in_verdict": len(user_rows_in_verdict),
                "current_turn_user_is_tail": current_turn_user_is_tail,
                "persisted_rows": len(frozen_persisted_stripped),
                "reopened_full_rows": len(reopened_full),
                "originals_retrievable": originals_retrievable,
            }
            print("hcc_detector_x2=" + json.dumps(telemetry, sort_keys=True, default=str), flush=True)

            # Provider-overflow recovery outcome assertions.
            self.assertEqual(
                recover_calls,
                1,
                "gate:x2_recover_from_overflow_invoked_once",
            )
            self.assertEqual(
                stock_compress_calls,
                0,
                "gate:x2_stock_compress_zero",
            )
            overflow_verdict_cls = getattr(agent_turn_overflow, "OverflowVerdict", None)
            if overflow_verdict_cls is not None:
                self.assertIsInstance(
                    verdict,
                    overflow_verdict_cls,
                    "gate:x2_returned_overflow_verdict",
                )
            else:
                self.assertEqual(
                    type(verdict).__name__,
                    "OverflowVerdict",
                    "gate:x2_returned_overflow_verdict_name",
                )
            self.assertNotEqual(
                verdict_action,
                "return",
                "gate:x2_verdict_action_not_return",
            )
            self.assertFalse(
                result_has_failure_text,
                "gate:x2_verdict_result_no_failure_text",
            )
            self.assertIsInstance(
                verdict_messages,
                list,
                "gate:x2_verdict_messages_list",
            )
            assert isinstance(verdict_messages, list)
            self.assertTrue(
                verdict_messages,
                "gate:x2_verdict_messages_nonempty",
            )
            self.assertTrue(
                conversation_shrank,
                "gate:x2_conversation_shrank",
            )
            self.assertEqual(
                len(user_rows_in_verdict),
                1,
                "gate:x2_current_turn_user_row_present_once",
            )
            self.assertTrue(
                current_turn_user_is_tail,
                "gate:x2_current_turn_user_row_is_tail",
            )
            self.assertGreaterEqual(
                len(reopened_full),
                len(frozen_persisted_stripped),
                "gate:x2_originals_count_preserved",
            )
            self.assertEqual(
                _strip_row_id(originals_prefix),
                frozen_persisted_stripped,
                "gate:x2_originals_retrievable_via_include_compacted",
            )

    def test_b2_x2_small_noise_requires_host_visible_progress_through_recover_from_overflow(
        self,
    ) -> None:
        """Provider-overflow recovery (bypass_cooldown=True) on a small-noise fixture (~1.2% compiled cut, same row count) must not take direct commit without host-visible progress; falls through to aux leg and recovers cleanly."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import context_engine as agent_context_engine
            from agent import error_classifier as agent_error_classifier
            from agent import turn_context as agent_turn_context
            from agent import turn_overflow as agent_turn_overflow
            from agent import turn_retry_state as agent_turn_retry_state

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_error_classifier, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_overflow, hermes_src)
            _assert_hermes_module_identity(agent_turn_retry_state, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "cl_b2_x2_small_noise_session_1"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                self.assertEqual(
                    eng.name,
                    "hermes-context-compiler",
                    "gate:x2_small_noise_compiler_loaded",
                )
                self.assertIsNotNone(
                    eng._stock,
                    "gate:x2_small_noise_stock_delegate_bound",
                )
                effective_budget = min(eng.threshold_tokens, eng.context_length)
                protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
                protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
                preamble_turns = max(0, (protect_first - 5 + 1) // 2)
                tail_turns = max(12, protect_first + protect_last + 6)

                lo = int(effective_budget * 0.90)
                hi = int(effective_budget * 0.96)
                user_row = {"role": "user", "content": _USER_MESSAGE}
                words = 180
                seed_rows: list[dict[str, Any]] = []
                calibrated = False
                for _ in range(12):
                    seed_rows = _build_x1_seed_history(
                        removable_repeats=40,
                        preamble_turns=preamble_turns,
                        tail_turns=tail_turns,
                        retained_turns=24,
                        retained_words_per_turn=words,
                    )
                    tok, _ = selection.count_messages_tokens(seed_rows + [user_row])
                    if lo <= tok <= hi:
                        calibrated = True
                        break
                    words = max(1, int(words * ((lo + hi) / 2) / max(1, tok)))
                self.assertTrue(
                    calibrated,
                    "gate:x2_small_noise_seed_calibrated",
                )

                _persist_seed_history(db, session_id, seed_rows)
                persisted_history = db.get_messages_as_conversation(session_id)
                self.assertEqual(
                    len(persisted_history),
                    len(seed_rows),
                    "gate:x2_small_noise_session_db_roundtrip_count",
                )
                frozen_persisted_stripped = _strip_row_id(copy.deepcopy(persisted_history))
                turn_messages = copy.deepcopy(persisted_history) + [dict(user_row)]
                rows_before = len(turn_messages)
                raw_tokens_before, _ = selection.count_messages_tokens(turn_messages)

                _admit_agent_turn(agent, admission_ts=time.time())
                approx_tokens_before = agent_turn_context._preflight_request_tokens(
                    agent,
                    turn_messages,
                    _SYSTEM_PROMPT,
                )
                self.assertLessEqual(
                    approx_tokens_before,
                    eng.context_length,
                    "gate:x2_small_noise_approx_within_context_length",
                )

                precompile = selection.compile_for_budget(
                    turn_messages,
                    window=effective_budget,
                    allow_restart_hint=False,
                )
                self.assertEqual(
                    precompile.status,
                    "fit_changed",
                    "gate:x2_small_noise_precompile_fit_changed",
                )
                self.assertIsNotNone(precompile.rows)
                assert precompile.rows is not None
                self.assertEqual(
                    len(precompile.rows),
                    rows_before,
                    "gate:x2_small_noise_precompile_same_row_count",
                )
                self.assertLess(
                    precompile.tokens,
                    raw_tokens_before,
                    "gate:x2_small_noise_precompile_strictly_fewer_tokens",
                )
                self.assertGreater(
                    precompile.tokens * 100,
                    raw_tokens_before * 90,
                    "gate:x2_small_noise_precompile_below_host_progress_margin",
                )

                transport = _SyntheticChatCompletionsTransport()
                _, assembled, _ = _assemble_and_capture_chat_messages(
                    agent,
                    turn_messages,
                    current_turn_user_idx=len(turn_messages) - 1,
                    active_system_prompt=_SYSTEM_PROMPT,
                    transport=transport,
                    api_request_id="cl_b2_x2_small_noise_req_1",
                    effective_task_id="cl_b2_x2_small_noise_task_1",
                    turn_id="cl_b2_x2_small_noise_turn_1",
                )
                api_messages = copy.deepcopy(assembled.api_messages)

                error_msg = (
                    f"This model's maximum context length is {eng.context_length} tokens. "
                    f"However, your messages resulted in {eng.context_length + 4096} tokens."
                )
                api_error = _SyntheticOverflowError(error_msg, status_code=400)
                classified, used_host_classifier = _classify_overflow_error(
                    agent_error_classifier,
                    api_error,
                    status_code=400,
                )
                self.assertTrue(
                    used_host_classifier,
                    "gate:x2_small_noise_used_host_classifier",
                )
                self.assertEqual(
                    getattr(classified, "reason", None),
                    agent_error_classifier.FailoverReason.context_overflow,
                    "gate:x2_small_noise_overflow_classified",
                )
                retry_state = _construct_turn_retry_state(agent_turn_retry_state)

                pos_args, kw_args = self._bind_recover_from_overflow_args(
                    agent_turn_overflow.recover_from_overflow,
                    {
                        "agent": agent,
                        "api_error": api_error,
                        "classified": classified,
                        "_retry": retry_state,
                        "retry": retry_state,
                        "status_code": 400,
                        "error_msg": error_msg,
                        "wrapped_output_cap_budget": None,
                        "messages": turn_messages,
                        "api_messages": api_messages,
                        "system_message": _SYSTEM_PROMPT,
                        "active_system_prompt": _SYSTEM_PROMPT,
                        "conversation_history": persisted_history,
                        "approx_tokens": approx_tokens_before,
                        "compression_attempts": 0,
                        "max_compression_attempts": 3,
                        "api_call_count": 1,
                        "effective_task_id": "cl_b2_x2_small_noise_task_1",
                    },
                    gate_prefix="x2_small_noise",
                )

                compress_calls: list[dict[str, Any]] = []
                observe_compress = _make_signature_preserving_compress_observer(
                    eng.compress,
                    compress_calls,
                )
                aux_calls, stub_aux = _make_aux_llm_stub(
                    "X2小ノイズ補助要約: 非保護の中間記録を要約済み。"
                )

                with (
                    mock.patch.object(
                        agent_turn_overflow,
                        "recover_from_overflow",
                        wraps=agent_turn_overflow.recover_from_overflow,
                    ) as recover_spy,
                    mock.patch.object(eng, "compress", new=observe_compress),
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as stock_compress_spy,
                    mock.patch.object(
                        agent_auxiliary_client,
                        "call_llm",
                        side_effect=stub_aux,
                    ),
                ):
                    verdict = agent_turn_overflow.recover_from_overflow(*pos_args, **kw_args)
                    recover_calls = recover_spy.call_count
                    stock_compress_calls = stock_compress_spy.call_count

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

            reopened_db = hermes_state.SessionDB(db_path)
            try:
                reopened_active = reopened_db.get_messages_as_conversation(session_id)
                reopened_full = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_compacted=True,
                )
            finally:
                reopened_db.close()

            verdict_action = getattr(verdict, "action", None)
            verdict_messages = getattr(verdict, "messages", None)
            rows_after = len(verdict_messages) if isinstance(verdict_messages, list) else None
            raw_tokens_after = (
                selection.count_messages_tokens(verdict_messages)[0]
                if isinstance(verdict_messages, list) and verdict_messages
                else None
            )
            verdict_result = getattr(verdict, "result", None)
            result_has_failure_text = False
            if isinstance(verdict_result, str):
                result_has_failure_text = bool(verdict_result.strip())
            elif isinstance(verdict_result, dict):
                for key in ("final_response", "error", "message", "content"):
                    val = verdict_result.get(key)
                    if isinstance(val, str) and val.strip():
                        result_has_failure_text = True
                        break
            elif verdict_result is not None:
                for key in ("final_response", "error", "message", "content"):
                    val = getattr(verdict_result, key, None)
                    if isinstance(val, str) and val.strip():
                        result_has_failure_text = True
                        break

            conversation_shrank = bool(
                isinstance(verdict_messages, list)
                and verdict_messages
                and rows_after is not None
                and raw_tokens_after is not None
                and agent_turn_context.compression_made_progress(
                    rows_before,
                    rows_after,
                    raw_tokens_before,
                    raw_tokens_after,
                )
            )
            user_rows_in_verdict = (
                [
                    r
                    for r in verdict_messages
                    if isinstance(r, dict)
                    and r.get("role") == "user"
                    and r.get("content") == _USER_MESSAGE
                ]
                if isinstance(verdict_messages, list)
                else []
            )
            current_turn_user_is_tail = bool(
                isinstance(verdict_messages, list)
                and verdict_messages
                and isinstance(verdict_messages[-1], dict)
                and verdict_messages[-1].get("role") == "user"
                and verdict_messages[-1].get("content") == _USER_MESSAGE
            )

            telemetry = {
                "scope": "dispatcher_x2_small_noise_host_visible_progress_gate",
                "used_host_classifier": used_host_classifier,
                "recover_calls": recover_calls,
                "action": verdict_action,
                "rows_before": rows_before,
                "rows_after": rows_after,
                "raw_tokens_before": raw_tokens_before,
                "raw_tokens_after": raw_tokens_after,
                "precompile_tokens": precompile.tokens,
                "precompile_rows": len(precompile.rows),
                "aux_calls": len(aux_calls),
                "stock_compress_calls": stock_compress_calls,
                "result_has_failure_text": result_has_failure_text,
                "conversation_shrank": conversation_shrank,
            }
            print(
                "hcc_detector_x2_small_noise="
                + json.dumps(telemetry, sort_keys=True, default=str),
                flush=True,
            )

            self.assertEqual(
                recover_calls,
                1,
                "gate:x2_small_noise_recover_from_overflow_invoked_once",
            )
            self.assertEqual(
                stock_compress_calls,
                0,
                "gate:x2_small_noise_stock_compress_zero",
            )
            self.assertNotEqual(
                verdict_action,
                "return",
                "gate:x2_verdict_action_not_return",
            )
            self.assertFalse(
                result_has_failure_text,
                "gate:x2_verdict_result_no_failure_text",
            )
            self.assertIsInstance(
                verdict_messages,
                list,
                "gate:x2_small_noise_verdict_messages_list",
            )
            assert isinstance(verdict_messages, list)
            self.assertTrue(
                verdict_messages,
                "gate:x2_small_noise_verdict_messages_nonempty",
            )
            self.assertTrue(
                conversation_shrank,
                "gate:x2_conversation_shrank",
            )
            self.assertEqual(
                len(aux_calls),
                1,
                "gate:x2_small_noise_aux_called_once",
            )
            self.assertEqual(
                aux_calls[0]["task"],
                "compression",
                "gate:x2_small_noise_aux_task_compression",
            )
            self.assertIn(
                "[HCC COMPACTED SUMMARY]",
                _flatten_rows(verdict_messages),
                "gate:x2_small_noise_summary_marker_present",
            )
            self.assertEqual(
                len(user_rows_in_verdict),
                1,
                "gate:x2_small_noise_current_turn_user_row_present_once",
            )
            self.assertTrue(
                current_turn_user_is_tail,
                "gate:x2_small_noise_current_turn_user_row_is_tail",
            )
            self.assertGreaterEqual(
                len(reopened_full),
                len(frozen_persisted_stripped),
                "gate:x2_small_noise_originals_count_preserved",
            )
            self.assertEqual(
                _strip_row_id(reopened_full[: len(frozen_persisted_stripped)]),
                frozen_persisted_stripped,
                "gate:x2_small_noise_originals_retrievable_via_include_compacted",
            )
            self.assertEqual(
                _canonical_conversation_rows(reopened_active),
                _canonical_conversation_rows(verdict_messages),
                "gate:x2_small_noise_db_active_matches_committed",
            )

    def test_detector_x3_row_id_bearing_in_place_commit(self) -> None:
        """Persisted _row_id-bearing history (include_row_ids=True) under automatic turn-start over-window in-place commit preserves originals, exact default view count, no duplicates/missing rows, and current-turn user row."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import context_engine as agent_context_engine
            from agent import turn_context as agent_turn_context
            from agent import turn_context_compaction as agent_turn_context_compaction

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "bz_detector_x3_session_1"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            outcome: Any = None
            raised_preflight_timeout = False
            preflight_calls = 0
            engine_compress_calls = 0
            stock_compress_calls = 0
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                self.assertEqual(eng.name, "hermes-context-compiler", "gate:x3_compiler_loaded")
                self.assertIsNotNone(eng._stock, "gate:x3_stock_delegate_bound")
                self.assertGreaterEqual(eng.context_length, 64000, "gate:x3_context_length_ge_64000")
                effective_budget = min(eng.threshold_tokens, eng.context_length)

                protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
                protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
                preamble_turns = max(0, (protect_first - 5 + 1) // 2)
                tail_turns = max(12, protect_first + protect_last + 6)

                seed_rows = self._size_seed_history_for_automatic_trigger(
                    eng,
                    preamble_turns=preamble_turns,
                    tail_turns=tail_turns,
                )
                _persist_seed_history(db, session_id, seed_rows)

                persisted_history = db.get_messages_as_conversation(
                    session_id,
                    include_row_ids=True,
                )
                self.assertEqual(
                    len(persisted_history),
                    len(seed_rows),
                    "gate:x3_session_db_roundtrip_count",
                )
                self.assertTrue(
                    all("_row_id" in r for r in persisted_history),
                    "gate:x3_persisted_rows_carry_row_id",
                )
                frozen_persisted_with_ids = copy.deepcopy(persisted_history)
                frozen_persisted_stripped = _strip_row_id(frozen_persisted_with_ids)
                self.assertIn(
                    _REMOVABLE_SENTINEL,
                    _flatten_rows(frozen_persisted_stripped),
                    "gate:x3_persisted_contains_removable_sentinel",
                )
                self._assert_valid_tool_pairs(
                    frozen_persisted_stripped,
                    required_call_ids=_REQUIRED_TOOL_CALL_IDS,
                )

                turn_messages = copy.deepcopy(persisted_history) + [
                    {"role": "user", "content": _USER_MESSAGE}
                ]
                current_turn_user_idx = len(turn_messages) - 1
                raw_tokens, _ = selection.count_messages_tokens(turn_messages)
                self.assertGreater(
                    raw_tokens,
                    eng.context_length,
                    "gate:x3_raw_exceeds_context_length",
                )
                self.assertTrue(
                    eng.should_compress_preflight(turn_messages),
                    "gate:x3_preflight_triggered",
                )
                self.assertTrue(
                    eng.has_content_to_compress(turn_messages),
                    "gate:x3_has_content_to_compress",
                )

                _admit_agent_turn(agent, admission_ts=time.time())
                compression_in_place_detected, compression_in_place_source = (
                    _detect_compression_in_place(agent, eng)
                )

                with (
                    mock.patch.object(
                        agent_turn_context_compaction,
                        "_preflight_compression",
                        wraps=agent_turn_context_compaction._preflight_compression,
                    ) as preflight_spy,
                    mock.patch.object(eng, "compress", wraps=eng.compress) as compress_spy,
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as stock_compress_spy,
                ):
                    try:
                        outcome = agent_turn_context_compaction.run_turn_start_compaction(
                            agent,
                            messages=turn_messages,
                            system_message=_SYSTEM_PROMPT,
                            active_system_prompt=_SYSTEM_PROMPT,
                            conversation_history=persisted_history,
                            current_turn_user_idx=current_turn_user_idx,
                            user_message=_USER_MESSAGE,
                            effective_task_id="bz_detector_x3_task_1",
                        )
                    except agent_turn_context.PreflightCompressionTimedOut:
                        raised_preflight_timeout = True

                    preflight_calls = preflight_spy.call_count
                    engine_compress_calls = compress_spy.call_count
                    stock_compress_calls = stock_compress_spy.call_count

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

            reopened_db = hermes_state.SessionDB(db_path)
            try:
                reopened_active = reopened_db.get_messages_as_conversation(session_id)
                reopened_active_with_ids = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_row_ids=True,
                )
                reopened_full = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_compacted=True,
                )
                reopened_full_with_ids = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_compacted=True,
                    include_row_ids=True,
                )
            finally:
                reopened_db.close()

            committed_rows = (
                copy.deepcopy(outcome.messages)
                if outcome is not None and isinstance(getattr(outcome, "messages", None), list)
                else []
            )
            committed_rows_with_row_id = sum(1 for r in committed_rows if "_row_id" in r)
            include_compacted_strips_row_id = not any("_row_id" in r for r in reopened_full)
            default_view_strips_row_id = not any("_row_id" in r for r in reopened_active)

            originals_prefix = reopened_full[: len(frozen_persisted_stripped)]
            originals_stripped_identical = (
                len(reopened_full) >= len(frozen_persisted_stripped)
                and _strip_row_id(originals_prefix) == frozen_persisted_stripped
            )
            originals_with_ids_identical = (
                len(reopened_full_with_ids) >= len(frozen_persisted_with_ids)
                and reopened_full_with_ids[: len(frozen_persisted_with_ids)]
                == frozen_persisted_with_ids
            )

            active_ids = [r.get("_row_id") for r in reopened_active_with_ids if "_row_id" in r]
            full_ids = [r.get("_row_id") for r in reopened_full_with_ids if "_row_id" in r]
            user_rows_in_active = [
                r
                for r in reopened_active
                if r.get("role") == "user" and r.get("content") == _USER_MESSAGE
            ]
            current_turn_user_is_tail = bool(
                reopened_active
                and reopened_active[-1].get("role") == "user"
                and reopened_active[-1].get("content") == _USER_MESSAGE
            )
            default_view_matches_committed = bool(committed_rows) and (
                _canonical_conversation_rows(reopened_active)
                == _canonical_conversation_rows(committed_rows)
            )
            removable_in_active = _REMOVABLE_SENTINEL in _flatten_rows(reopened_active)

            if compression_in_place_detected is not None:
                compression_in_place_effective = compression_in_place_detected
            else:
                compression_in_place_effective = bool(
                    agent.session_id == session_id
                    and len(reopened_full) > len(reopened_active)
                )
                compression_in_place_source = "observed_in_place_behavior"

            telemetry = {
                "scope": "dispatcher_x3_row_id_in_place_gate",
                "context_length": eng.context_length,
                "threshold_tokens": eng.threshold_tokens,
                "effective_budget": effective_budget,
                "raw_tokens": raw_tokens,
                "compression_in_place": compression_in_place_effective,
                "compression_in_place_source": compression_in_place_source,
                "preflight_calls": preflight_calls,
                "engine_compress_calls": engine_compress_calls,
                "stock_compress_calls": stock_compress_calls,
                "raised_preflight_timeout": raised_preflight_timeout,
                "outcome_present": outcome is not None,
                "outcome_blocked": bool(getattr(outcome, "blocked", False)) if outcome is not None else None,
                "session_id_unchanged": agent.session_id == session_id,
                "persisted_rows": len(frozen_persisted_stripped),
                "committed_rows": len(committed_rows),
                "committed_rows_with_row_id": committed_rows_with_row_id,
                "active_rows": len(reopened_active),
                "reopened_full_rows": len(reopened_full),
                "include_compacted_strips_row_id": include_compacted_strips_row_id,
                "default_view_strips_row_id": default_view_strips_row_id,
                "originals_stripped_identical": originals_stripped_identical,
                "originals_with_ids_identical": originals_with_ids_identical,
                "active_row_ids_unique": len(active_ids) == len(set(active_ids)),
                "full_row_ids_unique": len(full_ids) == len(set(full_ids)),
                "default_view_matches_committed": default_view_matches_committed,
                "removable_in_active": removable_in_active,
                "current_turn_user_rows_in_active": len(user_rows_in_active),
                "current_turn_user_is_tail": current_turn_user_is_tail,
                "compression_count": eng.compression_count,
            }
            print("hcc_detector_x3=" + json.dumps(telemetry, sort_keys=True), flush=True)

            # Gate assertions.
            self.assertFalse(
                raised_preflight_timeout,
                "gate:x3_no_preflight_compression_timed_out",
            )
            self.assertEqual(
                stock_compress_calls,
                0,
                "gate:x3_stock_compress_zero",
            )
            self.assertIsNotNone(outcome, "gate:x3_outcome_present")
            assert outcome is not None
            self.assertFalse(outcome.blocked, "gate:x3_outcome_not_blocked")
            self.assertEqual(agent.session_id, session_id, "gate:x3_session_id_unchanged")
            self.assertGreaterEqual(
                len(reopened_full),
                len(frozen_persisted_stripped),
                "gate:x3_originals_count_preserved",
            )
            if include_compacted_strips_row_id:
                self.assertEqual(
                    reopened_full[: len(frozen_persisted_stripped)],
                    frozen_persisted_stripped,
                    "gate:x3_originals_byte_identical_public_api_strips_row_id",
                )
            else:
                self.assertEqual(
                    reopened_full[: len(frozen_persisted_with_ids)],
                    frozen_persisted_with_ids,
                    "gate:x3_originals_byte_identical_public_api_keeps_row_id",
                )
            self.assertEqual(
                _strip_row_id(reopened_full_with_ids[: len(frozen_persisted_stripped)]),
                frozen_persisted_stripped,
                "gate:x3_originals_with_row_ids_content_byte_identical",
            )
            self.assertEqual(
                len(reopened_active),
                len(committed_rows),
                "gate:x3_default_view_count_equals_committed_count",
            )
            self.assertLessEqual(
                len(reopened_full),
                len(frozen_persisted_stripped) + len(committed_rows),
                "gate:x3_no_duplicate_persisted_rows_total",
            )
            self.assertEqual(
                len(active_ids),
                len(set(active_ids)),
                "gate:x3_active_row_ids_unique",
            )
            self.assertEqual(
                len(full_ids),
                len(set(full_ids)),
                "gate:x3_full_row_ids_unique",
            )
            self.assertEqual(
                _canonical_conversation_rows(reopened_active),
                _canonical_conversation_rows(committed_rows),
                "gate:x3_default_view_matches_committed_rows",
            )
            self.assertNotIn(
                _REMOVABLE_SENTINEL,
                _flatten_rows(reopened_active),
                "gate:x3_default_view_removable_excluded",
            )
            self._assert_valid_tool_pairs(
                reopened_active,
                required_call_ids=_REQUIRED_TOOL_CALL_IDS,
            )
            self.assertEqual(
                len(user_rows_in_active),
                1,
                "gate:x3_current_turn_user_row_persisted_once",
            )
            self.assertTrue(
                current_turn_user_is_tail,
                "gate:x3_current_turn_user_row_is_tail",
            )

    def test_engine_compress_over_window_full_request_overhead_boundary(self) -> None:
        """Full-request overhead boundary: compiled + overhead == context_length commits fit rows (stock 0); +1 over delegates to stock with compiled candidate (identity rule applied)."""
        import engine as hcc_engine
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            _require_isolated_offline_host_env()
            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            agent = _build_isolated_agent(
                self.hermes_home,
                self.work_cwd,
                session_id="cd_x1_overhead_boundary_1",
            )
            eng = agent.context_compressor
            self.assertEqual(eng.name, "hermes-context-compiler")
            self.assertIsNotNone(eng._stock)
            self.assertGreaterEqual(eng.context_length, 64000)
            effective_budget = min(eng.threshold_tokens, eng.context_length)
            self.assertLess(effective_budget, eng.context_length)

            protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
            protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
            preamble_turns = max(0, (protect_first - 5 + 1) // 2)
            tail_turns = max(12, protect_first + protect_last + 6)

            seed_rows = self._size_seed_history_for_automatic_trigger(
                eng,
                preamble_turns=preamble_turns,
                tail_turns=tail_turns,
            )
            turn_messages = copy.deepcopy(seed_rows) + [
                {"role": "user", "content": _USER_MESSAGE}
            ]
            frozen_turn = copy.deepcopy(turn_messages)

            input_tokens, _ = selection.count_messages_tokens(turn_messages)
            pre_compile = selection.compile_for_budget(
                turn_messages,
                window=effective_budget,
                allow_restart_hint=False,
            )
            self.assertEqual(pre_compile.status, "fit_changed")
            self.assertIsNotNone(pre_compile.rows)
            assert pre_compile.rows is not None
            compiled_rows = copy.deepcopy(pre_compile.rows)
            expected_compiled = hcc_engine._apply_persistence_identity_rule(
                frozen_turn,
                compiled_rows,
            )
            compiled_tokens = pre_compile.tokens
            self.assertLessEqual(compiled_tokens, effective_budget)
            self.assertLess(compiled_tokens, input_tokens)

            overhead_at_boundary = eng.context_length - compiled_tokens
            self.assertGreater(overhead_at_boundary, 0)
            req_at_boundary = input_tokens + overhead_at_boundary
            self.assertGreater(req_at_boundary, eng.context_length)

            # Exact boundary: compiled + overhead == context_length -> commits fit rows, stock 0.
            with mock.patch.object(
                eng._stock,
                "compress",
                wraps=eng._stock.compress,
            ) as stock_fit_spy:
                res_fit = eng.compress(
                    turn_messages,
                    current_tokens=req_at_boundary,
                    force=False,
                )
                self.assertIsNot(res_fit, turn_messages)
                self.assertEqual(turn_messages, frozen_turn)
                self.assertEqual(res_fit, expected_compiled)
                self.assertEqual(stock_fit_spy.call_count, 0)
                self.assertIsNone(eng._deferred_compaction_budget)
                self.assertEqual(eng.compression_count, 0)

            # +1 over boundary: compiled + overhead == context_length + 1 -> aux called once on non-protected oldest compiled rows (stock 0), commits summary + protected fitting budget.
            from agent import auxiliary_client as agent_auxiliary_client

            aux_calls, stub_aux = _make_aux_llm_stub(
                "境界超過要約: 非保護の古い履歴を要約済み。"
            )
            with (
                mock.patch.object(
                    eng._stock,
                    "compress",
                    wraps=eng._stock.compress,
                ) as stock_over_spy,
                mock.patch.object(
                    agent_auxiliary_client,
                    "call_llm",
                    side_effect=stub_aux,
                ),
            ):
                res_over = eng.compress(
                    turn_messages,
                    current_tokens=req_at_boundary + 1,
                    force=False,
                )
                self.assertEqual(stock_over_spy.call_count, 0)
                self.assertEqual(len(aux_calls), 1)
                self.assertEqual(aux_calls[0]["task"], "compression")
                aux_flat = _flatten_rows(aux_calls[0]["messages"])
                self.assertNotIn(_REMOVABLE_SENTINEL, aux_flat)
                self.assertNotIn("AGENTS_ORIGINAL_RULE_MARKER", aux_flat)
                self.assertNotIn(_PROTECTED_SPEC, aux_flat)
                self.assertNotIn(_REVOCATION_TEXT, aux_flat)
                self.assertNotIn(_FAILURE_EVIDENCE, aux_flat)
                self.assertEqual(turn_messages, frozen_turn)
                self.assertIsNone(eng._deferred_compaction_budget)
                self.assertIsNot(res_over, turn_messages)
                self.assertNotEqual(res_over, compiled_rows)
                self.assertIn("[HCC COMPACTED SUMMARY]", _flatten_rows(res_over))
                res_over_tokens, _ = selection.count_messages_tokens(res_over)
                self.assertLessEqual(
                    res_over_tokens + overhead_at_boundary + 1,
                    eng.context_length,
                )
                self.assertEqual(res_over[-1].get("content"), _USER_MESSAGE)

    def test_automatic_turn_start_over_window_commit_engages_and_clears_anti_thrash_latch(
        self,
    ) -> None:
        """Dispatcher-level anti-thrash latch on automatic turn-start over-window fixture: host sets engine anti-thrash latch on commit and update_from_response clears it."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import context_engine as agent_context_engine
            from agent import turn_context as agent_turn_context
            from agent import turn_context_compaction as agent_turn_context_compaction

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "cd_b1_bj_over_window_latch_1"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                self.assertEqual(eng.name, "hermes-context-compiler")
                self.assertIsNotNone(eng._stock)
                self.assertIs(eng.awaiting_real_usage_after_compression, False)

                protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
                protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
                preamble_turns = max(0, (protect_first - 5 + 1) // 2)
                tail_turns = max(12, protect_first + protect_last + 6)

                seed_rows = self._size_seed_history_for_automatic_trigger(
                    eng,
                    preamble_turns=preamble_turns,
                    tail_turns=tail_turns,
                )
                _persist_seed_history(db, session_id, seed_rows)
                persisted_history = db.get_messages_as_conversation(session_id)
                turn_messages = copy.deepcopy(persisted_history) + [
                    {"role": "user", "content": _USER_MESSAGE}
                ]
                frozen_turn_messages = copy.deepcopy(turn_messages)

                raw_tokens, _ = selection.count_messages_tokens(turn_messages)
                rough_tokens = _estimate_rough_tokens(turn_messages)
                self.assertFalse(eng.should_defer_preflight_to_real_usage(raw_tokens))
                self.assertFalse(eng.should_defer_preflight_to_real_usage(rough_tokens))

                _admit_agent_turn(agent, admission_ts=time.time())
                with mock.patch.object(
                    eng._stock,
                    "compress",
                    wraps=eng._stock.compress,
                ) as stock_compress_spy:
                    outcome = agent_turn_context_compaction.run_turn_start_compaction(
                        agent,
                        messages=turn_messages,
                        system_message=_SYSTEM_PROMPT,
                        active_system_prompt=_SYSTEM_PROMPT,
                        conversation_history=persisted_history,
                        current_turn_user_idx=len(turn_messages) - 1,
                        user_message=_USER_MESSAGE,
                        effective_task_id="cd_b1_bj_over_window_task_1",
                    )
                    self.assertFalse(outcome.blocked)
                    self.assertEqual(stock_compress_spy.call_count, 0)

                threshold = eng._effective_preflight_threshold()
                self.assertGreater(threshold, 1)
                self.assertIs(eng.awaiting_real_usage_after_compression, True)
                self.assertTrue(eng.should_defer_preflight_to_real_usage(threshold + 1))
                self.assertFalse(eng.should_defer_preflight_to_real_usage(threshold - 1))
                self.assertFalse(eng.should_compress_preflight(frozen_turn_messages))

                eng.update_from_response(
                    {"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500}
                )
                self.assertIs(eng.awaiting_real_usage_after_compression, False)
                self.assertFalse(eng.should_defer_preflight_to_real_usage(threshold + 1))
                self.assertTrue(eng.should_compress_preflight(frozen_turn_messages))

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

    def test_b1_latched_preflight_deferral_through_pinned_dispatcher(self) -> None:
        """Pinned run_turn_start_compaction while latched defers without AttributeError, resumes after update_from_response({}), and tracks last_real_prompt_tokens."""
        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import context_engine as agent_context_engine
            from agent import turn_context as agent_turn_context
            from agent import turn_context_compaction as agent_turn_context_compaction

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "cl_b1_latched_deferral_session_1"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                self.assertEqual(eng.name, "hermes-context-compiler")
                self.assertIsNotNone(eng._stock)

                protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
                protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
                preamble_turns = max(0, (protect_first - 5 + 1) // 2)
                tail_turns = max(12, protect_first + protect_last + 6)

                seed_rows = self._size_seed_history_for_automatic_trigger(
                    eng,
                    preamble_turns=preamble_turns,
                    tail_turns=tail_turns,
                )
                _persist_seed_history(db, session_id, seed_rows)
                persisted_history = db.get_messages_as_conversation(session_id)
                turn1 = copy.deepcopy(persisted_history) + [
                    {"role": "user", "content": _USER_MESSAGE}
                ]

                aux_calls, stub_aux = _make_aux_llm_stub(
                    "B1遅延確認要約: 非保護の履歴を要約済み。"
                )

                # Turn 1: automatic turn-start over-window compiled commit; host engages anti-thrash latch.
                _admit_agent_turn(agent, admission_ts=time.time())
                with (
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as stock_t1_spy,
                    mock.patch.object(
                        agent_auxiliary_client,
                        "call_llm",
                        side_effect=stub_aux,
                    ),
                ):
                    outcome1 = agent_turn_context_compaction.run_turn_start_compaction(
                        agent,
                        messages=turn1,
                        system_message=_SYSTEM_PROMPT,
                        active_system_prompt=_SYSTEM_PROMPT,
                        conversation_history=persisted_history,
                        current_turn_user_idx=len(turn1) - 1,
                        user_message=_USER_MESSAGE,
                        effective_task_id="cl_b1_latched_deferral_t1",
                    )
                    stock_t1_calls = stock_t1_spy.call_count

                self.assertEqual(stock_t1_calls, 0, "gate:l1_turn1_stock_zero")
                self.assertTrue(outcome1.compressed, "gate:l1_turn1_compressed")
                self.assertFalse(outcome1.blocked, "gate:l1_turn1_not_blocked")
                self.assertIs(
                    eng.awaiting_real_usage_after_compression,
                    True,
                    "gate:l1_turn1_latch_engaged",
                )

                # Turn 2: over-threshold transcript before any provider usage (unanchored).
                user2 = "診断: 次の確認事項は？"
                pad_rows: list[dict[str, Any]] = [
                    {"role": "assistant", "content": "了解。Bの調査を続けます。"}
                ]
                for i in range(16):
                    pad_rows.append(
                        {
                            "role": "user",
                            "content": f"b1 pad request {i:02d} "
                            + ("pad_request_word " * 700),
                        }
                    )
                    pad_rows.append(
                        {
                            "role": "assistant",
                            "content": f"b1 pad reply {i:02d} "
                            + ("pad_reply_word " * 700),
                        }
                    )
                turn2 = (
                    copy.deepcopy(outcome1.messages)
                    + pad_rows
                    + [{"role": "user", "content": user2}]
                )
                _admit_agent_turn(agent, admission_ts=time.time())
                turn2_estimate = agent_turn_context._preflight_request_tokens(
                    agent,
                    turn2,
                    _SYSTEM_PROMPT,
                )
                self.assertGreaterEqual(
                    turn2_estimate,
                    eng.threshold_tokens,
                    "gate:l1_turn2_estimate_ge_threshold",
                )
                self.assertFalse(
                    bool(getattr(agent, "_request_pressure_anchored", False)),
                    "gate:l1_turn2_unanchored",
                )

                turn2_compress_calls: list[dict[str, Any]] = []
                observe_t2 = _make_signature_preserving_compress_observer(
                    eng.compress,
                    turn2_compress_calls,
                )
                with (
                    mock.patch.object(eng, "compress", new=observe_t2),
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as stock_t2_spy,
                    mock.patch.object(
                        agent_auxiliary_client,
                        "call_llm",
                        side_effect=stub_aux,
                    ),
                ):
                    outcome2 = agent_turn_context_compaction.run_turn_start_compaction(
                        agent,
                        messages=copy.deepcopy(turn2),
                        system_message=_SYSTEM_PROMPT,
                        active_system_prompt=_SYSTEM_PROMPT,
                        conversation_history=outcome1.conversation_history,
                        current_turn_user_idx=len(turn2) - 1,
                        user_message=user2,
                        effective_task_id="cl_b1_latched_deferral_t2",
                    )
                    stock_t2_calls = stock_t2_spy.call_count

                self.assertEqual(
                    len(turn2_compress_calls),
                    0,
                    "gate:l1_latched_turn2_compress_zero",
                )
                self.assertEqual(stock_t2_calls, 0, "gate:l1_latched_turn2_stock_zero")
                self.assertIs(
                    outcome2.compressed,
                    False,
                    "gate:l1_latched_turn2_not_compressed",
                )
                self.assertIs(
                    eng.awaiting_real_usage_after_compression,
                    True,
                    "gate:l1_latched_turn2_latch_retained",
                )

                # Clear latch with empty usage; Turn 3 must resume calling engine.compress.
                eng.update_from_response({})
                self.assertIs(
                    eng.awaiting_real_usage_after_compression,
                    False,
                    "gate:l1_empty_usage_clears_latch",
                )

                _admit_agent_turn(agent, admission_ts=time.time())
                turn3_compress_calls: list[dict[str, Any]] = []
                observe_t3 = _make_signature_preserving_compress_observer(
                    eng.compress,
                    turn3_compress_calls,
                )
                with (
                    mock.patch.object(eng, "compress", new=observe_t3),
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as stock_t3_spy,
                    mock.patch.object(
                        agent_auxiliary_client,
                        "call_llm",
                        side_effect=stub_aux,
                    ),
                ):
                    outcome3 = agent_turn_context_compaction.run_turn_start_compaction(
                        agent,
                        messages=copy.deepcopy(turn2),
                        system_message=_SYSTEM_PROMPT,
                        active_system_prompt=_SYSTEM_PROMPT,
                        conversation_history=outcome1.conversation_history,
                        current_turn_user_idx=len(turn2) - 1,
                        user_message=user2,
                        effective_task_id="cl_b1_latched_deferral_t3",
                    )
                    stock_t3_calls = stock_t3_spy.call_count

                self.assertGreaterEqual(
                    len(turn3_compress_calls),
                    1,
                    "gate:l1_turn3_after_empty_usage_calls_compress",
                )
                self.assertEqual(stock_t3_calls, 0, "gate:l1_turn3_stock_zero")
                self.assertTrue(outcome3.compressed, "gate:l1_turn3_compressed")
                self.assertLess(
                    agent_turn_context._preflight_request_tokens(
                        agent,
                        outcome3.messages,
                        outcome3.active_system_prompt or _SYSTEM_PROMPT,
                    ),
                    turn2_estimate,
                    "gate:l1_turn3_committed_progress",
                )

                # Real usage update populates last_real_prompt_tokens and clears latch.
                eng.update_from_response(
                    {"prompt_tokens": 2345, "completion_tokens": 111, "total_tokens": 2456}
                )
                self.assertEqual(
                    eng.last_real_prompt_tokens,
                    2345,
                    "gate:l1_last_real_prompt_tokens_equals_real_usage",
                )
                self.assertIs(
                    eng.awaiting_real_usage_after_compression,
                    False,
                    "gate:l1_real_usage_clears_latch",
                )

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

    def test_b1_manual_commit_then_large_paste_turn_start_deferral(self) -> None:
        """Real compress_now commit with compression.enabled=true followed by large-paste turn start defers cleanly without AttributeError."""
        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import context_engine as agent_context_engine
            from agent import conversation_compression as agent_conv_comp
            from agent import conversation_compression_manual as agent_manual_comp
            from agent import turn_context as agent_turn_context
            from agent import turn_context_compaction as agent_turn_context_compaction

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_conv_comp, hermes_src)
            _assert_hermes_module_identity(agent_manual_comp, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "cl_b1_manual_then_turn_start_1"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                self.assertEqual(eng.name, "hermes-context-compiler")
                self.assertIsNotNone(eng._stock)

                seed_rows = self._build_manual_in_window_seed_history(
                    eng,
                    extra_tail_turns=[
                        {"role": "user", "content": "L1_MANUAL_TAIL: 次に何をする？"},
                        {"role": "assistant", "content": "Bの時計固定テストを確認します。"},
                    ],
                )
                _persist_seed_history(db, session_id, seed_rows)
                history = db.get_messages_as_conversation(
                    session_id,
                    include_row_ids=True,
                )
                _admit_agent_turn(agent, admission_ts=time.time())
                aux_calls, stub_aux = _make_aux_llm_stub(
                    "手動要約: 非保護の履歴を要約済み。"
                )
                manual_request = agent_manual_comp.parse_compress_args("")
                prev_session_id = agent.session_id

                with (
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as manual_stock_spy,
                    mock.patch.object(
                        agent_auxiliary_client,
                        "call_llm",
                        side_effect=stub_aux,
                    ),
                ):
                    manual_result = _invoke_compress_now(
                        agent_manual_comp.compress_now,
                        agent=agent,
                        conversation_history=history,
                        request=manual_request,
                        task_id=session_id,
                    )
                    installed = _apply_manual_compress_result(
                        agent=agent,
                        result=manual_result,
                        prev_session_id=prev_session_id,
                        conv_comp_mod=agent_conv_comp,
                    )
                    manual_stock_calls = manual_stock_spy.call_count

                self.assertEqual(manual_stock_calls, 0, "gate:l1_manual_stock_zero")
                self.assertEqual(
                    manual_result.status,
                    "compressed",
                    "gate:l1_manual_status_compressed",
                )
                self.assertIsNotNone(installed, "gate:l1_manual_installed_nonnull")
                assert installed is not None
                self.assertEqual(len(aux_calls), 1, "gate:l1_manual_aux_once")
                self.assertIs(
                    eng.awaiting_real_usage_after_compression,
                    True,
                    "gate:l1_manual_latch_engaged",
                )

                # Next turn before any provider response: large paste pushes rough estimate >= threshold.
                big_user = "L1_BIG_PASTE " + ("paste_word " * 21000)
                turn = copy.deepcopy(installed) + [{"role": "user", "content": big_user}]
                _admit_agent_turn(agent, admission_ts=time.time())
                estimate = agent_turn_context._preflight_request_tokens(
                    agent,
                    turn,
                    _SYSTEM_PROMPT,
                )
                self.assertGreaterEqual(
                    estimate,
                    eng.threshold_tokens,
                    "gate:l1_manual_next_turn_estimate_ge_threshold",
                )
                self.assertFalse(
                    bool(getattr(agent, "_request_pressure_anchored", False)),
                    "gate:l1_manual_next_turn_unanchored",
                )

                turn_compress_calls: list[dict[str, Any]] = []
                observe_turn = _make_signature_preserving_compress_observer(
                    eng.compress,
                    turn_compress_calls,
                )
                with (
                    mock.patch.object(eng, "compress", new=observe_turn),
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as turn_stock_spy,
                    mock.patch.object(
                        agent_auxiliary_client,
                        "call_llm",
                        side_effect=stub_aux,
                    ),
                ):
                    outcome = agent_turn_context_compaction.run_turn_start_compaction(
                        agent,
                        messages=turn,
                        system_message=_SYSTEM_PROMPT,
                        active_system_prompt=_SYSTEM_PROMPT,
                        conversation_history=installed,
                        current_turn_user_idx=len(turn) - 1,
                        user_message=big_user,
                        effective_task_id="cl_b1_manual_then_turn_start_turn",
                    )
                    turn_stock_calls = turn_stock_spy.call_count

                self.assertEqual(
                    len(turn_compress_calls),
                    0,
                    "gate:l1_manual_next_turn_compress_zero",
                )
                self.assertEqual(
                    turn_stock_calls,
                    0,
                    "gate:l1_manual_next_turn_stock_zero",
                )
                self.assertIs(
                    outcome.compressed,
                    False,
                    "gate:l1_manual_next_turn_not_compressed",
                )
                self.assertIs(
                    eng.awaiting_real_usage_after_compression,
                    True,
                    "gate:l1_manual_next_turn_latch_retained",
                )

                # Real usage update populates last_real_prompt_tokens and clears latch.
                eng.update_from_response(
                    {"prompt_tokens": 4321, "completion_tokens": 55, "total_tokens": 4376}
                )
                self.assertEqual(
                    eng.last_real_prompt_tokens,
                    4321,
                    "gate:l1_manual_last_real_prompt_tokens_equals_real_usage",
                )
                self.assertIs(
                    eng.awaiting_real_usage_after_compression,
                    False,
                    "gate:l1_manual_real_usage_clears_latch",
                )

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

    def _build_true_overflow_seed_history(
        self,
        *,
        removable_repeats: int,
        preamble_turns: int,
        tail_turns: int,
        retained_turns: int,
        retained_words_per_turn: int,
    ) -> list[dict[str, Any]]:
        """Build persisted history whose protected middle user turns overflow effective_budget while head/tail stay short for stock."""
        rows = _build_x1_seed_history(
            removable_repeats=removable_repeats,
            preamble_turns=preamble_turns,
            tail_turns=0,
            retained_turns=retained_turns,
            retained_words_per_turn=retained_words_per_turn,
        )
        for i in range(max(0, tail_turns)):
            rows.append({"role": "user", "content": f"確認メモ {i:02d}: 調査を続けて。"})
            rows.append(
                {
                    "role": "assistant",
                    "content": f"中間確認ステップ {i:02d}: 認証セッションの関連箇所を確認中。",
                }
            )
        return rows

    def _size_true_overflow_seed_history(
        self,
        eng: Any,
        *,
        preamble_turns: int,
        tail_turns: int,
    ) -> list[dict[str, Any]]:
        """Calibrate over-window history where compile_for_budget returns overflow (candidate still > effective_budget)."""
        import selection

        effective_budget = min(eng.threshold_tokens, eng.context_length)
        user_row = {"role": "user", "content": _USER_MESSAGE}
        retained_turns = 16
        target_compiled = effective_budget + min(
            4000,
            max(1500, (eng.context_length - effective_budget) // 4),
        )

        probe_low = selection.compile_for_budget(
            self._build_true_overflow_seed_history(
                removable_repeats=1,
                preamble_turns=preamble_turns,
                tail_turns=tail_turns,
                retained_turns=retained_turns,
                retained_words_per_turn=10,
            )
            + [user_row],
            window=1,
            allow_restart_hint=False,
        )
        probe_high = selection.compile_for_budget(
            self._build_true_overflow_seed_history(
                removable_repeats=1,
                preamble_turns=preamble_turns,
                tail_turns=tail_turns,
                retained_turns=retained_turns,
                retained_words_per_turn=110,
            )
            + [user_row],
            window=1,
            allow_restart_hint=False,
        )
        delta_100 = probe_high.tokens - probe_low.tokens
        self.assertGreater(delta_100, 0, "gate:true_overflow_retained_delta_positive")

        retained_words = max(
            10,
            10 + ((target_compiled - probe_low.tokens) * 100) // delta_100 + 20,
        )
        max_compiled = max(target_compiled + 4000, eng.context_length - 2000)
        for _ in range(6):
            cand_probe = (
                self._build_true_overflow_seed_history(
                    removable_repeats=1,
                    preamble_turns=preamble_turns,
                    tail_turns=tail_turns,
                    retained_turns=retained_turns,
                    retained_words_per_turn=retained_words,
                )
                + [user_row]
            )
            res = selection.compile_for_budget(
                cand_probe,
                window=effective_budget,
                allow_restart_hint=False,
            )
            if (
                res.status == "overflow"
                and res.candidate is not None
                and effective_budget < res.tokens <= max_compiled
            ):
                break
            if res.tokens > max_compiled:
                retained_words = max(
                    1,
                    int(retained_words * target_compiled / max(1, res.tokens)),
                )
            else:
                step = max(20, ((target_compiled - res.tokens) * 100) // delta_100 + 10)
                retained_words += step

        rem_low = (
            self._build_true_overflow_seed_history(
                removable_repeats=1,
                preamble_turns=preamble_turns,
                tail_turns=tail_turns,
                retained_turns=retained_turns,
                retained_words_per_turn=retained_words,
            )
            + [user_row]
        )
        rem_high = (
            self._build_true_overflow_seed_history(
                removable_repeats=11,
                preamble_turns=preamble_turns,
                tail_turns=tail_turns,
                retained_turns=retained_turns,
                retained_words_per_turn=retained_words,
            )
            + [user_row]
        )
        rem_tok_low, _ = selection.count_messages_tokens(rem_low)
        rem_tok_high, _ = selection.count_messages_tokens(rem_high)
        delta_10_rem = rem_tok_high - rem_tok_low
        self.assertGreater(delta_10_rem, 0, "gate:true_overflow_removable_delta_positive")

        target_raw = max(eng.context_length + 8000, int(eng.context_length * 1.15))
        removable_repeats = max(50, ((target_raw - rem_tok_low) * 10) // delta_10_rem + 16)
        seed_rows: list[dict[str, Any]] = []
        for _ in range(5):
            seed_rows = self._build_true_overflow_seed_history(
                removable_repeats=removable_repeats,
                preamble_turns=preamble_turns,
                tail_turns=tail_turns,
                retained_turns=retained_turns,
                retained_words_per_turn=retained_words,
            )
            turn_probe = seed_rows + [user_row]
            raw_tok, _ = selection.count_messages_tokens(turn_probe)
            rough_tok = _estimate_rough_tokens(turn_probe)
            if (
                raw_tok > eng.context_length
                and eng.should_compress_preflight(turn_probe)
                and eng.has_content_to_compress(turn_probe)
                and not eng.should_defer_preflight_to_real_usage(raw_tok)
                and not eng.should_defer_preflight_to_real_usage(rough_tok)
            ):
                break
            removable_repeats = int(removable_repeats * 1.4) + 64
        return seed_rows

    def _make_stock_calibration_engine(self, eng: Any) -> Any:
        import selection

        effective_budget = min(eng.threshold_tokens, eng.context_length)
        return types.SimpleNamespace(
            context_length=eng.context_length,
            threshold_tokens=eng.threshold_tokens,
            should_compress_preflight=(
                eng.should_compress_preflight
                if callable(getattr(eng, "should_compress_preflight", None))
                else (
                    lambda msgs: selection.count_messages_tokens(msgs)[0]
                    >= effective_budget
                )
            ),
            has_content_to_compress=(
                eng.has_content_to_compress
                if callable(getattr(eng, "has_content_to_compress", None))
                else (lambda _msgs: True)
            ),
            should_defer_preflight_to_real_usage=(
                eng.should_defer_preflight_to_real_usage
                if callable(getattr(eng, "should_defer_preflight_to_real_usage", None))
                else (lambda _tok: False)
            ),
        )

    def _assert_persistence_identity_rule_applied(
        self,
        input_rows: list[dict[str, Any]],
        candidate_rows: list[dict[str, Any]],
        *,
        gate_name: str,
        require_modified: bool = False,
    ) -> None:
        """Assert rows keeping persistence identity are byte-identical to input; modified/synthesized rows carry none."""
        input_by_uid: dict[Any, dict[str, Any]] = {}
        input_by_row_id: dict[Any, dict[str, Any]] = {}
        input_content_keys: set[str] = set()
        for row in input_rows:
            uid = row.get("message_uid")
            if uid is not None:
                input_by_uid[uid] = row
            rid = row.get("_row_id")
            if rid is not None:
                input_by_row_id[rid] = row
            input_content_keys.add(_row_content_key(row))

        modified_count = 0
        identity_kept_count = 0
        for row in candidate_rows:
            has_identity = any(k in row for k in _PERSISTENCE_IDENTITY_KEYS)
            is_modified = _row_content_key(row) not in input_content_keys
            if is_modified:
                modified_count += 1
                for key in _PERSISTENCE_IDENTITY_KEYS:
                    self.assertNotIn(key, row, f"{gate_name}:modified_row_has_{key}")
            if has_identity:
                identity_kept_count += 1
                uid = row.get("message_uid")
                rid = row.get("_row_id")
                if uid is not None:
                    self.assertIn(uid, input_by_uid, f"{gate_name}:uid_matches_input")
                    self.assertEqual(
                        row,
                        input_by_uid[uid],
                        f"{gate_name}:uid_row_byte_identical",
                    )
                if rid is not None:
                    self.assertIn(rid, input_by_row_id, f"{gate_name}:row_id_matches_input")
                    self.assertEqual(
                        row,
                        input_by_row_id[rid],
                        f"{gate_name}:row_id_byte_identical",
                    )
                if uid is None and rid is None:
                    self.assertIn(row, input_rows, f"{gate_name}:identity_row_byte_identical")
        if require_modified:
            self.assertGreaterEqual(modified_count, 1, f"{gate_name}:has_modified_row")
        if input_by_uid or input_by_row_id:
            self.assertGreaterEqual(
                identity_kept_count,
                1,
                f"{gate_name}:unchanged_rows_keep_identity",
            )

    def _assert_originals_ordered_subsequence(
        self,
        originals: list[dict[str, Any]],
        full_view: list[dict[str, Any]],
        committed_rows: list[dict[str, Any]],
        *,
        gate_name: str,
    ) -> None:
        """Assert O matches F as an order-preserving exact-dict subsequence and every unmatched row in F matches a distinct non-original committed row."""
        matched_f_indices: set[int] = set()
        f_cursor = 0
        for o_idx, o_row in enumerate(originals):
            found_idx: int | None = None
            while f_cursor < len(full_view):
                if full_view[f_cursor] == o_row:
                    found_idx = f_cursor
                    f_cursor += 1
                    break
                f_cursor += 1
            if found_idx is None:
                self.fail(
                    f"{gate_name}: original row {o_idx} not found in order with exact dict equality"
                )
            matched_f_indices.add(found_idx)

        orig_cmp = [
            {k: v for k, v in r.items() if k not in ("_row_id", "_db_persisted")}
            for r in originals
        ]
        non_original_committed_canon: list[dict[str, Any]] = []
        for c_row in committed_rows:
            c_cmp = {
                k: v for k, v in c_row.items() if k not in ("_row_id", "_db_persisted")
            }
            if any(c_cmp == o_row for o_row in orig_cmp):
                continue
            non_original_committed_canon.append(_canonical_conversation_rows([c_row])[0])

        unmatched_f_rows = [
            row for idx, row in enumerate(full_view) if idx not in matched_f_indices
        ]
        unmatched_f_canon = _canonical_conversation_rows(unmatched_f_rows)

        remaining_committed = list(non_original_committed_canon)
        seen_unmatched: list[dict[str, Any]] = []
        for f_canon in unmatched_f_canon:
            if any(f_canon == prev for prev in seen_unmatched):
                self.fail(
                    f"{gate_name}: duplicate unmatched row in include_compacted view"
                )
            seen_unmatched.append(f_canon)
            match_pos: int | None = None
            for idx, c_canon in enumerate(remaining_committed):
                if c_canon == f_canon:
                    match_pos = idx
                    break
            if match_pos is None:
                self.fail(
                    f"{gate_name}: unmatched row in include_compacted view is foreign or duplicated"
                )
            remaining_committed.pop(match_pos)

    def _assert_originals_baseline_differential(
        self,
        *,
        orig_rows: list[dict[str, Any]],
        baseline: dict[str, Any],
        candidate: dict[str, Any],
        gate_name: str,
        compiler_modified_indices: set[int] | None = None,
    ) -> None:
        """Assert baseline-differential original preservation predicate on identical fixture."""
        base_classes = baseline["classes"]
        cand_classes = candidate["classes"]
        self.assertEqual(
            len(cand_classes),
            len(base_classes),
            f"{gate_name}:fixture_length_mismatch",
        )
        base_changed = set(baseline["changed_uid_idx"])
        cand_changed = set(candidate["changed_uid_idx"])
        mod_set = compiler_modified_indices or set()

        worse_than_compacted: list[int] = []
        rewound_lost: list[int] = []
        missing_in_candidate: list[int] = []
        for idx, (b_cls, c_cls) in enumerate(zip(base_classes, cand_classes)):
            if b_cls in ("active", "compaction_archived") and c_cls not in (
                "active",
                "compaction_archived",
            ):
                worse_than_compacted.append(idx)
            if b_cls == "rewound" and c_cls not in (
                "active",
                "compaction_archived",
                "rewound",
            ):
                rewound_lost.append(idx)
            if c_cls == "missing":
                missing_in_candidate.append(idx)
        extra_changed_uid = sorted(cand_changed - base_changed)

        if (
            worse_than_compacted
            or rewound_lost
            or missing_in_candidate
            or extra_changed_uid
        ):
            per_row_diff = [
                {
                    "orig_index": idx,
                    "role": orig_rows[idx].get("role") if idx < len(orig_rows) else None,
                    "baseline_class": b_cls,
                    "candidate_class": c_cls,
                    "compiler_modified": idx in mod_set,
                }
                for idx, (b_cls, c_cls) in enumerate(zip(base_classes, cand_classes))
                if b_cls != c_cls or idx in mod_set or c_cls == "missing"
            ]
            diag = {
                "worse_than_compacted": worse_than_compacted,
                "rewound_lost": rewound_lost,
                "missing_in_candidate": missing_in_candidate,
                "extra_changed_uid": extra_changed_uid,
                "baseline_row_class_counts": baseline.get("row_class_counts"),
                "candidate_row_class_counts": candidate.get("row_class_counts"),
                "baseline_changed_uid_idx": sorted(base_changed),
                "candidate_changed_uid_idx": sorted(cand_changed),
                "per_row_diff": per_row_diff,
            }
            self.fail(f"{gate_name} diff={json.dumps(diag, sort_keys=True)}")

    def _run_stock_only_baseline(
        self,
        *,
        seed_rows: list[dict[str, Any]],
        system_message: str,
        session_id: str,
        task_id: str,
        build_active_system_prompt: bool,
        include_row_ids: bool,
        context_length: int = 64000,
        observe_overhead_marker: str | None = None,
        gate_prefix: str = "baseline_stock",
        compacted_gate: str | None = None,
    ) -> dict[str, Any]:
        """Run isolated stock-only (context.engine: compressor) baseline on an identical seed and return {classes, changed_uid_idx, ...}."""
        baseline_root = pathlib.Path(
            tempfile.mkdtemp(prefix=f"hcc_{gate_prefix}_", dir=str(self.root))
        )
        baseline_home = baseline_root / "hermes_home"
        baseline_cwd = baseline_root / "fixture_cwd"
        baseline_home.mkdir(mode=0o700, exist_ok=True)
        baseline_cwd.mkdir(mode=0o700, exist_ok=True)
        prev_cwd = os.getcwd()

        try:
            with mock.patch.dict(
                os.environ,
                _isolated_roots_env(baseline_root, baseline_home),
            ):
                hermes_src = _require_isolated_offline_host_env()
                import hermes_state
                from agent import context_engine as agent_context_engine
                from agent import turn_context as agent_turn_context
                from agent import turn_context_compaction as agent_turn_context_compaction

                _assert_hermes_module_identity(hermes_state, hermes_src)
                _assert_hermes_module_identity(agent_context_engine, hermes_src)
                _assert_hermes_module_identity(agent_turn_context, hermes_src)
                _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)

                _write_config(
                    baseline_home,
                    (
                        "context:\n"
                        "  engine: compressor\n"
                        "memory:\n"
                        "  provider: ''\n"
                        "compression:\n"
                        "  enabled: true\n"
                    ),
                    context_length=context_length,
                )

                db_path = baseline_home / "state.db"
                db = hermes_state.SessionDB(db_path)
                db_closed = False
                outcome: Any = None
                raised_preflight_timeout = False
                host_preflight_calls: list[dict[str, Any]] = []
                preflight_calls = 0
                stock_compress_calls = 0
                anchor_prompt_tokens: int | None = None
                last_prompt_tokens_anchor: int | None = None
                frozen_persisted: list[dict[str, Any]] = []
                frozen_persisted_with_ids: list[dict[str, Any]] = []
                try:
                    db.create_session(session_id, "cli")
                    agent = _build_isolated_agent(
                        baseline_home,
                        baseline_cwd,
                        session_db=db,
                        session_id=session_id,
                    )
                    eng = agent.context_compressor
                    self.assertEqual(
                        eng.name,
                        "compressor",
                        f"gate:{gate_prefix}_engine_loaded",
                    )
                    self.assertGreaterEqual(
                        eng.context_length,
                        context_length,
                        f"gate:{gate_prefix}_ctx_len",
                    )

                    anchor_prompt_tokens = int(eng.threshold_tokens) + 1000
                    eng.update_from_response(
                        {
                            "prompt_tokens": anchor_prompt_tokens,
                            "completion_tokens": 10,
                            "total_tokens": anchor_prompt_tokens + 10,
                        }
                    )
                    last_prompt_tokens_anchor = int(
                        getattr(eng, "last_prompt_tokens", 0) or 0
                    )

                    _persist_seed_history(db, session_id, seed_rows)
                    persisted_history = db.get_messages_as_conversation(
                        session_id,
                        include_row_ids=include_row_ids,
                    )
                    frozen_persisted = copy.deepcopy(
                        db.get_messages_as_conversation(session_id)
                    )
                    frozen_persisted_with_ids = copy.deepcopy(
                        db.get_messages_as_conversation(
                            session_id,
                            include_row_ids=True,
                        )
                    )
                    turn_messages = copy.deepcopy(persisted_history) + [
                        {"role": "user", "content": _USER_MESSAGE}
                    ]
                    current_turn_user_idx = len(turn_messages) - 1

                    _admit_agent_turn(agent, admission_ts=time.time())
                    active_system_prompt = (
                        agent._build_system_prompt(system_message)
                        if build_active_system_prompt
                        else system_message
                    )
                    if observe_overhead_marker is not None:
                        self.assertIn(
                            observe_overhead_marker,
                            system_message,
                            f"gate:{gate_prefix}_marker_in_system_message",
                        )
                        self.assertIn(
                            observe_overhead_marker,
                            active_system_prompt,
                            f"gate:{gate_prefix}_marker_in_active_system_prompt",
                        )

                    orig_preflight_request_tokens = (
                        agent_turn_context._preflight_request_tokens
                    )
                    preflight_sig = inspect.signature(orig_preflight_request_tokens)
                    preflight_param_names = list(preflight_sig.parameters.keys())

                    def _observe_preflight_request_tokens(
                        *args: Any, **kwargs: Any
                    ) -> Any:
                        sys_prompt_val: Any = None
                        try:
                            bound = preflight_sig.bind(*args, **kwargs)
                            bound.apply_defaults()
                            if len(preflight_param_names) >= 3:
                                sys_prompt_val = bound.arguments.get(
                                    preflight_param_names[2]
                                )
                        except Exception:
                            if len(args) >= 3:
                                sys_prompt_val = args[2]
                            else:
                                for key in (
                                    "active_system_prompt",
                                    "system_prompt",
                                    "system_message",
                                ):
                                    if key in kwargs:
                                        sys_prompt_val = kwargs[key]
                                        break
                        sys_prompt_str = (
                            sys_prompt_val if isinstance(sys_prompt_val, str) else ""
                        )
                        tokens = orig_preflight_request_tokens(*args, **kwargs)
                        host_preflight_calls.append(
                            {
                                "sys_len": len(sys_prompt_str),
                                "marker_seen": (
                                    observe_overhead_marker in sys_prompt_str
                                    if observe_overhead_marker is not None
                                    else True
                                ),
                                "tokens": tokens,
                            }
                        )
                        return tokens

                    with (
                        mock.patch.object(
                            agent_turn_context_compaction,
                            "_preflight_compression",
                            wraps=agent_turn_context_compaction._preflight_compression,
                        ) as preflight_spy,
                        mock.patch.object(
                            agent_turn_context,
                            "_preflight_request_tokens",
                            new=_observe_preflight_request_tokens,
                        ),
                        mock.patch.object(
                            eng,
                            "compress",
                            wraps=eng.compress,
                        ) as stock_compress_spy,
                    ):
                        try:
                            outcome = (
                                agent_turn_context_compaction.run_turn_start_compaction(
                                    agent,
                                    messages=turn_messages,
                                    system_message=system_message,
                                    active_system_prompt=active_system_prompt,
                                    conversation_history=persisted_history,
                                    current_turn_user_idx=current_turn_user_idx,
                                    user_message=_USER_MESSAGE,
                                    effective_task_id=task_id,
                                )
                            )
                        except agent_turn_context.PreflightCompressionTimedOut:
                            raised_preflight_timeout = True

                        preflight_calls = preflight_spy.call_count
                        stock_compress_calls = stock_compress_spy.call_count

                    db.close()
                    db_closed = True
                finally:
                    if not db_closed:
                        db.close()

                reopened_db = hermes_state.SessionDB(db_path)
                try:
                    reopened_active = reopened_db.get_messages_as_conversation(session_id)
                    reopened_active_with_ids = reopened_db.get_messages_as_conversation(
                        session_id,
                        include_row_ids=True,
                    )
                    reopened_full = reopened_db.get_messages_as_conversation(
                        session_id,
                        include_compacted=True,
                    )
                    reopened_full_with_ids = reopened_db.get_messages_as_conversation(
                        session_id,
                        include_compacted=True,
                        include_row_ids=True,
                    )
                    reopened_inactive_with_ids = reopened_db.get_messages_as_conversation(
                        session_id,
                        include_inactive=True,
                        include_row_ids=True,
                    )
                finally:
                    reopened_db.close()

                classified = _classify_originals_by_content(
                    frozen_persisted_with_ids,
                    reopened_active=reopened_active_with_ids,
                    reopened_full=reopened_full_with_ids,
                    reopened_inactive=reopened_inactive_with_ids,
                )

                originals_byte_identical = (
                    len(reopened_full) >= len(frozen_persisted)
                    and reopened_full[: len(frozen_persisted)] == frozen_persisted
                )
                host_committed = bool(
                    len(reopened_full) > len(reopened_active)
                    or len(reopened_inactive_with_ids) > len(reopened_active_with_ids)
                    or reopened_active != frozen_persisted
                    or agent.session_id != session_id
                )
                host_first_estimate = (
                    host_preflight_calls[0]["tokens"] if host_preflight_calls else None
                )
                host_marker_seen_all = bool(host_preflight_calls) and all(
                    c["marker_seen"] for c in host_preflight_calls
                )
                if compacted_gate is not None:
                    self.assertTrue(
                        eng.compression_count >= 1 or host_committed,
                        compacted_gate,
                    )

                return {
                    "classes": classified["classes"],
                    "changed_uid_idx": classified["changed_uid_idx"],
                    "row_class_counts": classified["row_class_counts"],
                    "original_row_classes": classified["original_row_classes"],
                    "changed_uid_details": classified["changed_uid_details"],
                    "engine_name": eng.name,
                    "context_length": eng.context_length,
                    "threshold_tokens": eng.threshold_tokens,
                    "anchor_prompt_tokens": anchor_prompt_tokens,
                    "last_prompt_tokens_anchor": last_prompt_tokens_anchor,
                    "host_first_estimate": host_first_estimate,
                    "host_marker_seen_all": host_marker_seen_all,
                    "host_preflight_call_count": len(host_preflight_calls),
                    "preflight_calls": preflight_calls,
                    "stock_compress_calls": stock_compress_calls,
                    "raised_preflight_timeout": raised_preflight_timeout,
                    "outcome_present": outcome is not None,
                    "outcome_blocked": (
                        bool(getattr(outcome, "blocked", False))
                        if outcome is not None
                        else None
                    ),
                    "persisted_rows": len(frozen_persisted),
                    "active_rows": len(reopened_active),
                    "full_rows": len(reopened_full),
                    "inactive_rows": len(reopened_inactive_with_ids),
                    "host_committed": host_committed,
                    "originals_byte_identical": originals_byte_identical,
                    "session_id_unchanged": agent.session_id == session_id,
                    "compression_count": eng.compression_count,
                }
        finally:
            os.chdir(prev_cwd)
            try:
                from hermes_cli import config as hcfg

                hcfg.ConfigStore.active().invalidate()
            except Exception:
                pass

    def test_baseline_stock_x1_large_overhead_observe(self) -> None:
        """Stock baseline (observe only beyond compacted precondition): same large-system-overhead scenario with stock engine only (context.engine: compressor, no compiler), anchored with real usage so stock compacts."""
        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import turn_context as agent_turn_context

            _assert_hermes_module_identity(agent_turn_context, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: compressor\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )

            cal_agent = _build_isolated_agent(
                self.hermes_home,
                self.work_cwd,
                session_id="cf_baseline_stock_x1_cal_1",
            )
            cal_raw_eng = cal_agent.context_compressor
            self.assertEqual(cal_raw_eng.name, "compressor", "gate:baseline_stock_x1_engine_loaded")
            self.assertGreaterEqual(cal_raw_eng.context_length, 64000, "gate:baseline_stock_x1_ctx_len")
            anchor_prompt_tokens = int(cal_raw_eng.threshold_tokens) + 1000
            cal_raw_eng.update_from_response(
                {
                    "prompt_tokens": anchor_prompt_tokens,
                    "completion_tokens": 10,
                    "total_tokens": anchor_prompt_tokens + 10,
                }
            )
            protect_first = int(getattr(cal_raw_eng, "protect_first_n", 3) or 3)
            protect_last = int(getattr(cal_raw_eng, "protect_last_n", 6) or 6)
            preamble_turns = max(0, (protect_first - 5 + 1) // 2)
            tail_turns = max(12, protect_first + protect_last + 6)
            cal_eng = self._make_stock_calibration_engine(cal_raw_eng)
            seed_rows, system_message, _, _cal = self._size_x1_seed_history_and_overhead(
                cal_eng,
                cal_agent,
                agent_turn_context._preflight_request_tokens,
                preamble_turns=preamble_turns,
                tail_turns=tail_turns,
            )

            baseline = self._run_stock_only_baseline(
                seed_rows=seed_rows,
                system_message=system_message,
                session_id="cf_baseline_stock_x1_session_1",
                task_id="cf_baseline_stock_x1_task_1",
                build_active_system_prompt=True,
                include_row_ids=False,
                context_length=64000,
                observe_overhead_marker=_X1_SYSTEM_OVERHEAD_MARKER,
                gate_prefix="baseline_stock_x1",
                compacted_gate=None,
            )

            telemetry = {
                "scope": "baseline_stock_x1_observe_only",
                "engine_name": baseline["engine_name"],
                "context_length": baseline["context_length"],
                "threshold_tokens": baseline["threshold_tokens"],
                "anchor_prompt_tokens": baseline["anchor_prompt_tokens"],
                "last_prompt_tokens_anchor": baseline["last_prompt_tokens_anchor"],
                "host_first_estimate": baseline["host_first_estimate"],
                "host_marker_seen_all": baseline["host_marker_seen_all"],
                "host_preflight_call_count": baseline["host_preflight_call_count"],
                "preflight_calls": baseline["preflight_calls"],
                "stock_compress_calls": baseline["stock_compress_calls"],
                "raised_preflight_timeout": baseline["raised_preflight_timeout"],
                "outcome_present": baseline["outcome_present"],
                "outcome_blocked": baseline["outcome_blocked"],
                "persisted_rows": baseline["persisted_rows"],
                "active_rows": baseline["active_rows"],
                "full_rows": baseline["full_rows"],
                "inactive_rows": baseline["inactive_rows"],
                "host_committed": baseline["host_committed"],
                "originals_byte_identical": baseline["originals_byte_identical"],
                "classes": baseline["classes"],
                "row_class_counts": baseline["row_class_counts"],
                "original_row_classes": baseline["original_row_classes"],
                "any_original_content_changed_under_uid": bool(baseline["changed_uid_idx"]),
                "changed_content_same_message_uid_count": len(baseline["changed_uid_details"]),
                "changed_content_same_message_uid_orig_indices": baseline["changed_uid_idx"],
                "changed_uid_idx": baseline["changed_uid_idx"],
                "changed_content_same_message_uid_details": baseline["changed_uid_details"],
                "session_id_unchanged": baseline["session_id_unchanged"],
                "compression_count": baseline["compression_count"],
            }
            print("hcc_baseline_stock_x1=" + json.dumps(telemetry, sort_keys=True), flush=True)

            # Observe-only preconditions: assert only that the scenario ran, host saw the overhead
            # marker, and stock actually compacted (compression_count >= 1 or a host commit).
            self.assertGreater(
                baseline["host_preflight_call_count"],
                0,
                "gate:baseline_stock_x1_host_preflight_ran",
            )
            self.assertTrue(
                baseline["host_marker_seen_all"],
                "gate:baseline_stock_x1_host_saw_overhead_marker",
            )
            self.assertGreaterEqual(
                baseline["preflight_calls"],
                1,
                "gate:baseline_stock_x1_preflight_invoked",
            )
            self.assertTrue(
                baseline["compression_count"] >= 1 or baseline["host_committed"],
                "gate:baseline_stock_x1_compacted",
            )

    def test_baseline_stock_true_overflow_observe(self) -> None:
        """Stock true-overflow baseline (observe only beyond compacted precondition): identical true-overflow fixture with stock engine only (context.engine: compressor, no compiler), anchored with real usage so stock compacts."""
        with mock.patch.dict(os.environ, self._isolated_env()):
            _require_isolated_offline_host_env()

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: compressor\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )

            cal_agent = _build_isolated_agent(
                self.hermes_home,
                self.work_cwd,
                session_id="ch_baseline_stock_true_overflow_cal_1",
            )
            cal_raw_eng = cal_agent.context_compressor
            self.assertEqual(
                cal_raw_eng.name,
                "compressor",
                "gate:baseline_true_overflow_engine_loaded",
            )
            self.assertGreaterEqual(
                cal_raw_eng.context_length,
                64000,
                "gate:baseline_true_overflow_ctx_len",
            )
            anchor_prompt_tokens = int(cal_raw_eng.threshold_tokens) + 1000
            cal_raw_eng.update_from_response(
                {
                    "prompt_tokens": anchor_prompt_tokens,
                    "completion_tokens": 10,
                    "total_tokens": anchor_prompt_tokens + 10,
                }
            )
            protect_first = int(getattr(cal_raw_eng, "protect_first_n", 3) or 3)
            protect_last = int(getattr(cal_raw_eng, "protect_last_n", 6) or 6)
            preamble_turns = max(0, (protect_first - 5 + 1) // 2)
            tail_turns = max(12, protect_first + protect_last + 6)
            cal_eng = self._make_stock_calibration_engine(cal_raw_eng)
            seed_rows = self._size_true_overflow_seed_history(
                cal_eng,
                preamble_turns=preamble_turns,
                tail_turns=tail_turns,
            )

            baseline = self._run_stock_only_baseline(
                seed_rows=seed_rows,
                system_message=_SYSTEM_PROMPT,
                session_id="ch_baseline_stock_true_overflow_session_1",
                task_id="ch_baseline_stock_true_overflow_task_1",
                build_active_system_prompt=False,
                include_row_ids=True,
                context_length=64000,
                observe_overhead_marker=None,
                gate_prefix="baseline_true_overflow",
                compacted_gate=None,
            )

            telemetry = {
                "scope": "baseline_stock_true_overflow_observe_only",
                "engine_name": baseline["engine_name"],
                "context_length": baseline["context_length"],
                "threshold_tokens": baseline["threshold_tokens"],
                "anchor_prompt_tokens": baseline["anchor_prompt_tokens"],
                "last_prompt_tokens_anchor": baseline["last_prompt_tokens_anchor"],
                "host_first_estimate": baseline["host_first_estimate"],
                "host_preflight_call_count": baseline["host_preflight_call_count"],
                "preflight_calls": baseline["preflight_calls"],
                "stock_compress_calls": baseline["stock_compress_calls"],
                "raised_preflight_timeout": baseline["raised_preflight_timeout"],
                "outcome_present": baseline["outcome_present"],
                "outcome_blocked": baseline["outcome_blocked"],
                "persisted_rows": baseline["persisted_rows"],
                "active_rows": baseline["active_rows"],
                "full_rows": baseline["full_rows"],
                "inactive_rows": baseline["inactive_rows"],
                "host_committed": baseline["host_committed"],
                "originals_byte_identical": baseline["originals_byte_identical"],
                "classes": baseline["classes"],
                "row_class_counts": baseline["row_class_counts"],
                "original_row_classes": baseline["original_row_classes"],
                "any_original_content_changed_under_uid": bool(baseline["changed_uid_idx"]),
                "changed_content_same_message_uid_count": len(baseline["changed_uid_details"]),
                "changed_content_same_message_uid_orig_indices": baseline["changed_uid_idx"],
                "changed_uid_idx": baseline["changed_uid_idx"],
                "changed_content_same_message_uid_details": baseline["changed_uid_details"],
                "session_id_unchanged": baseline["session_id_unchanged"],
                "compression_count": baseline["compression_count"],
            }
            print(
                "hcc_baseline_stock_true_overflow="
                + json.dumps(telemetry, sort_keys=True),
                flush=True,
            )

            self.assertGreaterEqual(
                baseline["preflight_calls"],
                1,
                "gate:baseline_true_overflow_preflight_invoked",
            )
            self.assertTrue(
                baseline["compression_count"] >= 1 or baseline["host_committed"],
                "gate:baseline_true_overflow_compacted",
            )

    def test_true_overflow_stock_leg_preserves_originals_and_identity(self) -> None:
        """True-overflow gate: compile_for_budget overflow on persisted over-window history summarizes non-protected oldest compiled rows via aux (stock 0) and preserves byte-identical originals via include_compacted, clean default view, and single current-turn user row."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import context_engine as agent_context_engine
            from agent import turn_context as agent_turn_context
            from agent import turn_context_compaction as agent_turn_context_compaction

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "cf_true_overflow_stock_session_1"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            outcome: Any = None
            raised_preflight_timeout = False
            preflight_calls = 0
            compress_calls: list[dict[str, Any]] = []
            stock_candidates: list[list[dict[str, Any]]] = []
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                self.assertEqual(
                    eng.name,
                    "hermes-context-compiler",
                    "gate:true_overflow_compiler_loaded",
                )
                self.assertIsNotNone(eng._stock, "gate:true_overflow_stock_delegate_bound")
                self.assertGreaterEqual(
                    eng.context_length,
                    64000,
                    "gate:true_overflow_context_length_ge_64000",
                )
                effective_budget = min(eng.threshold_tokens, eng.context_length)
                self.assertLess(
                    effective_budget,
                    eng.context_length,
                    "gate:true_overflow_effective_budget_below_context_length",
                )

                protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
                protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
                preamble_turns = max(0, (protect_first - 5 + 1) // 2)
                tail_turns = max(12, protect_first + protect_last + 6)

                seed_rows = self._size_true_overflow_seed_history(
                    eng,
                    preamble_turns=preamble_turns,
                    tail_turns=tail_turns,
                )
                _persist_seed_history(db, session_id, seed_rows)
                persisted_history = db.get_messages_as_conversation(
                    session_id,
                    include_row_ids=True,
                )
                self.assertEqual(
                    len(persisted_history),
                    len(seed_rows),
                    "gate:true_overflow_session_db_roundtrip_count",
                )
                self.assertTrue(
                    all("_row_id" in r for r in persisted_history),
                    "gate:true_overflow_persisted_rows_carry_row_id",
                )
                frozen_persisted_with_ids = copy.deepcopy(persisted_history)
                frozen_persisted_stripped = _strip_row_id(frozen_persisted_with_ids)
                turn_messages = copy.deepcopy(persisted_history) + [
                    {"role": "user", "content": _USER_MESSAGE}
                ]
                frozen_turn_messages = copy.deepcopy(turn_messages)
                current_turn_user_idx = len(turn_messages) - 1

                raw_tokens, _ = selection.count_messages_tokens(turn_messages)
                pre_compile = selection.compile_for_budget(
                    turn_messages,
                    window=effective_budget,
                    allow_restart_hint=False,
                )
                self.assertGreater(
                    raw_tokens,
                    eng.context_length,
                    "gate:true_overflow_precondition_raw_over_window",
                )
                self.assertEqual(
                    pre_compile.status,
                    "overflow",
                    "gate:true_overflow_precondition_compile_overflow",
                )
                self.assertIsNotNone(
                    pre_compile.candidate,
                    "gate:true_overflow_precondition_candidate_present",
                )
                self.assertGreater(
                    pre_compile.tokens,
                    effective_budget,
                    "gate:true_overflow_precondition_candidate_exceeds_budget",
                )
                self.assertLess(
                    pre_compile.tokens,
                    raw_tokens,
                    "gate:true_overflow_precondition_candidate_smaller_than_raw",
                )

                _admit_agent_turn(agent, admission_ts=time.time())
                observe_compress = _make_signature_preserving_compress_observer(
                    eng.compress,
                    compress_calls,
                )
                orig_stock_compress = eng._stock.compress
                stock_sig = inspect.signature(orig_stock_compress)

                def _observe_stock_compress(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
                    bound = stock_sig.bind(*args, **kwargs)
                    bound.apply_defaults()
                    msgs = bound.arguments.get("messages")
                    if isinstance(msgs, list):
                        stock_candidates.append(copy.deepcopy(msgs))
                    return orig_stock_compress(*args, **kwargs)

                _observe_stock_compress.__signature__ = stock_sig  # type: ignore[attr-defined]
                _observe_stock_compress.__wrapped__ = orig_stock_compress  # type: ignore[attr-defined]

                aux_calls, stub_aux = _make_aux_llm_stub(
                    "真の超過要約: 非保護の中間監査記録を要約済み。src/auth/session.py の調査を継続。"
                )

                with (
                    mock.patch.object(
                        agent_turn_context_compaction,
                        "_preflight_compression",
                        wraps=agent_turn_context_compaction._preflight_compression,
                    ) as preflight_spy,
                    mock.patch.object(eng, "compress", new=observe_compress),
                    mock.patch.object(eng._stock, "compress", new=_observe_stock_compress),
                    mock.patch.object(
                        agent_auxiliary_client,
                        "call_llm",
                        side_effect=stub_aux,
                    ),
                ):
                    try:
                        outcome = agent_turn_context_compaction.run_turn_start_compaction(
                            agent,
                            messages=turn_messages,
                            system_message=_SYSTEM_PROMPT,
                            active_system_prompt=_SYSTEM_PROMPT,
                            conversation_history=persisted_history,
                            current_turn_user_idx=current_turn_user_idx,
                            user_message=_USER_MESSAGE,
                            effective_task_id="cf_true_overflow_stock_task_1",
                        )
                    except agent_turn_context.PreflightCompressionTimedOut:
                        raised_preflight_timeout = True

                    preflight_calls = preflight_spy.call_count

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

            reopened_db = hermes_state.SessionDB(db_path)
            try:
                reopened_active = reopened_db.get_messages_as_conversation(session_id)
                reopened_active_with_ids = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_row_ids=True,
                )
                reopened_full = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_compacted=True,
                )
                reopened_full_with_ids = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_compacted=True,
                    include_row_ids=True,
                )
                reopened_inactive = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_inactive=True,
                )
                reopened_inactive_with_ids = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_inactive=True,
                    include_row_ids=True,
                )
            finally:
                reopened_db.close()

            assert pre_compile.candidate is not None
            committed_rows = (
                copy.deepcopy(outcome.messages)
                if outcome is not None and isinstance(getattr(outcome, "messages", None), list)
                else []
            )
            include_compacted_strips_row_id = not any("_row_id" in r for r in reopened_full)
            active_row_ids = [
                r.get("_row_id") for r in reopened_active_with_ids if "_row_id" in r
            ]
            full_row_ids = [
                r.get("_row_id") for r in reopened_full_with_ids if "_row_id" in r
            ]
            active_uids = [
                r.get("message_uid")
                for r in reopened_active
                if r.get("message_uid") is not None
            ]
            full_uids = [
                r.get("message_uid")
                for r in reopened_full
                if r.get("message_uid") is not None
            ]
            user_rows_in_active = [
                r
                for r in reopened_active
                if r.get("role") == "user" and r.get("content") == _USER_MESSAGE
            ]
            current_turn_user_is_tail = bool(
                reopened_active
                and reopened_active[-1].get("role") == "user"
                and reopened_active[-1].get("content") == _USER_MESSAGE
            )

            telemetry = {
                "scope": "dispatcher_true_overflow_aux_gate",
                "preflight_calls": preflight_calls,
                "engine_compress_calls": len(compress_calls),
                "stock_compress_calls": len(stock_candidates),
                "aux_calls": len(aux_calls),
                "raised_preflight_timeout": raised_preflight_timeout,
                "outcome_present": outcome is not None,
                "outcome_blocked": (
                    bool(getattr(outcome, "blocked", False)) if outcome is not None else None
                ),
                "persisted_rows": len(frozen_persisted_stripped),
                "committed_rows": len(committed_rows),
                "active_rows": len(reopened_active),
                "full_rows": len(reopened_full),
                "inactive_rows": len(reopened_inactive),
                "active_row_ids_unique": len(active_row_ids) == len(set(active_row_ids)),
                "full_row_ids_unique": len(full_row_ids) == len(set(full_row_ids)),
                "active_uids_unique": len(active_uids) == len(set(active_uids)),
                "full_uids_unique": len(full_uids) == len(set(full_uids)),
                "current_turn_user_rows_in_active": len(user_rows_in_active),
                "current_turn_user_is_tail": current_turn_user_is_tail,
            }
            print("hcc_true_overflow_aux=" + json.dumps(telemetry, sort_keys=True), flush=True)

            self.assertFalse(
                raised_preflight_timeout,
                "gate:true_overflow_aux_no_preflight_timeout",
            )
            self.assertIsNotNone(outcome, "gate:true_overflow_aux_outcome_present")
            assert outcome is not None
            self.assertFalse(outcome.blocked, "gate:true_overflow_aux_outcome_not_blocked")
            self.assertEqual(preflight_calls, 1, "gate:true_overflow_aux_preflight_once")
            self.assertEqual(
                len(stock_candidates),
                0,
                "gate:true_overflow_stock_compress_zero",
            )
            self.assertEqual(
                len(aux_calls),
                1,
                "gate:true_overflow_aux_called_once",
            )
            self.assertEqual(
                aux_calls[0]["task"],
                "compression",
                "gate:true_overflow_aux_task_compression",
            )
            aux_flat = _flatten_rows(aux_calls[0]["messages"])
            self.assertIn("session_audit_note_00", aux_flat, "gate:true_overflow_aux_has_non_protected")
            for forbidden in (
                _REMOVABLE_SENTINEL,
                "AGENTS_ORIGINAL_RULE_MARKER",
                _PROTECTED_SPEC,
                _REVOCATION_TEXT,
                _FAILURE_EVIDENCE,
            ):
                self.assertNotIn(
                    forbidden,
                    aux_flat,
                    f"gate:true_overflow_aux_excludes_{forbidden}",
                )
            committed_flat = _flatten_rows(committed_rows)
            self.assertIn(
                "[HCC COMPACTED SUMMARY]",
                committed_flat,
                "gate:true_overflow_summary_marker_present",
            )
            self.assertNotIn(
                _REMOVABLE_SENTINEL,
                committed_flat,
                "gate:true_overflow_removable_excluded",
            )
            for required in (
                _PROTECTED_SPEC,
                _REVOCATION_TEXT,
                _FAILURE_EVIDENCE,
                _AGENTS_RULE,
                _USER_MESSAGE,
            ):
                self.assertIn(
                    required,
                    committed_flat,
                    f"gate:true_overflow_protected_kept_{required[:16]}",
                )
            self._assert_valid_tool_pairs(
                committed_rows,
                required_call_ids=_REQUIRED_TOOL_CALL_IDS,
            )
            self.assertEqual(
                persisted_history,
                frozen_persisted_with_ids,
                "gate:true_overflow_aux_conversation_history_unmutated",
            )
            self.assertGreaterEqual(
                len(reopened_full),
                len(frozen_persisted_stripped),
                "gate:true_overflow_aux_originals_count_preserved",
            )
            if include_compacted_strips_row_id:
                self._assert_originals_ordered_subsequence(
                    frozen_persisted_stripped,
                    reopened_full,
                    committed_rows,
                    gate_name="gate:true_overflow_aux_originals_byte_identical_ordered",
                )
            else:
                self._assert_originals_ordered_subsequence(
                    frozen_persisted_with_ids,
                    reopened_full,
                    committed_rows,
                    gate_name="gate:true_overflow_aux_originals_byte_identical_with_row_id_ordered",
                )
            self._assert_originals_ordered_subsequence(
                frozen_persisted_stripped,
                _strip_row_id(reopened_full_with_ids),
                committed_rows,
                gate_name="gate:true_overflow_aux_originals_with_row_ids_byte_identical_ordered",
            )
            self.assertEqual(
                len(reopened_active),
                len(committed_rows),
                "gate:true_overflow_aux_default_view_count_matches_committed",
            )
            self.assertEqual(
                _canonical_conversation_rows(reopened_active),
                _canonical_conversation_rows(committed_rows),
                "gate:true_overflow_aux_default_view_matches_committed",
            )
            self.assertEqual(
                len(active_row_ids),
                len(set(active_row_ids)),
                "gate:true_overflow_aux_active_row_ids_unique",
            )
            self.assertEqual(
                len(full_row_ids),
                len(set(full_row_ids)),
                "gate:true_overflow_aux_full_row_ids_unique",
            )
            self.assertEqual(
                len(active_uids),
                len(set(active_uids)),
                "gate:true_overflow_aux_active_uids_unique",
            )
            self.assertEqual(
                len(full_uids),
                len(set(full_uids)),
                "gate:true_overflow_aux_full_uids_unique",
            )
            self.assertEqual(
                len(user_rows_in_active),
                1,
                "gate:true_overflow_aux_current_turn_user_persisted_once",
            )
            self.assertTrue(
                current_turn_user_is_tail,
                "gate:true_overflow_aux_current_turn_user_is_tail",
            )

    def test_compiled_commit_persistence_identity_rule_on_bj_over_window(self) -> None:
        """Persistence identity gate: on automatic turn-start over-window compiled-commit path, rows keeping message_uid/_db_persisted/_row_id are byte-identical to input and modified rows carry none of those keys."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import context_engine as agent_context_engine
            from agent import turn_context as agent_turn_context
            from agent import turn_context_compaction as agent_turn_context_compaction

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "cf_compiled_commit_identity_session_1"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            captured_compress: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
            stock_compress_calls = 0
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                self.assertEqual(
                    eng.name,
                    "hermes-context-compiler",
                    "gate:compiled_commit_identity_compiler_loaded",
                )
                self.assertIsNotNone(eng._stock, "gate:compiled_commit_identity_stock_bound")

                protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
                protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
                preamble_turns = max(0, (protect_first - 5 + 1) // 2)
                tail_turns = max(12, protect_first + protect_last + 6)

                seed_rows = self._size_seed_history_for_automatic_trigger(
                    eng,
                    preamble_turns=preamble_turns,
                    tail_turns=tail_turns,
                )
                _persist_seed_history(db, session_id, seed_rows)
                persisted_history = db.get_messages_as_conversation(
                    session_id,
                    include_row_ids=True,
                )
                frozen_persisted_with_ids = copy.deepcopy(persisted_history)
                frozen_persisted_stripped = _strip_row_id(frozen_persisted_with_ids)
                turn_messages = copy.deepcopy(persisted_history) + [
                    {"role": "user", "content": _USER_MESSAGE}
                ]
                current_turn_user_idx = len(turn_messages) - 1

                _admit_agent_turn(agent, admission_ts=time.time())
                orig_compress = eng.compress
                orig_sig = inspect.signature(orig_compress)

                def _capture_compress(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
                    bound = orig_sig.bind(*args, **kwargs)
                    bound.apply_defaults()
                    in_msgs = bound.arguments.get("messages")
                    in_snap = copy.deepcopy(in_msgs) if isinstance(in_msgs, list) else []
                    res = orig_compress(*args, **kwargs)
                    out_snap = copy.deepcopy(res) if isinstance(res, list) else []
                    self.assertEqual(
                        in_msgs,
                        in_snap,
                        "gate:compiled_commit_identity_input_unmutated",
                    )
                    captured_compress.append((in_snap, out_snap))
                    return res

                _capture_compress.__signature__ = orig_sig  # type: ignore[attr-defined]
                _capture_compress.__wrapped__ = orig_compress  # type: ignore[attr-defined]

                with (
                    mock.patch.object(eng, "compress", new=_capture_compress),
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as stock_compress_spy,
                ):
                    outcome = agent_turn_context_compaction.run_turn_start_compaction(
                        agent,
                        messages=turn_messages,
                        system_message=_SYSTEM_PROMPT,
                        active_system_prompt=_SYSTEM_PROMPT,
                        conversation_history=persisted_history,
                        current_turn_user_idx=current_turn_user_idx,
                        user_message=_USER_MESSAGE,
                        effective_task_id="cf_compiled_commit_identity_task_1",
                    )
                    stock_compress_calls = stock_compress_spy.call_count

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

            self.assertEqual(
                stock_compress_calls,
                0,
                "gate:compiled_commit_identity_stock_skipped",
            )
            self.assertFalse(outcome.blocked, "gate:compiled_commit_identity_not_blocked")
            self.assertEqual(
                len(captured_compress),
                1,
                "gate:compiled_commit_identity_compress_called_once",
            )
            input_rows, returned_rows = captured_compress[0]
            self.assertTrue(returned_rows, "gate:compiled_commit_identity_returned_nonempty")

            identity_keys = ("message_uid", "_db_persisted", "_row_id")
            input_by_uid: dict[Any, dict[str, Any]] = {}
            input_canonical_set: set[str] = set()
            for row in input_rows:
                uid = row.get("message_uid")
                if uid is not None:
                    input_by_uid[uid] = row
                stripped = {k: v for k, v in row.items() if k not in identity_keys}
                input_canonical_set.add(
                    json.dumps(stripped, sort_keys=True, ensure_ascii=False, default=str)
                )
            self.assertGreater(
                len(input_by_uid),
                0,
                "gate:compiled_commit_identity_input_has_message_uid",
            )

            orig_verbose_rows = [
                r
                for r in input_rows
                if r.get("role") == "tool" and r.get("tool_call_id") == "call_verbose_ok"
            ]
            self.assertEqual(
                len(orig_verbose_rows),
                1,
                "gate:compiled_commit_identity_orig_verbose_present",
            )
            orig_verbose_uid = orig_verbose_rows[0].get("message_uid")
            orig_verbose_row_id = orig_verbose_rows[0].get("_row_id")
            self.assertIsNotNone(
                orig_verbose_uid,
                "gate:compiled_commit_identity_orig_verbose_has_uid",
            )

            modified_count = 0
            identity_kept_count = 0
            for out_row in returned_rows:
                has_identity = any(k in out_row for k in identity_keys)
                stripped_out = {k: v for k, v in out_row.items() if k not in identity_keys}
                out_canon = json.dumps(
                    stripped_out, sort_keys=True, ensure_ascii=False, default=str
                )
                is_modified = out_canon not in input_canonical_set
                if is_modified:
                    modified_count += 1
                    for key in identity_keys:
                        self.assertNotIn(
                            key,
                            out_row,
                            f"gate:compiled_commit_modified_row_stripped_{key}",
                        )
                if has_identity:
                    identity_kept_count += 1
                    self.assertIn(
                        "message_uid",
                        out_row,
                        "gate:compiled_commit_identity_row_has_message_uid",
                    )
                    uid = out_row["message_uid"]
                    self.assertIn(
                        uid,
                        input_by_uid,
                        "gate:compiled_commit_identity_uid_matches_input",
                    )
                    self.assertEqual(
                        out_row,
                        input_by_uid[uid],
                        "gate:compiled_commit_identity_row_byte_identical_to_input",
                    )

            self.assertGreaterEqual(
                modified_count,
                1,
                "gate:compiled_commit_at_least_one_modified_row",
            )
            self.assertGreaterEqual(
                identity_kept_count,
                1,
                "gate:compiled_commit_unchanged_rows_keep_identity",
            )
            out_verbose_rows = [
                r
                for r in returned_rows
                if r.get("role") == "tool" and r.get("tool_call_id") == "call_verbose_ok"
            ]
            self.assertEqual(
                len(out_verbose_rows),
                1,
                "gate:compiled_commit_verbose_row_present",
            )
            self.assertNotEqual(
                out_verbose_rows[0].get("content"),
                orig_verbose_rows[0].get("content"),
                "gate:compiled_commit_verbose_row_modified",
            )
            for key in identity_keys:
                self.assertNotIn(
                    key,
                    out_verbose_rows[0],
                    f"gate:compiled_commit_verbose_row_no_{key}",
                )

            reopened_db = hermes_state.SessionDB(db_path)
            try:
                reopened_active = reopened_db.get_messages_as_conversation(session_id)
                reopened_active_with_ids = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_row_ids=True,
                )
                reopened_full = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_compacted=True,
                )
            finally:
                reopened_db.close()

            self.assertEqual(
                _strip_row_id(reopened_full[: len(frozen_persisted_stripped)]),
                frozen_persisted_stripped,
                "gate:compiled_commit_db_originals_byte_identical",
            )
            active_verbose_rows = [
                r
                for r in reopened_active_with_ids
                if r.get("role") == "tool" and r.get("tool_call_id") == "call_verbose_ok"
            ]
            self.assertEqual(
                len(active_verbose_rows),
                1,
                "gate:compiled_commit_db_active_verbose_present",
            )
            self.assertNotEqual(
                active_verbose_rows[0].get("message_uid"),
                orig_verbose_uid,
                "gate:compiled_commit_db_modified_row_new_uid",
            )
            if orig_verbose_row_id is not None:
                self.assertNotEqual(
                    active_verbose_rows[0].get("_row_id"),
                    orig_verbose_row_id,
                    "gate:compiled_commit_db_modified_row_new_row_id",
                )
            active_uids = [
                r.get("message_uid")
                for r in reopened_active
                if r.get("message_uid") is not None
            ]
            self.assertEqual(
                len(active_uids),
                len(set(active_uids)),
                "gate:compiled_commit_db_active_uids_unique",
            )
            user_rows_in_active = [
                r
                for r in reopened_active
                if r.get("role") == "user" and r.get("content") == _USER_MESSAGE
            ]
            self.assertEqual(
                len(user_rows_in_active),
                1,
                "gate:compiled_commit_db_current_turn_user_once",
            )
            self.assertEqual(
                reopened_active[-1].get("content"),
                _USER_MESSAGE,
                "gate:compiled_commit_db_current_turn_user_tail",
            )

    def test_engine_compress_bypass_cooldown_commit_fallback_and_stock_signature(
        self,
    ) -> None:
        """Provider-overflow recovery: bypass_cooldown=True commits compiled rows with identity rule or falls back with compiled/identity-ruled input."""
        import engine as hcc_engine
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            _require_isolated_offline_host_env()
            from agent import turn_context as agent_turn_context

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            agent = _build_isolated_agent(
                self.hermes_home,
                self.work_cwd,
                session_id="cf_bypass_cooldown_unit_1",
            )
            eng = agent.context_compressor
            self.assertEqual(eng.name, "hermes-context-compiler")
            self.assertIsNotNone(eng._stock)
            effective_budget = min(eng.threshold_tokens, eng.context_length)

            protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
            protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
            preamble_turns = max(0, (protect_first - 5 + 1) // 2)
            tail_turns = max(12, protect_first + protect_last + 6)

            seed_rows = self._size_seed_history_for_in_window_trigger(
                eng,
                agent,
                agent_turn_context._preflight_request_tokens,
                preamble_turns=preamble_turns,
                tail_turns=tail_turns,
            )
            persisted_rows: list[dict[str, Any]] = []
            for idx, row in enumerate(seed_rows, start=1):
                item = copy.deepcopy(row)
                item["message_uid"] = f"cf_uid_{idx:04d}"
                item["_db_persisted"] = True
                item["_row_id"] = idx
                persisted_rows.append(item)
            turn_messages = persisted_rows + [{"role": "user", "content": _USER_MESSAGE}]
            frozen_turn = copy.deepcopy(turn_messages)

            raw_tokens, _ = selection.count_messages_tokens(turn_messages)
            self.assertGreater(raw_tokens, effective_budget)
            self.assertLessEqual(raw_tokens, eng.context_length)

            # Without bypass_cooldown: in-window still defers (returns same list, stock 0).
            with mock.patch.object(
                eng._stock,
                "compress",
                wraps=eng._stock.compress,
            ) as stock_defer_spy:
                deferred = eng.compress(
                    turn_messages,
                    current_tokens=eng.context_length,
                    force=False,
                )
                self.assertIs(deferred, turn_messages)
                self.assertEqual(stock_defer_spy.call_count, 0)

            # With bypass_cooldown=True: in-window shrinkable fit_changed commits compiled rows with identity rule.
            with mock.patch.object(
                eng._stock,
                "compress",
                wraps=eng._stock.compress,
            ) as stock_commit_spy:
                committed = eng.compress(
                    turn_messages,
                    current_tokens=raw_tokens,
                    force=False,
                    bypass_cooldown=True,
                )
                self.assertIsNot(committed, turn_messages)
                self.assertEqual(turn_messages, frozen_turn)
                self.assertEqual(stock_commit_spy.call_count, 0)

            committed_tokens, _ = selection.count_messages_tokens(committed)
            self.assertLess(committed_tokens, raw_tokens)
            identity_keys = ("message_uid", "_db_persisted", "_row_id")
            input_by_uid = {
                r["message_uid"]: r for r in frozen_turn if "message_uid" in r
            }
            for row in committed:
                if any(k in row for k in identity_keys):
                    self.assertIn("message_uid", row)
                    self.assertEqual(row, input_by_uid[row["message_uid"]])
            verbose_committed = [
                r
                for r in committed
                if r.get("role") == "tool" and r.get("tool_call_id") == "call_verbose_ok"
            ]
            self.assertEqual(len(verbose_committed), 1)
            for key in identity_keys:
                self.assertNotIn(key, verbose_committed[0])

            # Already-compiled rows (fit_unchanged) + bypass_cooldown=True -> summarizes non-protected oldest compiled rows via aux (stock 0), never calls stock.
            from agent import auxiliary_client as agent_auxiliary_client

            already_compiled: list[dict[str, Any]] = []
            for idx, row in enumerate(committed, start=100):
                item = copy.deepcopy(row)
                item["message_uid"] = f"cf_uid2_{idx:04d}"
                item["_db_persisted"] = True
                item["_row_id"] = idx
                already_compiled.append(item)
            frozen_already = copy.deepcopy(already_compiled)
            pre_second = selection.compile_for_budget(
                already_compiled,
                window=effective_budget,
                allow_restart_hint=False,
            )
            self.assertEqual(pre_second.status, "fit_unchanged")
            self.assertIsNotNone(pre_second.candidate)

            aux_calls_unchanged, stub_aux_unchanged = _make_aux_llm_stub(
                "X2補助要約: 既にコンパイル済みの非保護履歴を要約済み。"
            )
            with (
                mock.patch.object(
                    eng._stock,
                    "compress",
                    wraps=eng._stock.compress,
                ) as stock_unchanged_spy,
                mock.patch.object(
                    agent_auxiliary_client,
                    "call_llm",
                    side_effect=stub_aux_unchanged,
                ),
            ):
                res_unchanged = eng.compress(
                    already_compiled,
                    current_tokens=committed_tokens,
                    force=True,
                    bypass_cooldown=True,
                )
            self.assertEqual(stock_unchanged_spy.call_count, 0)
            self.assertEqual(len(aux_calls_unchanged), 1)
            self.assertEqual(aux_calls_unchanged[0]["task"], "compression")
            self.assertEqual(already_compiled, frozen_already)
            self.assertIsNot(res_unchanged, already_compiled)
            self.assertIn("[HCC COMPACTED SUMMARY]", _flatten_rows(res_unchanged))
            res_unchanged_tok, _ = selection.count_messages_tokens(res_unchanged)
            self.assertLess(res_unchanged_tok, committed_tokens)
            self._assert_persistence_identity_rule_applied(
                frozen_already,
                res_unchanged,
                gate_name="gate:x2_bypass_fallback_unchanged_identity_rule",
                require_modified=True,
            )

            # Modifiable rows (fit_changed) whose compiled + overhead > context_length + bypass_cooldown=True ->
            # summarizes non-protected oldest compiled rows via aux (stock 0), never forwards raw removable sentinel.
            pre_fit = selection.compile_for_budget(
                frozen_turn,
                window=effective_budget,
                allow_restart_hint=False,
            )
            self.assertEqual(pre_fit.status, "fit_changed")
            self.assertIsNotNone(pre_fit.rows)
            fit_fallback_overhead = eng.context_length - pre_fit.tokens + 1
            self.assertGreater(fit_fallback_overhead, 0)
            aux_calls_fit_fb, stub_aux_fit_fb = _make_aux_llm_stub(
                "X2オーバーヘッド要約: 非保護の古い履歴を要約済み。"
            )
            with (
                mock.patch.object(
                    eng._stock,
                    "compress",
                    wraps=eng._stock.compress,
                ) as stock_fit_fb_spy,
                mock.patch.object(
                    agent_auxiliary_client,
                    "call_llm",
                    side_effect=stub_aux_fit_fb,
                ),
            ):
                res_fit_fallback = eng.compress(
                    turn_messages,
                    current_tokens=raw_tokens + fit_fallback_overhead,
                    force=True,
                    bypass_cooldown=True,
                )
            self.assertEqual(stock_fit_fb_spy.call_count, 0)
            self.assertEqual(len(aux_calls_fit_fb), 1)
            self.assertEqual(aux_calls_fit_fb[0]["task"], "compression")
            aux_fb_flat = _flatten_rows(aux_calls_fit_fb[0]["messages"])
            self.assertNotIn(_REMOVABLE_SENTINEL, aux_fb_flat)
            self.assertNotIn("AGENTS_ORIGINAL_RULE_MARKER", aux_fb_flat)
            self.assertEqual(turn_messages, frozen_turn)
            self.assertIsNot(res_fit_fallback, turn_messages)
            self.assertIn("[HCC COMPACTED SUMMARY]", _flatten_rows(res_fit_fallback))
            res_fb_tok, _ = selection.count_messages_tokens(res_fit_fallback)
            self.assertLessEqual(res_fb_tok + fit_fallback_overhead, eng.context_length)
            self._assert_persistence_identity_rule_applied(
                frozen_turn,
                res_fit_fallback,
                gate_name="gate:x2_bypass_fallback_fit_changed_identity_rule",
                require_modified=True,
            )

    def test_aux_failure_over_window_cannot_fit_triggers_host_fail_closed_without_data_loss(
        self,
    ) -> None:
        """Item 4 host fail-closed gate: when aux fails and protected rows alone exceed budget, stock is never called, host stops via PreflightCompressionTimedOut, and SessionDB stays intact."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import context_engine as agent_context_engine
            from agent import turn_context as agent_turn_context
            from agent import turn_context_compaction as agent_turn_context_compaction

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "cj_aux_fail_cannot_fit_session_1"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                self.assertEqual(eng.name, "hermes-context-compiler")
                self.assertIsNotNone(eng._stock)

                # Build an unshrinkable history where protected head row alone exceeds context_length.
                huge_protected_block = (
                    f"{_PROTECTED_SPEC} mandatory auth invariant clause.\n"
                    * ((eng.context_length // 8) + 2000)
                )
                seed_rows = [
                    {
                        "role": "user",
                        "content": (
                            "実装と公開を許可。対象は src/auth/session.py。\n"
                            + huge_protected_block
                        ),
                    },
                    {"role": "assistant", "content": "方針を確認した。"},
                    {"role": "user", "content": _REVOCATION_TEXT},
                ]
                _persist_seed_history(db, session_id, seed_rows)
                persisted_history = db.get_messages_as_conversation(session_id)
                frozen_persisted = copy.deepcopy(persisted_history)
                turn_messages = copy.deepcopy(persisted_history) + [
                    {"role": "user", "content": _USER_MESSAGE}
                ]
                raw_tokens, _ = selection.count_messages_tokens(turn_messages)
                self.assertGreater(raw_tokens, eng.context_length)

                _admit_agent_turn(agent, admission_ts=time.time())
                aux_calls, fail_aux = _make_failing_aux_llm_stub()
                raised_timeout = False
                with (
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as stock_spy,
                    mock.patch.object(
                        agent_auxiliary_client,
                        "call_llm",
                        side_effect=fail_aux,
                    ),
                ):
                    try:
                        outcome = agent_turn_context_compaction.run_turn_start_compaction(
                            agent,
                            messages=turn_messages,
                            system_message=_SYSTEM_PROMPT,
                            active_system_prompt=_SYSTEM_PROMPT,
                            conversation_history=persisted_history,
                            current_turn_user_idx=len(turn_messages) - 1,
                            user_message=_USER_MESSAGE,
                            effective_task_id="cj_aux_fail_cannot_fit_task_1",
                        )
                    except agent_turn_context.PreflightCompressionTimedOut:
                        raised_timeout = True
                        outcome = None
                    stock_calls = stock_spy.call_count

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

            self.assertEqual(stock_calls, 0, "gate:aux_fail_cannot_fit_stock_zero")
            self.assertTrue(
                raised_timeout or (outcome is not None and bool(getattr(outcome, "blocked", False))),
                "gate:aux_fail_cannot_fit_explicit_stop",
            )
            self.assertIsNotNone(eng.last_compaction_error, "gate:aux_fail_error_recorded")

            reopened_db = hermes_state.SessionDB(db_path)
            try:
                reopened_active = reopened_db.get_messages_as_conversation(session_id)
                reopened_full = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_compacted=True,
                )
            finally:
                reopened_db.close()

            self.assertEqual(reopened_active, frozen_persisted, "gate:aux_fail_no_data_loss_active")
            self.assertEqual(reopened_full, frozen_persisted, "gate:aux_fail_no_data_loss_full")

    def _build_manual_in_window_seed_history(
        self,
        eng: Any,
        *,
        extra_tail_turns: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Build an in-window multi-turn conversation with removable noise, AGENTS, FAIL B, and non-protected middle turns."""
        protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
        protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
        middle_turns = max(16, protect_first + protect_last + 8)
        rows = _build_x1_seed_history(
            removable_repeats=25,
            preamble_turns=2,
            tail_turns=0,
            retained_turns=middle_turns,
            retained_words_per_turn=14,
        )
        for i in range(max(4, protect_last)):
            rows.append({"role": "user", "content": f"直近確認 {i:02d}: 調査継続。"})
            rows.append({"role": "assistant", "content": f"直近応答 {i:02d}: 確認中。"})
        if extra_tail_turns:
            rows.extend(copy.deepcopy(extra_tail_turns))
        return rows

    def test_manual_compress_now_within_window_focus_topic_and_compression_disabled(
        self,
    ) -> None:
        """Real agent.conversation_compression_manual.compress_now commits within window (with compression.enabled true and false), honors focus_topic, stock 0, aux only on non-protected rows, originals retrievable via include_compacted, tail intact."""
        import selection

        for comp_enabled in (True, False):
            with (
                self.subTest(compression_enabled=comp_enabled),
                mock.patch.dict(os.environ, self._isolated_env()),
            ):
                hermes_src = _require_isolated_offline_host_env()
                import hermes_state
                from agent import auxiliary_client as agent_auxiliary_client
                from agent import context_engine as agent_context_engine
                from agent import conversation_compression as agent_conv_comp
                from agent import conversation_compression_manual as agent_manual_comp

                _assert_hermes_module_identity(hermes_state, hermes_src)
                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _assert_hermes_module_identity(agent_context_engine, hermes_src)
                _assert_hermes_module_identity(agent_conv_comp, hermes_src)
                _assert_hermes_module_identity(agent_manual_comp, hermes_src)

                _write_config(
                    self.hermes_home,
                    (
                        "context:\n"
                        "  engine: hermes-context-compiler\n"
                        "memory:\n"
                        "  provider: ''\n"
                        "compression:\n"
                        f"  enabled: {'true' if comp_enabled else 'false'}\n"
                    ),
                    context_length=64000,
                )

                db_path = self.hermes_home / "state.db"
                session_id = f"ck_manual_compress_session_{comp_enabled}"
                db = hermes_state.SessionDB(db_path)
                db_closed = False
                compress_calls: list[dict[str, Any]] = []
                focus_marker = "auth_clock_skew_focus_77"
                tail_marker = "MANUAL_CURRENT_TAIL_MARKER_88"
                try:
                    db.create_session(session_id, "cli")
                    agent = _build_isolated_agent(
                        self.hermes_home,
                        self.work_cwd,
                        session_db=db,
                        session_id=session_id,
                    )
                    eng = agent.context_compressor
                    self.assertEqual(eng.name, "hermes-context-compiler")
                    self.assertIsNotNone(eng._stock)

                    seed_rows = self._build_manual_in_window_seed_history(
                        eng,
                        extra_tail_turns=[
                            {"role": "user", "content": f"{tail_marker}: 次に何をする？"},
                            {"role": "assistant", "content": "Bの時計固定テストを確認します。"},
                        ],
                    )
                    _persist_seed_history(db, session_id, seed_rows)
                    persisted_history = db.get_messages_as_conversation(
                        session_id,
                        include_row_ids=True,
                    )
                    frozen_persisted_stripped = _strip_row_id(copy.deepcopy(persisted_history))
                    raw_tokens, _ = selection.count_messages_tokens(persisted_history)
                    effective_budget = min(eng.threshold_tokens, eng.context_length)
                    self.assertLess(
                        raw_tokens,
                        effective_budget,
                        "gate:manual_precondition_within_window",
                    )

                    _admit_agent_turn(agent, admission_ts=time.time())
                    observe_compress = _make_signature_preserving_compress_observer(
                        eng.compress,
                        compress_calls,
                    )
                    aux_calls, stub_aux = _make_aux_llm_stub(
                        f"手動要約 ({focus_marker}): 認証セッションの中間記録を要約済み。"
                    )
                    manual_request = agent_manual_comp.parse_compress_args(focus_marker)
                    prev_session_id = agent.session_id

                    with (
                        mock.patch.object(eng, "compress", new=observe_compress),
                        mock.patch.object(
                            eng._stock,
                            "compress",
                            wraps=eng._stock.compress,
                        ) as stock_spy,
                        mock.patch.object(
                            agent_auxiliary_client,
                            "call_llm",
                            side_effect=stub_aux,
                        ),
                    ):
                        manual_result = _invoke_compress_now(
                            agent_manual_comp.compress_now,
                            agent=agent,
                            conversation_history=persisted_history,
                            request=manual_request,
                            task_id=session_id,
                        )
                        _apply_manual_compress_result(
                            agent=agent,
                            result=manual_result,
                            prev_session_id=prev_session_id,
                            conv_comp_mod=agent_conv_comp,
                        )
                        stock_calls = stock_spy.call_count

                    db.close()
                    db_closed = True
                finally:
                    if not db_closed:
                        db.close()

                self.assertEqual(stock_calls, 0, "gate:manual_stock_compress_zero")
                self.assertEqual(
                    manual_result.status,
                    "compressed",
                    "gate:manual_status_compressed",
                )
                self.assertIsInstance(
                    manual_result.after_messages,
                    list,
                    "gate:manual_after_messages_list",
                )
                self.assertEqual(len(compress_calls), 1, "gate:manual_engine_compress_once")
                self.assertTrue(compress_calls[0]["force"], "gate:manual_engine_compress_forced")
                self.assertTrue(
                    compress_calls[0]["returned_new_list"],
                    "gate:manual_returned_new_list",
                )
                self.assertEqual(len(aux_calls), 1, "gate:manual_aux_called_once")
                self.assertEqual(aux_calls[0]["task"], "compression", "gate:manual_aux_task")

                aux_flat = _flatten_rows(aux_calls[0]["messages"])
                self.assertIn(focus_marker, aux_flat, "gate:manual_focus_topic_in_aux_prompt")
                self.assertIn("session_audit_note_00", aux_flat, "gate:manual_aux_has_non_protected")
                for forbidden in (
                    _REMOVABLE_SENTINEL,
                    "AGENTS_ORIGINAL_RULE_MARKER",
                    _PROTECTED_SPEC,
                    _REVOCATION_TEXT,
                    _FAILURE_EVIDENCE,
                    tail_marker,
                ):
                    self.assertNotIn(
                        forbidden,
                        aux_flat,
                        f"gate:manual_aux_excludes_{forbidden}",
                    )

                reopened_db = hermes_state.SessionDB(db_path)
                try:
                    reopened_full = reopened_db.get_messages_as_conversation(
                        session_id,
                        include_compacted=True,
                    )
                finally:
                    reopened_db.close()

                effective_out = manual_result.after_messages
                out_tokens, _ = selection.count_messages_tokens(effective_out)
                self.assertLess(out_tokens, raw_tokens, "gate:manual_fewer_tokens")
                self.assertIn(
                    "[HCC COMPACTED SUMMARY]",
                    _flatten_rows(effective_out),
                    "gate:manual_summary_marker_present",
                )
                self.assertIn(tail_marker, _flatten_rows(effective_out), "gate:manual_tail_intact")
                self.assertEqual(
                    _canonical_conversation_rows(effective_out[-2:]),
                    _canonical_conversation_rows(frozen_persisted_stripped[-2:]),
                    "gate:manual_current_tail_rows_verbatim",
                )
                self.assertEqual(
                    _strip_row_id(reopened_full[: len(frozen_persisted_stripped)]),
                    frozen_persisted_stripped,
                    "gate:manual_originals_retrievable_via_include_compacted",
                )

    def test_manual_compress_now_here_n_keeps_verbatim_tail_and_passes_only_head(
        self,
    ) -> None:
        """Real compress_now with 'here 2' keeps the host's verbatim tail unmodified and passes only head to engine.compress."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import context_engine as agent_context_engine
            from agent import conversation_compression as agent_conv_comp
            from agent import conversation_compression_manual as agent_manual_comp

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_conv_comp, hermes_src)
            _assert_hermes_module_identity(agent_manual_comp, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: false\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "ck_manual_here_n_session_1"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            captured_engine_inputs: list[list[dict[str, Any]]] = []
            captured_engine_forces: list[bool] = []
            verbatim_tail_turns = [
                {"role": "user", "content": "VERBATIM_TAIL_TURN_1_USER: 直前ターン1の質問。"},
                {"role": "assistant", "content": "VERBATIM_TAIL_TURN_1_ASST: 直前ターン1の応答。"},
                {"role": "user", "content": "VERBATIM_TAIL_TURN_2_USER: 最終ターン2の質問。"},
                {"role": "assistant", "content": "VERBATIM_TAIL_TURN_2_ASST: 最終ターン2の応答。"},
            ]
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                seed_rows = self._build_manual_in_window_seed_history(
                    eng,
                    extra_tail_turns=verbatim_tail_turns,
                )
                _persist_seed_history(db, session_id, seed_rows)
                persisted_history = db.get_messages_as_conversation(
                    session_id,
                    include_row_ids=True,
                )
                frozen_persisted_stripped = _strip_row_id(copy.deepcopy(persisted_history))
                raw_tokens, _ = selection.count_messages_tokens(persisted_history)

                _admit_agent_turn(agent, admission_ts=time.time())

                orig_compress = eng.compress
                orig_sig = inspect.signature(orig_compress)

                def _capture_head_compress(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
                    bound = orig_sig.bind(*args, **kwargs)
                    bound.apply_defaults()
                    in_msgs = bound.arguments.get("messages")
                    captured_engine_inputs.append(copy.deepcopy(in_msgs))
                    captured_engine_forces.append(bool(bound.arguments.get("force", False)))
                    return orig_compress(*args, **kwargs)

                _capture_head_compress.__signature__ = orig_sig  # type: ignore[attr-defined]
                _capture_head_compress.__wrapped__ = orig_compress  # type: ignore[attr-defined]

                aux_calls, stub_aux = _make_aux_llm_stub(
                    "here N ヘッド要約: 先頭側の非保護中間記録を要約済み。"
                )
                manual_request = agent_manual_comp.parse_compress_args("here 2")
                prev_session_id = agent.session_id

                with (
                    mock.patch.object(eng, "compress", new=_capture_head_compress),
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as stock_spy,
                    mock.patch.object(
                        agent_auxiliary_client,
                        "call_llm",
                        side_effect=stub_aux,
                    ),
                ):
                    manual_result = _invoke_compress_now(
                        agent_manual_comp.compress_now,
                        agent=agent,
                        conversation_history=persisted_history,
                        request=manual_request,
                        task_id=session_id,
                    )
                    _apply_manual_compress_result(
                        agent=agent,
                        result=manual_result,
                        prev_session_id=prev_session_id,
                        conv_comp_mod=agent_conv_comp,
                    )
                    stock_calls = stock_spy.call_count

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

            self.assertEqual(stock_calls, 0, "gate:here_n_stock_compress_zero")
            self.assertEqual(
                manual_result.status,
                "compressed",
                "gate:here_n_status_compressed",
            )
            self.assertIsInstance(
                manual_result.after_messages,
                list,
                "gate:here_n_after_messages_list",
            )
            self.assertEqual(len(captured_engine_inputs), 1, "gate:here_n_engine_compress_once")
            self.assertTrue(captured_engine_forces[0], "gate:here_n_engine_compress_forced")
            self.assertEqual(len(aux_calls), 1, "gate:here_n_aux_called_once")

            head_received = captured_engine_inputs[0]
            self.assertLess(
                len(head_received),
                len(frozen_persisted_stripped),
                "gate:here_n_engine_received_only_head",
            )
            tail_split_len = len(frozen_persisted_stripped) - len(head_received)
            self.assertGreaterEqual(tail_split_len, 2, "gate:here_n_tail_at_least_two_rows")
            expected_verbatim_tail = frozen_persisted_stripped[len(head_received) :]

            head_flat = _flatten_rows(head_received)
            self.assertNotIn("VERBATIM_TAIL_TURN_2_USER", head_flat, "gate:here_n_tail_excluded_from_head_u2")
            self.assertNotIn("VERBATIM_TAIL_TURN_2_ASST", head_flat, "gate:here_n_tail_excluded_from_head_a2")
            aux_flat = _flatten_rows(aux_calls[0]["messages"])
            self.assertNotIn("VERBATIM_TAIL_TURN_2_USER", aux_flat, "gate:here_n_tail_excluded_from_aux")
            self.assertNotIn(_REMOVABLE_SENTINEL, aux_flat, "gate:here_n_aux_excludes_removable")
            self.assertNotIn("AGENTS_ORIGINAL_RULE_MARKER", aux_flat, "gate:here_n_aux_excludes_guidance")

            reopened_db = hermes_state.SessionDB(db_path)
            try:
                reopened_active = reopened_db.get_messages_as_conversation(session_id)
                reopened_full = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_compacted=True,
                )
            finally:
                reopened_db.close()

            effective_out = manual_result.after_messages
            out_tokens, _ = selection.count_messages_tokens(effective_out)
            self.assertLess(out_tokens, raw_tokens, "gate:here_n_fewer_tokens")
            self.assertIn("[HCC COMPACTED SUMMARY]", _flatten_rows(effective_out))
            self.assertEqual(
                _canonical_conversation_rows(effective_out[-tail_split_len:]),
                _canonical_conversation_rows(expected_verbatim_tail),
                "gate:here_n_verbatim_tail_preserved_in_output",
            )
            self.assertEqual(
                _canonical_conversation_rows(reopened_active[-tail_split_len:]),
                _canonical_conversation_rows(expected_verbatim_tail),
                "gate:here_n_verbatim_tail_preserved_in_db",
            )
            self._assert_originals_ordered_subsequence(
                frozen_persisted_stripped,
                _strip_row_id(reopened_full),
                manual_result.after_messages,
                gate_name="gate:here_n_originals_retrievable_via_include_compacted_ordered",
            )

    def test_manual_compress_now_aux_failure_mechanical_reduction_no_stock(self) -> None:
        """Real compress_now within window with aux RuntimeError falls back to mechanical reduction with stock 0 and preserves originals & tail."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import context_engine as agent_context_engine
            from agent import conversation_compression as agent_conv_comp
            from agent import conversation_compression_manual as agent_manual_comp

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_conv_comp, hermes_src)
            _assert_hermes_module_identity(agent_manual_comp, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: false\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "ck_manual_aux_fail_session_1"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            tail_marker = "MANUAL_AUX_FAIL_TAIL_99"
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                seed_rows = self._build_manual_in_window_seed_history(
                    eng,
                    extra_tail_turns=[
                        {"role": "user", "content": f"{tail_marker}: 次に何をする？"},
                        {"role": "assistant", "content": "Bの調査を進めます。"},
                    ],
                )
                _persist_seed_history(db, session_id, seed_rows)
                persisted_history = db.get_messages_as_conversation(
                    session_id,
                    include_row_ids=True,
                )
                frozen_persisted_stripped = _strip_row_id(copy.deepcopy(persisted_history))
                raw_tokens, _ = selection.count_messages_tokens(persisted_history)

                _admit_agent_turn(agent, admission_ts=time.time())
                aux_calls, fail_aux = _make_failing_aux_llm_stub()
                manual_request = agent_manual_comp.parse_compress_args("")
                prev_session_id = agent.session_id

                with (
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as stock_spy,
                    mock.patch.object(
                        agent_auxiliary_client,
                        "call_llm",
                        side_effect=fail_aux,
                    ),
                ):
                    manual_result = _invoke_compress_now(
                        agent_manual_comp.compress_now,
                        agent=agent,
                        conversation_history=persisted_history,
                        request=manual_request,
                        task_id=session_id,
                    )
                    _apply_manual_compress_result(
                        agent=agent,
                        result=manual_result,
                        prev_session_id=prev_session_id,
                        conv_comp_mod=agent_conv_comp,
                    )
                    stock_calls = stock_spy.call_count

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

            self.assertEqual(stock_calls, 0, "gate:manual_aux_fail_stock_zero")
            self.assertEqual(
                manual_result.status,
                "compressed",
                "gate:manual_aux_fail_status_compressed",
            )
            self.assertIsInstance(
                manual_result.after_messages,
                list,
                "gate:manual_aux_fail_after_messages_list",
            )
            self.assertEqual(len(aux_calls), 1, "gate:manual_aux_fail_aux_attempted_once")

            reopened_db = hermes_state.SessionDB(db_path)
            try:
                reopened_full = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_compacted=True,
                )
            finally:
                reopened_db.close()

            effective_out = manual_result.after_messages
            out_tokens, _ = selection.count_messages_tokens(effective_out)
            self.assertLess(out_tokens, raw_tokens, "gate:manual_aux_fail_mechanical_reduction")
            self.assertNotIn("[HCC COMPACTED SUMMARY]", _flatten_rows(effective_out))
            self.assertNotIn(_REMOVABLE_SENTINEL, _flatten_rows(effective_out))
            self.assertIn(tail_marker, _flatten_rows(effective_out))
            self.assertIn(_REVOCATION_TEXT, _flatten_rows(effective_out))
            self.assertIn(_FAILURE_EVIDENCE, _flatten_rows(effective_out))
            self.assertEqual(
                _strip_row_id(reopened_full[: len(frozen_persisted_stripped)]),
                frozen_persisted_stripped,
                "gate:manual_aux_fail_originals_retrievable",
            )

    def test_m3_x1_large_current_turn_fits_window_not_threshold(self) -> None:
        """Automatic over-window fallback with large current turn: overhead ~1.5k, current turn ~57k, window 64k, threshold 54.4k commits window-fitting aux result, proceeds through run_preflight_gate to stub provider call, and defers cleanly on next latched turn."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import context_engine as agent_context_engine
            from agent import turn_context as agent_turn_context
            from agent import turn_context_compaction as agent_turn_context_compaction
            from agent import turn_preflight_gate as agent_turn_preflight_gate

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)
            _assert_hermes_module_identity(agent_turn_preflight_gate, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "cm_m3_o1_large_turn_session_1"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                self.assertEqual(eng.name, "hermes-context-compiler")
                self.assertIsNotNone(eng._stock)

                protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
                protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
                preamble_turns = max(0, (protect_first - 5 + 1) // 2)
                tail_turns = max(12, protect_first + protect_last + 6)

                seed_rows = _build_x1_seed_history(
                    removable_repeats=200,
                    preamble_turns=preamble_turns,
                    tail_turns=tail_turns,
                    retained_turns=12,
                    retained_words_per_turn=150,
                    pad_user_rows=False,
                )
                _persist_seed_history(db, session_id, seed_rows)
                persisted_history = db.get_messages_as_conversation(session_id)
                frozen_persisted = copy.deepcopy(persisted_history)
                large_user_text = "DIAG_LARGE_PASTE " + ("paste_word " * 20700)
                expected_m3_getter_user_text = (
                    "DIAG_LARGE_PASTE " + ("paste_word " * 20699) + "paste_word"
                )
                turn_messages = copy.deepcopy(persisted_history) + [
                    {"role": "user", "content": large_user_text}
                ]
                frozen_turn_messages = copy.deepcopy(turn_messages)

                _admit_agent_turn(agent, admission_ts=time.time())
                active_system_prompt = agent._build_system_prompt(_SYSTEM_PROMPT)
                msg_tokens, _ = selection.count_messages_tokens(turn_messages)
                pre_request_tokens = agent_turn_context._preflight_request_tokens(
                    agent,
                    turn_messages,
                    active_system_prompt,
                )
                overhead_tokens = max(0, pre_request_tokens - msg_tokens)
                user_only_tokens, _ = selection.count_messages_tokens(
                    [{"role": "user", "content": large_user_text}]
                )
                m3_protected_user_floor = agent_turn_context._preflight_request_tokens(
                    agent,
                    [r for r in frozen_turn_messages if r.get("role") == "user"],
                    active_system_prompt,
                )
                self.assertGreater(
                    pre_request_tokens,
                    eng.context_length,
                    "gate:m3_o1_precondition_over_window",
                )
                self.assertGreater(
                    user_only_tokens + overhead_tokens,
                    eng.threshold_tokens,
                    "gate:m3_o1_precondition_current_turn_exceeds_threshold",
                )
                self.assertLessEqual(
                    user_only_tokens + overhead_tokens,
                    eng.context_length,
                    "gate:m3_o1_precondition_current_turn_fits_window",
                )
                self.assertGreater(
                    m3_protected_user_floor,
                    eng.threshold_tokens,
                    "gate:m3_o1_precondition_protected_user_floor_above_threshold",
                )
                self.assertLessEqual(
                    m3_protected_user_floor,
                    eng.context_length,
                    "gate:m3_o1_precondition_protected_user_floor_fits_window",
                )

                stub_summary_text = "M3 O1 要約: 非保護の中間記録を要約済み。"
                aux_calls, stub_aux = _make_aux_llm_stub(stub_summary_text)
                preflight_compress_calls: list[dict[str, Any]] = []
                observe_preflight_compress = _make_signature_preserving_compress_observer(
                    eng.compress,
                    preflight_compress_calls,
                )
                raised_timeout = False
                outcome: Any = None
                with (
                    mock.patch.object(eng, "compress", new=observe_preflight_compress),
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as stock_spy,
                    mock.patch.object(
                        agent_auxiliary_client,
                        "call_llm",
                        side_effect=stub_aux,
                    ),
                ):
                    try:
                        outcome = agent_turn_context_compaction.run_turn_start_compaction(
                            agent,
                            messages=turn_messages,
                            system_message=_SYSTEM_PROMPT,
                            active_system_prompt=active_system_prompt,
                            conversation_history=persisted_history,
                            current_turn_user_idx=len(turn_messages) - 1,
                            user_message=large_user_text,
                            effective_task_id="cm_m3_o1_task_1",
                        )
                    except agent_turn_context.PreflightCompressionTimedOut:
                        raised_timeout = True
                    stock_calls = stock_spy.call_count

                self.assertFalse(raised_timeout, "gate:m3_o1_no_hard_stop_timeout")
                self.assertIsNotNone(outcome, "gate:m3_o1_outcome_present")
                assert outcome is not None
                self.assertEqual(stock_calls, 0, "gate:m3_o1_stock_zero")
                passes_run = len(preflight_compress_calls)
                max_preflight_passes = max(
                    1,
                    int(getattr(agent, "max_compression_attempts", 3) or 3),
                )
                self.assertEqual(
                    len(aux_calls),
                    passes_run,
                    "gate:m3_o1_aux_calls_equal_host_passes",
                )
                self.assertLessEqual(
                    passes_run,
                    max_preflight_passes,
                    "gate:m3_o1_aux_calls_equal_host_passes",
                )
                summary_rows = [
                    r
                    for r in outcome.messages
                    if isinstance(r.get("content"), str)
                    and "[HCC COMPACTED SUMMARY]" in r["content"]
                ]
                self.assertEqual(
                    len(summary_rows),
                    1,
                    "gate:m3_o1_single_summary_row_from_stub_aux",
                )
                summary_row_text = str(summary_rows[0].get("content", ""))
                self.assertIn(
                    stub_summary_text,
                    summary_row_text,
                    "gate:m3_o1_single_summary_row_from_stub_aux",
                )
                self.assertEqual(
                    summary_row_text.count(stub_summary_text),
                    1,
                    "gate:m3_o1_single_summary_row_from_stub_aux",
                )
                self.assertEqual(
                    summary_row_text.count("[HCC COMPACTED SUMMARY]"),
                    1,
                    "gate:m3_o1_single_summary_row_from_stub_aux",
                )
                # Pinned host run_turn_start_compaction sets outcome.blocked=True after the
                # follow-up pass reports insufficient progress; blocked only suppresses further
                # proactive preflight passes (agent/turn_preflight.py L103-104).
                self.assertIs(
                    outcome.blocked,
                    True,
                    "gate:m3_o1_host_blocked_after_window_fit",
                )
                self.assertTrue(outcome.compressed, "gate:m3_o1_committed")
                self.assertIs(
                    eng.awaiting_real_usage_after_compression,
                    True,
                    "gate:m3_o1_latch_engaged",
                )

                post_sys = outcome.active_system_prompt or active_system_prompt
                post_request_tokens = agent_turn_context._preflight_request_tokens(
                    agent,
                    outcome.messages,
                    post_sys,
                )
                self.assertLessEqual(
                    post_request_tokens,
                    eng.context_length,
                    "gate:m3_o1_post_commit_fits_window",
                )
                self.assertGreaterEqual(
                    post_request_tokens,
                    eng.threshold_tokens,
                    "gate:m3_o1_post_commit_ge_threshold",
                )
                self.assertLess(
                    post_request_tokens,
                    pre_request_tokens,
                    "gate:m3_o1_post_commit_shorter_than_input",
                )
                self.assertEqual(
                    outcome.messages[-1].get("content"),
                    large_user_text,
                    "gate:m3_o1_current_turn_user_tail",
                )

                committed_outcome = copy.deepcopy(outcome.messages)
                commit_active, commit_full, commit_inactive = _read_session_db_views(
                    db, session_id
                )
                commit_raw = copy.deepcopy(db.get_messages(session_id, include_compacted=True))
                frozen_commit_active = copy.deepcopy(commit_active)

                # Prove through pinned run_preflight_gate + request assembly that the turn
                # proceeds to the provider call even with outcome.blocked=True and post >= threshold.
                gate_compress_calls: list[dict[str, Any]] = []
                observe_gate_compress = _make_signature_preserving_compress_observer(
                    eng.compress,
                    gate_compress_calls,
                )
                agent._request_pressure_anchored = False
                with (
                    mock.patch.object(eng, "compress", new=observe_gate_compress),
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as gate_stock_spy,
                    mock.patch.object(
                        agent_auxiliary_client,
                        "call_llm",
                        side_effect=stub_aux,
                    ),
                ):
                    verdict = agent_turn_preflight_gate.run_preflight_gate(
                        agent,
                        request_pressure_tokens=post_request_tokens,
                        _moa_prepared_request=None,
                        pending_moa_prepared_request=None,
                        messages=outcome.messages,
                        system_message=_SYSTEM_PROMPT,
                        user_message=large_user_text,
                        active_system_prompt=post_sys,
                        conversation_history=outcome.conversation_history,
                        api_call_count=1,
                        compression_attempts=0,
                        max_compression_attempts=3,
                        effective_task_id="cm_m3_o1_preflight_gate",
                        final_response=None,
                        failed=False,
                        _turn_exit_reason=None,
                        _compression_timeout_exhausted=False,
                        _preflight_compression_blocked=outcome.blocked,
                        _provider_overflow_recovery_pending=False,
                        _last_preflight_pressure=None,
                    )
                    gate_stock_calls = gate_stock_spy.call_count

                self.assertEqual(
                    verdict.action,
                    "fallthrough",
                    "gate:m3_o1_preflight_gate_proceeds_to_provider",
                )
                self.assertFalse(verdict.failed, "gate:m3_o1_preflight_gate_not_failed")
                self.assertIsNone(verdict.result, "gate:m3_o1_preflight_gate_no_abort_result")
                self.assertEqual(
                    verdict.compression_attempts,
                    0,
                    "gate:m3_o1_preflight_gate_no_recompaction",
                )
                self.assertEqual(len(gate_compress_calls), 0, "gate:m3_o1_gate_compress_zero")
                self.assertEqual(gate_stock_calls, 0, "gate:m3_o1_gate_stock_zero")

                transport = _SyntheticChatCompletionsTransport()
                wire_api, _, _ = _assemble_and_capture_chat_messages(
                    agent,
                    verdict.messages,
                    current_turn_user_idx=len(verdict.messages) - 1,
                    active_system_prompt=verdict.active_system_prompt or post_sys,
                    transport=transport,
                    api_request_id="cm_m3_o1_req_1",
                    effective_task_id="cm_m3_o1_task_1",
                    turn_id="cm_m3_o1_turn_1",
                )
                self.assertEqual(
                    len(transport.captured_messages),
                    1,
                    "gate:m3_o1_reached_provider_transport",
                )
                # Pinned host request assembly/payload build strips trailing whitespace from
                # user message wire content; compare full equality against the independent
                # final-word-without-trailing-space expectation.
                self.assertEqual(
                    wire_api[-1].get("content"),
                    expected_m3_getter_user_text,
                    "gate:m3_o1_wire_carries_current_turn",
                )

                # Next turn while latch is still set defers cleanly, with no re-compaction loop.
                next_user = "次の確認事項は？"
                turn2 = copy.deepcopy(outcome.messages) + [
                    {"role": "assistant", "content": "了解しました。"},
                    {"role": "user", "content": next_user},
                ]
                _admit_agent_turn(agent, admission_ts=time.time())
                turn2_compress_calls: list[dict[str, Any]] = []
                observe_t2 = _make_signature_preserving_compress_observer(
                    eng.compress,
                    turn2_compress_calls,
                )
                with (
                    mock.patch.object(eng, "compress", new=observe_t2),
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as t2_stock_spy,
                    mock.patch.object(
                        agent_auxiliary_client,
                        "call_llm",
                        side_effect=stub_aux,
                    ),
                ):
                    outcome2 = agent_turn_context_compaction.run_turn_start_compaction(
                        agent,
                        messages=turn2,
                        system_message=_SYSTEM_PROMPT,
                        active_system_prompt=post_sys,
                        conversation_history=outcome.conversation_history,
                        current_turn_user_idx=len(turn2) - 1,
                        user_message=next_user,
                        effective_task_id="cm_m3_o1_task_2",
                    )
                    t2_stock_calls = t2_stock_spy.call_count

                self.assertEqual(
                    len(turn2_compress_calls),
                    0,
                    "gate:m3_o1_next_turn_latched_defers_no_loop",
                )
                self.assertEqual(t2_stock_calls, 0, "gate:m3_o1_next_turn_stock_zero")
                self.assertIs(
                    outcome2.compressed,
                    False,
                    "gate:m3_o1_next_turn_not_compressed",
                )
                self.assertIs(
                    eng.awaiting_real_usage_after_compression,
                    True,
                    "gate:m3_o1_next_turn_latch_retained",
                )

                next_turn_active, next_turn_full, next_turn_inactive = _read_session_db_views(
                    db, session_id
                )
                next_turn_raw = copy.deepcopy(db.get_messages(session_id, include_compacted=True))

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

            reopened_active, reopened_full, reopened_inactive = _reopen_session_db_views(
                hermes_state, db_path, session_id
            )
            reopened_raw = _reopen_session_db_raw_messages(hermes_state, db_path, session_id)

            m3_reopen_status = _classify_originals_by_content(
                frozen_persisted,
                reopened_active=reopened_active,
                reopened_full=reopened_full,
                reopened_inactive=reopened_inactive,
            )
            self._emit_originals_diagnostics(
                "hcc_diag_m3",
                "cm_m3_o1_originals_diagnostics",
                frozen_persisted,
                sampled_views={
                    "at_commit": (commit_active, commit_full, commit_inactive),
                    "at_next_turn": (next_turn_active, next_turn_full, next_turn_inactive),
                    "at_reopen": (reopened_active, reopened_full, reopened_inactive),
                },
                extra={"protected_user_floor_tokens": m3_protected_user_floor},
            )
            self.assertEqual(
                m3_reopen_status["row_class_counts"]["missing"],
                0,
                "gate:m3_o1_originals_zero_missing",
            )
            self.assertEqual(
                m3_reopen_status["changed_uid_idx"],
                [],
                "gate:m3_o1_originals_no_uid_mutation",
            )
            m3_expected_events = self._freeze_committed_compaction_events(
                frozen_persisted,
                committed_outcome=committed_outcome,
                commit_active=frozen_commit_active,
                expected_summary_text=stub_summary_text,
                expected_current_turn_user_content=large_user_text,
                expected_getter_user_content=expected_m3_getter_user_text,
                gate_prefix="m3_o1",
            )
            self._assert_sampled_db_states_preserve_originals_and_events(
                frozen_persisted,
                sampled_states=[
                    ("commit", commit_active, commit_full, commit_raw),
                    ("next_turn", next_turn_active, next_turn_full, next_turn_raw),
                    ("reopen", reopened_active, reopened_full, reopened_raw),
                ],
                expected_events=m3_expected_events,
                gate_prefix="m3_o1",
            )

    def test_m3_x1_protected_user_floor_exceeds_window_safe_stop_control(self) -> None:
        """Explicit D1 safe-stop control: when protected user rows + large current turn + overhead exceed context_length, pinned host raises PreflightCompressionTimedOut with zero stock calls, zero dispatch/commit, unchanged frozen input, and intact DB across reopen."""
        home_m3_floor = self.root / "hermes_home_m3_o1_user_floor_safe_stop"
        with mock.patch.dict(os.environ, self._isolated_env(home_m3_floor)):
            home_m3_floor.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_m3_floor)
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import turn_context as agent_turn_context
            from agent import turn_context_compaction as agent_turn_context_compaction

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)
            _write_config(
                home_m3_floor,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            mf_db_path = home_m3_floor / "state.db"
            mf_sid = "cm_m3_o1_user_floor_1"
            mf_db = hermes_state.SessionDB(mf_db_path)
            mf_compress_calls: list[dict[str, Any]] = []
            mf_outcome: Any = None
            try:
                mf_db.create_session(mf_sid, "cli")
                mf_agent = _build_isolated_agent(
                    home_m3_floor,
                    self.work_cwd,
                    session_db=mf_db,
                    session_id=mf_sid,
                )
                mf_eng = mf_agent.context_compressor
                self.assertEqual(
                    mf_eng.name,
                    "hermes-context-compiler",
                    "gate:m3_o1_floor_compiler_loaded",
                )
                self.assertGreaterEqual(
                    mf_eng.context_length,
                    64000,
                    "gate:m3_o1_floor_context_length_ge_64000",
                )
                pf = int(getattr(mf_eng, "protect_first_n", 3) or 3)
                pl = int(getattr(mf_eng, "protect_last_n", 6) or 6)
                mf_seed = _build_x1_seed_history(
                    removable_repeats=200,
                    preamble_turns=max(0, (pf - 5 + 1) // 2),
                    tail_turns=max(12, pf + pl + 6),
                    retained_turns=12,
                    retained_words_per_turn=150,
                    pad_user_rows=True,
                )
                _persist_seed_history(mf_db, mf_sid, mf_seed)
                mf_persisted = mf_db.get_messages_as_conversation(mf_sid)
                mf_frozen = copy.deepcopy(mf_persisted)
                mf_large_user = "DIAG_LARGE_PASTE " + ("paste_word " * 20700)
                mf_turn = copy.deepcopy(mf_persisted) + [{"role": "user", "content": mf_large_user}]
                mf_frozen_turn = copy.deepcopy(mf_turn)
                _admit_agent_turn(mf_agent, admission_ts=time.time())
                mf_sys = mf_agent._build_system_prompt(_SYSTEM_PROMPT)
                mf_user_floor = agent_turn_context._preflight_request_tokens(
                    mf_agent,
                    [r for r in mf_frozen_turn if r.get("role") == "user"],
                    mf_sys,
                )
                self.assertGreater(
                    mf_user_floor,
                    mf_eng.context_length,
                    "gate:m3_o1_floor_exceeds_window",
                )
                _, mf_stub_aux = _make_aux_llm_stub("M3 O1 floor summary.")
                mf_observe_compress = _make_compress_observer(mf_eng.compress, mf_compress_calls)
                mf_transport = _SyntheticChatCompletionsTransport()
                mf_dispatch_spy = mock.Mock(wraps=_assemble_and_capture_chat_messages)
                with contextlib.ExitStack() as stack:
                    stack.enter_context(mock.patch.object(mf_eng, "compress", new=mf_observe_compress))
                    mf_stock_spy = stack.enter_context(
                        mock.patch.object(mf_eng._stock, "compress", wraps=mf_eng._stock.compress)
                    )
                    mf_select_spy = stack.enter_context(
                        mock.patch.object(mf_eng, "select_context", wraps=mf_eng.select_context)
                    )
                    stack.enter_context(
                        mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=mf_stub_aux)
                    )
                    mf_client_spies: list[Any] = []
                    mf_client = getattr(mf_agent, "client", None)
                    mf_chat_completions = getattr(getattr(mf_client, "chat", None), "completions", None)
                    if mf_chat_completions is not None and callable(
                        getattr(mf_chat_completions, "create", None)
                    ):
                        mf_client_spies.append(
                            stack.enter_context(
                                mock.patch.object(
                                    mf_chat_completions,
                                    "create",
                                    wraps=mf_chat_completions.create,
                                )
                            )
                        )
                    mf_responses = getattr(mf_client, "responses", None)
                    if mf_responses is not None and callable(getattr(mf_responses, "create", None)):
                        mf_client_spies.append(
                            stack.enter_context(
                                mock.patch.object(
                                    mf_responses,
                                    "create",
                                    wraps=mf_responses.create,
                                )
                            )
                        )
                    with self.assertRaises(agent_turn_context.PreflightCompressionTimedOut) as stop_ctx:
                        mf_outcome = agent_turn_context_compaction.run_turn_start_compaction(
                            mf_agent,
                            messages=mf_turn,
                            system_message=_SYSTEM_PROMPT,
                            active_system_prompt=mf_sys,
                            conversation_history=mf_persisted,
                            current_turn_user_idx=len(mf_turn) - 1,
                            user_message=mf_large_user,
                            effective_task_id="cm_m3_o1_floor_task_1",
                        )
                        mf_dispatch_spy(
                            mf_agent,
                            mf_outcome.messages,
                            current_turn_user_idx=len(mf_outcome.messages) - 1,
                            active_system_prompt=mf_outcome.active_system_prompt or mf_sys,
                            transport=mf_transport,
                            api_request_id="cm_m3_o1_floor_req_1",
                            effective_task_id="cm_m3_o1_floor_task_1",
                            turn_id="cm_m3_o1_floor_turn_1",
                        )
                    mf_stock_calls = mf_stock_spy.call_count
                    mf_select_calls = mf_select_spy.call_count
                    mf_client_calls = sum(s.call_count for s in mf_client_spies)
                mf_commit_active, mf_commit_full, mf_commit_inactive = _read_session_db_views(
                    mf_db, mf_sid
                )
            finally:
                mf_db.close()

            mf_reopened_active, mf_reopened_full, mf_reopened_inactive = _reopen_session_db_views(
                hermes_state, mf_db_path, mf_sid
            )
            self.assertIsInstance(
                stop_ctx.exception,
                agent_turn_context.PreflightCompressionTimedOut,
                "gate:m3_o1_floor_specific_timeout_stop",
            )
            self.assertIsNone(mf_outcome, "gate:m3_o1_floor_no_dispatch_outcome")
            self.assertEqual(mf_dispatch_spy.call_count, 0, "gate:m3_o1_floor_dispatch_spy_zero")
            self.assertEqual(len(mf_transport.captured_messages), 0, "gate:m3_o1_floor_transport_zero")
            self.assertEqual(mf_select_calls, 0, "gate:m3_o1_floor_select_context_zero")
            self.assertEqual(mf_client_calls, 0, "gate:m3_o1_floor_client_dispatch_zero")
            self.assertEqual(mf_stock_calls, 0, "gate:m3_o1_floor_stock_zero")
            self.assertEqual(mf_eng.compression_count, 0, "gate:m3_o1_floor_compression_count_zero")
            self.assertGreaterEqual(len(mf_compress_calls), 1, "gate:m3_o1_floor_compiler_invoked")
            self.assertTrue(
                all(not c["returned_new_list"] for c in mf_compress_calls),
                "gate:m3_o1_floor_compiler_returned_input_unchanged",
            )
            self.assertEqual(mf_agent.session_id, mf_sid, "gate:m3_o1_floor_session_id_unchanged")
            self.assertEqual(mf_turn, mf_frozen_turn, "gate:m3_o1_floor_frozen_turn_input_intact")
            self.assertEqual(
                mf_persisted,
                mf_frozen,
                "gate:m3_o1_floor_frozen_persisted_input_intact",
            )
            self.assertEqual(mf_commit_active, mf_frozen, "gate:m3_o1_floor_no_commit_active")
            self.assertEqual(mf_commit_full, mf_frozen, "gate:m3_o1_floor_no_commit_full")
            self.assertEqual(mf_commit_inactive, mf_frozen, "gate:m3_o1_floor_no_commit_inactive")
            self.assertEqual(mf_reopened_active, mf_frozen, "gate:m3_o1_floor_reopen_active_exact")
            self.assertEqual(mf_reopened_full, mf_frozen, "gate:m3_o1_floor_reopen_full_exact")
            self.assertEqual(
                mf_reopened_inactive,
                mf_frozen,
                "gate:m3_o1_floor_reopen_inactive_exact",
            )

    def test_m3_x1_direct_commit_between_threshold_and_window(self) -> None:
        """Compiled rows between threshold and window try aux first (landing < threshold when aux works); with failing aux, window-fitting compiled rows commit, host marks blocked=True, turn proceeds through run_preflight_gate to provider call, and next latched turn defers cleanly."""
        import selection

        for aux_fail in (False, True):
            case_label = "aux_fail" if aux_fail else "aux_ok"
            # Per-subtest HERMES_HOME pattern (source:
            # tests/test_manual_real_session.py::test_real_session_compress_now_empty_here_2_and_focus_topic):
            # hermes_state.SessionDB only opens a profile's state.db.
            variant_hermes_home = self.root / f"hermes_home_{case_label}"
            with (
                self.subTest(case=case_label),
                mock.patch.dict(os.environ, self._isolated_env(variant_hermes_home)),
            ):
                variant_hermes_home.mkdir(mode=0o700, exist_ok=True)
                _install_candidate_plugin(variant_hermes_home)
                hermes_src = _require_isolated_offline_host_env()
                import hermes_state
                from agent import auxiliary_client as agent_auxiliary_client
                from agent import context_engine as agent_context_engine
                from agent import turn_context as agent_turn_context
                from agent import turn_context_compaction as agent_turn_context_compaction
                from agent import turn_preflight_gate as agent_turn_preflight_gate

                _assert_hermes_module_identity(hermes_state, hermes_src)
                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _assert_hermes_module_identity(agent_context_engine, hermes_src)
                _assert_hermes_module_identity(agent_turn_context, hermes_src)
                _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)
                _assert_hermes_module_identity(agent_turn_preflight_gate, hermes_src)

                _write_config(
                    variant_hermes_home,
                    (
                        "context:\n"
                        "  engine: hermes-context-compiler\n"
                        "memory:\n"
                        "  provider: ''\n"
                        "compression:\n"
                        "  enabled: true\n"
                    ),
                    context_length=64000,
                )

                db_path = variant_hermes_home / "state.db"
                session_id = f"cm_m3_n2_between_{case_label}_1"
                db = hermes_state.SessionDB(db_path)
                db_closed = False
                try:
                    db.create_session(session_id, "cli")
                    agent = _build_isolated_agent(
                        variant_hermes_home,
                        self.work_cwd,
                        session_db=db,
                        session_id=session_id,
                    )
                    eng = agent.context_compressor
                    self.assertEqual(eng.name, "hermes-context-compiler")
                    self.assertIsNotNone(eng._stock)

                    effective_budget = min(eng.threshold_tokens, eng.context_length)
                    ctx = eng.context_length
                    protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
                    protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
                    preamble_turns = max(0, (protect_first - 5 + 1) // 2)
                    tail_turns = max(12, protect_first + protect_last + 6)

                    seed_rows = _build_x1_seed_history(
                        removable_repeats=1800,
                        preamble_turns=preamble_turns,
                        tail_turns=tail_turns,
                        retained_turns=12,
                        retained_words_per_turn=150,
                    )
                    _persist_seed_history(db, session_id, seed_rows)
                    persisted_history = db.get_messages_as_conversation(session_id)
                    frozen_persisted = copy.deepcopy(persisted_history)
                    turn_messages = copy.deepcopy(persisted_history) + [
                        {"role": "user", "content": _USER_MESSAGE}
                    ]

                    _admit_agent_turn(agent, admission_ts=time.time())
                    msg_tokens, _ = selection.count_messages_tokens(turn_messages)
                    pre_compile = selection.compile_for_budget(
                        turn_messages,
                        window=effective_budget,
                        allow_restart_hint=False,
                    )
                    self.assertEqual(
                        pre_compile.status,
                        "fit_changed",
                        f"gate:m3_n2_{case_label}_precondition_fit_changed",
                    )
                    self.assertIsNotNone(pre_compile.rows)
                    assert pre_compile.rows is not None

                    # Calibrate synthetic system overhead so compiled + overhead lands strictly
                    # between threshold_tokens and context_length while overhead < threshold_tokens.
                    lo = ctx - pre_compile.tokens - 3000
                    hi = ctx - pre_compile.tokens - 500

                    def _measure_overhead(blocks: int) -> tuple[str, str, int]:
                        sm = _build_synthetic_overhead_system_prompt(_SYSTEM_PROMPT, blocks)
                        active = agent._build_system_prompt(sm)
                        ovh = (
                            agent_turn_context._preflight_request_tokens(
                                agent,
                                turn_messages,
                                active,
                            )
                            - msg_tokens
                        )
                        return sm, active, ovh

                    _, _, o10 = _measure_overhead(10)
                    _, _, o110 = _measure_overhead(110)
                    per_block = max(1.0, (o110 - o10) / 100.0)
                    target_ovh = (lo + hi) // 2
                    blocks = max(1, int(10 + (target_ovh - o10) / per_block))
                    system_message, active_system_prompt, overhead = _measure_overhead(blocks)
                    for _ in range(12):
                        if lo <= overhead <= hi:
                            break
                        blocks = max(1, int(blocks + (target_ovh - overhead) / per_block))
                        system_message, active_system_prompt, overhead = _measure_overhead(blocks)

                    self.assertTrue(
                        lo <= overhead <= hi,
                        f"gate:m3_n2_{case_label}_overhead_calibrated ({overhead} not in [{lo}, {hi}])",
                    )
                    self.assertLess(
                        overhead,
                        effective_budget,
                        f"gate:m3_n2_{case_label}_overhead_below_threshold",
                    )
                    self.assertGreaterEqual(
                        pre_compile.tokens + overhead,
                        effective_budget,
                        f"gate:m3_n2_{case_label}_compiled_plus_ovh_ge_threshold",
                    )
                    self.assertLessEqual(
                        pre_compile.tokens + overhead,
                        ctx,
                        f"gate:m3_n2_{case_label}_compiled_plus_ovh_le_window",
                    )
                    pre_request_tokens = agent_turn_context._preflight_request_tokens(
                        agent,
                        turn_messages,
                        active_system_prompt,
                    )
                    self.assertGreater(
                        pre_request_tokens,
                        ctx,
                        f"gate:m3_n2_{case_label}_raw_request_over_window",
                    )

                    if aux_fail:
                        aux_calls, stub_aux = _make_failing_aux_llm_stub(
                            RuntimeError("m3 n2 synthetic aux failure")
                        )
                    else:
                        aux_calls, stub_aux = _make_aux_llm_stub(
                            "M3 N2 補助要約: 非保護の中間履歴を要約済み。"
                        )

                    raised_timeout = False
                    outcome: Any = None
                    with (
                        mock.patch.object(
                            eng._stock,
                            "compress",
                            wraps=eng._stock.compress,
                        ) as stock_spy,
                        mock.patch.object(
                            agent_auxiliary_client,
                            "call_llm",
                            side_effect=stub_aux,
                        ),
                    ):
                        try:
                            outcome = agent_turn_context_compaction.run_turn_start_compaction(
                                agent,
                                messages=turn_messages,
                                system_message=system_message,
                                active_system_prompt=active_system_prompt,
                                conversation_history=persisted_history,
                                current_turn_user_idx=len(turn_messages) - 1,
                                user_message=_USER_MESSAGE,
                                effective_task_id=f"cm_m3_n2_{case_label}_task_1",
                            )
                        except agent_turn_context.PreflightCompressionTimedOut:
                            raised_timeout = True
                        stock_calls = stock_spy.call_count

                    self.assertFalse(raised_timeout, f"gate:m3_n2_{case_label}_no_timeout")
                    self.assertIsNotNone(outcome, f"gate:m3_n2_{case_label}_outcome_present")
                    assert outcome is not None
                    self.assertEqual(stock_calls, 0, f"gate:m3_n2_{case_label}_stock_zero")
                    self.assertEqual(len(aux_calls), 1, f"gate:m3_n2_{case_label}_aux_tried_once")
                    self.assertTrue(outcome.compressed, f"gate:m3_n2_{case_label}_committed")
                    self.assertIs(
                        eng.awaiting_real_usage_after_compression,
                        True,
                        f"gate:m3_n2_{case_label}_latch_engaged",
                    )

                    post_sys = outcome.active_system_prompt or active_system_prompt
                    post_request_tokens = agent_turn_context._preflight_request_tokens(
                        agent,
                        outcome.messages,
                        post_sys,
                    )
                    self.assertLessEqual(
                        post_request_tokens,
                        ctx,
                        f"gate:m3_n2_{case_label}_post_commit_fits_window",
                    )
                    self.assertLess(
                        post_request_tokens,
                        pre_request_tokens,
                        f"gate:m3_n2_{case_label}_post_commit_shorter",
                    )
                    self.assertNotIn(
                        _REMOVABLE_SENTINEL,
                        _flatten_rows(outcome.messages),
                        f"gate:m3_n2_{case_label}_removable_trimmed",
                    )

                    if not aux_fail:
                        self.assertLess(
                            post_request_tokens,
                            eng.threshold_tokens,
                            "gate:m3_n2_aux_ok_lands_below_threshold",
                        )
                        self.assertFalse(
                            outcome.blocked,
                            "gate:m3_n2_aux_ok_not_blocked",
                        )
                        self.assertIn(
                            "[HCC COMPACTED SUMMARY]",
                            _flatten_rows(outcome.messages),
                            "gate:m3_n2_aux_ok_summary_present",
                        )
                    else:
                        self.assertGreaterEqual(
                            post_request_tokens,
                            eng.threshold_tokens,
                            "gate:m3_n2_aux_fail_between_threshold_and_window",
                        )
                        self.assertTrue(
                            outcome.blocked,
                            "gate:m3_n2_aux_fail_host_marks_blocked",
                        )
                        self.assertNotIn(
                            "[HCC COMPACTED SUMMARY]",
                            _flatten_rows(outcome.messages),
                            "gate:m3_n2_aux_fail_compiled_rows_no_summary",
                        )
                        self.assertEqual(
                            len(outcome.messages),
                            len(pre_compile.rows),
                            "gate:m3_n2_aux_fail_commits_compiled_rows_no_mechanical_drop",
                        )

                    # Prove through pinned run_preflight_gate + request assembly that the
                    # turn proceeds to the provider call.
                    gate_compress_calls: list[dict[str, Any]] = []
                    observe_gate = _make_signature_preserving_compress_observer(
                        eng.compress,
                        gate_compress_calls,
                    )
                    agent._request_pressure_anchored = False
                    with (
                        mock.patch.object(eng, "compress", new=observe_gate),
                        mock.patch.object(
                            eng._stock,
                            "compress",
                            wraps=eng._stock.compress,
                        ) as gate_stock_spy,
                        mock.patch.object(
                            agent_auxiliary_client,
                            "call_llm",
                            side_effect=stub_aux,
                        ),
                    ):
                        verdict = agent_turn_preflight_gate.run_preflight_gate(
                            agent,
                            request_pressure_tokens=post_request_tokens,
                            _moa_prepared_request=None,
                            pending_moa_prepared_request=None,
                            messages=outcome.messages,
                            system_message=system_message,
                            user_message=_USER_MESSAGE,
                            active_system_prompt=post_sys,
                            conversation_history=outcome.conversation_history,
                            api_call_count=1,
                            compression_attempts=0,
                            max_compression_attempts=3,
                            effective_task_id=f"cm_m3_n2_{case_label}_gate",
                            final_response=None,
                            failed=False,
                            _turn_exit_reason=None,
                            _compression_timeout_exhausted=False,
                            _preflight_compression_blocked=outcome.blocked,
                            _provider_overflow_recovery_pending=False,
                            _last_preflight_pressure=None,
                        )
                        gate_stock_calls = gate_stock_spy.call_count

                    self.assertEqual(
                        verdict.action,
                        "fallthrough",
                        f"gate:m3_n2_{case_label}_preflight_gate_proceeds_to_provider",
                    )
                    self.assertFalse(
                        verdict.failed,
                        f"gate:m3_n2_{case_label}_preflight_gate_not_failed",
                    )
                    self.assertEqual(
                        verdict.compression_attempts,
                        0,
                        f"gate:m3_n2_{case_label}_preflight_gate_no_recompaction",
                    )
                    self.assertEqual(
                        len(gate_compress_calls),
                        0,
                        f"gate:m3_n2_{case_label}_gate_compress_zero",
                    )
                    self.assertEqual(
                        gate_stock_calls,
                        0,
                        f"gate:m3_n2_{case_label}_gate_stock_zero",
                    )

                    transport = _SyntheticChatCompletionsTransport()
                    _assemble_and_capture_chat_messages(
                        agent,
                        verdict.messages,
                        current_turn_user_idx=len(verdict.messages) - 1,
                        active_system_prompt=verdict.active_system_prompt or post_sys,
                        transport=transport,
                        api_request_id=f"cm_m3_n2_{case_label}_req_1",
                        effective_task_id=f"cm_m3_n2_{case_label}_task_1",
                        turn_id=f"cm_m3_n2_{case_label}_turn_1",
                    )
                    self.assertEqual(
                        len(transport.captured_messages),
                        1,
                        f"gate:m3_n2_{case_label}_reached_provider_transport",
                    )

                    # Next turn while latched defers cleanly, with no re-compaction loop.
                    next_user = "M3_N2_NEXT_TURN " + ("followup_pad " * 4000)
                    turn2 = copy.deepcopy(outcome.messages) + [
                        {"role": "assistant", "content": "了解しました。"},
                        {"role": "user", "content": next_user},
                    ]
                    _admit_agent_turn(agent, admission_ts=time.time())
                    turn2_est = agent_turn_context._preflight_request_tokens(
                        agent,
                        turn2,
                        post_sys,
                    )
                    self.assertGreaterEqual(
                        turn2_est,
                        eng.threshold_tokens,
                        f"gate:m3_n2_{case_label}_next_turn_ge_threshold",
                    )
                    turn2_compress_calls: list[dict[str, Any]] = []
                    observe_t2 = _make_signature_preserving_compress_observer(
                        eng.compress,
                        turn2_compress_calls,
                    )
                    with (
                        mock.patch.object(eng, "compress", new=observe_t2),
                        mock.patch.object(
                            eng._stock,
                            "compress",
                            wraps=eng._stock.compress,
                        ) as t2_stock_spy,
                        mock.patch.object(
                            agent_auxiliary_client,
                            "call_llm",
                            side_effect=stub_aux,
                        ),
                    ):
                        outcome2 = agent_turn_context_compaction.run_turn_start_compaction(
                            agent,
                            messages=turn2,
                            system_message=system_message,
                            active_system_prompt=post_sys,
                            conversation_history=outcome.conversation_history,
                            current_turn_user_idx=len(turn2) - 1,
                            user_message=next_user,
                            effective_task_id=f"cm_m3_n2_{case_label}_task_2",
                        )
                        t2_stock_calls = t2_stock_spy.call_count

                    self.assertEqual(
                        len(turn2_compress_calls),
                        0,
                        f"gate:m3_n2_{case_label}_next_turn_latched_defers",
                    )
                    self.assertEqual(t2_stock_calls, 0, f"gate:m3_n2_{case_label}_next_turn_stock_zero")
                    self.assertIs(
                        outcome2.compressed,
                        False,
                        f"gate:m3_n2_{case_label}_next_turn_not_compressed",
                    )
                    self.assertIs(
                        eng.awaiting_real_usage_after_compression,
                        True,
                        f"gate:m3_n2_{case_label}_next_turn_latch_retained",
                    )

                    db.close()
                    db_closed = True
                finally:
                    if not db_closed:
                        db.close()

                reopened_db = hermes_state.SessionDB(db_path)
                try:
                    reopened_full = reopened_db.get_messages_as_conversation(
                        session_id,
                        include_compacted=True,
                    )
                finally:
                    reopened_db.close()
                self.assertEqual(
                    reopened_full[: len(frozen_persisted)],
                    frozen_persisted,
                    f"gate:m3_n2_{case_label}_originals_retrievable",
                )

    def test_cm_r1_x2_reasoning_host_rough_progress_through_recover_from_overflow(
        self,
    ) -> None:
        """Provider-overflow (bypass_cooldown=True) progress check must measure host-rough tokens so reasoning-heavy transcripts with >=10% engine cut but <5% host cut fall through to aux instead of compression_exhausted; plain ~12.6% cut still takes direct commit with aux 0."""
        import selection

        cases = (
            ("reasoning_ratio_2p2_cut_10p7pct", 20000, 135, 85, True),
            ("plain_cut_12p6pct_control", 50000, 400, 0, False),
        )
        for case_label, target_tokens, removable_repeats, reasoning_words, expect_aux in cases:
            # Per-subtest HERMES_HOME pattern (source:
            # tests/test_manual_real_session.py::test_real_session_compress_now_empty_here_2_and_focus_topic):
            # hermes_state.SessionDB only opens a profile's state.db.
            variant_hermes_home = self.root / f"hermes_home_{case_label}"
            with (
                self.subTest(case=case_label),
                mock.patch.dict(os.environ, self._isolated_env(variant_hermes_home)),
            ):
                variant_hermes_home.mkdir(mode=0o700, exist_ok=True)
                _install_candidate_plugin(variant_hermes_home)
                hermes_src = _require_isolated_offline_host_env()
                import hermes_state
                from agent import auxiliary_client as agent_auxiliary_client
                from agent import context_engine as agent_context_engine
                from agent import error_classifier as agent_error_classifier
                from agent import model_metadata as agent_model_metadata
                from agent import turn_context as agent_turn_context
                from agent import turn_overflow as agent_turn_overflow
                from agent import turn_retry_state as agent_turn_retry_state

                _assert_hermes_module_identity(hermes_state, hermes_src)
                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _assert_hermes_module_identity(agent_context_engine, hermes_src)
                _assert_hermes_module_identity(agent_error_classifier, hermes_src)
                _assert_hermes_module_identity(agent_model_metadata, hermes_src)
                _assert_hermes_module_identity(agent_turn_context, hermes_src)
                _assert_hermes_module_identity(agent_turn_overflow, hermes_src)
                _assert_hermes_module_identity(agent_turn_retry_state, hermes_src)

                _write_config(
                    variant_hermes_home,
                    (
                        "context:\n"
                        "  engine: hermes-context-compiler\n"
                        "memory:\n"
                        "  provider: ''\n"
                        "compression:\n"
                        "  enabled: true\n"
                    ),
                    context_length=64000,
                )

                db_path = variant_hermes_home / "state.db"
                session_id = f"cm_r1_x2_{case_label}_1"
                db = hermes_state.SessionDB(db_path)
                db_closed = False
                try:
                    db.create_session(session_id, "cli")
                    agent = _build_isolated_agent(
                        variant_hermes_home,
                        self.work_cwd,
                        session_db=db,
                        session_id=session_id,
                    )
                    eng = agent.context_compressor
                    self.assertEqual(eng.name, "hermes-context-compiler")
                    self.assertIsNotNone(eng._stock)

                    effective_budget = min(eng.threshold_tokens, eng.context_length)
                    protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
                    protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
                    preamble_turns = max(0, (protect_first - 5 + 1) // 2)
                    tail_turns = max(12, protect_first + protect_last + 6)
                    user_row = {"role": "user", "content": _USER_MESSAGE}

                    def _build(words: int) -> list[dict[str, Any]]:
                        return _build_x1_seed_history(
                            removable_repeats=removable_repeats,
                            preamble_turns=preamble_turns,
                            tail_turns=tail_turns,
                            retained_turns=24,
                            retained_words_per_turn=words,
                        )

                    t_lo = selection.count_messages_tokens(_build(10) + [user_row])[0]
                    t_hi = selection.count_messages_tokens(_build(110) + [user_row])[0]
                    per_word = max(0.001, (t_hi - t_lo) / 100.0)
                    words = max(1, int(round(10 + (target_tokens - t_lo) / per_word)))
                    seed_rows = _build(words)

                    reasoning_rows = 0
                    if reasoning_words:
                        for idx, row in enumerate(seed_rows):
                            if row.get("role") == "assistant" and not row.get("tool_calls"):
                                row["reasoning_content"] = (
                                    f"推論メモ {idx:03d}: "
                                    + ("reasoning_step_word " * reasoning_words)
                                )
                                reasoning_rows += 1

                    append_params = inspect.signature(db.append_message).parameters
                    for row in seed_rows:
                        role = str(row["role"])
                        content = str(row.get("content", ""))
                        extra: dict[str, Any] = {}
                        if "reasoning_content" in row and "reasoning_content" in append_params:
                            extra["reasoning_content"] = row["reasoning_content"]
                        if role == "tool":
                            db.append_message(
                                session_id,
                                role,
                                content,
                                tool_name=row.get("name"),
                                tool_call_id=row.get("tool_call_id"),
                                **extra,
                            )
                        elif role == "assistant" and row.get("tool_calls"):
                            db.append_message(
                                session_id,
                                role,
                                content,
                                tool_calls=row["tool_calls"],
                                **extra,
                            )
                        else:
                            db.append_message(session_id, role, content, **extra)

                    persisted_history = db.get_messages_as_conversation(session_id)
                    self.assertEqual(
                        len(persisted_history),
                        len(seed_rows),
                        f"gate:cm_r1_{case_label}_db_roundtrip_count",
                    )
                    if reasoning_words:
                        persisted_reasoning = sum(
                            1 for r in persisted_history if r.get("reasoning_content")
                        )
                        if persisted_reasoning < reasoning_rows:
                            for live, src in zip(persisted_history, seed_rows):
                                if "reasoning_content" in src and not live.get("reasoning_content"):
                                    live["reasoning_content"] = src["reasoning_content"]

                    frozen_persisted_stripped = _strip_row_id(copy.deepcopy(persisted_history))
                    turn_messages = copy.deepcopy(persisted_history) + [dict(user_row)]
                    rows_before = len(turn_messages)
                    raw_tokens_before, _ = selection.count_messages_tokens(turn_messages)
                    host_tokens_before = agent_model_metadata.estimate_messages_tokens_rough(
                        turn_messages
                    )

                    _admit_agent_turn(agent, admission_ts=time.time())
                    approx_tokens_before = agent_turn_context._preflight_request_tokens(
                        agent,
                        turn_messages,
                        _SYSTEM_PROMPT,
                    )
                    self.assertLessEqual(
                        approx_tokens_before,
                        eng.context_length,
                        f"gate:cm_r1_{case_label}_approx_within_window",
                    )

                    precompile = selection.compile_for_budget(
                        turn_messages,
                        window=effective_budget,
                        allow_restart_hint=False,
                    )
                    self.assertEqual(
                        precompile.status,
                        "fit_changed",
                        f"gate:cm_r1_{case_label}_precompile_fit_changed",
                    )
                    self.assertIsNotNone(precompile.rows)
                    assert precompile.rows is not None
                    self.assertEqual(
                        len(precompile.rows),
                        rows_before,
                        f"gate:cm_r1_{case_label}_precompile_same_row_count",
                    )
                    host_compiled = agent_model_metadata.estimate_messages_tokens_rough(
                        precompile.rows
                    )
                    self.assertLessEqual(
                        precompile.tokens * 100,
                        raw_tokens_before * 90,
                        f"gate:cm_r1_{case_label}_precondition_engine_cut_ge_10pct",
                    )
                    if expect_aux:
                        self.assertGreaterEqual(
                            host_compiled * 100,
                            host_tokens_before * 95,
                            "gate:cm_r1_precondition_host_cut_lt_5pct",
                        )
                    else:
                        self.assertLessEqual(
                            host_compiled * 100,
                            host_tokens_before * 90,
                            "gate:cm_r1_control_precondition_host_cut_ge_10pct",
                        )

                    transport = _SyntheticChatCompletionsTransport()
                    _, assembled, _ = _assemble_and_capture_chat_messages(
                        agent,
                        turn_messages,
                        current_turn_user_idx=len(turn_messages) - 1,
                        active_system_prompt=_SYSTEM_PROMPT,
                        transport=transport,
                        api_request_id=f"cm_r1_{case_label}_req_1",
                        effective_task_id=f"cm_r1_{case_label}_task_1",
                        turn_id=f"cm_r1_{case_label}_turn_1",
                    )
                    api_messages = copy.deepcopy(assembled.api_messages)

                    error_msg = (
                        f"This model's maximum context length is {eng.context_length} tokens. "
                        f"However, your messages resulted in {eng.context_length + 4096} tokens."
                    )
                    api_error = _SyntheticOverflowError(error_msg, status_code=400)
                    classified, used_host_classifier = _classify_overflow_error(
                        agent_error_classifier,
                        api_error,
                        status_code=400,
                    )
                    self.assertTrue(
                        used_host_classifier,
                        f"gate:cm_r1_{case_label}_used_host_classifier",
                    )
                    retry_state = _construct_turn_retry_state(agent_turn_retry_state)

                    pos_args, kw_args = self._bind_recover_from_overflow_args(
                        agent_turn_overflow.recover_from_overflow,
                        {
                            "agent": agent,
                            "api_error": api_error,
                            "classified": classified,
                            "_retry": retry_state,
                            "retry": retry_state,
                            "status_code": 400,
                            "error_msg": error_msg,
                            "wrapped_output_cap_budget": None,
                            "messages": turn_messages,
                            "api_messages": api_messages,
                            "system_message": _SYSTEM_PROMPT,
                            "active_system_prompt": _SYSTEM_PROMPT,
                            "conversation_history": persisted_history,
                            "approx_tokens": approx_tokens_before,
                            "compression_attempts": 0,
                            "max_compression_attempts": 3,
                            "api_call_count": 1,
                            "effective_task_id": f"cm_r1_{case_label}_task_1",
                        },
                        gate_prefix=f"cm_r1_{case_label}",
                    )
                    if "wrapped_output_cap_budget" in kw_args:
                        kw_args["wrapped_output_cap_budget"] = None

                    aux_calls, stub_aux = _make_aux_llm_stub(
                        "CM-R1 X2補助要約: 推論付き非保護履歴を要約済み。"
                    )
                    with (
                        mock.patch.object(
                            eng._stock,
                            "compress",
                            wraps=eng._stock.compress,
                        ) as stock_compress_spy,
                        mock.patch.object(
                            agent_auxiliary_client,
                            "call_llm",
                            side_effect=stub_aux,
                        ),
                    ):
                        verdict = agent_turn_overflow.recover_from_overflow(*pos_args, **kw_args)
                        stock_compress_calls = stock_compress_spy.call_count

                    db.close()
                    db_closed = True
                finally:
                    if not db_closed:
                        db.close()

                verdict_action = getattr(verdict, "action", None)
                verdict_messages = getattr(verdict, "messages", None)
                verdict_result = getattr(verdict, "result", None)
                result_has_failure_text = False
                if isinstance(verdict_result, str):
                    result_has_failure_text = bool(verdict_result.strip())
                elif isinstance(verdict_result, dict):
                    for key in ("final_response", "error", "message", "content"):
                        val = verdict_result.get(key)
                        if isinstance(val, str) and val.strip():
                            result_has_failure_text = True
                            break
                elif verdict_result is not None:
                    for key in ("final_response", "error", "message", "content"):
                        val = getattr(verdict_result, key, None)
                        if isinstance(val, str) and val.strip():
                            result_has_failure_text = True
                            break

                self.assertEqual(
                    stock_compress_calls,
                    0,
                    f"gate:cm_r1_{case_label}_stock_zero",
                )
                self.assertNotEqual(
                    verdict_action,
                    "return",
                    "gate:x2_verdict_action_not_return",
                )
                self.assertFalse(
                    result_has_failure_text,
                    "gate:x2_verdict_result_no_failure_text",
                )
                self.assertIsInstance(verdict_messages, list)
                assert isinstance(verdict_messages, list)
                host_tokens_after = agent_model_metadata.estimate_messages_tokens_rough(
                    verdict_messages
                )
                conversation_shrank_host = bool(
                    len(verdict_messages) < rows_before
                    or (host_tokens_after > 0 and host_tokens_after < host_tokens_before * 0.95)
                )
                self.assertTrue(
                    conversation_shrank_host,
                    "gate:x2_conversation_shrank",
                )
                if expect_aux:
                    self.assertEqual(len(aux_calls), 1, "gate:cm_r1_aux_called_once")
                    self.assertIn(
                        "[HCC COMPACTED SUMMARY]",
                        _flatten_rows(verdict_messages),
                        "gate:cm_r1_summary_marker_present",
                    )
                else:
                    self.assertEqual(len(aux_calls), 0, "gate:cm_r1_control_direct_commit_aux_zero")
                    self.assertEqual(
                        len(verdict_messages),
                        rows_before,
                        "gate:cm_r1_control_direct_commit_same_rows",
                    )

                reopened_db = hermes_state.SessionDB(db_path)
                try:
                    reopened_active = reopened_db.get_messages_as_conversation(session_id)
                    reopened_full = reopened_db.get_messages_as_conversation(
                        session_id,
                        include_compacted=True,
                    )
                finally:
                    reopened_db.close()

                self.assertEqual(
                    _canonical_conversation_rows(reopened_active),
                    _canonical_conversation_rows(verdict_messages),
                    f"gate:cm_r1_{case_label}_db_active_matches_committed",
                )
                self.assertEqual(
                    _strip_row_id(reopened_full[: len(frozen_persisted_stripped)]),
                    frozen_persisted_stripped,
                    f"gate:cm_r1_{case_label}_originals_retrievable",
                )

    def test_cm_n1_stale_real_prompt_tokens_cleared_on_commit_no_spurious_preflight(
        self,
    ) -> None:
        """Real reading 60,000 -> commit -> usage-less response -> last_real_prompt_tokens is 0 and pinned run_preflight_gate runs NO pre-API compaction pass."""
        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import context_engine as agent_context_engine
            from agent import conversation_loop as agent_conversation_loop
            from agent import turn_context as agent_turn_context
            from agent import turn_context_compaction as agent_turn_context_compaction
            from agent import turn_preflight_gate as agent_turn_preflight_gate

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_conversation_loop, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)
            _assert_hermes_module_identity(agent_turn_preflight_gate, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "cm_n1_stale_real_after_commit_1"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                self.assertEqual(eng.name, "hermes-context-compiler")
                self.assertIsNotNone(eng._stock)

                protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
                protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
                preamble_turns = max(0, (protect_first - 5 + 1) // 2)
                tail_turns = max(12, protect_first + protect_last + 6)

                seed_rows = self._size_seed_history_for_automatic_trigger(
                    eng,
                    preamble_turns=preamble_turns,
                    tail_turns=tail_turns,
                )
                _persist_seed_history(db, session_id, seed_rows)
                persisted_history = db.get_messages_as_conversation(session_id)
                turn1 = copy.deepcopy(persisted_history) + [
                    {"role": "user", "content": _USER_MESSAGE}
                ]

                # Pre-compaction real reading 60,000 (>= threshold 54,400).
                eng.update_from_response(
                    {"prompt_tokens": 60000, "completion_tokens": 100, "total_tokens": 60100}
                )
                self.assertEqual(
                    eng.last_real_prompt_tokens,
                    60000,
                    "gate:cm_n1_precondition_real_60000",
                )

                aux_calls, stub_aux = _make_aux_llm_stub("CM-N1 補助要約。")
                _admit_agent_turn(agent, admission_ts=time.time())
                with mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux):
                    out1 = agent_turn_context_compaction.run_turn_start_compaction(
                        agent,
                        messages=turn1,
                        system_message=_SYSTEM_PROMPT,
                        active_system_prompt=_SYSTEM_PROMPT,
                        conversation_history=persisted_history,
                        current_turn_user_idx=len(turn1) - 1,
                        user_message=_USER_MESSAGE,
                        effective_task_id="cm_n1_t1",
                    )

                self.assertTrue(out1.compressed, "gate:cm_n1_turn1_committed")
                self.assertEqual(
                    eng.last_real_prompt_tokens,
                    0,
                    "gate:cm_n1_zeroed_after_commit_session_end",
                )

                # Usage-less response clears latch; last_real_prompt_tokens must stay 0.
                if bool(getattr(eng, "awaiting_real_usage_after_compression", False)):
                    eng.update_from_response({})
                self.assertEqual(
                    eng.last_real_prompt_tokens,
                    0,
                    "gate:cm_n1_stays_zero_after_usage_less_response",
                )

                sys_prompt = out1.active_system_prompt or _SYSTEM_PROMPT
                rough = agent_turn_context._preflight_request_tokens(
                    agent,
                    out1.messages,
                    sys_prompt,
                )
                self.assertLess(rough, eng.threshold_tokens, "gate:cm_n1_post_commit_rough_below_threshold")
                floored = agent_conversation_loop._pressure_with_real_floor(eng, rough)
                self.assertEqual(
                    floored,
                    rough,
                    "gate:cm_n1_pressure_floor_not_inflated_by_stale_60000",
                )

                gate_compress_calls: list[dict[str, Any]] = []
                observe_compress = _make_signature_preserving_compress_observer(
                    eng.compress,
                    gate_compress_calls,
                )
                _admit_agent_turn(agent, admission_ts=time.time())
                agent._request_pressure_anchored = False
                before_rows = out1.messages
                with (
                    mock.patch.object(eng, "compress", new=observe_compress),
                    mock.patch.object(
                        eng._stock,
                        "compress",
                        wraps=eng._stock.compress,
                    ) as gate_stock_spy,
                    mock.patch.object(
                        agent_auxiliary_client,
                        "call_llm",
                        side_effect=stub_aux,
                    ),
                ):
                    verdict = agent_turn_preflight_gate.run_preflight_gate(
                        agent,
                        request_pressure_tokens=floored,
                        _moa_prepared_request=None,
                        pending_moa_prepared_request=None,
                        messages=before_rows,
                        system_message=_SYSTEM_PROMPT,
                        user_message=_USER_MESSAGE,
                        active_system_prompt=sys_prompt,
                        conversation_history=out1.conversation_history,
                        api_call_count=1,
                        compression_attempts=0,
                        max_compression_attempts=3,
                        effective_task_id="cm_n1_midturn",
                        final_response=None,
                        failed=False,
                        _turn_exit_reason=None,
                        _compression_timeout_exhausted=False,
                        _preflight_compression_blocked=False,
                        _provider_overflow_recovery_pending=False,
                        _last_preflight_pressure=None,
                    )
                    gate_stock_calls = gate_stock_spy.call_count

                self.assertEqual(
                    verdict.action,
                    "fallthrough",
                    "gate:cm_n1_preflight_gate_no_compaction_action",
                )
                self.assertEqual(
                    verdict.compression_attempts,
                    0,
                    "gate:cm_n1_preflight_gate_zero_attempts",
                )
                self.assertEqual(
                    len(gate_compress_calls),
                    0,
                    "gate:cm_n1_preflight_gate_compress_zero",
                )
                self.assertEqual(gate_stock_calls, 0, "gate:cm_n1_preflight_gate_stock_zero")
                self.assertIs(verdict.messages, before_rows, "gate:cm_n1_messages_untouched")

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

    @staticmethod
    def _persist_and_reattach_opaque_rows(
        db: Any,
        session_id: str,
        rows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Persist synthetic rows into SessionDB and reattach live in-memory provider replay fields."""
        import selection

        for row in rows:
            role = str(row["role"])
            raw_content = row.get("content", "")
            plain_content = (
                raw_content
                if isinstance(raw_content, str)
                else selection._extract_plain_text(row)
            )
            if role == "tool":
                db.append_message(
                    session_id,
                    role,
                    plain_content,
                    tool_name=row.get("name"),
                    tool_call_id=row.get("tool_call_id"),
                )
            elif role == "assistant" and row.get("tool_calls"):
                db.append_message(
                    session_id,
                    role,
                    plain_content,
                    tool_calls=row["tool_calls"],
                )
            else:
                db.append_message(session_id, role, plain_content)

        persisted = db.get_messages_as_conversation(session_id, include_row_ids=True)
        live_rows = copy.deepcopy(persisted)
        for live_row, src_row in zip(live_rows, rows):
            if isinstance(src_row.get("content"), list):
                live_row["content"] = copy.deepcopy(src_row["content"])
            for key in (
                "codex_reasoning_items",
                "reasoning_details",
                "encrypted_content",
                "anthropic_content_blocks",
            ):
                if key in src_row:
                    live_row[key] = copy.deepcopy(src_row[key])
        return live_rows

    @staticmethod
    def _build_anthropic_signed_thinking_session(
        *,
        bulky_words: int,
        include_current_chain: bool,
    ) -> list[dict[str, Any]]:
        """Build a >=40-row Anthropic signed-thinking session with thinking+signature, redacted_thinking, and tool pairs."""
        rows: list[dict[str, Any]] = []
        for i in range(18):
            rows.append(
                {
                    "role": "user",
                    "content": f"ANTHROPIC_OLD_USER_{i:02d}: review module note {i:02d}.",
                }
            )
            if 2 <= i <= 13:
                text_body = (
                    f"ANTHROPIC_OLD_ASST_{i:02d} 理由: 設計案の比較記録 "
                    + (f"anthropic_turn_{i:02d}_detail " * bulky_words)
                )
            else:
                text_body = (
                    f"ANTHROPIC_OLD_ASST_{i:02d}: neutral status update "
                    + (f"anthropic_neutral_{i:02d}_detail " * max(8, bulky_words // 10))
                )
            parts: list[dict[str, Any]] = [
                {
                    "type": "thinking",
                    "thinking": f"ANTHROPIC_OLD_THINKING_TEXT_{i:02d} internal deliberation.",
                    "signature": f"sig_opaque_old_turn_{i:02d}_payload",
                },
            ]
            if i % 3 == 0:
                parts.append(
                    {
                        "type": "redacted_thinking",
                        "data": f"redacted_opaque_old_turn_{i:02d}_payload",
                    }
                )
            parts.append({"type": "text", "text": text_body})
            asst_row: dict[str, Any] = {"role": "assistant", "content": parts}
            if i in (3, 6, 9, 12, 15, 17):
                call_id = f"toolu_old_{i:02d}"
                target_path = "src/service.py" if i == 3 else f"src/mod_{i:02d}.py"
                asst_row["tool_calls"] = [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": target_path}),
                        },
                    }
                ]
                rows.append(asst_row)
                rows.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": "read_file",
                        "content": f"FILE {target_path} exit=0\nCURRENT_SERVICE_OK\n",
                    }
                )
            else:
                rows.append(asst_row)

        rows.append(
            {
                "role": "user",
                "content": "ANTHROPIC_CURRENT_TURN_USER: finalize the current check.",
            }
        )
        if include_current_chain:
            rows.extend(
                [
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": "Current turn step 1 deliberation.",
                                "signature": "sig_opaque_current_turn_step_1",
                            },
                            {
                                "type": "redacted_thinking",
                                "data": "redacted_opaque_current_turn_step_1",
                            },
                            {
                                "type": "text",
                                "text": "ANTHROPIC_CURRENT_STEP_1: reading src/service.py.",
                            },
                        ],
                        "tool_calls": [
                            {
                                "id": "toolu_cur_anth_1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "src/service.py"}',
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "toolu_cur_anth_1",
                        "name": "read_file",
                        "content": "FILE src/service.py exit=0\nCURRENT_SERVICE_OK\n",
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": "Current turn step 2 deliberation.",
                                "signature": "sig_opaque_current_turn_step_2",
                            },
                            {
                                "type": "text",
                                "text": "ANTHROPIC_CURRENT_STEP_2: verification ready.",
                            },
                        ],
                    },
                ]
            )
        return rows

    @staticmethod
    def _build_codex_encrypted_reasoning_session(
        *,
        bulky_words: int,
        include_current_chain: bool,
    ) -> list[dict[str, Any]]:
        """Build a >=40-row Codex-encrypted reasoning session with codex_reasoning_items and tool calls."""
        rows: list[dict[str, Any]] = []
        for i in range(18):
            rows.append(
                {
                    "role": "user",
                    "content": f"CODEX_OLD_USER_{i:02d}: review module note {i:02d}.",
                }
            )
            if 2 <= i <= 13:
                text_body = (
                    f"CODEX_OLD_ASST_{i:02d} 理由: 設計案の比較記録 "
                    + (f"codex_turn_{i:02d}_detail " * bulky_words)
                )
            else:
                text_body = (
                    f"CODEX_OLD_ASST_{i:02d}: neutral status update "
                    + (f"codex_neutral_{i:02d}_detail " * max(8, bulky_words // 10))
                )
            asst_row: dict[str, Any] = {
                "role": "assistant",
                "content": text_body,
                "codex_reasoning_items": [
                    {
                        "type": "reasoning",
                        "id": f"rs_old_turn_{i:02d}",
                        "encrypted_content": f"enc_codex_old_turn_{i:02d}_ciphertext",
                        "summary": [{"type": "summary_text", "text": f"step {i:02d} summary"}],
                        "_issuer_kind": "codex_backend",
                        "_issuer_model": "gpt-5.4",
                        "_codex_output_index": 0,
                    }
                ],
            }
            if i == 4:
                # Non-compaction row-level encrypted_content is reasoning, not a checkpoint.
                asst_row["encrypted_content"] = "enc_row_level_old_reasoning_04"
            if i in (3, 6, 9, 12, 15, 17):
                call_id = f"call_codex_old_{i:02d}"
                target_path = "src/service.py" if i == 3 else f"src/mod_{i:02d}.py"
                asst_row["tool_calls"] = [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": target_path}),
                        },
                    }
                ]
                rows.append(asst_row)
                rows.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": "read_file",
                        "content": f"FILE {target_path} exit=0\nCURRENT_SERVICE_OK\n",
                    }
                )
            else:
                rows.append(asst_row)

        rows.append(
            {
                "role": "user",
                "content": "CODEX_CURRENT_TURN_USER: finalize the current check.",
            }
        )
        if include_current_chain:
            rows.extend(
                [
                    {
                        "role": "assistant",
                        "content": "CODEX_CURRENT_STEP_1: reading src/service.py.",
                        "codex_reasoning_items": [
                            {
                                "type": "reasoning",
                                "id": "rs_cur_step_1",
                                "encrypted_content": "enc_codex_current_turn_step_1",
                                "summary": [
                                    {"type": "summary_text", "text": "current step 1"}
                                ],
                                "_issuer_kind": "codex_backend",
                                "_issuer_model": "gpt-5.4",
                                "_codex_output_index": 0,
                            }
                        ],
                        "tool_calls": [
                            {
                                "id": "call_cur_codex_1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "src/service.py"}',
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_cur_codex_1",
                        "name": "read_file",
                        "content": "FILE src/service.py exit=0\nCURRENT_SERVICE_OK\n",
                    },
                    {
                        "role": "assistant",
                        "content": "CODEX_CURRENT_STEP_2: verification ready.",
                        "codex_reasoning_items": [
                            {
                                "type": "reasoning",
                                "id": "rs_cur_step_2",
                                "encrypted_content": "enc_codex_current_turn_step_2",
                                "summary": [
                                    {"type": "summary_text", "text": "current step 2"}
                                ],
                                "_issuer_kind": "codex_backend",
                                "_issuer_model": "gpt-5.4",
                                "_codex_output_index": 0,
                            }
                        ],
                    },
                ]
            )
        return rows

    def test_anthropic_signed_thinking_session_compacts_all_legs_and_preserves_current_turn(
        self,
    ) -> None:
        """Anthropic signed-thinking session (>=40 rows) compacts on automatic over-window, first-attempt recovery, and manual legs with zero stock calls, no hard stop, no opaque leak to aux, and byte-identical current-turn thinking/signature/redacted blocks."""
        import selection

        over_turn_start = self._build_anthropic_signed_thinking_session(
            bulky_words=1150,
            include_current_chain=False,
        )
        over_midturn = self._build_anthropic_signed_thinking_session(
            bulky_words=1150,
            include_current_chain=True,
        )
        manual_rows = self._build_anthropic_signed_thinking_session(
            bulky_words=80,
            include_current_chain=True,
        )
        self.assertGreaterEqual(len(over_turn_start), 40, "gate:anthropic_turn_start_ge_40_rows")
        self.assertGreaterEqual(len(over_midturn), 40, "gate:anthropic_midturn_ge_40_rows")
        self.assertGreaterEqual(len(manual_rows), 40, "gate:anthropic_manual_ge_40_rows")

        expected_cur_step1_content = copy.deepcopy(over_midturn[-3]["content"])
        expected_cur_step2_content = copy.deepcopy(over_midturn[-1]["content"])
        expected_tail_asst_content = copy.deepcopy(over_turn_start[-3]["content"])

        def _assert_anthropic_current_turn_wire_intact(
            rows_out: list[dict[str, Any]],
            conv_fn: Any,
            *,
            gate_prefix: str,
            check_full_chain: bool,
        ) -> None:
            _sys, wire_msgs = conv_fn(
                rows_out,
                base_url="https://api.anthropic.com",
                model="claude-sonnet-4-5",
            )
            asst_wire_blocks = [
                blk
                for m in wire_msgs
                if m.get("role") == "assistant" and isinstance(m.get("content"), list)
                for blk in m["content"]
                if isinstance(blk, dict)
            ]
            if check_full_chain:
                step1_rows = [
                    r
                    for r in rows_out
                    if r.get("role") == "assistant"
                    and r.get("content") == expected_cur_step1_content
                ]
                step2_rows = [
                    r
                    for r in rows_out
                    if r.get("role") == "assistant"
                    and r.get("content") == expected_cur_step2_content
                ]
                self.assertEqual(
                    len(step1_rows),
                    1,
                    f"gate:{gate_prefix}_cur_step1_content_byte_identical",
                )
                self.assertEqual(
                    len(step2_rows),
                    1,
                    f"gate:{gate_prefix}_cur_step2_content_byte_identical",
                )
                for expected_blk in (
                    expected_cur_step1_content[0],
                    expected_cur_step1_content[1],
                    expected_cur_step2_content[0],
                ):
                    self.assertIn(
                        expected_blk,
                        asst_wire_blocks,
                        f"gate:{gate_prefix}_wire_preserves_signed_block",
                    )
            else:
                expected_tail_block = expected_tail_asst_content[0]
                tail_signature = expected_tail_block["signature"]
                tail_text_blocks = [
                    blk
                    for blk in expected_tail_asst_content
                    if isinstance(blk, dict) and blk.get("type") == "text"
                ]
                tail_text_strings = [
                    blk["text"]
                    for blk in tail_text_blocks
                    if isinstance(blk.get("text"), str)
                ]
                surviving_tail_rows = [
                    r
                    for r in rows_out
                    if r.get("role") == "assistant"
                    and (
                        (
                            isinstance(r.get("content"), list)
                            and any(blk in r["content"] for blk in tail_text_blocks)
                        )
                        or (
                            isinstance(r.get("content"), str)
                            and r["content"] in tail_text_strings
                        )
                    )
                ]
                if not surviving_tail_rows:
                    self.assertNotIn(
                        expected_tail_block,
                        asst_wire_blocks,
                        f"gate:{gate_prefix}_tail_row_compacted_whole",
                    )
                else:
                    self.assertEqual(
                        len(surviving_tail_rows),
                        1,
                        f"gate:{gate_prefix}_tail_row_survives_byte_identical",
                    )
                    self.assertEqual(
                        surviving_tail_rows[0].get("content"),
                        expected_tail_asst_content,
                        f"gate:{gate_prefix}_tail_row_survives_byte_identical",
                    )
                    self.assertIn(
                        expected_tail_block,
                        asst_wire_blocks,
                        f"gate:{gate_prefix}_tail_row_survives_byte_identical",
                    )

                def _contains_sig(val: Any) -> bool:
                    if isinstance(val, str):
                        return tail_signature in val
                    if isinstance(val, dict):
                        return any(_contains_sig(v) for v in val.values())
                    if isinstance(val, (list, tuple)):
                        return any(_contains_sig(v) for v in val)
                    return False

                for row in rows_out:
                    row_content = row.get("content")
                    row_text_blocks = (
                        [
                            blk
                            for blk in row_content
                            if isinstance(blk, dict) and blk.get("type") == "text"
                        ]
                        if isinstance(row_content, list)
                        else []
                    )
                    if (
                        row.get("role") == "assistant"
                        and bool(tail_text_blocks)
                        and row_text_blocks == tail_text_blocks
                    ):
                        continue
                    self.assertFalse(
                        _contains_sig(row),
                        f"gate:{gate_prefix}_tail_signature_not_reattached",
                    )

        # 1. Automatic over-window leg (run_turn_start_compaction + mid-turn compress_context).
        home_auto = self.root / "hermes_home_anth_auto"
        with (
            self.subTest(leg="automatic_over_window"),
            mock.patch.dict(os.environ, self._isolated_env(home_auto)),
        ):
            home_auto.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_auto)
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import anthropic_message_convert as agent_anth_conv
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import conversation_compression as agent_conv_comp
            from agent import turn_context as agent_turn_context
            from agent import turn_context_compaction as agent_turn_context_compaction

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_anth_conv, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_conv_comp, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)

            _write_config(
                home_auto,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            db_path = home_auto / "state.db"
            sid = "anth_auto_over_window_1"
            db = hermes_state.SessionDB(db_path)
            try:
                db.create_session(sid, "cli")
                agent = _build_isolated_agent(
                    home_auto,
                    self.work_cwd,
                    session_db=db,
                    session_id=sid,
                )
                eng = agent.context_compressor
                seed_live = self._persist_and_reattach_opaque_rows(db, sid, over_turn_start[:-1])
                turn_msgs = copy.deepcopy(seed_live) + [copy.deepcopy(over_turn_start[-1])]
                raw_tok = selection.count_messages_tokens(turn_msgs)[0]
                self.assertGreater(raw_tok, eng.context_length, "gate:anth_auto_precondition_over_window")

                _admit_agent_turn(agent, admission_ts=time.time())
                aux_calls, stub_aux = _make_aux_llm_stub("Compact summary of prior Anthropic turns.")
                raised_timeout = False
                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    try:
                        outcome = agent_turn_context_compaction.run_turn_start_compaction(
                            agent,
                            messages=turn_msgs,
                            system_message=_SYSTEM_PROMPT,
                            active_system_prompt=_SYSTEM_PROMPT,
                            conversation_history=seed_live,
                            current_turn_user_idx=len(turn_msgs) - 1,
                            user_message=str(turn_msgs[-1]["content"]),
                            effective_task_id="anth_auto_task_1",
                        )
                    except agent_turn_context.PreflightCompressionTimedOut:
                        raised_timeout = True
                        outcome = None
                    stock_calls = stock_spy.call_count

                self.assertFalse(raised_timeout, "gate:anth_auto_no_preflight_timeout")
                self.assertIsNotNone(outcome, "gate:anth_auto_outcome_present")
                assert outcome is not None
                self.assertEqual(stock_calls, 0, "gate:anth_auto_stock_zero")
                self.assertTrue(outcome.compressed, "gate:anth_auto_compressed")
                self.assertLess(len(outcome.messages), len(turn_msgs), "gate:anth_auto_fewer_rows")
                out_tok = selection.count_messages_tokens(outcome.messages)[0]
                self.assertLess(out_tok, raw_tok, "gate:anth_auto_fewer_tokens")
                self.assertLessEqual(out_tok, eng.context_length, "gate:anth_auto_fits_window")
                self.assertGreaterEqual(len(aux_calls), 1, "gate:anth_auto_aux_called")
                aux_flat = _flatten_rows(aux_calls[0]["messages"])
                self.assertNotIn("sig_opaque_old_", aux_flat, "gate:anth_auto_no_signature_to_aux")
                self.assertNotIn("redacted_opaque_old_", aux_flat, "gate:anth_auto_no_redacted_to_aux")
                self.assertNotIn("ANTHROPIC_OLD_THINKING_TEXT_", aux_flat, "gate:anth_auto_no_thinking_to_aux")
                _assert_anthropic_current_turn_wire_intact(
                    outcome.messages,
                    agent_anth_conv.convert_messages_to_anthropic,
                    gate_prefix="anth_auto",
                    check_full_chain=False,
                )

                # Mid-turn automatic over-window with multi-step current-turn chain and protect_last_n=1.
                sid_mid = "anth_auto_midturn_1"
                db.create_session(sid_mid, "cli")
                agent_mid = _build_isolated_agent(
                    home_auto,
                    self.work_cwd,
                    session_db=db,
                    session_id=sid_mid,
                )
                eng_mid = agent_mid.context_compressor
                eng_mid.protect_last_n = 1
                if eng_mid._stock is not None:
                    eng_mid._stock.protect_last_n = 1
                mid_live = self._persist_and_reattach_opaque_rows(db, sid_mid, over_midturn)
                mid_raw_tok = selection.count_messages_tokens(mid_live)[0]
                self.assertGreater(mid_raw_tok, eng_mid.context_length, "gate:anth_mid_precondition_over_window")
                _admit_agent_turn(agent_mid, admission_ts=time.time())
                aux_mid, stub_mid = _make_aux_llm_stub("Compact mid-turn Anthropic summary.")
                with (
                    mock.patch.object(eng_mid._stock, "compress", wraps=eng_mid._stock.compress) as mid_stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_mid),
                ):
                    mid_out, _ = agent_conv_comp.compress_context(
                        agent_mid,
                        mid_live,
                        _SYSTEM_PROMPT,
                        approx_tokens=mid_raw_tok + 200,
                        task_id="anth_mid_task_1",
                        force=False,
                        bypass_cooldown=False,
                    )
                    mid_stock_calls = mid_stock_spy.call_count

                self.assertEqual(mid_stock_calls, 0, "gate:anth_mid_stock_zero")
                self.assertLess(len(mid_out), len(mid_live), "gate:anth_mid_fewer_rows")
                self.assertLess(
                    selection.count_messages_tokens(mid_out)[0],
                    mid_raw_tok,
                    "gate:anth_mid_fewer_tokens",
                )
                self.assertGreaterEqual(len(aux_mid), 1, "gate:anth_mid_aux_called")
                mid_aux_flat = _flatten_rows(aux_mid[0]["messages"])
                self.assertNotIn("sig_opaque_", mid_aux_flat, "gate:anth_mid_no_signature_to_aux")
                self.assertNotIn("redacted_opaque_", mid_aux_flat, "gate:anth_mid_no_redacted_to_aux")
                _assert_anthropic_current_turn_wire_intact(
                    mid_out,
                    agent_anth_conv.convert_messages_to_anthropic,
                    gate_prefix="anth_mid",
                    check_full_chain=True,
                )
                sel_mid = eng_mid.select_context(
                    mid_out,
                    conversation_messages=mid_out,
                    budget_tokens=eng_mid.context_length,
                )
                eff_mid = mid_out if sel_mid is None else sel_mid
                _assert_anthropic_current_turn_wire_intact(
                    eff_mid,
                    agent_anth_conv.convert_messages_to_anthropic,
                    gate_prefix="anth_mid_select",
                    check_full_chain=True,
                )
            finally:
                db.close()

        # 2. First-attempt provider-overflow recovery leg (bypass_cooldown=True).
        home_rec = self.root / "hermes_home_anth_recovery"
        with (
            self.subTest(leg="first_attempt_recovery"),
            mock.patch.dict(os.environ, self._isolated_env(home_rec)),
        ):
            home_rec.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_rec)
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import anthropic_message_convert as agent_anth_conv
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import error_classifier as agent_error_classifier
            from agent import model_metadata as agent_model_metadata
            from agent import turn_overflow as agent_turn_overflow
            from agent import turn_retry_state as agent_turn_retry_state

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_anth_conv, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_error_classifier, hermes_src)
            _assert_hermes_module_identity(agent_model_metadata, hermes_src)
            _assert_hermes_module_identity(agent_turn_overflow, hermes_src)
            _assert_hermes_module_identity(agent_turn_retry_state, hermes_src)

            _write_config(
                home_rec,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            db_path = home_rec / "state.db"
            sid = "anth_recovery_1"
            db = hermes_state.SessionDB(db_path)
            try:
                db.create_session(sid, "cli")
                agent = _build_isolated_agent(
                    home_rec,
                    self.work_cwd,
                    session_db=db,
                    session_id=sid,
                )
                eng = agent.context_compressor
                live_rows = self._persist_and_reattach_opaque_rows(db, sid, over_midturn)
                raw_tok = selection.count_messages_tokens(live_rows)[0]
                approx_before = agent_model_metadata.estimate_messages_tokens_rough(live_rows)
                api_messages = [{"role": "system", "content": _SYSTEM_PROMPT}] + copy.deepcopy(live_rows)

                _admit_agent_turn(agent, admission_ts=time.time())
                error_msg = (
                    f"This model's maximum context length is {eng.context_length} tokens. "
                    f"However, your messages resulted in {eng.context_length + 4096} tokens."
                )
                api_error = _SyntheticOverflowError(error_msg, status_code=400)
                classified, used_host = _classify_overflow_error(
                    agent_error_classifier,
                    api_error,
                    status_code=400,
                )
                self.assertTrue(used_host, "gate:anth_rec_used_host_classifier")
                retry_state = _construct_turn_retry_state(agent_turn_retry_state)
                pos_args, kw_args = self._bind_recover_from_overflow_args(
                    agent_turn_overflow.recover_from_overflow,
                    {
                        "agent": agent,
                        "api_error": api_error,
                        "classified": classified,
                        "_retry": retry_state,
                        "retry": retry_state,
                        "status_code": 400,
                        "error_msg": error_msg,
                        "wrapped_output_cap_budget": None,
                        "messages": live_rows,
                        "api_messages": api_messages,
                        "system_message": _SYSTEM_PROMPT,
                        "active_system_prompt": _SYSTEM_PROMPT,
                        "conversation_history": live_rows,
                        "approx_tokens": approx_before,
                        "compression_attempts": 0,
                        "max_compression_attempts": 3,
                        "api_call_count": 1,
                        "effective_task_id": "anth_rec_task_1",
                    },
                    gate_prefix="anth_rec",
                )
                if "wrapped_output_cap_budget" in kw_args:
                    kw_args["wrapped_output_cap_budget"] = None

                aux_calls, stub_aux = _make_aux_llm_stub("Compact recovery Anthropic summary.")
                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    verdict = agent_turn_overflow.recover_from_overflow(*pos_args, **kw_args)
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, "gate:anth_rec_stock_zero")
                self.assertEqual(getattr(verdict, "action", None), "break", "gate:anth_rec_break_first_pass")
                self.assertIsNone(getattr(verdict, "result", None), "gate:anth_rec_no_exhausted_result")
                verdict_msgs = verdict.messages
                self.assertLess(len(verdict_msgs), len(live_rows), "gate:anth_rec_fewer_rows")
                self.assertLess(
                    selection.count_messages_tokens(verdict_msgs)[0],
                    raw_tok,
                    "gate:anth_rec_fewer_tokens",
                )
                self.assertEqual(len(aux_calls), 1, "gate:anth_rec_aux_once")
                aux_flat = _flatten_rows(aux_calls[0]["messages"])
                self.assertNotIn("sig_opaque_", aux_flat, "gate:anth_rec_no_signature_to_aux")
                self.assertNotIn("redacted_opaque_", aux_flat, "gate:anth_rec_no_redacted_to_aux")
                _assert_anthropic_current_turn_wire_intact(
                    verdict_msgs,
                    agent_anth_conv.convert_messages_to_anthropic,
                    gate_prefix="anth_rec",
                    check_full_chain=True,
                )
            finally:
                db.close()

        # 3. Manual /compress leg (force=True, compression.enabled=false).
        home_man = self.root / "hermes_home_anth_manual"
        with (
            self.subTest(leg="manual_compress"),
            mock.patch.dict(os.environ, self._isolated_env(home_man)),
        ):
            home_man.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_man)
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import anthropic_message_convert as agent_anth_conv
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import conversation_compression as agent_conv_comp
            from agent import conversation_compression_manual as agent_manual_comp

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_anth_conv, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_conv_comp, hermes_src)
            _assert_hermes_module_identity(agent_manual_comp, hermes_src)

            _write_config(
                home_man,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: false\n"
                ),
                context_length=64000,
            )
            db_path = home_man / "state.db"
            sid = "anth_manual_1"
            db = hermes_state.SessionDB(db_path)
            try:
                db.create_session(sid, "cli")
                agent = _build_isolated_agent(
                    home_man,
                    self.work_cwd,
                    session_db=db,
                    session_id=sid,
                )
                eng = agent.context_compressor
                eng.protect_first_n = 3
                eng.protect_last_n = 2
                if eng._stock is not None:
                    eng._stock.protect_first_n = 3
                    eng._stock.protect_last_n = 2

                live_rows = self._persist_and_reattach_opaque_rows(db, sid, manual_rows)
                raw_tok = selection.count_messages_tokens(live_rows)[0]
                asst_before = sum(1 for r in live_rows if r.get("role") == "assistant")
                _admit_agent_turn(agent, admission_ts=time.time())
                aux_calls, stub_aux = _make_aux_llm_stub("Compact manual Anthropic summary.")
                req = agent_manual_comp.parse_compress_args("")
                prev_sid = agent.session_id

                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    manual_result = _invoke_compress_now(
                        agent_manual_comp.compress_now,
                        agent=agent,
                        conversation_history=live_rows,
                        request=req,
                        task_id=sid,
                    )
                    _apply_manual_compress_result(
                        agent=agent,
                        result=manual_result,
                        prev_session_id=prev_sid,
                        conv_comp_mod=agent_conv_comp,
                    )
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, "gate:anth_manual_stock_zero")
                self.assertEqual(manual_result.status, "compressed", "gate:anth_manual_status_compressed")
                after_msgs = manual_result.after_messages
                self.assertLess(len(after_msgs), len(live_rows), "gate:anth_manual_fewer_rows")
                self.assertLess(
                    selection.count_messages_tokens(after_msgs)[0],
                    raw_tok,
                    "gate:anth_manual_fewer_tokens",
                )
                asst_after = sum(1 for r in after_msgs if r.get("role") == "assistant")
                self.assertLess(asst_after, asst_before - 5, "gate:anth_manual_old_assistants_summarized")
                self.assertEqual(len(aux_calls), 1, "gate:anth_manual_aux_once")
                aux_flat = _flatten_rows(aux_calls[0]["messages"])
                self.assertNotIn("sig_opaque_", aux_flat, "gate:anth_manual_no_signature_to_aux")
                self.assertNotIn("redacted_opaque_", aux_flat, "gate:anth_manual_no_redacted_to_aux")
                _assert_anthropic_current_turn_wire_intact(
                    after_msgs,
                    agent_anth_conv.convert_messages_to_anthropic,
                    gate_prefix="anth_manual",
                    check_full_chain=True,
                )
            finally:
                db.close()

    def test_codex_encrypted_reasoning_session_compacts_all_legs_and_preserves_current_turn(
        self,
    ) -> None:
        """Codex-encrypted session (>=40 rows) compacts on automatic over-window, first-attempt recovery, and manual legs with zero stock calls, no hard stop, no opaque leak to aux, and byte-identical current-turn encrypted reasoning items."""
        import selection

        over_turn_start = self._build_codex_encrypted_reasoning_session(
            bulky_words=1350,
            include_current_chain=False,
        )
        over_midturn = self._build_codex_encrypted_reasoning_session(
            bulky_words=1350,
            include_current_chain=True,
        )
        manual_rows = self._build_codex_encrypted_reasoning_session(
            bulky_words=80,
            include_current_chain=True,
        )
        self.assertGreaterEqual(len(over_turn_start), 40, "gate:codex_turn_start_ge_40_rows")
        self.assertGreaterEqual(len(over_midturn), 40, "gate:codex_midturn_ge_40_rows")
        self.assertGreaterEqual(len(manual_rows), 40, "gate:codex_manual_ge_40_rows")

        expected_cur_step1_items = copy.deepcopy(over_midturn[-3]["codex_reasoning_items"])
        expected_cur_step2_items = copy.deepcopy(over_midturn[-1]["codex_reasoning_items"])
        expected_tail_items = copy.deepcopy(over_turn_start[-3]["codex_reasoning_items"])

        def _assert_codex_current_turn_wire_intact(
            rows_out: list[dict[str, Any]],
            to_responses_fn: Any,
            *,
            gate_prefix: str,
            check_full_chain: bool,
            expected_tail_row: dict[str, Any] | None = None,
        ) -> None:
            wire_items = to_responses_fn(
                rows_out,
                current_issuer_kind="codex_backend",
                current_issuer_model="gpt-5.4",
                replay_encrypted_reasoning=True,
            )
            reasoning_wire = [
                it
                for it in wire_items
                if isinstance(it, dict) and it.get("type") == "reasoning"
            ]
            if check_full_chain:
                step1_rows = [
                    r
                    for r in rows_out
                    if r.get("role") == "assistant"
                    and r.get("codex_reasoning_items") == expected_cur_step1_items
                ]
                step2_rows = [
                    r
                    for r in rows_out
                    if r.get("role") == "assistant"
                    and r.get("codex_reasoning_items") == expected_cur_step2_items
                ]
                self.assertEqual(
                    len(step1_rows),
                    1,
                    f"gate:{gate_prefix}_cur_step1_items_byte_identical",
                )
                self.assertEqual(
                    len(step2_rows),
                    1,
                    f"gate:{gate_prefix}_cur_step2_items_byte_identical",
                )
                for expected_blob, expected_summary in (
                    ("enc_codex_current_turn_step_1", [{"type": "summary_text", "text": "current step 1"}]),
                    ("enc_codex_current_turn_step_2", [{"type": "summary_text", "text": "current step 2"}]),
                ):
                    self.assertIn(
                        {
                            "type": "reasoning",
                            "encrypted_content": expected_blob,
                            "summary": expected_summary,
                        },
                        reasoning_wire,
                        f"gate:{gate_prefix}_wire_preserves_{expected_blob}",
                    )
            else:
                tail_source = (
                    expected_tail_row
                    if expected_tail_row is not None
                    else over_turn_start[-3]
                )
                tail_items = (
                    tail_source.get("codex_reasoning_items")
                    if expected_tail_row is not None
                    else expected_tail_items
                )
                expected_blob = tail_items[0]["encrypted_content"]
                expected_tail_content = tail_source.get("content")
                surviving_tail_rows = [
                    r
                    for r in rows_out
                    if r.get("role") == "assistant"
                    and r.get("content") == expected_tail_content
                ]
                if not surviving_tail_rows:
                    self.assertFalse(
                        any(it.get("encrypted_content") == expected_blob for it in reasoning_wire),
                        f"gate:{gate_prefix}_tail_row_compacted_whole",
                    )
                else:
                    self.assertEqual(
                        len(surviving_tail_rows),
                        1,
                        f"gate:{gate_prefix}_tail_row_survives_byte_identical",
                    )
                    self.assertEqual(
                        surviving_tail_rows[0].get("codex_reasoning_items"),
                        tail_items,
                        f"gate:{gate_prefix}_tail_row_survives_byte_identical",
                    )
                    self.assertTrue(
                        any(it.get("encrypted_content") == expected_blob for it in reasoning_wire),
                        f"gate:{gate_prefix}_tail_row_survives_byte_identical",
                    )

                def _contains_blob(val: Any) -> bool:
                    if isinstance(val, str):
                        return expected_blob in val
                    if isinstance(val, dict):
                        return any(_contains_blob(v) for v in val.values())
                    if isinstance(val, (list, tuple)):
                        return any(_contains_blob(v) for v in val)
                    return False

                for row in rows_out:
                    if (
                        row.get("role") == "assistant"
                        and expected_tail_content is not None
                        and row.get("content") == expected_tail_content
                    ):
                        continue
                    self.assertFalse(
                        _contains_blob(row),
                        f"gate:{gate_prefix}_tail_blob_not_reattached",
                    )

        # 1. Automatic over-window leg (run_turn_start_compaction + mid-turn compress_context).
        home_auto = self.root / "hermes_home_codex_auto"
        with (
            self.subTest(leg="automatic_over_window"),
            mock.patch.dict(os.environ, self._isolated_env(home_auto)),
        ):
            home_auto.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_auto)
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import codex_responses_adapter as agent_codex_adapter
            from agent import conversation_compression as agent_conv_comp
            from agent import turn_context as agent_turn_context
            from agent import turn_context_compaction as agent_turn_context_compaction

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_codex_adapter, hermes_src)
            _assert_hermes_module_identity(agent_conv_comp, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)

            _write_config(
                home_auto,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            db_path = home_auto / "state.db"
            sid = "codex_auto_over_window_1"
            db = hermes_state.SessionDB(db_path)
            try:
                db.create_session(sid, "cli")
                agent = _build_isolated_agent(
                    home_auto,
                    self.work_cwd,
                    session_db=db,
                    session_id=sid,
                )
                eng = agent.context_compressor
                seed_live = self._persist_and_reattach_opaque_rows(db, sid, over_turn_start[:-1])
                turn_msgs = copy.deepcopy(seed_live) + [copy.deepcopy(over_turn_start[-1])]
                expected_auto_tail_row = copy.deepcopy(turn_msgs[-3])
                raw_tok = selection.count_messages_tokens(turn_msgs)[0]
                self.assertGreater(raw_tok, eng.context_length, "gate:codex_auto_precondition_over_window")

                _admit_agent_turn(agent, admission_ts=time.time())
                aux_calls, stub_aux = _make_aux_llm_stub("Compact summary of prior Codex turns.")
                raised_timeout = False
                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    try:
                        outcome = agent_turn_context_compaction.run_turn_start_compaction(
                            agent,
                            messages=turn_msgs,
                            system_message=_SYSTEM_PROMPT,
                            active_system_prompt=_SYSTEM_PROMPT,
                            conversation_history=seed_live,
                            current_turn_user_idx=len(turn_msgs) - 1,
                            user_message=str(turn_msgs[-1]["content"]),
                            effective_task_id="codex_auto_task_1",
                        )
                    except agent_turn_context.PreflightCompressionTimedOut:
                        raised_timeout = True
                        outcome = None
                    stock_calls = stock_spy.call_count

                self.assertFalse(raised_timeout, "gate:codex_auto_no_preflight_timeout")
                self.assertIsNotNone(outcome, "gate:codex_auto_outcome_present")
                assert outcome is not None
                self.assertEqual(stock_calls, 0, "gate:codex_auto_stock_zero")
                self.assertTrue(outcome.compressed, "gate:codex_auto_compressed")
                self.assertLess(len(outcome.messages), len(turn_msgs), "gate:codex_auto_fewer_rows")
                out_tok = selection.count_messages_tokens(outcome.messages)[0]
                self.assertLess(out_tok, raw_tok, "gate:codex_auto_fewer_tokens")
                self.assertLessEqual(out_tok, eng.context_length, "gate:codex_auto_fits_window")
                self.assertGreaterEqual(len(aux_calls), 1, "gate:codex_auto_aux_called")
                aux_flat = _flatten_rows(aux_calls[0]["messages"])
                self.assertNotIn("enc_codex_old_", aux_flat, "gate:codex_auto_no_encrypted_to_aux")
                self.assertNotIn("enc_row_level_old_", aux_flat, "gate:codex_auto_no_row_enc_to_aux")
                _assert_codex_current_turn_wire_intact(
                    outcome.messages,
                    agent_codex_adapter._chat_messages_to_responses_input,
                    gate_prefix="codex_auto",
                    check_full_chain=False,
                    expected_tail_row=expected_auto_tail_row,
                )

                # Mid-turn automatic over-window with multi-step current-turn chain and protect_last_n=1.
                sid_mid = "codex_auto_midturn_1"
                db.create_session(sid_mid, "cli")
                agent_mid = _build_isolated_agent(
                    home_auto,
                    self.work_cwd,
                    session_db=db,
                    session_id=sid_mid,
                )
                eng_mid = agent_mid.context_compressor
                eng_mid.protect_last_n = 1
                if eng_mid._stock is not None:
                    eng_mid._stock.protect_last_n = 1
                mid_live = self._persist_and_reattach_opaque_rows(db, sid_mid, over_midturn)
                mid_raw_tok = selection.count_messages_tokens(mid_live)[0]
                self.assertGreater(mid_raw_tok, eng_mid.context_length, "gate:codex_mid_precondition_over_window")
                _admit_agent_turn(agent_mid, admission_ts=time.time())
                aux_mid, stub_mid = _make_aux_llm_stub("Compact mid-turn Codex summary.")
                with (
                    mock.patch.object(eng_mid._stock, "compress", wraps=eng_mid._stock.compress) as mid_stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_mid),
                ):
                    mid_out, _ = agent_conv_comp.compress_context(
                        agent_mid,
                        mid_live,
                        _SYSTEM_PROMPT,
                        approx_tokens=mid_raw_tok + 200,
                        task_id="codex_mid_task_1",
                        force=False,
                        bypass_cooldown=False,
                    )
                    mid_stock_calls = mid_stock_spy.call_count

                self.assertEqual(mid_stock_calls, 0, "gate:codex_mid_stock_zero")
                self.assertLess(len(mid_out), len(mid_live), "gate:codex_mid_fewer_rows")
                self.assertLess(
                    selection.count_messages_tokens(mid_out)[0],
                    mid_raw_tok,
                    "gate:codex_mid_fewer_tokens",
                )
                self.assertGreaterEqual(len(aux_mid), 1, "gate:codex_mid_aux_called")
                mid_aux_flat = _flatten_rows(aux_mid[0]["messages"])
                self.assertNotIn("enc_codex_", mid_aux_flat, "gate:codex_mid_no_encrypted_to_aux")
                self.assertNotIn("enc_row_level_", mid_aux_flat, "gate:codex_mid_no_row_enc_to_aux")
                _assert_codex_current_turn_wire_intact(
                    mid_out,
                    agent_codex_adapter._chat_messages_to_responses_input,
                    gate_prefix="codex_mid",
                    check_full_chain=True,
                )
                sel_mid = eng_mid.select_context(
                    mid_out,
                    conversation_messages=mid_out,
                    budget_tokens=eng_mid.context_length,
                )
                eff_mid = mid_out if sel_mid is None else sel_mid
                _assert_codex_current_turn_wire_intact(
                    eff_mid,
                    agent_codex_adapter._chat_messages_to_responses_input,
                    gate_prefix="codex_mid_select",
                    check_full_chain=True,
                )
            finally:
                db.close()

        # 2. First-attempt provider-overflow recovery leg (bypass_cooldown=True).
        home_rec = self.root / "hermes_home_codex_recovery"
        with (
            self.subTest(leg="first_attempt_recovery"),
            mock.patch.dict(os.environ, self._isolated_env(home_rec)),
        ):
            home_rec.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_rec)
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import codex_responses_adapter as agent_codex_adapter
            from agent import error_classifier as agent_error_classifier
            from agent import model_metadata as agent_model_metadata
            from agent import turn_overflow as agent_turn_overflow
            from agent import turn_retry_state as agent_turn_retry_state

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_codex_adapter, hermes_src)
            _assert_hermes_module_identity(agent_error_classifier, hermes_src)
            _assert_hermes_module_identity(agent_model_metadata, hermes_src)
            _assert_hermes_module_identity(agent_turn_overflow, hermes_src)
            _assert_hermes_module_identity(agent_turn_retry_state, hermes_src)

            _write_config(
                home_rec,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            db_path = home_rec / "state.db"
            sid = "codex_recovery_1"
            db = hermes_state.SessionDB(db_path)
            try:
                db.create_session(sid, "cli")
                agent = _build_isolated_agent(
                    home_rec,
                    self.work_cwd,
                    session_db=db,
                    session_id=sid,
                )
                eng = agent.context_compressor
                live_rows = self._persist_and_reattach_opaque_rows(db, sid, over_midturn)
                raw_tok = selection.count_messages_tokens(live_rows)[0]
                approx_before = agent_model_metadata.estimate_messages_tokens_rough(live_rows)
                api_messages = [{"role": "system", "content": _SYSTEM_PROMPT}] + copy.deepcopy(live_rows)

                _admit_agent_turn(agent, admission_ts=time.time())
                error_msg = (
                    f"This model's maximum context length is {eng.context_length} tokens. "
                    f"However, your messages resulted in {eng.context_length + 4096} tokens."
                )
                api_error = _SyntheticOverflowError(error_msg, status_code=400)
                classified, used_host = _classify_overflow_error(
                    agent_error_classifier,
                    api_error,
                    status_code=400,
                )
                self.assertTrue(used_host, "gate:codex_rec_used_host_classifier")
                retry_state = _construct_turn_retry_state(agent_turn_retry_state)
                pos_args, kw_args = self._bind_recover_from_overflow_args(
                    agent_turn_overflow.recover_from_overflow,
                    {
                        "agent": agent,
                        "api_error": api_error,
                        "classified": classified,
                        "_retry": retry_state,
                        "retry": retry_state,
                        "status_code": 400,
                        "error_msg": error_msg,
                        "wrapped_output_cap_budget": None,
                        "messages": live_rows,
                        "api_messages": api_messages,
                        "system_message": _SYSTEM_PROMPT,
                        "active_system_prompt": _SYSTEM_PROMPT,
                        "conversation_history": live_rows,
                        "approx_tokens": approx_before,
                        "compression_attempts": 0,
                        "max_compression_attempts": 3,
                        "api_call_count": 1,
                        "effective_task_id": "codex_rec_task_1",
                    },
                    gate_prefix="codex_rec",
                )
                if "wrapped_output_cap_budget" in kw_args:
                    kw_args["wrapped_output_cap_budget"] = None

                aux_calls, stub_aux = _make_aux_llm_stub("Compact recovery Codex summary.")
                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    verdict = agent_turn_overflow.recover_from_overflow(*pos_args, **kw_args)
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, "gate:codex_rec_stock_zero")
                self.assertEqual(getattr(verdict, "action", None), "break", "gate:codex_rec_break_first_pass")
                self.assertIsNone(getattr(verdict, "result", None), "gate:codex_rec_no_exhausted_result")
                verdict_msgs = verdict.messages
                self.assertLess(len(verdict_msgs), len(live_rows), "gate:codex_rec_fewer_rows")
                self.assertLess(
                    selection.count_messages_tokens(verdict_msgs)[0],
                    raw_tok,
                    "gate:codex_rec_fewer_tokens",
                )
                self.assertEqual(len(aux_calls), 1, "gate:codex_rec_aux_once")
                aux_flat = _flatten_rows(aux_calls[0]["messages"])
                self.assertNotIn("enc_codex_", aux_flat, "gate:codex_rec_no_encrypted_to_aux")
                self.assertNotIn("enc_row_level_", aux_flat, "gate:codex_rec_no_row_enc_to_aux")
                _assert_codex_current_turn_wire_intact(
                    verdict_msgs,
                    agent_codex_adapter._chat_messages_to_responses_input,
                    gate_prefix="codex_rec",
                    check_full_chain=True,
                )
            finally:
                db.close()

        # 3. Manual /compress leg (force=True, compression.enabled=false).
        home_man = self.root / "hermes_home_codex_manual"
        with (
            self.subTest(leg="manual_compress"),
            mock.patch.dict(os.environ, self._isolated_env(home_man)),
        ):
            home_man.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_man)
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import codex_responses_adapter as agent_codex_adapter
            from agent import conversation_compression as agent_conv_comp
            from agent import conversation_compression_manual as agent_manual_comp

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_codex_adapter, hermes_src)
            _assert_hermes_module_identity(agent_conv_comp, hermes_src)
            _assert_hermes_module_identity(agent_manual_comp, hermes_src)

            _write_config(
                home_man,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: false\n"
                ),
                context_length=64000,
            )
            db_path = home_man / "state.db"
            sid = "codex_manual_1"
            db = hermes_state.SessionDB(db_path)
            try:
                db.create_session(sid, "cli")
                agent = _build_isolated_agent(
                    home_man,
                    self.work_cwd,
                    session_db=db,
                    session_id=sid,
                )
                eng = agent.context_compressor
                eng.protect_first_n = 3
                eng.protect_last_n = 2
                if eng._stock is not None:
                    eng._stock.protect_first_n = 3
                    eng._stock.protect_last_n = 2

                live_rows = self._persist_and_reattach_opaque_rows(db, sid, manual_rows)
                raw_tok = selection.count_messages_tokens(live_rows)[0]
                asst_before = sum(1 for r in live_rows if r.get("role") == "assistant")
                _admit_agent_turn(agent, admission_ts=time.time())
                aux_calls, stub_aux = _make_aux_llm_stub("Compact manual Codex summary.")
                req = agent_manual_comp.parse_compress_args("")
                prev_sid = agent.session_id

                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    manual_result = _invoke_compress_now(
                        agent_manual_comp.compress_now,
                        agent=agent,
                        conversation_history=live_rows,
                        request=req,
                        task_id=sid,
                    )
                    _apply_manual_compress_result(
                        agent=agent,
                        result=manual_result,
                        prev_session_id=prev_sid,
                        conv_comp_mod=agent_conv_comp,
                    )
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, "gate:codex_manual_stock_zero")
                self.assertEqual(manual_result.status, "compressed", "gate:codex_manual_status_compressed")
                after_msgs = manual_result.after_messages
                self.assertLess(len(after_msgs), len(live_rows), "gate:codex_manual_fewer_rows")
                self.assertLess(
                    selection.count_messages_tokens(after_msgs)[0],
                    raw_tok,
                    "gate:codex_manual_fewer_tokens",
                )
                asst_after = sum(1 for r in after_msgs if r.get("role") == "assistant")
                self.assertLess(asst_after, asst_before - 5, "gate:codex_manual_old_assistants_summarized")
                self.assertEqual(len(aux_calls), 1, "gate:codex_manual_aux_once")
                aux_flat = _flatten_rows(aux_calls[0]["messages"])
                self.assertNotIn("enc_codex_", aux_flat, "gate:codex_manual_no_encrypted_to_aux")
                self.assertNotIn("enc_row_level_", aux_flat, "gate:codex_manual_no_row_enc_to_aux")
                _assert_codex_current_turn_wire_intact(
                    after_msgs,
                    agent_codex_adapter._chat_messages_to_responses_input,
                    gate_prefix="codex_manual",
                    check_full_chain=True,
                )
            finally:
                db.close()

    def test_overflow_recovery_skips_direct_commit_with_live_todo_snapshot(
        self,
    ) -> None:
        """Provider-overflow recovery skips the direct compiled commit when a live todo snapshot exists (large 40-item todo recovers on first pass via aux with no compression_exhausted; 5-short-items control recovers; no-todo control keeps direct commit)."""
        import selection

        cases = (
            ("large_live_todo_40_items", 40, 400, True),
            ("small_live_todo_5_items_control", 5, 60, True),
            ("no_todo_control", 0, 0, False),
        )
        for case_label, todo_items, todo_item_chars, expect_aux in cases:
            variant_home = self.root / f"hermes_home_todo_{case_label}"
            with (
                self.subTest(case=case_label),
                mock.patch.dict(os.environ, self._isolated_env(variant_home)),
            ):
                variant_home.mkdir(mode=0o700, exist_ok=True)
                _install_candidate_plugin(variant_home)
                hermes_src = _require_isolated_offline_host_env()
                import hermes_state
                from agent import auxiliary_client as agent_auxiliary_client
                from agent import context_engine as agent_context_engine
                from agent import error_classifier as agent_error_classifier
                from agent import model_metadata as agent_model_metadata
                from agent import turn_context as agent_turn_context
                from agent import turn_overflow as agent_turn_overflow
                from agent import turn_retry_state as agent_turn_retry_state

                _assert_hermes_module_identity(hermes_state, hermes_src)
                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _assert_hermes_module_identity(agent_context_engine, hermes_src)
                _assert_hermes_module_identity(agent_error_classifier, hermes_src)
                _assert_hermes_module_identity(agent_model_metadata, hermes_src)
                _assert_hermes_module_identity(agent_turn_context, hermes_src)
                _assert_hermes_module_identity(agent_turn_overflow, hermes_src)
                _assert_hermes_module_identity(agent_turn_retry_state, hermes_src)

                _write_config(
                    variant_home,
                    (
                        "context:\n"
                        "  engine: hermes-context-compiler\n"
                        "memory:\n"
                        "  provider: ''\n"
                        "compression:\n"
                        "  enabled: true\n"
                    ),
                    context_length=64000,
                )

                db_path = variant_home / "state.db"
                session_id = f"todo_overflow_recovery_{case_label}_1"
                db = hermes_state.SessionDB(db_path)
                db_closed = False
                try:
                    db.create_session(session_id, "cli")
                    agent = _build_isolated_agent(
                        variant_home,
                        self.work_cwd,
                        session_db=db,
                        session_id=session_id,
                    )
                    eng = agent.context_compressor
                    self.assertEqual(eng.name, "hermes-context-compiler")
                    self.assertIsNotNone(eng._stock)

                    if todo_items > 0:
                        body_words = max(1, todo_item_chars // len("todo_detail "))
                        agent._todo_store.write(
                            [
                                {
                                    "id": f"t{i:02d}",
                                    "content": f"TODO_ITEM_{i:02d} " + ("todo_detail " * body_words),
                                    "status": "pending",
                                }
                                for i in range(todo_items)
                            ]
                        )
                        snapshot = agent._todo_store.format_for_injection() or ""
                        self.assertTrue(
                            bool(snapshot),
                            f"gate:todo_recovery_{case_label}_snapshot_live",
                        )
                        if todo_items == 40:
                            self.assertGreaterEqual(
                                len(snapshot),
                                15000,
                                "gate:todo_recovery_large_snapshot_ge_15k_chars",
                            )
                    else:
                        self.assertFalse(
                            bool(agent._todo_store.format_for_injection()),
                            "gate:todo_recovery_no_todo_snapshot_empty",
                        )

                    effective_budget = min(eng.threshold_tokens, eng.context_length)
                    protect_first = int(getattr(eng, "protect_first_n", 3) or 3)
                    protect_last = int(getattr(eng, "protect_last_n", 6) or 6)
                    preamble_turns = max(0, (protect_first - 5 + 1) // 2)
                    tail_turns = max(12, protect_first + protect_last + 6)
                    user_row = {"role": "user", "content": _USER_MESSAGE}

                    def _build(words: int) -> list[dict[str, Any]]:
                        return _build_x1_seed_history(
                            removable_repeats=400,
                            preamble_turns=preamble_turns,
                            tail_turns=tail_turns,
                            retained_turns=24,
                            retained_words_per_turn=words,
                        )

                    t_lo = selection.count_messages_tokens(_build(10) + [user_row])[0]
                    t_hi = selection.count_messages_tokens(_build(110) + [user_row])[0]
                    per_word = max(0.001, (t_hi - t_lo) / 100.0)
                    words = max(1, int(round(10 + (50000 - t_lo) / per_word)))
                    seed_rows = _build(words)

                    _persist_seed_history(db, session_id, seed_rows)
                    persisted_history = db.get_messages_as_conversation(session_id)
                    frozen_persisted_stripped = _strip_row_id(copy.deepcopy(persisted_history))
                    turn_messages = copy.deepcopy(persisted_history) + [dict(user_row)]
                    rows_before = len(turn_messages)
                    raw_tokens_before = selection.count_messages_tokens(turn_messages)[0]
                    host_tokens_before = agent_model_metadata.estimate_messages_tokens_rough(
                        turn_messages
                    )

                    _admit_agent_turn(agent, admission_ts=time.time())
                    approx_tokens_before = agent_turn_context._preflight_request_tokens(
                        agent,
                        turn_messages,
                        _SYSTEM_PROMPT,
                    )
                    self.assertLessEqual(
                        approx_tokens_before,
                        eng.context_length,
                        f"gate:todo_recovery_{case_label}_approx_within_window",
                    )

                    precompile = selection.compile_for_budget(
                        turn_messages,
                        window=effective_budget,
                        allow_restart_hint=False,
                    )
                    self.assertEqual(
                        precompile.status,
                        "fit_changed",
                        f"gate:todo_recovery_{case_label}_precompile_fit_changed",
                    )
                    self.assertIsNotNone(precompile.rows)
                    assert precompile.rows is not None
                    self.assertEqual(
                        len(precompile.rows),
                        rows_before,
                        f"gate:todo_recovery_{case_label}_precompile_same_rows",
                    )
                    host_compiled = agent_model_metadata.estimate_messages_tokens_rough(
                        precompile.rows
                    )
                    self.assertLessEqual(
                        precompile.tokens * 100,
                        raw_tokens_before * 90,
                        f"gate:todo_recovery_{case_label}_engine_cut_ge_10pct",
                    )
                    self.assertLessEqual(
                        host_compiled * 100,
                        host_tokens_before * 90,
                        f"gate:todo_recovery_{case_label}_host_cut_ge_10pct",
                    )

                    transport = _SyntheticChatCompletionsTransport()
                    _, assembled, _ = _assemble_and_capture_chat_messages(
                        agent,
                        turn_messages,
                        current_turn_user_idx=len(turn_messages) - 1,
                        active_system_prompt=_SYSTEM_PROMPT,
                        transport=transport,
                        api_request_id=f"todo_rec_{case_label}_req_1",
                        effective_task_id=f"todo_rec_{case_label}_task_1",
                        turn_id=f"todo_rec_{case_label}_turn_1",
                    )
                    api_messages = copy.deepcopy(assembled.api_messages)

                    error_msg = (
                        f"This model's maximum context length is {eng.context_length} tokens. "
                        f"However, your messages resulted in {eng.context_length + 4096} tokens."
                    )
                    api_error = _SyntheticOverflowError(error_msg, status_code=400)
                    classified, used_host_classifier = _classify_overflow_error(
                        agent_error_classifier,
                        api_error,
                        status_code=400,
                    )
                    self.assertTrue(
                        used_host_classifier,
                        f"gate:todo_recovery_{case_label}_used_host_classifier",
                    )
                    retry_state = _construct_turn_retry_state(agent_turn_retry_state)
                    pos_args, kw_args = self._bind_recover_from_overflow_args(
                        agent_turn_overflow.recover_from_overflow,
                        {
                            "agent": agent,
                            "api_error": api_error,
                            "classified": classified,
                            "_retry": retry_state,
                            "retry": retry_state,
                            "status_code": 400,
                            "error_msg": error_msg,
                            "wrapped_output_cap_budget": None,
                            "messages": turn_messages,
                            "api_messages": api_messages,
                            "system_message": _SYSTEM_PROMPT,
                            "active_system_prompt": _SYSTEM_PROMPT,
                            "conversation_history": persisted_history,
                            "approx_tokens": approx_tokens_before,
                            "compression_attempts": 0,
                            "max_compression_attempts": 3,
                            "api_call_count": 1,
                            "effective_task_id": f"todo_rec_{case_label}_task_1",
                        },
                        gate_prefix=f"todo_rec_{case_label}",
                    )
                    if "wrapped_output_cap_budget" in kw_args:
                        kw_args["wrapped_output_cap_budget"] = None

                    aux_calls, stub_aux = _make_aux_llm_stub(
                        "Compact overflow recovery summary with live todo list."
                    )
                    with (
                        mock.patch.object(
                            eng._stock,
                            "compress",
                            wraps=eng._stock.compress,
                        ) as stock_spy,
                        mock.patch.object(
                            agent_auxiliary_client,
                            "call_llm",
                            side_effect=stub_aux,
                        ),
                    ):
                        verdict = agent_turn_overflow.recover_from_overflow(*pos_args, **kw_args)
                        stock_calls = stock_spy.call_count

                    db.close()
                    db_closed = True
                finally:
                    if not db_closed:
                        db.close()

                verdict_action = getattr(verdict, "action", None)
                verdict_result = getattr(verdict, "result", None)
                verdict_messages = getattr(verdict, "messages", None)

                self.assertEqual(stock_calls, 0, f"gate:todo_recovery_{case_label}_stock_zero")
                self.assertEqual(
                    verdict_action,
                    "break",
                    f"gate:todo_recovery_{case_label}_first_pass_break",
                )
                self.assertIsNone(
                    verdict_result,
                    f"gate:todo_recovery_{case_label}_no_compression_exhausted",
                )
                self.assertIsInstance(verdict_messages, list)
                assert isinstance(verdict_messages, list)
                host_tokens_after = agent_model_metadata.estimate_messages_tokens_rough(
                    verdict_messages
                )
                shrank_host = bool(
                    len(verdict_messages) < rows_before
                    or (host_tokens_after > 0 and host_tokens_after < host_tokens_before * 0.95)
                )
                self.assertTrue(shrank_host, f"gate:todo_recovery_{case_label}_conversation_shrank")

                if expect_aux:
                    self.assertEqual(
                        len(aux_calls),
                        1,
                        f"gate:todo_recovery_{case_label}_aux_tried_once",
                    )
                    self.assertIn(
                        "[HCC COMPACTED SUMMARY]",
                        _flatten_rows(verdict_messages),
                        f"gate:todo_recovery_{case_label}_summary_present",
                    )
                    self.assertLess(
                        len(verdict_messages),
                        rows_before,
                        f"gate:todo_recovery_{case_label}_rows_reduced",
                    )
                else:
                    self.assertEqual(
                        len(aux_calls),
                        0,
                        f"gate:todo_recovery_{case_label}_direct_commit_aux_zero",
                    )
                    self.assertEqual(
                        len(verdict_messages),
                        rows_before,
                        f"gate:todo_recovery_{case_label}_direct_commit_same_rows",
                    )

                reopened_db = hermes_state.SessionDB(db_path)
                try:
                    reopened_active = reopened_db.get_messages_as_conversation(session_id)
                    reopened_full = reopened_db.get_messages_as_conversation(
                        session_id,
                        include_compacted=True,
                    )
                finally:
                    reopened_db.close()

                self.assertEqual(
                    _canonical_conversation_rows(reopened_active),
                    _canonical_conversation_rows(verdict_messages),
                    f"gate:todo_recovery_{case_label}_db_active_matches_committed",
                )
                self.assertEqual(
                    _strip_row_id(reopened_full[: len(frozen_persisted_stripped)]),
                    frozen_persisted_stripped,
                    f"gate:todo_recovery_{case_label}_originals_retrievable",
                )

    @classmethod
    def _persist_and_reattach_inflight_rows(
        cls,
        db: Any,
        session_id: str,
        rows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Persist rows and reattach live replay and reasoning fields."""
        live_rows = cls._persist_and_reattach_opaque_rows(db, session_id, rows)
        for live_row, src_row in zip(live_rows, rows):
            for key in ("reasoning", "reasoning_content", "codex_message_items"):
                if key in src_row:
                    live_row[key] = copy.deepcopy(src_row[key])
        return live_rows

    @staticmethod
    def _build_inflight_anthropic_single_loop(
        *,
        steps: int,
        tool_words: int,
    ) -> tuple[list[dict[str, Any]], int]:
        """Build earlier history plus one Anthropic-signed tool loop (returns rows and turn-start index)."""
        rows: list[dict[str, Any]] = []
        for i in range(3):
            rows.append(
                {
                    "role": "user",
                    "content": f"PRIOR_ANTH_USER_{i:02d}: check preliminary note {i:02d}.",
                }
            )
            rows.append(
                {
                    "role": "assistant",
                    "content": f"PRIOR_ANTH_ASST_{i:02d}: preliminary note {i:02d} recorded.",
                    "reasoning_details": [
                        {
                            "type": "thinking",
                            "thinking": f"PRIOR_ANTH_THINKING_{i:02d} brief note.",
                            "signature": f"sig_prior_anth_{i:02d}_blob",
                        }
                    ],
                }
            )

        cur_user_idx = len(rows)
        rows.append(
            {
                "role": "user",
                "content": "INFLIGHT_ANTH_USER: audit every module sequentially and summarize findings.",
            }
        )
        for i in range(steps):
            call_id = f"toolu_inflight_anth_{i:02d}"
            target_path = f"src/audit/mod_{i:02d}.py"
            text_body = f"INFLIGHT_ANTH_STEP_{i:02d}: inspecting {target_path}."
            details: list[dict[str, Any]] = [
                {
                    "type": "thinking",
                    "thinking": f"INFLIGHT_ANTH_THINKING_{i:02d} analyzing {target_path}.",
                    "signature": f"sig_inflight_anth_step_{i:02d}_blob",
                }
            ]
            if i % 3 == 0 or i == steps - 1:
                details.append(
                    {
                        "type": "redacted_thinking",
                        "data": f"redacted_inflight_anth_step_{i:02d}_blob",
                    }
                )
            tool_call = {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": json.dumps({"path": target_path}),
                },
            }
            if i % 2 == 0 or i == steps - 1:
                asst_row: dict[str, Any] = {
                    "role": "assistant",
                    "content": text_body,
                    "reasoning": f"INFLIGHT_ANTH_THINKING_{i:02d} analyzing {target_path}.",
                    "reasoning_details": copy.deepcopy(details),
                    "anthropic_content_blocks": [
                        *copy.deepcopy(details),
                        {"type": "text", "text": text_body},
                        {
                            "type": "tool_use",
                            "id": call_id,
                            "name": "read_file",
                            "input": {"path": target_path},
                        },
                    ],
                    "tool_calls": [tool_call],
                }
            else:
                asst_row = {
                    "role": "assistant",
                    "content": [
                        *copy.deepcopy(details),
                        {"type": "text", "text": text_body},
                    ],
                    "tool_calls": [tool_call],
                }
            rows.append(asst_row)
            rows.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": "read_file",
                    "content": (
                        f"FILE {target_path} exit=0\n"
                        f"AUDIT_STEP_{i:02d}_MARKER\n"
                        + (f"audit_step_{i:02d}_payload_token " * tool_words)
                    ),
                }
            )
        return rows, cur_user_idx

    def _assert_inflight_pairs_and_no_reasoning(
        self,
        rows_out: list[dict[str, Any]],
        *,
        cur_user_row: dict[str, Any],
        latest_asst_row: dict[str, Any],
        latest_tool_row: dict[str, Any],
        expected_latest_content: Any,
        gate_prefix: str,
    ) -> None:
        import selection

        # Every tool_call has an immediately following tool result, and no orphan tool row exists.
        idx = 0
        n = len(rows_out)
        while idx < n:
            row = rows_out[idx]
            role = row.get("role")
            self.assertNotEqual(role, "tool", f"gate:{gate_prefix}_no_orphan_tool_at_{idx}")
            tcs = row.get("tool_calls")
            if role == "assistant" and isinstance(tcs, list) and tcs:
                declared = [tc["id"] for tc in tcs]
                j = idx + 1
                matched: list[str] = []
                while j < n and rows_out[j].get("role") == "tool":
                    matched.append(rows_out[j].get("tool_call_id"))
                    j += 1
                self.assertEqual(
                    set(matched),
                    set(declared),
                    f"gate:{gate_prefix}_pair_exact_at_{idx}",
                )
                self.assertEqual(
                    len(matched),
                    len(declared),
                    f"gate:{gate_prefix}_pair_count_at_{idx}",
                )
                idx = j
                continue
            idx += 1

        out_turn_start = selection._current_turn_start_index(rows_out)
        self.assertGreaterEqual(out_turn_start, 0, f"gate:{gate_prefix}_turn_start_found")
        self.assertEqual(
            rows_out[out_turn_start].get("role"),
            cur_user_row.get("role"),
            f"gate:{gate_prefix}_turn_user_role",
        )
        self.assertEqual(
            rows_out[out_turn_start].get("content"),
            cur_user_row.get("content"),
            f"gate:{gate_prefix}_turn_user_content_identical",
        )

        # Latest assistant step + its tool result survive at the end of the turn.
        self.assertGreaterEqual(len(rows_out), out_turn_start + 3, f"gate:{gate_prefix}_latest_step_present")
        out_latest_asst = rows_out[-2]
        out_latest_tool = rows_out[-1]
        self.assertEqual(out_latest_asst.get("role"), "assistant", f"gate:{gate_prefix}_latest_asst_role")
        self.assertEqual(
            out_latest_asst.get("content"),
            expected_latest_content,
            f"gate:{gate_prefix}_latest_asst_content",
        )
        self.assertEqual(
            out_latest_asst.get("tool_calls"),
            latest_asst_row.get("tool_calls"),
            f"gate:{gate_prefix}_latest_asst_tool_calls",
        )
        self.assertEqual(out_latest_tool.get("role"), "tool", f"gate:{gate_prefix}_latest_tool_role")
        self.assertEqual(
            out_latest_tool.get("tool_call_id"),
            latest_tool_row.get("tool_call_id"),
            f"gate:{gate_prefix}_latest_tool_call_id",
        )
        self.assertEqual(
            out_latest_tool.get("tool_name"),
            latest_tool_row.get("name"),
            f"gate:{gate_prefix}_latest_tool_name",
        )
        self.assertEqual(
            out_latest_tool.get("content"),
            latest_tool_row.get("content"),
            f"gate:{gate_prefix}_latest_tool_content",
        )

        # Zero opaque reasoning remains on ANY surviving row of the in-flight turn.
        forbidden_keys = (
            "codex_reasoning_items",
            "reasoning_details",
            "encrypted_content",
            "anthropic_content_blocks",
            "_anthropic_content_blocks",
            "reasoning",
            "reasoning_content",
        )
        for rel_i, row in enumerate(rows_out[out_turn_start:]):
            for key in forbidden_keys:
                self.assertNotIn(
                    key,
                    row,
                    f"gate:{gate_prefix}_no_{key}_on_turn_row_{rel_i}",
                )
            content = row.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        self.assertNotIn(
                            part.get("type"),
                            ("thinking", "redacted_thinking"),
                            f"gate:{gate_prefix}_no_thinking_part_on_turn_row_{rel_i}",
                        )
                        self.assertFalse(
                            bool(part.get("signature")),
                            f"gate:{gate_prefix}_no_signature_part_on_turn_row_{rel_i}",
                        )
                        self.assertFalse(
                            bool(part.get("encrypted_content")),
                            f"gate:{gate_prefix}_no_encrypted_part_on_turn_row_{rel_i}",
                        )

    def _assert_anthropic_inflight_wire_valid(
        self,
        rows_out: list[dict[str, Any]],
        conv_fn: Any,
        *,
        cur_user_text: str,
        latest_call_id: str,
        gate_prefix: str,
    ) -> None:
        for model_tag, model_name in (("sonnet", "claude-sonnet-4-5"), ("opus", "claude-opus-4-6")):
            _sys, wire_msgs = conv_fn(
                copy.deepcopy(rows_out),
                base_url="https://api.anthropic.com",
                model=model_name,
            )
            for idx in range(len(wire_msgs) - 1):
                self.assertNotEqual(
                    wire_msgs[idx]["role"],
                    wire_msgs[idx + 1]["role"],
                    f"gate:{gate_prefix}_{model_tag}_roles_alternate",
                )
            wire_flat = _flatten_rows(wire_msgs)
            for repair_marker in ("(tool call removed)", "(tool result removed)"):
                self.assertNotIn(
                    repair_marker,
                    wire_flat,
                    f"gate:{gate_prefix}_{model_tag}_no_repair_marker",
                )

            seen_latest_use = False
            seen_latest_result = False
            for idx, m in enumerate(wire_msgs):
                content = m.get("content")
                if not isinstance(content, list):
                    continue
                if m.get("role") == "assistant":
                    use_ids = [
                        b.get("id")
                        for b in content
                        if isinstance(b, dict) and b.get("type") == "tool_use"
                    ]
                    if use_ids:
                        self.assertLess(
                            idx + 1,
                            len(wire_msgs),
                            f"gate:{gate_prefix}_{model_tag}_tool_use_has_adjacent_next",
                        )
                        nxt = wire_msgs[idx + 1]
                        self.assertEqual(
                            nxt.get("role"),
                            "user",
                            f"gate:{gate_prefix}_{model_tag}_tool_result_is_user",
                        )
                        nxt_content = nxt.get("content") if isinstance(nxt.get("content"), list) else []
                        res_ids = [
                            b.get("tool_use_id")
                            for b in nxt_content
                            if isinstance(b, dict) and b.get("type") == "tool_result"
                        ]
                        self.assertEqual(
                            set(use_ids),
                            set(res_ids),
                            f"gate:{gate_prefix}_{model_tag}_adjacent_tool_use_result_match",
                        )
                        if latest_call_id in use_ids:
                            seen_latest_use = True
                elif m.get("role") == "user":
                    res_ids = [
                        b.get("tool_use_id")
                        for b in content
                        if isinstance(b, dict) and b.get("type") == "tool_result"
                    ]
                    if res_ids:
                        self.assertGreater(
                            idx,
                            0,
                            f"gate:{gate_prefix}_{model_tag}_tool_result_has_prev",
                        )
                        prev = wire_msgs[idx - 1]
                        self.assertEqual(
                            prev.get("role"),
                            "assistant",
                            f"gate:{gate_prefix}_{model_tag}_tool_result_prev_assistant",
                        )
                        prev_content = prev.get("content") if isinstance(prev.get("content"), list) else []
                        use_ids = [
                            b.get("id")
                            for b in prev_content
                            if isinstance(b, dict) and b.get("type") == "tool_use"
                        ]
                        self.assertEqual(
                            set(res_ids),
                            set(use_ids),
                            f"gate:{gate_prefix}_{model_tag}_no_orphan_tool_result",
                        )
                        if latest_call_id in res_ids:
                            seen_latest_result = True

            self.assertTrue(
                seen_latest_use,
                f"gate:{gate_prefix}_{model_tag}_latest_tool_use_present",
            )
            self.assertTrue(
                seen_latest_result,
                f"gate:{gate_prefix}_{model_tag}_latest_tool_result_present",
            )

            loop_user_idx = next(
                (
                    i
                    for i in range(len(wire_msgs) - 1, -1, -1)
                    if wire_msgs[i].get("role") == "user"
                    and cur_user_text in _flatten_rows([wire_msgs[i]])
                ),
                None,
            )
            self.assertIsNotNone(loop_user_idx, f"gate:{gate_prefix}_{model_tag}_cur_user_on_wire")
            assert loop_user_idx is not None
            for m in wire_msgs[loop_user_idx:]:
                content = m.get("content")
                if isinstance(content, list):
                    for blk in content:
                        if isinstance(blk, dict):
                            self.assertNotIn(
                                blk.get("type"),
                                ("thinking", "redacted_thinking"),
                                f"gate:{gate_prefix}_{model_tag}_no_thinking_in_inflight_loop",
                            )

    def test_inflight_anthropic_single_loop_compacts_all_legs(self) -> None:
        """An Anthropic-signed in-flight tool loop that alone exceeds the window compacts on automatic over-window, recovery, and manual legs with zero stock calls, no PreflightCompressionTimedOut, no compression_exhausted, intact pairs, and full in-turn reasoning removal."""
        import selection

        rows, cur_user_idx = self._build_inflight_anthropic_single_loop(
            steps=29,
            tool_words=380,
        )
        turn_alone_tokens = selection.count_messages_tokens(rows[cur_user_idx:])[0]
        self.assertGreater(
            turn_alone_tokens,
            64000,
            "gate:inflight_anth_precondition_turn_alone_over_window",
        )
        cur_user_row = copy.deepcopy(rows[cur_user_idx])
        latest_asst_row = copy.deepcopy(rows[-2])
        latest_tool_row = copy.deepcopy(rows[-1])
        latest_call_id = latest_asst_row["tool_calls"][0]["id"]
        expected_latest_content = copy.deepcopy(latest_asst_row["content"])

        # 1. Automatic over-window leg.
        home_auto = self.root / "hermes_home_inflight_anth_auto"
        with (
            self.subTest(leg="automatic_over_window"),
            mock.patch.dict(os.environ, self._isolated_env(home_auto)),
        ):
            home_auto.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_auto)
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import anthropic_message_convert as agent_anth_conv
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import conversation_compression as agent_conv_comp
            from agent import turn_context as agent_turn_context

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_anth_conv, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_conv_comp, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)

            _write_config(
                home_auto,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            db_path = home_auto / "state.db"
            sid = "inflight_anth_auto_1"
            db = hermes_state.SessionDB(db_path)
            try:
                db.create_session(sid, "cli")
                agent = _build_isolated_agent(
                    home_auto,
                    self.work_cwd,
                    session_db=db,
                    session_id=sid,
                )
                eng = agent.context_compressor
                live_rows = self._persist_and_reattach_inflight_rows(db, sid, rows)
                raw_tok = selection.count_messages_tokens(live_rows)[0]
                self.assertGreater(raw_tok, eng.context_length, "gate:inflight_anth_auto_over_window")

                _admit_agent_turn(agent, admission_ts=time.time())
                host_tok_before = agent_turn_context._preflight_request_tokens(
                    agent,
                    copy.deepcopy(live_rows),
                    _SYSTEM_PROMPT,
                )
                aux_calls, stub_aux = _make_aux_llm_stub(
                    "Compact summary of earlier Anthropic in-flight tool steps."
                )
                raised_timeout = False
                out_msgs: list[dict[str, Any]] | None = None
                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    try:
                        out_msgs, _ = agent_conv_comp.compress_context(
                            agent,
                            copy.deepcopy(live_rows),
                            _SYSTEM_PROMPT,
                            approx_tokens=raw_tok + 200,
                            task_id="inflight_anth_auto_task",
                            force=False,
                            bypass_cooldown=False,
                        )
                    except agent_turn_context.PreflightCompressionTimedOut:
                        raised_timeout = True
                    stock_calls = stock_spy.call_count

                self.assertFalse(raised_timeout, "gate:inflight_anth_auto_no_preflight_timeout")
                self.assertIsInstance(out_msgs, list, "gate:inflight_anth_auto_output_list")
                assert isinstance(out_msgs, list)
                self.assertEqual(stock_calls, 0, "gate:inflight_anth_auto_stock_zero")
                host_tok_after = agent_turn_context._preflight_request_tokens(
                    agent,
                    out_msgs,
                    _SYSTEM_PROMPT,
                )
                self.assertLessEqual(
                    len(out_msgs),
                    len(live_rows),
                    "gate:inflight_anth_auto_no_row_growth",
                )
                if len(out_msgs) == len(live_rows):
                    self.assertLess(
                        host_tok_after,
                        host_tok_before,
                        "gate:inflight_anth_auto_inplace_host_tokens_reduced",
                    )
                    self.assertLessEqual(
                        host_tok_after,
                        eng.context_length,
                        "gate:inflight_anth_auto_inplace_request_fits_window",
                    )
                out_tok = selection.count_messages_tokens(out_msgs)[0]
                self.assertLess(out_tok, raw_tok, "gate:inflight_anth_auto_fewer_tokens")
                self.assertLessEqual(out_tok, eng.threshold_tokens, "gate:inflight_anth_auto_fits_target")
                self.assertLessEqual(
                    host_tok_after,
                    eng.context_length,
                    "gate:inflight_anth_auto_request_fits_window",
                )
                self.assertGreaterEqual(len(aux_calls), 1, "gate:inflight_anth_auto_aux_called")
                aux_flat = _flatten_rows(aux_calls[0]["messages"])
                self.assertNotIn("sig_inflight_anth_", aux_flat, "gate:inflight_anth_auto_no_sig_to_aux")
                self.assertNotIn("redacted_inflight_anth_", aux_flat, "gate:inflight_anth_auto_no_redacted_to_aux")
                self.assertNotIn("INFLIGHT_ANTH_THINKING_", aux_flat, "gate:inflight_anth_auto_no_thinking_to_aux")
                self._assert_inflight_pairs_and_no_reasoning(
                    out_msgs,
                    cur_user_row=cur_user_row,
                    latest_asst_row=latest_asst_row,
                    latest_tool_row=latest_tool_row,
                    expected_latest_content=expected_latest_content,
                    gate_prefix="inflight_anth_auto",
                )
                self._assert_anthropic_inflight_wire_valid(
                    out_msgs,
                    agent_anth_conv.convert_messages_to_anthropic,
                    cur_user_text=str(cur_user_row["content"]),
                    latest_call_id=latest_call_id,
                    gate_prefix="inflight_anth_auto",
                )
            finally:
                db.close()

        # 2. Provider-overflow recovery leg (bypass_cooldown=True).
        home_rec = self.root / "hermes_home_inflight_anth_recovery"
        with (
            self.subTest(leg="provider_overflow_recovery"),
            mock.patch.dict(os.environ, self._isolated_env(home_rec)),
        ):
            home_rec.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_rec)
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import anthropic_message_convert as agent_anth_conv
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import error_classifier as agent_error_classifier
            from agent import model_metadata as agent_model_metadata
            from agent import turn_context as agent_turn_context
            from agent import turn_overflow as agent_turn_overflow
            from agent import turn_retry_state as agent_turn_retry_state

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_anth_conv, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_error_classifier, hermes_src)
            _assert_hermes_module_identity(agent_model_metadata, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_overflow, hermes_src)
            _assert_hermes_module_identity(agent_turn_retry_state, hermes_src)

            _write_config(
                home_rec,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            db_path = home_rec / "state.db"
            sid = "inflight_anth_recovery_1"
            db = hermes_state.SessionDB(db_path)
            try:
                db.create_session(sid, "cli")
                agent = _build_isolated_agent(
                    home_rec,
                    self.work_cwd,
                    session_db=db,
                    session_id=sid,
                )
                eng = agent.context_compressor
                live_rows = self._persist_and_reattach_inflight_rows(db, sid, rows)
                frozen_live_rows = copy.deepcopy(live_rows)
                raw_tok = selection.count_messages_tokens(frozen_live_rows)[0]
                approx_before = agent_model_metadata.estimate_messages_tokens_rough(frozen_live_rows)
                api_messages = [{"role": "system", "content": _SYSTEM_PROMPT}] + copy.deepcopy(frozen_live_rows)

                _admit_agent_turn(agent, admission_ts=time.time())
                host_tok_before = agent_turn_context._preflight_request_tokens(
                    agent,
                    copy.deepcopy(frozen_live_rows),
                    _SYSTEM_PROMPT,
                )
                error_msg = (
                    f"This model's maximum context length is {eng.context_length} tokens. "
                    f"However, your messages resulted in {eng.context_length + 8192} tokens."
                )
                api_error = _SyntheticOverflowError(error_msg, status_code=400)
                classified, used_host = _classify_overflow_error(
                    agent_error_classifier,
                    api_error,
                    status_code=400,
                )
                self.assertTrue(used_host, "gate:inflight_anth_rec_used_host_classifier")
                retry_state = _construct_turn_retry_state(agent_turn_retry_state)
                pos_args, kw_args = self._bind_recover_from_overflow_args(
                    agent_turn_overflow.recover_from_overflow,
                    {
                        "agent": agent,
                        "api_error": api_error,
                        "classified": classified,
                        "_retry": retry_state,
                        "retry": retry_state,
                        "status_code": 400,
                        "error_msg": error_msg,
                        "wrapped_output_cap_budget": None,
                        "messages": live_rows,
                        "api_messages": api_messages,
                        "system_message": _SYSTEM_PROMPT,
                        "active_system_prompt": _SYSTEM_PROMPT,
                        "conversation_history": live_rows,
                        "approx_tokens": approx_before,
                        "compression_attempts": 0,
                        "max_compression_attempts": 3,
                        "api_call_count": 1,
                        "effective_task_id": "inflight_anth_rec_task",
                    },
                    gate_prefix="inflight_anth_rec",
                )
                if "wrapped_output_cap_budget" in kw_args:
                    kw_args["wrapped_output_cap_budget"] = None

                aux_calls, stub_aux = _make_aux_llm_stub(
                    "Compact recovery summary of earlier Anthropic in-flight tool steps."
                )
                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    verdict = agent_turn_overflow.recover_from_overflow(*pos_args, **kw_args)
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, "gate:inflight_anth_rec_stock_zero")
                self.assertEqual(getattr(verdict, "action", None), "break", "gate:inflight_anth_rec_break")
                self.assertIsNone(getattr(verdict, "result", None), "gate:inflight_anth_rec_no_exhausted")
                verdict_msgs = verdict.messages
                host_tok_after = agent_turn_context._preflight_request_tokens(
                    agent,
                    verdict_msgs,
                    _SYSTEM_PROMPT,
                )
                self.assertLessEqual(
                    len(verdict_msgs),
                    len(frozen_live_rows),
                    "gate:inflight_anth_rec_no_row_growth",
                )
                if len(verdict_msgs) == len(frozen_live_rows):
                    self.assertLess(
                        host_tok_after,
                        host_tok_before,
                        "gate:inflight_anth_rec_inplace_host_tokens_reduced",
                    )
                    self.assertLessEqual(
                        host_tok_after,
                        eng.context_length,
                        "gate:inflight_anth_rec_inplace_request_fits_window",
                    )
                out_tok = selection.count_messages_tokens(verdict_msgs)[0]
                self.assertLess(out_tok, raw_tok, "gate:inflight_anth_rec_fewer_tokens")
                self.assertLessEqual(out_tok, eng.threshold_tokens, "gate:inflight_anth_rec_fits_target")
                self.assertLessEqual(
                    host_tok_after,
                    eng.context_length,
                    "gate:inflight_anth_rec_request_fits_window",
                )
                self.assertEqual(len(aux_calls), 1, "gate:inflight_anth_rec_aux_once")
                aux_flat = _flatten_rows(aux_calls[0]["messages"])
                self.assertNotIn("sig_inflight_anth_", aux_flat, "gate:inflight_anth_rec_no_sig_to_aux")
                self.assertNotIn("redacted_inflight_anth_", aux_flat, "gate:inflight_anth_rec_no_redacted_to_aux")
                self._assert_inflight_pairs_and_no_reasoning(
                    verdict_msgs,
                    cur_user_row=cur_user_row,
                    latest_asst_row=latest_asst_row,
                    latest_tool_row=latest_tool_row,
                    expected_latest_content=expected_latest_content,
                    gate_prefix="inflight_anth_rec",
                )
                self._assert_anthropic_inflight_wire_valid(
                    verdict_msgs,
                    agent_anth_conv.convert_messages_to_anthropic,
                    cur_user_text=str(cur_user_row["content"]),
                    latest_call_id=latest_call_id,
                    gate_prefix="inflight_anth_rec",
                )
            finally:
                db.close()

        # 3. Manual /compress leg (force=True, compression.enabled=false).
        home_man = self.root / "hermes_home_inflight_anth_manual"
        with (
            self.subTest(leg="manual_compress"),
            mock.patch.dict(os.environ, self._isolated_env(home_man)),
        ):
            home_man.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_man)
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import anthropic_message_convert as agent_anth_conv
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import conversation_compression as agent_conv_comp
            from agent import conversation_compression_manual as agent_manual_comp
            from agent import turn_context as agent_turn_context

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_anth_conv, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_conv_comp, hermes_src)
            _assert_hermes_module_identity(agent_manual_comp, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)

            _write_config(
                home_man,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: false\n"
                ),
                context_length=64000,
            )
            db_path = home_man / "state.db"
            sid = "inflight_anth_manual_1"
            db = hermes_state.SessionDB(db_path)
            try:
                db.create_session(sid, "cli")
                agent = _build_isolated_agent(
                    home_man,
                    self.work_cwd,
                    session_db=db,
                    session_id=sid,
                )
                eng = agent.context_compressor
                live_rows = self._persist_and_reattach_inflight_rows(db, sid, rows)
                frozen_live_rows = copy.deepcopy(live_rows)
                raw_tok = selection.count_messages_tokens(frozen_live_rows)[0]
                _admit_agent_turn(agent, admission_ts=time.time())
                host_tok_before = agent_turn_context._preflight_request_tokens(
                    agent,
                    copy.deepcopy(frozen_live_rows),
                    _SYSTEM_PROMPT,
                )
                aux_calls, stub_aux = _make_aux_llm_stub(
                    "Compact manual summary of earlier Anthropic in-flight tool steps."
                )
                req = agent_manual_comp.parse_compress_args("")
                prev_sid = agent.session_id

                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    manual_result = _invoke_compress_now(
                        agent_manual_comp.compress_now,
                        agent=agent,
                        conversation_history=live_rows,
                        request=req,
                        task_id=sid,
                    )
                    _apply_manual_compress_result(
                        agent=agent,
                        result=manual_result,
                        prev_session_id=prev_sid,
                        conv_comp_mod=agent_conv_comp,
                    )
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, "gate:inflight_anth_manual_stock_zero")
                self.assertEqual(
                    manual_result.status,
                    "compressed",
                    "gate:inflight_anth_manual_status_compressed",
                )
                after_msgs = manual_result.after_messages
                host_tok_after = agent_turn_context._preflight_request_tokens(
                    agent,
                    after_msgs,
                    _SYSTEM_PROMPT,
                )
                self.assertLessEqual(
                    len(after_msgs),
                    len(frozen_live_rows),
                    "gate:inflight_anth_manual_no_row_growth",
                )
                if len(after_msgs) == len(frozen_live_rows):
                    self.assertLess(
                        host_tok_after,
                        host_tok_before,
                        "gate:inflight_anth_manual_inplace_host_tokens_reduced",
                    )
                    self.assertLessEqual(
                        host_tok_after,
                        eng.context_length,
                        "gate:inflight_anth_manual_inplace_request_fits_window",
                    )
                out_tok = selection.count_messages_tokens(after_msgs)[0]
                self.assertLess(out_tok, raw_tok, "gate:inflight_anth_manual_fewer_tokens")
                self.assertLessEqual(out_tok, eng.threshold_tokens, "gate:inflight_anth_manual_fits_target")
                self.assertLessEqual(
                    host_tok_after,
                    eng.context_length,
                    "gate:inflight_anth_manual_request_fits_window",
                )
                self.assertEqual(len(aux_calls), 1, "gate:inflight_anth_manual_aux_once")
                aux_flat = _flatten_rows(aux_calls[0]["messages"])
                self.assertNotIn("sig_inflight_anth_", aux_flat, "gate:inflight_anth_manual_no_sig_to_aux")
                self.assertNotIn("redacted_inflight_anth_", aux_flat, "gate:inflight_anth_manual_no_redacted_to_aux")
                self._assert_inflight_pairs_and_no_reasoning(
                    after_msgs,
                    cur_user_row=cur_user_row,
                    latest_asst_row=latest_asst_row,
                    latest_tool_row=latest_tool_row,
                    expected_latest_content=expected_latest_content,
                    gate_prefix="inflight_anth_manual",
                )
                self._assert_anthropic_inflight_wire_valid(
                    after_msgs,
                    agent_anth_conv.convert_messages_to_anthropic,
                    cur_user_text=str(cur_user_row["content"]),
                    latest_call_id=latest_call_id,
                    gate_prefix="inflight_anth_manual",
                )
            finally:
                db.close()

    @staticmethod
    def _build_inflight_codex_single_loop(
        *,
        steps: int,
        tool_words: int,
    ) -> tuple[list[dict[str, Any]], int]:
        """Build earlier history plus one Codex-encrypted tool loop (returns rows and turn-start index)."""
        rows: list[dict[str, Any]] = []
        for i in range(3):
            rows.append(
                {
                    "role": "user",
                    "content": f"PRIOR_CODEX_USER_{i:02d}: check preliminary note {i:02d}.",
                }
            )
            rows.append(
                {
                    "role": "assistant",
                    "content": f"PRIOR_CODEX_ASST_{i:02d}: preliminary note {i:02d} recorded.",
                    "codex_reasoning_items": [
                        {
                            "type": "reasoning",
                            "id": f"rs_prior_codex_{i:02d}",
                            "encrypted_content": f"enc_prior_codex_{i:02d}_ciphertext",
                            "summary": [{"type": "summary_text", "text": f"prior {i:02d}"}],
                            "_issuer_kind": "codex_backend",
                            "_issuer_model": "gpt-5.4",
                            "_codex_output_index": 0,
                        }
                    ],
                }
            )

        cur_user_idx = len(rows)
        rows.append(
            {
                "role": "user",
                "content": "INFLIGHT_CODEX_USER: audit every module sequentially and summarize findings.",
            }
        )
        for i in range(steps):
            call_id = f"call_inflight_codex_{i:02d}"
            target_path = f"src/audit/codex_mod_{i:02d}.py"
            step_text = f"INFLIGHT_CODEX_STEP_{i:02d}: inspecting {target_path}."
            asst_row: dict[str, Any] = {
                "role": "assistant",
                "content": step_text,
                "codex_reasoning_items": [
                    {
                        "type": "reasoning",
                        "id": f"rs_inflight_codex_{i:02d}",
                        "encrypted_content": f"enc_inflight_codex_step_{i:02d}_ciphertext",
                        "summary": [{"type": "summary_text", "text": f"inflight step {i:02d}"}],
                        "_issuer_kind": "codex_backend",
                        "_issuer_model": "gpt-5.4",
                        "_codex_output_index": 0,
                    }
                ],
                "codex_message_items": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "id": f"msg_inflight_codex_{i:02d}",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": step_text}],
                    }
                ],
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": target_path}),
                        },
                    }
                ],
            }
            if i % 4 == 0 or i == steps - 1:
                asst_row["encrypted_content"] = f"enc_inflight_codex_row_{i:02d}_ciphertext"
            rows.append(asst_row)
            rows.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": "read_file",
                    "content": (
                        f"FILE {target_path} exit=0\n"
                        f"CODEX_AUDIT_STEP_{i:02d}_MARKER\n"
                        + (f"codex_step_{i:02d}_payload_token " * tool_words)
                    ),
                }
            )
        return rows, cur_user_idx

    @staticmethod
    def _make_marked_aux_llm_stub(
        base_summary_text: str,
        *,
        marker_prefix: str,
    ) -> tuple[list[dict[str, Any]], Any]:
        aux_calls: list[dict[str, Any]] = []

        def _stub_call_llm(*args: Any, **kwargs: Any) -> Any:
            marker = f"{marker_prefix}_{len(aux_calls) + 1:02d}"
            response_text = f"{base_summary_text} [{marker}]"
            aux_calls.append(
                {
                    "args": copy.deepcopy(args),
                    "task": kwargs.get("task"),
                    "messages": copy.deepcopy(kwargs.get("messages")),
                    "max_tokens": kwargs.get("max_tokens"),
                    "timeout": kwargs.get("timeout"),
                    "marker": marker,
                    "response_text": response_text,
                }
            )
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(
                            content=response_text,
                            reasoning_content=None,
                        )
                    )
                ]
            )

        return aux_calls, _stub_call_llm

    def _assert_codex_inflight_wire_valid(
        self,
        rows_out: list[dict[str, Any]],
        to_responses_fn: Any,
        *,
        orig_rows: list[dict[str, Any]],
        orig_turn_start: int,
        aux_calls: list[dict[str, Any]],
        latest_call_id: str,
        gate_prefix: str,
    ) -> None:
        import selection

        # Derive eligible older in-flight steps strictly from the original fixture.
        orig_turn_user_text = str(orig_rows[orig_turn_start].get("content", ""))
        orig_asst_steps: list[tuple[str, dict[str, Any]]] = []
        orig_prose_by_call_id: dict[str, str] = {}
        orig_call_pairs_by_call_id: dict[str, list[tuple[str, str]]] = {}
        orig_name_by_call_id: dict[str, str] = {}
        orig_other_msg_items_by_call_id: dict[str, list[Any]] = {}
        for row in orig_rows[orig_turn_start + 1 :]:
            if row.get("role") != "assistant":
                continue
            tcs = row.get("tool_calls")
            self.assertIsInstance(tcs, list, f"gate:{gate_prefix}_codex_orig_asst_has_tool_calls")
            assert isinstance(tcs, list)
            call_pairs: list[tuple[str, str]] = []
            for tc in tcs:
                self.assertIsInstance(tc, dict, f"gate:{gate_prefix}_codex_orig_tc_dict")
                cid = tc.get("id")
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                cname = fn.get("name")
                self.assertIsInstance(cid, str, f"gate:{gate_prefix}_codex_orig_tc_id")
                self.assertIsInstance(cname, str, f"gate:{gate_prefix}_codex_orig_tc_name")
                assert isinstance(cid, str) and isinstance(cname, str)
                call_pairs.append((cid, cname))
                orig_name_by_call_id[cid] = cname
            self.assertEqual(len(call_pairs), 1, f"gate:{gate_prefix}_codex_orig_single_call_step")
            step_call_id = call_pairs[0][0]
            step_prose = str(row.get("content", ""))
            self.assertTrue(bool(step_prose.strip()), f"gate:{gate_prefix}_codex_orig_prose_nonempty")
            orig_other_items: list[Any] = []
            for item in row.get("codex_message_items") or ():
                if (
                    isinstance(item, dict)
                    and item.get("type") == "message"
                    and item.get("role", "assistant") == "assistant"
                ):
                    continue
                if isinstance(item, dict):
                    orig_other_items.append(
                        {k: copy.deepcopy(v) for k, v in item.items() if k != "id"}
                    )
                else:
                    orig_other_items.append(copy.deepcopy(item))
            orig_asst_steps.append((step_call_id, row))
            orig_prose_by_call_id[step_call_id] = step_prose
            orig_call_pairs_by_call_id[step_call_id] = call_pairs
            orig_other_msg_items_by_call_id[step_call_id] = orig_other_items

        self.assertGreaterEqual(len(orig_asst_steps), 2, f"gate:{gate_prefix}_codex_orig_has_older_steps")
        self.assertEqual(
            orig_asst_steps[-1][0],
            latest_call_id,
            f"gate:{gate_prefix}_codex_orig_latest_call_id_matches",
        )
        older_fixture_call_ids = [cid for cid, _ in orig_asst_steps[:-1]]

        # Bind the actual committed summary row to its unique auxiliary request (never a union).
        aux_markers = [call.get("marker") for call in aux_calls]
        self.assertEqual(
            len(aux_markers),
            len(set(aux_markers)),
            f"gate:{gate_prefix}_codex_aux_markers_distinct",
        )
        summary_rows = [
            row
            for row in rows_out
            if row.get("role") == "assistant"
            and str(row.get("content", "")).lstrip().startswith("[HCC COMPACTED SUMMARY]")
        ]
        self.assertEqual(
            len(summary_rows),
            1,
            f"gate:{gate_prefix}_codex_single_committed_summary_row",
        )
        committed_summary_text = str(summary_rows[0].get("content", ""))
        matched_aux_calls = [
            call
            for call in aux_calls
            if isinstance(call.get("marker"), str)
            and bool(call["marker"])
            and call["marker"] in committed_summary_text
            and isinstance(call.get("response_text"), str)
            and call["response_text"] in committed_summary_text
        ]
        self.assertEqual(
            len(matched_aux_calls),
            1,
            f"gate:{gate_prefix}_codex_committed_summary_binds_unique_aux_request",
        )
        committed_aux_messages = matched_aux_calls[0].get("messages")
        self.assertIsInstance(
            committed_aux_messages,
            list,
            f"gate:{gate_prefix}_codex_committed_aux_messages_list",
        )
        self.assertTrue(
            bool(committed_aux_messages),
            f"gate:{gate_prefix}_codex_committed_aux_messages_nonempty",
        )
        committed_aux_flat = _flatten_rows(committed_aux_messages)
        self.assertNotIn(
            "enc_inflight_codex_",
            committed_aux_flat,
            f"gate:{gate_prefix}_codex_committed_aux_no_enc",
        )
        self.assertNotIn(
            orig_prose_by_call_id[latest_call_id],
            committed_aux_flat,
            f"gate:{gate_prefix}_codex_latest_prose_not_in_committed_aux",
        )
        self.assertNotIn(
            orig_turn_user_text,
            committed_aux_flat,
            f"gate:{gate_prefix}_codex_turn_user_not_in_committed_aux",
        )

        # Prove covered older non-protected call IDs against that unique committed request alone.
        covered_older_call_ids = [
            cid
            for cid in older_fixture_call_ids
            if orig_prose_by_call_id[cid] in committed_aux_flat
        ]
        self.assertGreaterEqual(
            len(covered_older_call_ids),
            1,
            f"gate:{gate_prefix}_codex_at_least_one_older_step_covered_by_committed_aux",
        )
        self.assertEqual(
            covered_older_call_ids,
            older_fixture_call_ids[: len(covered_older_call_ids)],
            f"gate:{gate_prefix}_codex_covered_older_steps_oldest_first_prefix",
        )
        covered_older_set = frozenset(covered_older_call_ids)

        # Globally on rows_out, no assistant message item may have all-blank text parts.
        for row_i, row in enumerate(rows_out):
            msg_items = row.get("codex_message_items")
            if not isinstance(msg_items, list):
                continue
            for item_i, item in enumerate(msg_items):
                if (
                    isinstance(item, dict)
                    and item.get("type") == "message"
                    and item.get("role", "assistant") == "assistant"
                ):
                    item_content = item.get("content")
                    if isinstance(item_content, list):
                        text_parts = [
                            p.get("text")
                            for p in item_content
                            if isinstance(p, dict) and isinstance(p.get("text"), str)
                        ]
                        self.assertTrue(
                            any(bool(t.strip()) for t in text_parts),
                            f"gate:{gate_prefix}_codex_row_{row_i}_item_{item_i}_no_blank_asst_message_item",
                        )
                    elif isinstance(item_content, str):
                        self.assertTrue(
                            bool(item_content.strip()),
                            f"gate:{gate_prefix}_codex_row_{row_i}_item_{item_i}_no_blank_asst_message_str",
                        )
                    else:
                        self.fail(
                            f"gate:{gate_prefix}_codex_row_{row_i}_item_{item_i}_unexpected_asst_message_content"
                        )

        out_turn_start = selection._current_turn_start_index(rows_out)
        self.assertGreaterEqual(out_turn_start, 0, f"gate:{gate_prefix}_codex_turn_start")
        turn_rows = rows_out[out_turn_start:]
        checked_msg_items = 0
        checked_summarized_emptied = 0
        seen_latest_preserved = False
        for rel_i, row in enumerate(turn_rows):
            if row.get("role") != "assistant":
                continue
            if str(row.get("content", "")).lstrip().startswith("[HCC COMPACTED SUMMARY]"):
                continue
            tcs = row.get("tool_calls")
            self.assertIsInstance(
                tcs,
                list,
                f"gate:{gate_prefix}_codex_turn_row_{rel_i}_keeps_tool_calls",
            )
            assert isinstance(tcs, list)
            row_call_pairs: list[tuple[str, str]] = []
            for tc in tcs:
                self.assertIsInstance(tc, dict, f"gate:{gate_prefix}_codex_turn_row_{rel_i}_tc_dict")
                cid = tc.get("id")
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                cname = fn.get("name")
                self.assertIn(
                    cid,
                    orig_call_pairs_by_call_id,
                    f"gate:{gate_prefix}_codex_turn_row_{rel_i}_known_call_id",
                )
                assert isinstance(cid, str) and isinstance(cname, str)
                row_call_pairs.append((cid, cname))
            self.assertEqual(
                len(row_call_pairs),
                1,
                f"gate:{gate_prefix}_codex_turn_row_{rel_i}_single_call",
            )
            row_call_id = row_call_pairs[0][0]
            self.assertEqual(
                row_call_pairs,
                orig_call_pairs_by_call_id[row_call_id],
                f"gate:{gate_prefix}_codex_turn_row_{rel_i}_call_id_and_name_unchanged",
            )
            msg_items = row.get("codex_message_items")
            if row_call_id in covered_older_set:
                checked_summarized_emptied += 1
                self.assertEqual(
                    row.get("content"),
                    "",
                    f"gate:{gate_prefix}_codex_turn_row_{rel_i}_summarized_prose_empty",
                )
                expected_other = orig_other_msg_items_by_call_id[row_call_id]
                self.assertEqual(
                    msg_items,
                    expected_other if expected_other else None,
                    f"gate:{gate_prefix}_codex_turn_row_{rel_i}_summarized_message_items_match_retained_other",
                )
                if not expected_other:
                    self.assertNotIn(
                        "codex_message_items",
                        row,
                        f"gate:{gate_prefix}_codex_turn_row_{rel_i}_summarized_drops_empty_message_items_key",
                    )
                continue

            if row_call_id == latest_call_id:
                seen_latest_preserved = True
            expected_prose = orig_prose_by_call_id[row_call_id]
            self.assertEqual(
                row.get("content"),
                expected_prose,
                f"gate:{gate_prefix}_codex_turn_row_{rel_i}_unsummarized_prose_preserved",
            )
            self.assertIsInstance(
                msg_items,
                list,
                f"gate:{gate_prefix}_codex_turn_row_{rel_i}_keeps_message_items",
            )
            self.assertTrue(
                bool(msg_items),
                f"gate:{gate_prefix}_codex_turn_row_{rel_i}_message_items_nonempty",
            )
            checked_msg_items += 1
            for item_i, item in enumerate(msg_items):
                self.assertIsInstance(item, dict)
                self.assertNotIn(
                    "id",
                    item,
                    f"gate:{gate_prefix}_codex_turn_row_{rel_i}_item_{item_i}_no_id",
                )
                self.assertEqual(
                    item.get("status"),
                    "completed",
                    f"gate:{gate_prefix}_codex_turn_row_{rel_i}_item_{item_i}_status_unchanged",
                )
                self.assertEqual(
                    item.get("content"),
                    [{"type": "output_text", "text": expected_prose}],
                    f"gate:{gate_prefix}_codex_turn_row_{rel_i}_item_{item_i}_content_unchanged",
                )
        self.assertTrue(
            seen_latest_preserved,
            f"gate:{gate_prefix}_codex_latest_preserved_checked",
        )
        self.assertGreaterEqual(
            checked_msg_items,
            1,
            f"gate:{gate_prefix}_codex_checked_at_least_one_message_item",
        )
        self.assertGreaterEqual(
            checked_summarized_emptied,
            1,
            f"gate:{gate_prefix}_codex_checked_at_least_one_summarized_emptied",
        )

        wire_items = to_responses_fn(
            copy.deepcopy(rows_out),
            current_issuer_kind="codex_backend",
            current_issuer_model="gpt-5.4",
            replay_encrypted_reasoning=True,
        )
        fn_calls = [
            it for it in wire_items if isinstance(it, dict) and it.get("type") == "function_call"
        ]
        fn_outputs = [
            it
            for it in wire_items
            if isinstance(it, dict) and it.get("type") == "function_call_output"
        ]
        self.assertEqual(
            sorted(c.get("call_id") for c in fn_calls),
            sorted(o.get("call_id") for o in fn_outputs),
            f"gate:{gate_prefix}_codex_wire_call_ids_paired",
        )
        self.assertIn(
            latest_call_id,
            [c.get("call_id") for c in fn_calls],
            f"gate:{gate_prefix}_codex_wire_latest_call_present",
        )
        for c in fn_calls:
            cid = c.get("call_id")
            if cid in orig_name_by_call_id:
                self.assertEqual(
                    c.get("name"),
                    orig_name_by_call_id[cid],
                    f"gate:{gate_prefix}_codex_wire_call_name_unchanged_{cid}",
                )
        reasoning_items = [
            it for it in wire_items if isinstance(it, dict) and it.get("type") == "reasoning"
        ]
        for ri in reasoning_items:
            self.assertNotIn(
                "enc_inflight_codex_",
                str(ri.get("encrypted_content", "")),
                f"gate:{gate_prefix}_codex_wire_no_inflight_encrypted_reasoning",
            )
        turn_wire_items = to_responses_fn(
            copy.deepcopy(turn_rows),
            current_issuer_kind="codex_backend",
            current_issuer_model="gpt-5.4",
            replay_encrypted_reasoning=True,
        )
        for wire_label, items in (("full_wire", wire_items), ("turn_wire", turn_wire_items)):
            output_texts: list[str] = []
            for it_i, it in enumerate(items):
                if not isinstance(it, dict):
                    continue
                if it.get("type") == "output_text":
                    txt = it.get("text")
                    self.assertTrue(
                        isinstance(txt, str) and bool(txt.strip()),
                        f"gate:{gate_prefix}_codex_{wire_label}_item_{it_i}_no_blank_output_text",
                    )
                    output_texts.append(txt)
                    continue
                if it.get("type") != "message":
                    continue
                content = it.get("content")
                if it.get("role") == "assistant" and isinstance(content, str):
                    self.assertTrue(
                        bool(content.strip()),
                        f"gate:{gate_prefix}_codex_{wire_label}_item_{it_i}_no_blank_asst_text",
                    )
                if isinstance(content, list):
                    if it.get("role") == "assistant":
                        self.assertTrue(
                            bool(content),
                            f"gate:{gate_prefix}_codex_{wire_label}_item_{it_i}_asst_content_nonempty",
                        )
                    for part_i, part in enumerate(content):
                        if isinstance(part, dict) and part.get("type") == "output_text":
                            txt = part.get("text")
                            self.assertTrue(
                                isinstance(txt, str) and bool(txt.strip()),
                                f"gate:{gate_prefix}_codex_{wire_label}_item_{it_i}_part_{part_i}_no_blank_output_text",
                            )
                            output_texts.append(txt)
            self.assertIn(
                orig_prose_by_call_id[latest_call_id],
                output_texts,
                f"gate:{gate_prefix}_codex_{wire_label}_latest_output_text_present",
            )
        turn_wire_asst_ids = [
            it.get("id")
            for it in turn_wire_items
            if isinstance(it, dict)
            and it.get("type") == "message"
            and it.get("role") == "assistant"
            and it.get("id")
        ]
        self.assertEqual(
            turn_wire_asst_ids,
            [],
            f"gate:{gate_prefix}_codex_wire_no_inflight_message_ids",
        )
        full_wire_inflight_ids = [
            it.get("id")
            for it in wire_items
            if isinstance(it, dict)
            and it.get("type") == "message"
            and it.get("role") == "assistant"
            and str(it.get("id") or "").startswith("msg_inflight_codex_")
        ]
        self.assertEqual(
            full_wire_inflight_ids,
            [],
            f"gate:{gate_prefix}_codex_wire_no_inflight_msg_id_on_full_wire",
        )

    def test_inflight_codex_single_loop_compacts_all_legs(self) -> None:
        """A Codex-encrypted in-flight tool loop that alone exceeds the window compacts on automatic over-window, recovery, and manual legs with zero stock calls, no PreflightCompressionTimedOut, no compression_exhausted, intact function_call/output pairs, and full in-turn encrypted reasoning removal."""
        import selection

        rows, cur_user_idx = self._build_inflight_codex_single_loop(
            steps=29,
            tool_words=380,
        )
        turn_alone_tokens = selection.count_messages_tokens(rows[cur_user_idx:])[0]
        self.assertGreater(
            turn_alone_tokens,
            64000,
            "gate:inflight_codex_precondition_turn_alone_over_window",
        )
        cur_user_row = copy.deepcopy(rows[cur_user_idx])
        latest_asst_row = copy.deepcopy(rows[-2])
        latest_tool_row = copy.deepcopy(rows[-1])
        latest_call_id = latest_asst_row["tool_calls"][0]["id"]
        expected_latest_content = copy.deepcopy(latest_asst_row["content"])

        # 1. Automatic over-window leg.
        home_auto = self.root / "hermes_home_inflight_codex_auto"
        with (
            self.subTest(leg="automatic_over_window"),
            mock.patch.dict(os.environ, self._isolated_env(home_auto)),
        ):
            home_auto.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_auto)
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import codex_responses_adapter as agent_codex_adapter
            from agent import conversation_compression as agent_conv_comp
            from agent import turn_context as agent_turn_context

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_codex_adapter, hermes_src)
            _assert_hermes_module_identity(agent_conv_comp, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)

            _write_config(
                home_auto,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            db_path = home_auto / "state.db"
            sid = "inflight_codex_auto_1"
            db = hermes_state.SessionDB(db_path)
            try:
                db.create_session(sid, "cli")
                agent = _build_isolated_agent(
                    home_auto,
                    self.work_cwd,
                    session_db=db,
                    session_id=sid,
                )
                eng = agent.context_compressor
                live_rows = self._persist_and_reattach_inflight_rows(db, sid, rows)
                raw_tok = selection.count_messages_tokens(live_rows)[0]
                self.assertGreater(raw_tok, eng.context_length, "gate:inflight_codex_auto_over_window")

                _admit_agent_turn(agent, admission_ts=time.time())
                host_tok_before = agent_turn_context._preflight_request_tokens(
                    agent,
                    copy.deepcopy(live_rows),
                    _SYSTEM_PROMPT,
                )
                aux_calls, stub_aux = self._make_marked_aux_llm_stub(
                    "Compact summary of earlier Codex in-flight tool steps.",
                    marker_prefix="CODEX_AUTO_AUX_ATTEMPT",
                )
                raised_timeout = False
                out_msgs: list[dict[str, Any]] | None = None
                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    try:
                        out_msgs, _ = agent_conv_comp.compress_context(
                            agent,
                            copy.deepcopy(live_rows),
                            _SYSTEM_PROMPT,
                            approx_tokens=raw_tok + 200,
                            task_id="inflight_codex_auto_task",
                            force=False,
                            bypass_cooldown=False,
                        )
                    except agent_turn_context.PreflightCompressionTimedOut:
                        raised_timeout = True
                    stock_calls = stock_spy.call_count

                self.assertFalse(raised_timeout, "gate:inflight_codex_auto_no_preflight_timeout")
                self.assertIsInstance(out_msgs, list, "gate:inflight_codex_auto_output_list")
                assert isinstance(out_msgs, list)
                self.assertEqual(stock_calls, 0, "gate:inflight_codex_auto_stock_zero")
                host_tok_after = agent_turn_context._preflight_request_tokens(
                    agent,
                    out_msgs,
                    _SYSTEM_PROMPT,
                )
                self.assertLessEqual(
                    len(out_msgs),
                    len(live_rows),
                    "gate:inflight_codex_auto_no_row_growth",
                )
                if len(out_msgs) == len(live_rows):
                    self.assertLess(
                        host_tok_after,
                        host_tok_before,
                        "gate:inflight_codex_auto_inplace_host_tokens_reduced",
                    )
                    self.assertLessEqual(
                        host_tok_after,
                        eng.context_length,
                        "gate:inflight_codex_auto_inplace_request_fits_window",
                    )
                out_tok = selection.count_messages_tokens(out_msgs)[0]
                self.assertLess(out_tok, raw_tok, "gate:inflight_codex_auto_fewer_tokens")
                self.assertLessEqual(out_tok, eng.threshold_tokens, "gate:inflight_codex_auto_fits_target")
                self.assertLessEqual(
                    host_tok_after,
                    eng.context_length,
                    "gate:inflight_codex_auto_request_fits_window",
                )
                self.assertGreaterEqual(len(aux_calls), 1, "gate:inflight_codex_auto_aux_called")
                aux_flat = _flatten_rows(aux_calls[0]["messages"])
                self.assertNotIn("enc_inflight_codex_", aux_flat, "gate:inflight_codex_auto_no_enc_to_aux")
                self._assert_inflight_pairs_and_no_reasoning(
                    out_msgs,
                    cur_user_row=cur_user_row,
                    latest_asst_row=latest_asst_row,
                    latest_tool_row=latest_tool_row,
                    expected_latest_content=expected_latest_content,
                    gate_prefix="inflight_codex_auto",
                )
                self._assert_codex_inflight_wire_valid(
                    out_msgs,
                    agent_codex_adapter._chat_messages_to_responses_input,
                    orig_rows=rows,
                    orig_turn_start=cur_user_idx,
                    aux_calls=aux_calls,
                    latest_call_id=latest_call_id,
                    gate_prefix="inflight_codex_auto",
                )
            finally:
                db.close()

        # 2. Provider-overflow recovery leg (bypass_cooldown=True).
        home_rec = self.root / "hermes_home_inflight_codex_recovery"
        with (
            self.subTest(leg="provider_overflow_recovery"),
            mock.patch.dict(os.environ, self._isolated_env(home_rec)),
        ):
            home_rec.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_rec)
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import codex_responses_adapter as agent_codex_adapter
            from agent import error_classifier as agent_error_classifier
            from agent import model_metadata as agent_model_metadata
            from agent import turn_context as agent_turn_context
            from agent import turn_overflow as agent_turn_overflow
            from agent import turn_retry_state as agent_turn_retry_state

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_codex_adapter, hermes_src)
            _assert_hermes_module_identity(agent_error_classifier, hermes_src)
            _assert_hermes_module_identity(agent_model_metadata, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_overflow, hermes_src)
            _assert_hermes_module_identity(agent_turn_retry_state, hermes_src)

            _write_config(
                home_rec,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            db_path = home_rec / "state.db"
            sid = "inflight_codex_recovery_1"
            db = hermes_state.SessionDB(db_path)
            try:
                db.create_session(sid, "cli")
                agent = _build_isolated_agent(
                    home_rec,
                    self.work_cwd,
                    session_db=db,
                    session_id=sid,
                )
                eng = agent.context_compressor
                live_rows = self._persist_and_reattach_inflight_rows(db, sid, rows)
                frozen_live_rows = copy.deepcopy(live_rows)
                raw_tok = selection.count_messages_tokens(frozen_live_rows)[0]
                approx_before = agent_model_metadata.estimate_messages_tokens_rough(frozen_live_rows)
                api_messages = [{"role": "system", "content": _SYSTEM_PROMPT}] + copy.deepcopy(frozen_live_rows)

                _admit_agent_turn(agent, admission_ts=time.time())
                host_tok_before = agent_turn_context._preflight_request_tokens(
                    agent,
                    copy.deepcopy(frozen_live_rows),
                    _SYSTEM_PROMPT,
                )
                error_msg = (
                    f"This model's maximum context length is {eng.context_length} tokens. "
                    f"However, your messages resulted in {eng.context_length + 8192} tokens."
                )
                api_error = _SyntheticOverflowError(error_msg, status_code=400)
                classified, used_host = _classify_overflow_error(
                    agent_error_classifier,
                    api_error,
                    status_code=400,
                )
                self.assertTrue(used_host, "gate:inflight_codex_rec_used_host_classifier")
                retry_state = _construct_turn_retry_state(agent_turn_retry_state)
                pos_args, kw_args = self._bind_recover_from_overflow_args(
                    agent_turn_overflow.recover_from_overflow,
                    {
                        "agent": agent,
                        "api_error": api_error,
                        "classified": classified,
                        "_retry": retry_state,
                        "retry": retry_state,
                        "status_code": 400,
                        "error_msg": error_msg,
                        "wrapped_output_cap_budget": None,
                        "messages": live_rows,
                        "api_messages": api_messages,
                        "system_message": _SYSTEM_PROMPT,
                        "active_system_prompt": _SYSTEM_PROMPT,
                        "conversation_history": live_rows,
                        "approx_tokens": approx_before,
                        "compression_attempts": 0,
                        "max_compression_attempts": 3,
                        "api_call_count": 1,
                        "effective_task_id": "inflight_codex_rec_task",
                    },
                    gate_prefix="inflight_codex_rec",
                )
                if "wrapped_output_cap_budget" in kw_args:
                    kw_args["wrapped_output_cap_budget"] = None

                aux_calls, stub_aux = self._make_marked_aux_llm_stub(
                    "Compact recovery summary of earlier Codex in-flight tool steps.",
                    marker_prefix="CODEX_REC_AUX_ATTEMPT",
                )
                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    verdict = agent_turn_overflow.recover_from_overflow(*pos_args, **kw_args)
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, "gate:inflight_codex_rec_stock_zero")
                self.assertEqual(getattr(verdict, "action", None), "break", "gate:inflight_codex_rec_break")
                self.assertIsNone(getattr(verdict, "result", None), "gate:inflight_codex_rec_no_exhausted")
                verdict_msgs = verdict.messages
                host_tok_after = agent_turn_context._preflight_request_tokens(
                    agent,
                    verdict_msgs,
                    _SYSTEM_PROMPT,
                )
                self.assertLessEqual(
                    len(verdict_msgs),
                    len(frozen_live_rows),
                    "gate:inflight_codex_rec_no_row_growth",
                )
                if len(verdict_msgs) == len(frozen_live_rows):
                    self.assertLess(
                        host_tok_after,
                        host_tok_before,
                        "gate:inflight_codex_rec_inplace_host_tokens_reduced",
                    )
                    self.assertLessEqual(
                        host_tok_after,
                        eng.context_length,
                        "gate:inflight_codex_rec_inplace_request_fits_window",
                    )
                out_tok = selection.count_messages_tokens(verdict_msgs)[0]
                self.assertLess(out_tok, raw_tok, "gate:inflight_codex_rec_fewer_tokens")
                self.assertLessEqual(out_tok, eng.threshold_tokens, "gate:inflight_codex_rec_fits_target")
                self.assertLessEqual(
                    host_tok_after,
                    eng.context_length,
                    "gate:inflight_codex_rec_request_fits_window",
                )
                self.assertEqual(len(aux_calls), 1, "gate:inflight_codex_rec_aux_once")
                aux_flat = _flatten_rows(aux_calls[0]["messages"])
                self.assertNotIn("enc_inflight_codex_", aux_flat, "gate:inflight_codex_rec_no_enc_to_aux")
                self._assert_inflight_pairs_and_no_reasoning(
                    verdict_msgs,
                    cur_user_row=cur_user_row,
                    latest_asst_row=latest_asst_row,
                    latest_tool_row=latest_tool_row,
                    expected_latest_content=expected_latest_content,
                    gate_prefix="inflight_codex_rec",
                )
                self._assert_codex_inflight_wire_valid(
                    verdict_msgs,
                    agent_codex_adapter._chat_messages_to_responses_input,
                    orig_rows=rows,
                    orig_turn_start=cur_user_idx,
                    aux_calls=aux_calls,
                    latest_call_id=latest_call_id,
                    gate_prefix="inflight_codex_rec",
                )
            finally:
                db.close()

        # 3. Manual /compress leg (force=True, compression.enabled=false).
        home_man = self.root / "hermes_home_inflight_codex_manual"
        with (
            self.subTest(leg="manual_compress"),
            mock.patch.dict(os.environ, self._isolated_env(home_man)),
        ):
            home_man.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_man)
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import codex_responses_adapter as agent_codex_adapter
            from agent import conversation_compression as agent_conv_comp
            from agent import conversation_compression_manual as agent_manual_comp
            from agent import turn_context as agent_turn_context

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_codex_adapter, hermes_src)
            _assert_hermes_module_identity(agent_conv_comp, hermes_src)
            _assert_hermes_module_identity(agent_manual_comp, hermes_src)
            _assert_hermes_module_identity(agent_turn_context, hermes_src)

            _write_config(
                home_man,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: false\n"
                ),
                context_length=64000,
            )
            db_path = home_man / "state.db"
            sid = "inflight_codex_manual_1"
            db = hermes_state.SessionDB(db_path)
            try:
                db.create_session(sid, "cli")
                agent = _build_isolated_agent(
                    home_man,
                    self.work_cwd,
                    session_db=db,
                    session_id=sid,
                )
                eng = agent.context_compressor
                live_rows = self._persist_and_reattach_inflight_rows(db, sid, rows)
                frozen_live_rows = copy.deepcopy(live_rows)
                raw_tok = selection.count_messages_tokens(frozen_live_rows)[0]
                _admit_agent_turn(agent, admission_ts=time.time())
                host_tok_before = agent_turn_context._preflight_request_tokens(
                    agent,
                    copy.deepcopy(frozen_live_rows),
                    _SYSTEM_PROMPT,
                )
                aux_calls, stub_aux = self._make_marked_aux_llm_stub(
                    "Compact manual summary of earlier Codex in-flight tool steps.",
                    marker_prefix="CODEX_MANUAL_AUX_ATTEMPT",
                )
                req = agent_manual_comp.parse_compress_args("")
                prev_sid = agent.session_id

                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    manual_result = _invoke_compress_now(
                        agent_manual_comp.compress_now,
                        agent=agent,
                        conversation_history=live_rows,
                        request=req,
                        task_id=sid,
                    )
                    _apply_manual_compress_result(
                        agent=agent,
                        result=manual_result,
                        prev_session_id=prev_sid,
                        conv_comp_mod=agent_conv_comp,
                    )
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, "gate:inflight_codex_manual_stock_zero")
                self.assertEqual(
                    manual_result.status,
                    "compressed",
                    "gate:inflight_codex_manual_status_compressed",
                )
                after_msgs = manual_result.after_messages
                host_tok_after = agent_turn_context._preflight_request_tokens(
                    agent,
                    after_msgs,
                    _SYSTEM_PROMPT,
                )
                self.assertLessEqual(
                    len(after_msgs),
                    len(frozen_live_rows),
                    "gate:inflight_codex_manual_no_row_growth",
                )
                if len(after_msgs) == len(frozen_live_rows):
                    self.assertLess(
                        host_tok_after,
                        host_tok_before,
                        "gate:inflight_codex_manual_inplace_host_tokens_reduced",
                    )
                    self.assertLessEqual(
                        host_tok_after,
                        eng.context_length,
                        "gate:inflight_codex_manual_inplace_request_fits_window",
                    )
                out_tok = selection.count_messages_tokens(after_msgs)[0]
                self.assertLess(out_tok, raw_tok, "gate:inflight_codex_manual_fewer_tokens")
                self.assertLessEqual(out_tok, eng.threshold_tokens, "gate:inflight_codex_manual_fits_target")
                self.assertLessEqual(
                    host_tok_after,
                    eng.context_length,
                    "gate:inflight_codex_manual_request_fits_window",
                )
                self.assertEqual(len(aux_calls), 1, "gate:inflight_codex_manual_aux_once")
                aux_flat = _flatten_rows(aux_calls[0]["messages"])
                self.assertNotIn("enc_inflight_codex_", aux_flat, "gate:inflight_codex_manual_no_enc_to_aux")
                self._assert_inflight_pairs_and_no_reasoning(
                    after_msgs,
                    cur_user_row=cur_user_row,
                    latest_asst_row=latest_asst_row,
                    latest_tool_row=latest_tool_row,
                    expected_latest_content=expected_latest_content,
                    gate_prefix="inflight_codex_manual",
                )
                self._assert_codex_inflight_wire_valid(
                    after_msgs,
                    agent_codex_adapter._chat_messages_to_responses_input,
                    orig_rows=rows,
                    orig_turn_start=cur_user_idx,
                    aux_calls=aux_calls,
                    latest_call_id=latest_call_id,
                    gate_prefix="inflight_codex_manual",
                )
            finally:
                db.close()

    def test_inflight_in_window_loop_unchanged_negative_control(self) -> None:
        """Negative control: an in-window Anthropic-signed or Codex-encrypted in-flight tool loop is deferred byte-identically on automatic compress, including all reasoning blocks and signatures."""
        import selection

        cases = (
            ("anthropic", self._build_inflight_anthropic_single_loop(steps=4, tool_words=40)),
            ("codex", self._build_inflight_codex_single_loop(steps=4, tool_words=40)),
        )
        for shape, (rows, cur_user_idx) in cases:
            home_dir = self.root / f"hermes_home_inflight_inwin_{shape}"
            with (
                self.subTest(shape=shape),
                mock.patch.dict(os.environ, self._isolated_env(home_dir)),
            ):
                home_dir.mkdir(mode=0o700, exist_ok=True)
                _install_candidate_plugin(home_dir)
                hermes_src = _require_isolated_offline_host_env()
                from agent import anthropic_message_convert as agent_anth_conv
                from agent import auxiliary_client as agent_auxiliary_client
                from agent import codex_responses_adapter as agent_codex_adapter

                _assert_hermes_module_identity(agent_anth_conv, hermes_src)
                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _assert_hermes_module_identity(agent_codex_adapter, hermes_src)

                _write_config(
                    home_dir,
                    (
                        "context:\n"
                        "  engine: hermes-context-compiler\n"
                        "memory:\n"
                        "  provider: ''\n"
                        "compression:\n"
                        "  enabled: true\n"
                    ),
                    context_length=64000,
                )
                agent = _build_isolated_agent(home_dir, self.work_cwd)
                eng = agent.context_compressor
                inp = copy.deepcopy(rows)
                frozen = copy.deepcopy(rows)
                raw_tok = selection.count_messages_tokens(inp)[0]
                self.assertLess(raw_tok, eng.threshold_tokens, f"gate:inflight_inwin_{shape}_below_threshold")

                aux_calls, stub_aux = _make_aux_llm_stub("Should never be called.")
                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    result = eng.compress(
                        inp,
                        current_tokens=raw_tok,
                        force=False,
                        bypass_cooldown=False,
                    )
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, f"gate:inflight_inwin_{shape}_stock_zero")
                self.assertEqual(len(aux_calls), 0, f"gate:inflight_inwin_{shape}_aux_zero")
                self.assertIs(result, inp, f"gate:inflight_inwin_{shape}_returns_same_list")
                self.assertEqual(result, frozen, f"gate:inflight_inwin_{shape}_byte_identical")

                if shape == "anthropic":
                    _sys, wire_msgs = agent_anth_conv.convert_messages_to_anthropic(
                        copy.deepcopy(result),
                        base_url="https://api.anthropic.com",
                        model="claude-sonnet-4-5",
                    )
                    wire_blocks = [
                        b
                        for m in wire_msgs
                        if m.get("role") == "assistant" and isinstance(m.get("content"), list)
                        for b in m["content"]
                        if isinstance(b, dict)
                    ]
                    for step_i in range(4):
                        expected_sig = f"sig_inflight_anth_step_{step_i:02d}_blob"
                        self.assertTrue(
                            any(
                                b.get("type") == "thinking" and b.get("signature") == expected_sig
                                for b in wire_blocks
                            ),
                            f"gate:inflight_inwin_anth_wire_keeps_sig_{step_i:02d}",
                        )
                else:
                    for step_i in range(4):
                        expected_msg_id = f"msg_inflight_codex_{step_i:02d}"
                        asst_idx = cur_user_idx + 1 + step_i * 2
                        msg_items = result[asst_idx].get("codex_message_items")
                        self.assertIsInstance(
                            msg_items,
                            list,
                            f"gate:inflight_inwin_codex_keeps_msg_items_{step_i:02d}",
                        )
                        self.assertEqual(
                            msg_items[0].get("id"),
                            expected_msg_id,
                            f"gate:inflight_inwin_codex_msg_id_byte_identical_{step_i:02d}",
                        )
                    wire_items = agent_codex_adapter._chat_messages_to_responses_input(
                        copy.deepcopy(result),
                        current_issuer_kind="codex_backend",
                        current_issuer_model="gpt-5.4",
                        replay_encrypted_reasoning=True,
                    )
                    for step_i in range(4):
                        expected_enc = f"enc_inflight_codex_step_{step_i:02d}_ciphertext"
                        self.assertTrue(
                            any(
                                isinstance(it, dict)
                                and it.get("type") == "reasoning"
                                and it.get("encrypted_content") == expected_enc
                                for it in wire_items
                            ),
                            f"gate:inflight_inwin_codex_wire_keeps_enc_{step_i:02d}",
                        )

    def test_inflight_stripped_reasoning_drops_persistence_identity(self) -> None:
        """Rows whose in-turn reasoning is stripped drop message_uid/_db_persisted/_row_id; untouched rows and genuine in-turn native compaction checkpoints keep theirs (both aux summary and mechanical-drop fallback)."""
        import selection

        def _attach_persistence_ids(rows_in: list[dict[str, Any]]) -> list[dict[str, Any]]:
            stamped = copy.deepcopy(rows_in)
            for idx, r in enumerate(stamped):
                r["message_uid"] = f"uid_row_{idx:03d}"
                r["_db_persisted"] = True
                r["_row_id"] = idx + 1
            return stamped

        anth_rows, anth_cur_idx = self._build_inflight_anthropic_single_loop(
            steps=29,
            tool_words=380,
        )
        codex_rows, codex_cur_idx = self._build_inflight_codex_single_loop(
            steps=29,
            tool_words=380,
        )

        # Also construct a variant with a genuine native compaction checkpoint sitting inside the in-flight turn.
        ckpt_rows = copy.deepcopy(codex_rows)
        ckpt_insert_idx = codex_cur_idx + 5  # between earlier steps of the in-flight turn
        ckpt_row = {
            "role": "assistant",
            "content": "INFLIGHT_NATIVE_CHECKPOINT_ROW",
            "codex_reasoning_items": [
                {
                    "type": "compaction",
                    "encrypted_content": "ckpt_inflight_native_opaque_99",
                    "_issuer_kind": "openai_direct",
                    "_issuer_model": "gpt-5.6",
                }
            ],
        }
        ckpt_rows.insert(ckpt_insert_idx, ckpt_row)

        cases = (
            ("anthropic_aux", anth_rows, anth_cur_idx, False, False),
            ("anthropic_mech_drop", anth_rows, anth_cur_idx, True, False),
            ("codex_aux", codex_rows, codex_cur_idx, False, False),
            ("codex_with_native_ckpt", ckpt_rows, codex_cur_idx, False, True),
        )
        for label, base_rows, cur_idx, aux_fails, has_ckpt in cases:
            home_dir = self.root / f"hermes_home_inflight_persist_{label}"
            with (
                self.subTest(case=label),
                mock.patch.dict(os.environ, self._isolated_env(home_dir)),
            ):
                home_dir.mkdir(mode=0o700, exist_ok=True)
                _install_candidate_plugin(home_dir)
                hermes_src = _require_isolated_offline_host_env()
                from agent import auxiliary_client as agent_auxiliary_client
                from agent import turn_context as agent_turn_context

                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _assert_hermes_module_identity(agent_turn_context, hermes_src)
                _write_config(
                    home_dir,
                    (
                        "context:\n"
                        "  engine: hermes-context-compiler\n"
                        "memory:\n"
                        "  provider: ''\n"
                        "compression:\n"
                        "  enabled: true\n"
                    ),
                    context_length=64000,
                )
                agent = _build_isolated_agent(home_dir, self.work_cwd)
                eng = agent.context_compressor
                stamped = _attach_persistence_ids(base_rows)
                frozen = copy.deepcopy(stamped)
                raw_tok = selection.count_messages_tokens(frozen)[0]
                host_tok_before = agent_turn_context._preflight_request_tokens(
                    agent,
                    copy.deepcopy(frozen),
                    _SYSTEM_PROMPT,
                )

                if aux_fails:
                    aux_calls, aux_fn = _make_failing_aux_llm_stub(
                        RuntimeError("synthetic aux unavailable during in-flight compaction")
                    )
                else:
                    aux_calls, aux_fn = _make_aux_llm_stub(
                        "Compact summary of earlier in-flight steps."
                    )

                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=aux_fn),
                ):
                    out = eng.compress(
                        stamped,
                        current_tokens=raw_tok + 200,
                        force=False,
                        bypass_cooldown=False,
                    )
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, f"gate:persist_{label}_stock_zero")
                self.assertEqual(stamped, frozen, f"gate:persist_{label}_input_unmutated")
                self.assertIsNot(out, stamped, f"gate:persist_{label}_committed")
                host_tok_after = agent_turn_context._preflight_request_tokens(
                    agent,
                    out,
                    _SYSTEM_PROMPT,
                )
                if label == "anthropic_mech_drop":
                    self.assertLessEqual(
                        len(out),
                        len(frozen),
                        f"gate:persist_{label}_no_row_growth",
                    )
                    if len(out) == len(frozen):
                        self.assertLess(
                            host_tok_after,
                            host_tok_before,
                            f"gate:persist_{label}_inplace_host_tokens_reduced",
                        )
                        self.assertLessEqual(
                            host_tok_after,
                            eng.context_length,
                            f"gate:persist_{label}_inplace_request_fits_window",
                        )
                else:
                    self.assertLess(len(out), len(frozen), f"gate:persist_{label}_fewer_rows")
                out_tok = selection.count_messages_tokens(out)[0]
                self.assertLess(out_tok, raw_tok, f"gate:persist_{label}_fewer_tokens")
                self.assertLessEqual(out_tok, eng.threshold_tokens, f"gate:persist_{label}_fits_target")
                self.assertLessEqual(
                    host_tok_after,
                    eng.context_length,
                    f"gate:persist_{label}_request_fits_window",
                )

                out_turn_start = selection._current_turn_start_index(out)
                self.assertGreaterEqual(out_turn_start, 0, f"gate:persist_{label}_turn_start")

                # Turn's starting user row is untouched -> byte-identical and keeps all persistence keys.
                self.assertEqual(
                    out[out_turn_start],
                    frozen[cur_idx],
                    f"gate:persist_{label}_turn_user_byte_identical_with_ids",
                )

                # Latest tool row is untouched -> byte-identical and keeps all persistence keys.
                self.assertEqual(
                    out[-1],
                    frozen[-1],
                    f"gate:persist_{label}_latest_tool_byte_identical_with_ids",
                )

                # Untouched head row (index 0) keeps its persistence keys.
                self.assertEqual(
                    out[0],
                    frozen[0],
                    f"gate:persist_{label}_head_row_byte_identical_with_ids",
                )

                # Surviving in-flight assistant rows whose reasoning was stripped MUST NOT carry persistence keys.
                stripped_asst_count = 0
                ckpt_found = False
                for row in out[out_turn_start + 1 :]:
                    if row.get("role") != "assistant":
                        continue
                    if str(row.get("content", "")).lstrip().startswith("[HCC COMPACTED SUMMARY]"):
                        continue
                    if has_ckpt and row.get("content") == "INFLIGHT_NATIVE_CHECKPOINT_ROW":
                        ckpt_found = True
                        self.assertEqual(
                            row,
                            frozen[ckpt_insert_idx],
                            f"gate:persist_{label}_native_ckpt_byte_identical_with_ids",
                        )
                        continue
                    stripped_asst_count += 1
                    for pid_key in _PERSISTENCE_IDENTITY_KEYS:
                        self.assertNotIn(
                            pid_key,
                            row,
                            f"gate:persist_{label}_stripped_asst_drops_{pid_key}",
                        )
                self.assertGreaterEqual(
                    stripped_asst_count,
                    1,
                    f"gate:persist_{label}_checked_at_least_one_stripped_asst",
                )
                if has_ckpt:
                    self.assertTrue(ckpt_found, f"gate:persist_{label}_native_ckpt_preserved")

    def _assert_pairs_intact(
        self,
        rows_out: list[dict[str, Any]],
        *,
        gate_prefix: str,
    ) -> None:
        idx = 0
        n = len(rows_out)
        while idx < n:
            row = rows_out[idx]
            role = row.get("role")
            self.assertNotEqual(role, "tool", f"gate:{gate_prefix}_no_orphan_tool_at_{idx}")
            tcs = row.get("tool_calls")
            if role == "assistant" and isinstance(tcs, list) and tcs:
                declared = [tc["id"] for tc in tcs]
                j = idx + 1
                matched: list[str] = []
                while j < n and rows_out[j].get("role") == "tool":
                    matched.append(rows_out[j].get("tool_call_id"))
                    j += 1
                self.assertEqual(
                    set(matched),
                    set(declared),
                    f"gate:{gate_prefix}_pair_exact_at_{idx}",
                )
                self.assertEqual(
                    len(matched),
                    len(declared),
                    f"gate:{gate_prefix}_pair_count_at_{idx}",
                )
                idx = j
                continue
            idx += 1

    def _assert_turn_rows_have_no_reasoning(
        self,
        turn_rows: list[dict[str, Any]],
        *,
        gate_prefix: str,
    ) -> None:
        forbidden_keys = (
            "codex_reasoning_items",
            "reasoning_details",
            "encrypted_content",
            "anthropic_content_blocks",
            "_anthropic_content_blocks",
            "reasoning",
            "reasoning_content",
        )
        for rel_i, row in enumerate(turn_rows):
            for key in forbidden_keys:
                self.assertNotIn(
                    key,
                    row,
                    f"gate:{gate_prefix}_no_{key}_on_turn_row_{rel_i}",
                )
            content = row.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        self.assertNotIn(
                            part.get("type"),
                            ("thinking", "redacted_thinking"),
                            f"gate:{gate_prefix}_no_thinking_part_on_turn_row_{rel_i}",
                        )
                        self.assertFalse(
                            bool(part.get("signature")),
                            f"gate:{gate_prefix}_no_signature_part_on_turn_row_{rel_i}",
                        )
                        self.assertFalse(
                            bool(part.get("encrypted_content")),
                            f"gate:{gate_prefix}_no_encrypted_part_on_turn_row_{rel_i}",
                        )

    @staticmethod
    def _build_inflight_older_tool_steps(n: int, words: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for i in range(n):
            cid = f"toolu_older_step_{i:02d}"
            rows.append(
                {
                    "role": "assistant",
                    "content": f"OLDER_STEP_{i:02d}: reading module.",
                    "reasoning_details": [
                        {
                            "type": "thinking",
                            "thinking": f"older deliberation {i:02d}",
                            "signature": f"sig_older_step_{i:02d}",
                        }
                    ],
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps({"path": f"src/audit/older_{i:02d}.py"}),
                            },
                        }
                    ],
                }
            )
            rows.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": "read_file",
                    "content": (
                        f"FILE src/audit/older_{i:02d}.py exit=0\n"
                        + (f"step_{i:02d}_detail " * words)
                    ),
                }
            )
        return rows

    @staticmethod
    def _sized_text_for_token_goal(
        prefix: str,
        token_goal: int,
        fixed_rows: list[dict[str, Any]],
        key_row: dict[str, Any],
    ) -> str:
        """Return text so count_messages_tokens(fixed_rows + [key_row(content=text)]) is as close as possible to token_goal."""
        import selection

        lo, hi = 1, 400000
        best = prefix
        while lo <= hi:
            mid = (lo + hi) // 2
            text = prefix + ("w " * mid)
            trial = dict(key_row)
            trial["content"] = text
            tok = selection.count_messages_tokens(fixed_rows + [trial])[0]
            if tok <= token_goal:
                best = text
                lo = mid + 1
            else:
                hi = mid - 1
        return best

    def test_inflight_latest_step_hard_protected(self) -> None:
        """Tier 2 hard-protects the latest assistant step and its tool result (or plain final assistant step) when near the leg target, and fails closed returning the same input list when the latest step alone exceeds the target."""
        import selection

        user = {"role": "user", "content": "LATEST_STEP_USER: inspect modules and report."}
        older = self._build_inflight_older_tool_steps(14, 1100)

        cases = (
            ("tool_latest_near_auto", "auto", -350, False, True),
            ("tool_latest_near_recovery", "recovery", -350, False, True),
            ("plain_final_near_manual", "manual", -1000, True, True),
            ("tool_latest_over_recovery", "recovery", None, False, False),
            ("plain_final_over_manual", "manual", None, True, False),
        )
        for label, leg, delta_from_thr, plain_final, expect_commit in cases:
            home_dir = self.root / f"hermes_home_latest_step_{label}"
            with (
                self.subTest(case=label),
                mock.patch.dict(os.environ, self._isolated_env(home_dir)),
            ):
                home_dir.mkdir(mode=0o700, exist_ok=True)
                _install_candidate_plugin(home_dir)
                hermes_src = _require_isolated_offline_host_env()
                from agent import auxiliary_client as agent_auxiliary_client
                from agent import model_metadata as agent_model_metadata

                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _assert_hermes_module_identity(agent_model_metadata, hermes_src)
                _write_config(
                    home_dir,
                    (
                        "context:\n"
                        "  engine: hermes-context-compiler\n"
                        "memory:\n"
                        "  provider: ''\n"
                        "compression:\n"
                        "  enabled: true\n"
                    ),
                    context_length=64000,
                )
                agent = _build_isolated_agent(home_dir, self.work_cwd)
                eng = agent.context_compressor
                thr = int(eng.threshold_tokens)
                goal = thr + delta_from_thr if delta_from_thr is not None else int(thr * 1.2)

                if plain_final:
                    key_row: dict[str, Any] = {"role": "assistant", "content": ""}
                    text = self._sized_text_for_token_goal(
                        "FINAL_ANSWER_MARKER: ",
                        goal,
                        [user],
                        key_row,
                    )
                    latest_rows: list[dict[str, Any]] = [{"role": "assistant", "content": text}]
                else:
                    asst: dict[str, Any] = {
                        "role": "assistant",
                        "content": "LATEST_STEP_ASST: reading the large module.",
                        "reasoning_details": [
                            {
                                "type": "thinking",
                                "thinking": "latest step deliberation",
                                "signature": "sig_latest_step_01",
                            }
                        ],
                        "tool_calls": [
                            {
                                "id": "toolu_latest_step_01",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": "src/audit/latest_big.py"}),
                                },
                            }
                        ],
                    }
                    key_row = {
                        "role": "tool",
                        "tool_call_id": "toolu_latest_step_01",
                        "name": "read_file",
                        "content": "",
                    }
                    text = self._sized_text_for_token_goal(
                        "FILE src/audit/latest_big.py exit=0\nLATEST_STEP_MARKER\n",
                        goal,
                        [user, asst],
                        key_row,
                    )
                    tool = dict(key_row)
                    tool["content"] = text
                    latest_rows = [asst, tool]

                rows = [copy.deepcopy(user)] + copy.deepcopy(older) + latest_rows
                inp = copy.deepcopy(rows)
                frozen = copy.deepcopy(rows)
                raw_tok = selection.count_messages_tokens(inp)[0]
                aux_calls, aux_fn = _make_aux_llm_stub("Compact summary of earlier steps.")

                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=aux_fn),
                ):
                    out = eng.compress(
                        inp,
                        current_tokens=raw_tok + 200,
                        force=(leg == "manual"),
                        bypass_cooldown=(leg == "recovery"),
                    )
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, f"gate:latest_step_{label}_stock_zero")
                if expect_commit:
                    self.assertIsNot(out, inp, f"gate:latest_step_{label}_committed")
                    out_tok = selection.count_messages_tokens(out)[0]
                    self.assertLess(out_tok, raw_tok, f"gate:latest_step_{label}_fewer_tokens")
                    self.assertLessEqual(
                        out_tok,
                        eng.threshold_tokens,
                        f"gate:latest_step_{label}_fits_target",
                    )
                    if leg == "recovery":
                        host_in = agent_model_metadata.estimate_messages_tokens_rough(frozen)
                        host_out = agent_model_metadata.estimate_messages_tokens_rough(out)
                        self.assertTrue(
                            len(out) < len(frozen) or host_out * 100 <= host_in * 90,
                            f"gate:latest_step_{label}_recovery_host_progress_margin",
                        )
                        self.assertTrue(
                            len(out) < len(frozen) or host_out < host_in * 0.95,
                            f"gate:latest_step_{label}_recovery_host_progress_floor",
                        )
                    self.assertGreaterEqual(len(aux_calls), 1, f"gate:latest_step_{label}_aux_called")
                    self.assertEqual(
                        out[0].get("role"),
                        "user",
                        f"gate:latest_step_{label}_user_role",
                    )
                    self.assertEqual(
                        out[0].get("content"),
                        user["content"],
                        f"gate:latest_step_{label}_user_content_identical",
                    )
                    if plain_final:
                        self.assertEqual(
                            out[-1].get("role"),
                            "assistant",
                            f"gate:latest_step_{label}_final_asst_role",
                        )
                        self.assertEqual(
                            out[-1].get("content"),
                            latest_rows[-1]["content"],
                            f"gate:latest_step_{label}_final_content_identical",
                        )
                    else:
                        self._assert_pairs_intact(out, gate_prefix=f"latest_step_{label}")
                        self.assertGreaterEqual(
                            len(out),
                            3,
                            f"gate:latest_step_{label}_has_latest_pair",
                        )
                        self.assertEqual(
                            out[-2].get("role"),
                            "assistant",
                            f"gate:latest_step_{label}_latest_asst_role",
                        )
                        self.assertEqual(
                            out[-2].get("tool_calls"),
                            latest_rows[0]["tool_calls"],
                            f"gate:latest_step_{label}_latest_asst_tool_calls_identical",
                        )
                        self.assertEqual(
                            out[-1].get("role"),
                            "tool",
                            f"gate:latest_step_{label}_latest_tool_role",
                        )
                        self.assertEqual(
                            out[-1].get("tool_call_id"),
                            latest_rows[1]["tool_call_id"],
                            f"gate:latest_step_{label}_latest_tool_call_id_identical",
                        )
                        self.assertEqual(
                            out[-1].get("content"),
                            latest_rows[1]["content"],
                            f"gate:latest_step_{label}_latest_tool_content_identical",
                        )
                    out_turn_start = selection._current_turn_start_index(out)
                    self.assertGreaterEqual(out_turn_start, 0, f"gate:latest_step_{label}_turn_start")
                    self._assert_turn_rows_have_no_reasoning(
                        out[out_turn_start:],
                        gate_prefix=f"latest_step_{label}",
                    )
                else:
                    self.assertIs(out, inp, f"gate:latest_step_{label}_fail_closed_same_list")
                    self.assertEqual(out, frozen, f"gate:latest_step_{label}_fail_closed_unchanged")

    def test_inflight_duplicate_read_strips_turn_reasoning_all_legs(self) -> None:
        """Mechanical trimming of an identical duplicate read inside the in-flight turn counts as compaction of the turn: reasoning is removed from every surviving row of the turn on automatic, recovery, and manual legs, persistence identity drops only on changed/stripped rows, and the Anthropic wire has no thinking in the loop."""
        import selection

        rows: list[dict[str, Any]] = []
        for i in range(12):
            rows.append({"role": "user", "content": f"DUP_HIST_USER_{i:02d}: review notes {i:02d}."})
            cid = f"toolu_dup_hist_{i:02d}"
            rows.append(
                {
                    "role": "assistant",
                    "content": f"DUP_HIST_ASST_{i:02d}: looking at notes {i:02d}.",
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps({"path": f"docs/audit/notes_{i:02d}.md"}),
                            },
                        }
                    ],
                }
            )
            rows.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": "read_file",
                    "content": (
                        f"FILE docs/audit/notes_{i:02d}.md exit=0\n"
                        + (f"note_{i:02d}_token " * 1500)
                    ),
                }
            )
            rows.append(
                {"role": "assistant", "content": f"DUP_HIST_DONE_{i:02d}: notes {i:02d} reviewed."}
            )

        cur_user_idx = len(rows)
        rows.append({"role": "user", "content": "DUP_TURN_USER: compare the modules."})
        same_body = "FILE src/audit/x.py exit=0\n" + ("x_module_line = 1\n" * 120)
        for i, path in enumerate(
            ("src/audit/x.py", "src/audit/y.py", "src/audit/x.py", "src/audit/z.py")
        ):
            cid = f"toolu_dup_turn_{i:02d}"
            rows.append(
                {
                    "role": "assistant",
                    "content": f"DUP_TURN_STEP_{i:02d}: reading {path}.",
                    "reasoning_details": [
                        {
                            "type": "thinking",
                            "thinking": f"dup turn deliberation {i:02d}",
                            "signature": f"sig_dup_turn_{i:02d}",
                        }
                    ],
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps({"path": path}),
                            },
                        }
                    ],
                }
            )
            body = (
                same_body
                if path.endswith("x.py")
                else f"FILE {path} exit=0\n" + (f"other_{i:02d}_line = 1\n" * 120)
            )
            rows.append({"role": "tool", "tool_call_id": cid, "name": "read_file", "content": body})

        for idx, row in enumerate(rows):
            row["message_uid"] = f"uid_dup_{idx:03d}"
            row["_db_persisted"] = True
            row["_row_id"] = idx + 1

        legs = (
            ("auto", False, False, False),
            ("recovery", False, True, False),
            ("manual", True, False, True),
        )
        for leg, force_flag, bypass_flag, aux_fails in legs:
            home_dir = self.root / f"hermes_home_dup_read_{leg}"
            with (
                self.subTest(leg=leg),
                mock.patch.dict(os.environ, self._isolated_env(home_dir)),
            ):
                home_dir.mkdir(mode=0o700, exist_ok=True)
                _install_candidate_plugin(home_dir)
                hermes_src = _require_isolated_offline_host_env()
                from agent import anthropic_message_convert as agent_anth_conv
                from agent import auxiliary_client as agent_auxiliary_client

                _assert_hermes_module_identity(agent_anth_conv, hermes_src)
                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _write_config(
                    home_dir,
                    (
                        "context:\n"
                        "  engine: hermes-context-compiler\n"
                        "memory:\n"
                        "  provider: ''\n"
                        "compression:\n"
                        "  enabled: true\n"
                    ),
                    context_length=64000,
                )
                agent = _build_isolated_agent(home_dir, self.work_cwd)
                eng = agent.context_compressor
                inp = copy.deepcopy(rows)
                frozen = copy.deepcopy(rows)
                raw_tok = selection.count_messages_tokens(inp)[0]
                self.assertGreater(
                    raw_tok,
                    eng.context_length,
                    f"gate:dup_read_{leg}_precondition_over_window",
                )

                if aux_fails:
                    aux_calls, aux_fn = _make_failing_aux_llm_stub(
                        RuntimeError("synthetic aux unavailable on manual compiled fallback")
                    )
                else:
                    aux_calls, aux_fn = _make_aux_llm_stub("Should not be called on direct compiled commit.")

                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=aux_fn),
                ):
                    out = eng.compress(
                        inp,
                        current_tokens=raw_tok + 200,
                        force=force_flag,
                        bypass_cooldown=bypass_flag,
                    )
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, f"gate:dup_read_{leg}_stock_zero")
                self.assertEqual(
                    len(aux_calls),
                    1 if aux_fails else 0,
                    f"gate:dup_read_{leg}_aux_call_count",
                )
                self.assertIsNot(out, inp, f"gate:dup_read_{leg}_committed")
                out_tok = selection.count_messages_tokens(out)[0]
                self.assertLess(out_tok, raw_tok, f"gate:dup_read_{leg}_fewer_tokens")
                self.assertLessEqual(
                    out_tok,
                    eng.threshold_tokens,
                    f"gate:dup_read_{leg}_fits_target",
                )
                self._assert_pairs_intact(out, gate_prefix=f"dup_read_{leg}")

                out_turn_start = selection._current_turn_start_index(out)
                self.assertGreaterEqual(out_turn_start, 0, f"gate:dup_read_{leg}_turn_start")
                turn_out = out[out_turn_start:]
                turn_in = frozen[cur_user_idx:]
                self.assertEqual(
                    len(turn_out),
                    len(turn_in),
                    f"gate:dup_read_{leg}_turn_row_count_preserved",
                )

                changed_content_indices = [
                    k
                    for k, (a, b) in enumerate(zip(turn_in, turn_out))
                    if a.get("content") != b.get("content")
                ]
                self.assertEqual(
                    changed_content_indices,
                    [2],
                    f"gate:dup_read_{leg}_duplicate_tool_only_content_change",
                )
                self.assertIn(
                    "duplicate read omitted",
                    str(turn_out[2].get("content", "")),
                    f"gate:dup_read_{leg}_duplicate_tool_omitted_marker",
                )
                self._assert_turn_rows_have_no_reasoning(
                    turn_out,
                    gate_prefix=f"dup_read_{leg}",
                )

                for unchanged_idx in (0, 4, 6, 8):
                    self.assertEqual(
                        turn_out[unchanged_idx],
                        turn_in[unchanged_idx],
                        f"gate:dup_read_{leg}_unchanged_row_{unchanged_idx}_keeps_identity",
                    )
                for changed_idx in (1, 2, 3, 5, 7):
                    for pid_key in _PERSISTENCE_IDENTITY_KEYS:
                        self.assertNotIn(
                            pid_key,
                            turn_out[changed_idx],
                            f"gate:dup_read_{leg}_changed_row_{changed_idx}_drops_{pid_key}",
                        )

                self._assert_anthropic_inflight_wire_valid(
                    out,
                    agent_anth_conv.convert_messages_to_anthropic,
                    cur_user_text=str(turn_in[0]["content"]),
                    latest_call_id="toolu_dup_turn_03",
                    gate_prefix=f"dup_read_{leg}",
                )

    def test_inflight_short_reasoning_heavy_loop_relaxes_tail_in_tier2(self) -> None:
        """When tier 2 runs on a short reasoning-dominated loop sitting entirely inside protect_last_n whose stripped estimate fits budget, soft-tail relaxation releases at least one older step so compaction commits with no reasoning remaining."""
        import selection

        rows: list[dict[str, Any]] = [
            {"role": "user", "content": "SHORT_LOOP_USER: audit three modules."}
        ]
        for i in range(3):
            cid = f"toolu_short_loop_{i:02d}"
            rows.append(
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": f"SHORT_LOOP_THINK_{i:02d} " + ("deliberation " * 7200),
                            "signature": f"sig_short_loop_{i:02d}",
                        },
                        {"type": "text", "text": f"SHORT_LOOP_STEP_{i:02d}: reading."},
                    ],
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps({"path": f"src/audit/short_{i:02d}.py"}),
                            },
                        }
                    ],
                }
            )
            rows.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": "read_file",
                    "content": (
                        f"FILE src/audit/short_{i:02d}.py exit=0\n"
                        f"SHORT_LOOP_MARKER_{i:02d}\n"
                        + ("line " * 200)
                    ),
                }
            )

        legs = (
            ("auto", False, False),
            ("recovery", False, True),
            ("manual", True, False),
        )
        for leg, force_flag, bypass_flag in legs:
            home_dir = self.root / f"hermes_home_short_loop_{leg}"
            with (
                self.subTest(leg=leg),
                mock.patch.dict(os.environ, self._isolated_env(home_dir)),
            ):
                home_dir.mkdir(mode=0o700, exist_ok=True)
                _install_candidate_plugin(home_dir)
                hermes_src = _require_isolated_offline_host_env()
                from agent import anthropic_message_convert as agent_anth_conv
                from agent import auxiliary_client as agent_auxiliary_client
                from agent import model_metadata as agent_model_metadata

                _assert_hermes_module_identity(agent_anth_conv, hermes_src)
                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _assert_hermes_module_identity(agent_model_metadata, hermes_src)
                _write_config(
                    home_dir,
                    (
                        "context:\n"
                        "  engine: hermes-context-compiler\n"
                        "memory:\n"
                        "  provider: ''\n"
                        "compression:\n"
                        "  enabled: true\n"
                    ),
                    context_length=64000,
                )
                agent = _build_isolated_agent(home_dir, self.work_cwd)
                eng = agent.context_compressor
                inp = copy.deepcopy(rows)
                raw_tok = selection.count_messages_tokens(inp)[0]
                self.assertGreater(
                    raw_tok,
                    eng.context_length,
                    f"gate:short_loop_{leg}_precondition_over_window",
                )
                self.assertGreaterEqual(
                    int(eng.protect_last_n),
                    len(inp),
                    f"gate:short_loop_{leg}_precondition_all_within_protect_last_n",
                )

                aux_calls, aux_fn = _make_aux_llm_stub("Compact summary of step 0.")
                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=aux_fn),
                ):
                    out = eng.compress(
                        inp,
                        current_tokens=raw_tok + 200,
                        force=force_flag,
                        bypass_cooldown=bypass_flag,
                    )
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, f"gate:short_loop_{leg}_stock_zero")
                self.assertEqual(len(aux_calls), 1, f"gate:short_loop_{leg}_aux_once")
                self.assertIsNot(out, inp, f"gate:short_loop_{leg}_committed")
                out_tok = selection.count_messages_tokens(out)[0]
                self.assertLess(out_tok, raw_tok, f"gate:short_loop_{leg}_fewer_tokens")
                self.assertLessEqual(
                    out_tok,
                    eng.threshold_tokens,
                    f"gate:short_loop_{leg}_fits_target",
                )
                if leg == "recovery":
                    host_in = agent_model_metadata.estimate_messages_tokens_rough(rows)
                    host_out = agent_model_metadata.estimate_messages_tokens_rough(out)
                    self.assertTrue(
                        len(out) < len(rows) or host_out * 100 <= host_in * 90,
                        f"gate:short_loop_{leg}_recovery_host_progress_margin",
                    )
                    self.assertTrue(
                        len(out) < len(rows) or host_out < host_in * 0.95,
                        f"gate:short_loop_{leg}_recovery_host_progress_floor",
                    )
                flat_out = _flatten_rows(out)
                self.assertIn(
                    "[HCC COMPACTED SUMMARY]",
                    flat_out,
                    f"gate:short_loop_{leg}_summary_present",
                )
                input_loop_tools = [
                    r
                    for r in rows
                    if r.get("role") == "tool"
                    and str(r.get("tool_call_id", "")).startswith("toolu_short_loop_")
                ]
                for aux_idx, aux_call in enumerate(aux_calls):
                    aux_flat = _flatten_rows(aux_call["messages"])
                    self.assertNotIn(
                        "SHORT_LOOP_MARKER_00",
                        aux_flat,
                        f"gate:short_loop_{leg}_aux_{aux_idx}_no_step0_marker",
                    )
                    self.assertNotIn(
                        "toolu_short_loop_",
                        aux_flat,
                        f"gate:short_loop_{leg}_aux_{aux_idx}_no_tool_call_id",
                    )
                    self.assertNotIn(
                        "[tool",
                        aux_flat,
                        f"gate:short_loop_{leg}_aux_{aux_idx}_no_tool_header",
                    )
                    self.assertNotIn(
                        "tool_calls=",
                        aux_flat,
                        f"gate:short_loop_{leg}_aux_{aux_idx}_no_tool_calls",
                    )
                    for t_idx, trow in enumerate(input_loop_tools):
                        tcontent = str(trow.get("content", "")).strip()
                        if tcontent:
                            self.assertNotIn(
                                tcontent,
                                aux_flat,
                                f"gate:short_loop_{leg}_aux_{aux_idx}_no_tool_output_{t_idx}",
                            )
                step0_in_tool = next(
                    r
                    for r in rows
                    if r.get("role") == "tool" and r.get("tool_call_id") == "toolu_short_loop_00"
                )
                step0_tools = [
                    r
                    for r in out
                    if r.get("role") == "tool" and r.get("tool_call_id") == "toolu_short_loop_00"
                ]
                step0_calls = [
                    r
                    for r in out
                    if r.get("role") == "assistant"
                    and any(
                        isinstance(tc, dict) and tc.get("id") == "toolu_short_loop_00"
                        for tc in (r.get("tool_calls") or [])
                    )
                ]
                if step0_tools:
                    self.assertEqual(
                        len(step0_tools),
                        1,
                        f"gate:short_loop_{leg}_step0_single_tool_row",
                    )
                    self.assertEqual(
                        len(step0_calls),
                        1,
                        f"gate:short_loop_{leg}_step0_pair_present",
                    )
                    step0_out_content = str(step0_tools[0].get("content", ""))
                    step0_in_content = str(step0_in_tool.get("content", ""))
                    is_byte_identical = step0_tools[0] == step0_in_tool
                    is_single_line_reduced = (
                        bool(step0_out_content.strip())
                        and "\n" not in step0_out_content
                        and len(step0_out_content) < len(step0_in_content)
                    )
                    self.assertTrue(
                        is_byte_identical or is_single_line_reduced,
                        f"gate:short_loop_{leg}_step0_intact_or_single_line_stub",
                    )
                else:
                    self.assertEqual(
                        len(step0_calls),
                        0,
                        f"gate:short_loop_{leg}_step0_pair_dropped_together",
                    )
                self.assertEqual(
                    out[-2].get("tool_calls"),
                    rows[-2]["tool_calls"],
                    f"gate:short_loop_{leg}_latest_asst_preserved",
                )
                self.assertEqual(
                    out[-1].get("content"),
                    rows[-1]["content"],
                    f"gate:short_loop_{leg}_latest_tool_preserved",
                )
                self._assert_pairs_intact(out, gate_prefix=f"short_loop_{leg}")
                out_turn_start = selection._current_turn_start_index(out)
                self.assertGreaterEqual(out_turn_start, 0, f"gate:short_loop_{leg}_turn_start")
                self._assert_turn_rows_have_no_reasoning(
                    out[out_turn_start:],
                    gate_prefix=f"short_loop_{leg}",
                )
                self._assert_anthropic_inflight_wire_valid(
                    out,
                    agent_anth_conv.convert_messages_to_anthropic,
                    cur_user_text=str(rows[0]["content"]),
                    latest_call_id="toolu_short_loop_02",
                    gate_prefix=f"short_loop_{leg}",
                )

    def test_inflight_two_pass_tier1_suppresses_false_terminal_warning(self) -> None:
        """When tier 2 follows a non-committing tier-1 pass on the automatic over-window leg, tier 1 does not emit a false terminal WARNING ('stopping without data loss' / 'returning input unchanged'), and last_compaction_error reflects the final outcome."""
        import selection

        turn_steps = self._build_inflight_older_tool_steps(14, 1100)
        rows: list[dict[str, Any]] = []
        for i in range(20):
            rows.append(
                {
                    "role": "user",
                    "content": f"BAND_CHAT_USER_{i:02d}: check question {i:02d}.",
                }
            )
            rows.append(
                {
                    "role": "assistant",
                    "content": (
                        f"BAND_CHAT_ASST_{i:02d}: short answer {i:02d}."
                        if i == 0
                        else f"BAND_CHAT_ASST_{i:02d}: " + (f"answer_{i:02d} " * 900)
                    ),
                }
            )
        cur_user_idx = len(rows)
        rows.append({"role": "user", "content": "BAND_TURN_USER: audit modules."})
        rows.extend(turn_steps)

        home_dir = self.root / "hermes_home_double_pass_log"
        with mock.patch.dict(os.environ, self._isolated_env(home_dir)):
            home_dir.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_dir)
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _write_config(
                home_dir,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            agent = _build_isolated_agent(home_dir, self.work_cwd)
            eng = agent.context_compressor
            # Size the last non-protected history assistant so stubbing all 13 older in-turn
            # pairs alone still exceeds threshold_tokens while dropping older pairs fits.
            fixed_without_last_asst = rows[:39] + [rows[cur_user_idx], rows[-2], rows[-1]]
            rows[39] = {
                "role": "assistant",
                "content": self._sized_text_for_token_goal(
                    "BAND_CHAT_ASST_19: ",
                    eng.threshold_tokens - 150,
                    fixed_without_last_asst,
                    {"role": "assistant", "content": ""},
                ),
            }
            inp = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            turn_tok = selection.count_messages_tokens(inp[cur_user_idx:])[0]
            self.assertGreater(raw_tok, eng.context_length, "gate:double_pass_over_window")
            self.assertGreater(turn_tok, eng.threshold_tokens, "gate:double_pass_turn_over_threshold")
            self.assertLess(turn_tok, eng.context_length, "gate:double_pass_turn_under_window")

            aux_calls, aux_fn = _make_failing_aux_llm_stub(
                RuntimeError("synthetic aux unavailable")
            )
            with (
                self.assertLogs("hermes_context_compiler.engine", level="WARNING") as warn_logs,
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=aux_fn),
            ):
                out = eng.compress(
                    inp,
                    current_tokens=raw_tok + 200,
                    force=False,
                    bypass_cooldown=False,
                )
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:double_pass_stock_zero")
            self.assertEqual(len(aux_calls), 2, "gate:double_pass_both_tiers_ran")
            self.assertIsNot(out, inp, "gate:double_pass_tier2_committed")
            self.assertLess(len(out), len(inp), "gate:double_pass_fewer_rows")
            out_tok = selection.count_messages_tokens(out)[0]
            self.assertLessEqual(out_tok, eng.threshold_tokens, "gate:double_pass_fits_target")
            self._assert_pairs_intact(out, gate_prefix="double_pass")
            out_turn_start = selection._current_turn_start_index(out)
            self.assertGreaterEqual(out_turn_start, 0, "gate:double_pass_turn_start")
            self._assert_turn_rows_have_no_reasoning(
                out[out_turn_start:],
                gate_prefix="double_pass",
            )
            for rec in warn_logs.output:
                self.assertNotIn(
                    "stopping without data loss",
                    rec,
                    "gate:double_pass_no_false_stopping_warning",
                )
                self.assertNotIn(
                    "returning input unchanged",
                    rec,
                    "gate:double_pass_no_false_unchanged_warning",
                )
            self.assertEqual(
                eng.last_compaction_error,
                "summarizer unavailable: SummarizerUnavailableError",
                "gate:double_pass_last_error_matches_final",
            )

        # Explicit D1 tier-1 floor control: when protected user rows + current turn exceed
        # window_budget, tier 1 is skipped directly (1 aux call) and tier 2 commits cleanly.
        ctrl_rows: list[dict[str, Any]] = []
        for i in range(20):
            ctrl_rows.append(
                {
                    "role": "user",
                    "content": f"BAND_CHAT_USER_{i:02d}: " + (f"question_{i:02d} " * 300),
                }
            )
            ctrl_rows.append(
                {
                    "role": "assistant",
                    "content": f"BAND_CHAT_ASST_{i:02d}: " + (f"answer_{i:02d} " * 300),
                }
            )
        ctrl_cur_idx = len(ctrl_rows)
        ctrl_rows.append({"role": "user", "content": "BAND_TURN_USER: audit modules."})
        ctrl_rows.extend(copy.deepcopy(turn_steps))
        home_ctrl = self.root / "hermes_home_double_pass_tier1_floor"
        with (
            self.subTest(control="tier1_protected_user_floor_skips_tier1"),
            mock.patch.dict(os.environ, self._isolated_env(home_ctrl)),
        ):
            home_ctrl.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_ctrl)
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _write_config(
                home_ctrl,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            c_agent = _build_isolated_agent(home_ctrl, self.work_cwd)
            c_eng = c_agent.context_compressor
            c_inp = copy.deepcopy(ctrl_rows)
            c_raw_tok = selection.count_messages_tokens(c_inp)[0]
            c_t1_floor = selection.count_messages_tokens(
                [r for i, r in enumerate(c_inp[:ctrl_cur_idx]) if i < 3 or r.get("role") == "user"]
                + c_inp[ctrl_cur_idx:]
            )[0]
            self.assertGreater(c_t1_floor, c_eng.context_length - 200, "gate:double_pass_ctrl_t1_floor_over_window")
            c_aux_calls, c_aux_fn = _make_failing_aux_llm_stub(RuntimeError("synthetic aux unavailable"))
            with (
                mock.patch.object(c_eng._stock, "compress", wraps=c_eng._stock.compress) as c_stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=c_aux_fn),
            ):
                c_out = c_eng.compress(c_inp, current_tokens=c_raw_tok + 200, force=False, bypass_cooldown=False)
                c_stock_calls = c_stock_spy.call_count
            self.assertEqual(c_stock_calls, 0, "gate:double_pass_ctrl_stock_zero")
            self.assertEqual(len(c_aux_calls), 1, "gate:double_pass_ctrl_tier1_skipped_single_aux")
            self.assertIsNot(c_out, c_inp, "gate:double_pass_ctrl_tier2_committed")
            self.assertLessEqual(
                selection.count_messages_tokens(c_out)[0],
                c_eng.threshold_tokens,
                "gate:double_pass_ctrl_fits_target",
            )

    def test_inflight_mixed_checkpoint_row_strips_other_reasoning(self) -> None:
        """An in-turn row carrying both a genuine native compaction item and ordinary encrypted reasoning preserves the compaction item byte-identically (in order) while stripping all other reasoning from the row and wire and dropping persistence identity on the modified row."""
        import engine
        import selection

        rows, cur_idx = self._build_inflight_codex_single_loop(steps=29, tool_words=380)
        mixed_idx = len(rows) - 6
        expected_ckpt = {
            "type": "compaction",
            "encrypted_content": "ckpt_inflight_mixed_opaque_01",
            "_issuer_kind": "codex_backend",
            "_issuer_model": "gpt-5.4",
        }
        rows[mixed_idx]["codex_reasoning_items"].append(copy.deepcopy(expected_ckpt))
        rows[mixed_idx]["encrypted_content"] = "enc_mixed_row_level_reasoning"
        rows[mixed_idx]["reasoning"] = "mixed row plain reasoning"

        stamped = copy.deepcopy(rows)
        for idx, r in enumerate(stamped):
            r["message_uid"] = f"uid_mixed_{idx:03d}"
            r["_db_persisted"] = True
            r["_row_id"] = idx + 1
        frozen = copy.deepcopy(stamped)

        home_dir = self.root / "hermes_home_mixed_ckpt"
        with mock.patch.dict(os.environ, self._isolated_env(home_dir)):
            home_dir.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_dir)
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import codex_responses_adapter as agent_codex_adapter

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_codex_adapter, hermes_src)
            _write_config(
                home_dir,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            agent = _build_isolated_agent(home_dir, self.work_cwd)
            eng = agent.context_compressor
            raw_tok = selection.count_messages_tokens(stamped)[0]
            aux_calls, aux_fn = _make_aux_llm_stub("Compact summary of earlier Codex steps.")

            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=aux_fn),
            ):
                out = eng.compress(
                    stamped,
                    current_tokens=raw_tok + 200,
                    force=False,
                    bypass_cooldown=False,
                )
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:mixed_ckpt_stock_zero")
            self.assertGreaterEqual(len(aux_calls), 1, "gate:mixed_ckpt_aux_called")
            self.assertIsNot(out, stamped, "gate:mixed_ckpt_committed")
            self.assertLess(len(out), len(stamped), "gate:mixed_ckpt_fewer_rows")
            out_tok = selection.count_messages_tokens(out)[0]
            self.assertLessEqual(out_tok, eng.threshold_tokens, "gate:mixed_ckpt_fits_target")

            out_turn_start = selection._current_turn_start_index(out)
            self.assertGreaterEqual(out_turn_start, 0, "gate:mixed_ckpt_turn_start")
            turn_out = out[out_turn_start:]

            self.assertEqual(
                turn_out[0],
                frozen[cur_idx],
                "gate:mixed_ckpt_turn_user_byte_identical_with_ids",
            )
            self.assertEqual(
                out[-1],
                frozen[-1],
                "gate:mixed_ckpt_latest_tool_byte_identical_with_ids",
            )

            mixed_matches = [
                r for r in turn_out if r.get("content") == frozen[mixed_idx]["content"]
            ]
            self.assertEqual(len(mixed_matches), 1, "gate:mixed_ckpt_row_preserved")
            mixed_out = mixed_matches[0]
            self.assertEqual(
                mixed_out.get("codex_reasoning_items"),
                [expected_ckpt],
                "gate:mixed_ckpt_keeps_only_compaction_item_byte_identical",
            )
            for forbidden in (
                "encrypted_content",
                "reasoning",
                "reasoning_content",
                "reasoning_details",
                "anthropic_content_blocks",
                "_anthropic_content_blocks",
            ):
                self.assertNotIn(
                    forbidden,
                    mixed_out,
                    f"gate:mixed_ckpt_drops_{forbidden}",
                )
            mixed_msg_items = mixed_out.get("codex_message_items")
            self.assertIsInstance(mixed_msg_items, list, "gate:mixed_ckpt_keeps_message_items")
            assert isinstance(mixed_msg_items, list)
            for item in mixed_msg_items:
                self.assertNotIn("id", item, "gate:mixed_ckpt_drops_message_item_id")
                self.assertEqual(
                    item.get("status"),
                    "completed",
                    "gate:mixed_ckpt_message_item_status_unchanged",
                )
            for pid_key in _PERSISTENCE_IDENTITY_KEYS:
                self.assertNotIn(
                    pid_key,
                    mixed_out,
                    f"gate:mixed_ckpt_changed_row_drops_{pid_key}",
                )

            wire_items = agent_codex_adapter._chat_messages_to_responses_input(
                copy.deepcopy(turn_out),
                current_issuer_kind="codex_backend",
                current_issuer_model="gpt-5.4",
                replay_encrypted_reasoning=True,
            )
            wire_reasoning = [
                it for it in wire_items if isinstance(it, dict) and it.get("type") == "reasoning"
            ]
            self.assertEqual(
                wire_reasoning,
                [],
                "gate:mixed_ckpt_wire_no_reasoning_items",
            )
            wire_asst_ids = [
                it.get("id")
                for it in wire_items
                if isinstance(it, dict)
                and it.get("type") == "message"
                and it.get("role") == "assistant"
                and it.get("id")
            ]
            self.assertEqual(
                wire_asst_ids,
                [],
                "gate:mixed_ckpt_wire_no_message_item_ids",
            )

        # Order preservation for multiple compaction items around an ordinary reasoning item,
        # and byte-identity when a checkpoint row carries no other reasoning.
        ckpt_a = {"type": "compaction", "encrypted_content": "ckpt_order_a"}
        ckpt_b = {"type": "compaction", "encrypted_content": "ckpt_order_b"}
        multi_row = {
            "role": "assistant",
            "content": "checkpoint carrier",
            "codex_reasoning_items": [
                copy.deepcopy(ckpt_a),
                {"type": "reasoning", "id": "rs_mid", "encrypted_content": "enc_mid"},
                copy.deepcopy(ckpt_b),
            ],
            "reasoning": "plain reasoning to drop",
        }
        multi_clean = engine._strip_row_opaque_reasoning(multi_row)
        self.assertEqual(
            multi_clean.get("codex_reasoning_items"),
            [ckpt_a, ckpt_b],
            "gate:mixed_ckpt_preserves_compaction_item_order",
        )
        self.assertNotIn("reasoning", multi_clean, "gate:mixed_ckpt_multi_drops_plain_reasoning")

        pure_ckpt_row = {
            "role": "assistant",
            "content": "pure checkpoint",
            "codex_reasoning_items": [copy.deepcopy(ckpt_a)],
        }
        self.assertEqual(
            engine._strip_row_opaque_reasoning(pure_ckpt_row),
            pure_ckpt_row,
            "gate:mixed_ckpt_pure_row_byte_identical",
        )

    def test_summarizer_strip_drops_tool_anthropic_content_blocks(self) -> None:
        """The summarizer input sanitizer drops _anthropic_content_blocks on tool rows (including content=None) and leaves codex_message_items ids untouched, while the in-turn strip helper keeps its tool-row exception."""
        import engine
        import summarizer

        stash = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": "QUJD" * 40,
                },
            }
        ]
        tool_row: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": "call_vision_1",
            "name": "vision_capture",
            "content": None,
            "_anthropic_content_blocks": copy.deepcopy(stash),
        }
        codex_row: dict[str, Any] = {
            "role": "assistant",
            "content": "checked",
            "codex_reasoning_items": [
                {"type": "reasoning", "id": "rs_sum_1", "encrypted_content": "enc_sum_1"}
            ],
            "codex_message_items": [
                {
                    "type": "message",
                    "role": "assistant",
                    "id": "msg_sum_1",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "checked"}],
                }
            ],
        }
        cleaned = engine._strip_opaque_reasoning_for_summarizer(
            [copy.deepcopy(tool_row), copy.deepcopy(codex_row)]
        )
        self.assertEqual(len(cleaned), 2, "gate:summarizer_strip_row_count")
        self.assertNotIn(
            "_anthropic_content_blocks",
            cleaned[0],
            "gate:summarizer_strip_drops_tool_anthropic_blocks",
        )
        formatted = summarizer._format_row_for_summary(cleaned[0])
        self.assertNotIn(
            "QUJDQUJD",
            formatted,
            "gate:summarizer_format_no_base64_leak",
        )
        self.assertNotIn(
            "codex_reasoning_items",
            cleaned[1],
            "gate:summarizer_strip_drops_codex_reasoning",
        )
        self.assertEqual(
            cleaned[1]["codex_message_items"][0].get("id"),
            "msg_sum_1",
            "gate:summarizer_strip_no_codex_message_id_edit",
        )
        inflight_tool = engine._strip_row_opaque_reasoning(copy.deepcopy(tool_row))
        self.assertEqual(
            inflight_tool.get("_anthropic_content_blocks"),
            stash,
            "gate:inflight_strip_keeps_tool_nonreasoning_blocks",
        )

    def test_inflight_manual_moderate_summary_falls_back_to_mechanical_drop_and_warns(self) -> None:
        """On the manual leg within window, when summarizing non-protected rows outside the turn produces text not strictly shorter than the input, tier 1 falls back to dropping an eligible older history tool pair without narrowing the in-flight turn, logs a WARNING naming the actual fallback, and records the rejection in last_compaction_error; when only standalone prose sits outside the turn, D1 never deletes it mechanically."""
        import selection

        # 1. Feasible tier-1 rejection-and-fallback case: eligible older history tool pair drops
        # without narrowing the in-flight turn and emits a truthful WARNING.
        rows: list[dict[str, Any]] = []
        for i in range(4):
            rows.append(
                {
                    "role": "user",
                    "content": f"MANUAL_NOOP_USER_{i:02d}: short question {i:02d}.",
                }
            )
            rows.append(
                {
                    "role": "assistant",
                    "content": f"MANUAL_NOOP_ASST_{i:02d}: short answer {i:02d}.",
                }
            )
        rows.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "toolu_manual_noop_hist_00",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "src/noop/tiny.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "toolu_manual_noop_hist_00",
                    "name": "read_file",
                    "content": "ok",
                },
            ]
        )
        cur_user_idx = len(rows)
        rows.append(
            {
                "role": "user",
                "content": "MANUAL_NOOP_TURN_USER: check four modules.",
            }
        )
        rows.extend(self._build_inflight_older_tool_steps(4, 60))

        home_dir = self.root / "hermes_home_manual_noop_moderate_summary"
        with mock.patch.dict(os.environ, self._isolated_env(home_dir)):
            home_dir.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_dir)
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _write_config(
                home_dir,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            agent = _build_isolated_agent(home_dir, self.work_cwd)
            eng = agent.context_compressor
            inp = copy.deepcopy(rows)
            frozen = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(
                raw_tok,
                eng.threshold_tokens,
                "gate:manual_noop_mod_sum_in_window",
            )

            # ~300-token stub summary: longer than the short history outside the turn,
            # shorter than those rows plus the 3 older in-turn steps.
            aux_calls, aux_fn = _make_aux_llm_stub("s " * 600)
            with (
                self.assertLogs("hermes_context_compiler.engine", level="WARNING") as warn_logs,
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=aux_fn),
            ):
                out = eng.compress(
                    inp,
                    current_tokens=raw_tok,
                    force=True,
                    bypass_cooldown=False,
                )
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:manual_noop_mod_sum_stock_zero")
            self.assertIsNot(out, inp, "gate:manual_noop_mod_sum_commits_drop")
            out_tok = selection.count_messages_tokens(out)[0]
            self.assertLess(out_tok, raw_tok, "gate:manual_noop_mod_sum_fewer_tokens")
            self.assertEqual(len(aux_calls), 1, "gate:manual_noop_mod_sum_aux_once")
            out_turn_start = selection._current_turn_start_index(out)
            self.assertGreaterEqual(out_turn_start, 0, "gate:manual_noop_mod_sum_turn_start")
            self.assertEqual(
                out[out_turn_start:],
                frozen[cur_user_idx:],
                "gate:manual_noop_mod_sum_turn_byte_identical",
            )
            self.assertTrue(
                any("falling back to rule-based tool pair drop" in rec for rec in warn_logs.output),
                "gate:manual_noop_mod_sum_warns_tool_pair_drop",
            )
            self.assertIsNotNone(
                eng.last_compaction_error,
                "gate:manual_noop_mod_sum_last_error_set",
            )
            self.assertIn(
                "auxiliary summary rejected",
                str(eng.last_compaction_error),
                "gate:manual_noop_mod_sum_last_error_names_rejection",
            )
            self.assertIn(
                "falling back to rule-based tool pair drop",
                str(eng.last_compaction_error),
                "gate:manual_noop_mod_sum_last_error_names_tool_pair_drop",
            )

        # 2. Explicit D1 prose-only history control: without eligible history tool pairs, tier 1
        # does not delete standalone assistant rows mechanically and instead narrows to tier 2 cleanly.
        prose_only_rows = rows[:8] + rows[10:]
        home_prose_ctrl = self.root / "hermes_home_manual_noop_prose_only_d1"
        with (
            self.subTest(control="prose_only_history_no_mechanical_prose_deletion"),
            mock.patch.dict(os.environ, self._isolated_env(home_prose_ctrl)),
        ):
            home_prose_ctrl.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_prose_ctrl)
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _write_config(
                home_prose_ctrl,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            p_agent = _build_isolated_agent(home_prose_ctrl, self.work_cwd)
            p_eng = p_agent.context_compressor
            p_inp = copy.deepcopy(prose_only_rows)
            p_raw_tok = selection.count_messages_tokens(p_inp)[0]
            p_aux_calls, p_aux_fn = _make_aux_llm_stub("s " * 600)
            with (
                self.assertNoLogs("hermes_context_compiler.engine", level="WARNING"),
                mock.patch.object(p_eng._stock, "compress", wraps=p_eng._stock.compress) as p_stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=p_aux_fn),
            ):
                p_out = p_eng.compress(p_inp, current_tokens=p_raw_tok, force=True, bypass_cooldown=False)
                p_stock_calls = p_stock_spy.call_count
            self.assertEqual(p_stock_calls, 0, "gate:manual_noop_d1_ctrl_stock_zero")
            self.assertEqual(len(p_aux_calls), 2, "gate:manual_noop_d1_ctrl_both_tiers_ran")
            self.assertIsNot(p_out, p_inp, "gate:manual_noop_d1_ctrl_tier2_committed")
            self.assertLess(selection.count_messages_tokens(p_out)[0], p_raw_tok, "gate:manual_noop_d1_ctrl_fewer_tokens")
            self.assertIsNone(p_eng.last_compaction_error, "gate:manual_noop_d1_ctrl_no_error")

    def test_inflight_turn_only_in_window_manual_narrows_turn(self) -> None:
        """On the manual leg for an in-window session containing only the in-flight turn, compaction narrows in-turn protection to commit a strictly shorter result: summarizing older steps' prose alongside rule-based tool reduction when the auxiliary summarizer succeeds, or reducing older steps by rules (stubbing or oldest-first pair drop) when it fails, while keeping the turn user row and latest step intact and removing reasoning from every surviving turn row."""
        import selection

        rows: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": "TURN_ONLY_MANUAL_USER: check eight modules.",
            }
        ] + self._build_inflight_older_tool_steps(8, 265)

        cases = (
            ("ok", "Short summary of earlier in-turn work."),
            ("failing", None),
        )
        for mode, summary_text in cases:
            home_dir = self.root / f"hermes_home_turn_only_manual_{mode}"
            with (
                self.subTest(summarizer=mode),
                mock.patch.dict(os.environ, self._isolated_env(home_dir)),
            ):
                home_dir.mkdir(mode=0o700, exist_ok=True)
                _install_candidate_plugin(home_dir)
                hermes_src = _require_isolated_offline_host_env()
                from agent import auxiliary_client as agent_auxiliary_client

                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _write_config(
                    home_dir,
                    (
                        "context:\n"
                        "  engine: hermes-context-compiler\n"
                        "memory:\n"
                        "  provider: ''\n"
                        "compression:\n"
                        "  enabled: true\n"
                    ),
                    context_length=64000,
                )
                agent = _build_isolated_agent(home_dir, self.work_cwd)
                eng = agent.context_compressor
                inp = copy.deepcopy(rows)
                frozen = copy.deepcopy(rows)
                raw_tok = selection.count_messages_tokens(inp)[0]
                self.assertLess(
                    raw_tok,
                    eng.threshold_tokens,
                    f"gate:turn_only_manual_{mode}_below_threshold",
                )
                self.assertLess(
                    raw_tok,
                    eng.context_length,
                    f"gate:turn_only_manual_{mode}_in_window",
                )

                if summary_text is None:
                    aux_calls, aux_fn = _make_failing_aux_llm_stub(
                        RuntimeError("synthetic aux unavailable")
                    )
                else:
                    aux_calls, aux_fn = _make_aux_llm_stub(summary_text)

                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=aux_fn),
                ):
                    out = eng.compress(
                        inp,
                        current_tokens=raw_tok,
                        force=True,
                        bypass_cooldown=False,
                    )
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, f"gate:turn_only_manual_{mode}_stock_zero")
                self.assertEqual(len(aux_calls), 1, f"gate:turn_only_manual_{mode}_aux_once")
                self.assertIsNot(out, inp, f"gate:turn_only_manual_{mode}_committed")
                out_tok = selection.count_messages_tokens(out)[0]
                self.assertLess(out_tok, raw_tok, f"gate:turn_only_manual_{mode}_fewer_tokens")
                self.assertLessEqual(
                    out_tok,
                    eng.threshold_tokens,
                    f"gate:turn_only_manual_{mode}_fits_target",
                )

                flat_out = _flatten_rows(out)
                self.assertNotIn(
                    "step_00_detail",
                    flat_out,
                    f"gate:turn_only_manual_{mode}_oldest_tool_reduced",
                )
                step0_tools = [
                    r for r in out if r.get("role") == "tool" and r.get("tool_call_id") == "toolu_older_step_00"
                ]
                if step0_tools:
                    self.assertIn(
                        "read_file",
                        str(step0_tools[0].get("content", "")),
                        f"gate:turn_only_manual_{mode}_oldest_tool_stubbed",
                    )
                if summary_text is not None:
                    self.assertNotIn(
                        "OLDER_STEP_00",
                        flat_out,
                        f"gate:turn_only_manual_{mode}_oldest_step_prose_summarized",
                    )
                    self.assertIn(
                        "[HCC COMPACTED SUMMARY]",
                        flat_out,
                        f"gate:turn_only_manual_{mode}_summary_present",
                    )
                else:
                    self.assertNotIn(
                        "[HCC COMPACTED SUMMARY]",
                        flat_out,
                        f"gate:turn_only_manual_{mode}_no_summary_on_drop",
                    )

                self.assertEqual(
                    out[0],
                    frozen[0],
                    f"gate:turn_only_manual_{mode}_turn_user_identical",
                )
                self.assertGreaterEqual(len(out), 3, f"gate:turn_only_manual_{mode}_has_latest_step")
                self.assertEqual(
                    out[-2].get("role"),
                    "assistant",
                    f"gate:turn_only_manual_{mode}_latest_asst_role",
                )
                self.assertEqual(
                    out[-2].get("content"),
                    frozen[-2]["content"],
                    f"gate:turn_only_manual_{mode}_latest_asst_content_identical",
                )
                self.assertEqual(
                    out[-2].get("tool_calls"),
                    frozen[-2]["tool_calls"],
                    f"gate:turn_only_manual_{mode}_latest_asst_tool_calls_identical",
                )
                self.assertEqual(
                    out[-1],
                    frozen[-1],
                    f"gate:turn_only_manual_{mode}_latest_tool_identical",
                )
                self._assert_pairs_intact(out, gate_prefix=f"turn_only_manual_{mode}")
                out_turn_start = selection._current_turn_start_index(out)
                self.assertEqual(
                    out_turn_start,
                    0,
                    f"gate:turn_only_manual_{mode}_turn_start",
                )
                self._assert_turn_rows_have_no_reasoning(
                    out[out_turn_start:],
                    gate_prefix=f"turn_only_manual_{mode}",
                )

    def test_inflight_two_pass_summary_rejected_suppresses_tier1_warning(self) -> None:
        """When the automatic over-window leg runs tier 1 with a responding summarizer whose capped summary still exceeds both target and window fallback budgets and mechanical drop cannot fit, tier 1 emits no WARNING before tier 2 narrows in-turn protection and commits, leaving last_compaction_error None."""
        import selection
        import summarizer

        older_steps = self._build_inflight_older_tool_steps(12, 1100)
        rows: list[dict[str, Any]] = []
        for i in range(20):
            rows.append(
                {
                    "role": "user",
                    "content": f"TWOPASS_CHAT_USER_{i:02d}: check question {i:02d}.",
                }
            )
            rows.append(
                {
                    "role": "assistant",
                    "content": (
                        f"TWOPASS_CHAT_ASST_{i:02d}: short answer {i:02d}."
                        if i == 0
                        else f"TWOPASS_CHAT_ASST_{i:02d}: " + (f"answer_{i:02d} " * 450)
                    ),
                }
            )
        history_len = len(rows)
        rows.append({"role": "user", "content": "TWOPASS_TURN_USER: audit modules."})
        rows.extend(older_steps)

        latest_cid = "toolu_twopass_latest_00"
        latest_asst: dict[str, Any] = {
            "role": "assistant",
            "content": "TWOPASS_LATEST_STEP: reading module.",
            "reasoning_details": [
                {
                    "type": "thinking",
                    "thinking": "latest step deliberation",
                    "signature": "sig_twopass_latest_00",
                }
            ],
            "tool_calls": [
                {
                    "id": latest_cid,
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": json.dumps({"path": "src/audit/twopass_latest_00.py"}),
                    },
                }
            ],
        }
        latest_tool_template: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": latest_cid,
            "name": "read_file",
            "content": "",
        }

        home_dir = self.root / "hermes_home_two_pass_summary_rejected"
        with mock.patch.dict(os.environ, self._isolated_env(home_dir)):
            home_dir.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_dir)
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _write_config(
                home_dir,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            agent = _build_isolated_agent(home_dir, self.work_cwd)
            eng = agent.context_compressor
            window_budget = int(eng.context_length) - 200
            pf = int(getattr(eng, "protect_first_n", 3) or 3)
            head_indices: set[int] = set()
            non_sys_head = 0
            for idx, r in enumerate(rows[:history_len]):
                if r.get("role") == "system":
                    head_indices.add(idx)
                    continue
                if non_sys_head < pf:
                    head_indices.add(idx)
                    if r.get("role") != "assistant":
                        non_sys_head += 1
                else:
                    break
            self.assertIn(3, head_indices, "gate:two_pass_sum_rej_d1_head_includes_row3")
            self.assertIn(4, head_indices, "gate:two_pass_sum_rej_d1_head_includes_third_user")
            tier1_fixed_head = [
                r
                for i, r in enumerate(rows[:history_len])
                if i in head_indices or r.get("role") == "user"
            ]
            fixed = tier1_fixed_head + rows[history_len:] + [latest_asst]
            latest_text = self._sized_text_for_token_goal(
                "FILE src/audit/twopass_latest_00.py exit=0\n",
                window_budget - 400,
                fixed,
                latest_tool_template,
            )
            latest_tool = dict(latest_tool_template)
            latest_tool["content"] = latest_text
            all_rows = copy.deepcopy(rows) + [copy.deepcopy(latest_asst), latest_tool]

            summary_stub = "sum " * 900
            summary_row = summarizer.make_summary_row(summary_stub)
            summary_tok = selection.count_messages_tokens(
                [{"role": "assistant", "content": summary_stub}]
            )[0]
            tier1_prot_tok = selection.count_messages_tokens(
                tier1_fixed_head + all_rows[history_len:]
            )[0]
            tier1_with_summary_tok = selection.count_messages_tokens(
                tier1_fixed_head + [summary_row] + all_rows[history_len:]
            )[0]
            inp = copy.deepcopy(all_rows)
            raw_tok = selection.count_messages_tokens(inp)[0]

            self.assertEqual(len(inp), 67, "gate:two_pass_sum_rej_input_rows")
            self.assertGreater(raw_tok, eng.context_length, "gate:two_pass_sum_rej_over_window")
            self.assertLessEqual(
                summary_tok,
                summarizer.DEFAULT_SUMMARY_MAX_TOKENS,
                "gate:two_pass_sum_rej_summary_within_cap",
            )
            self.assertLess(
                tier1_prot_tok,
                window_budget,
                "gate:two_pass_sum_rej_tier1_prot_under_window",
            )
            self.assertGreater(
                tier1_prot_tok + summary_tok,
                window_budget,
                "gate:two_pass_sum_rej_tier1_summary_over_window",
            )
            self.assertGreater(
                tier1_with_summary_tok,
                window_budget,
                "gate:two_pass_sum_rej_tier1_summary_row_over_window",
            )

            aux_calls, aux_fn = _make_aux_llm_stub(summary_stub)
            with (
                self.assertNoLogs("hermes_context_compiler.engine", level="WARNING"),
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=aux_fn),
            ):
                out = eng.compress(
                    inp,
                    current_tokens=raw_tok + 200,
                    force=False,
                    bypass_cooldown=False,
                )
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:two_pass_sum_rej_stock_zero")
            self.assertEqual(len(aux_calls), 2, "gate:two_pass_sum_rej_aux_twice")
            aux0_flat = _flatten_rows(aux_calls[0]["messages"])
            aux1_flat = _flatten_rows(aux_calls[1]["messages"])
            self.assertNotIn(
                "OLDER_STEP_00",
                aux0_flat,
                "gate:two_pass_sum_rej_pass1_excludes_in_turn_steps",
            )
            self.assertIn(
                "OLDER_STEP_00",
                aux1_flat,
                "gate:two_pass_sum_rej_pass2_includes_narrowed_in_turn_steps",
            )
            self.assertNotIn(
                "TWOPASS_CHAT_ASST_01",
                aux0_flat,
                "gate:two_pass_sum_rej_pass1_protects_d1_head_row3",
            )
            self.assertNotIn(
                "TWOPASS_CHAT_ASST_01",
                aux1_flat,
                "gate:two_pass_sum_rej_pass2_protects_d1_head_row3",
            )
            self.assertIn(
                "TWOPASS_CHAT_ASST_02",
                aux0_flat,
                "gate:two_pass_sum_rej_pass1_has_eligible_history_prose",
            )
            self.assertIn(
                "TWOPASS_CHAT_ASST_02",
                aux1_flat,
                "gate:two_pass_sum_rej_pass2_has_eligible_history_prose",
            )
            self.assertIsNot(out, inp, "gate:two_pass_sum_rej_committed")
            self.assertLess(len(out), len(inp), "gate:two_pass_sum_rej_fewer_rows")
            out_tok = selection.count_messages_tokens(out)[0]
            self.assertLessEqual(
                out_tok,
                eng.threshold_tokens,
                "gate:two_pass_sum_rej_fits_target",
            )
            self.assertIsNone(eng.last_compaction_error, "gate:two_pass_sum_rej_no_error")
            self._assert_pairs_intact(out, gate_prefix="two_pass_sum_rej")
            out_turn_start = selection._current_turn_start_index(out)
            self.assertGreaterEqual(out_turn_start, 0, "gate:two_pass_sum_rej_turn_start")
            self._assert_turn_rows_have_no_reasoning(
                out[out_turn_start:],
                gate_prefix="two_pass_sum_rej",
            )

    def test_inflight_two_pass_summary_rejected_tier1_floor_skip_control(self) -> None:
        """Explicit D1 tier-1 floor control: when the real D1 protected head + user rows + current turn exceed window_budget while tier-2 floor + summary fits threshold_tokens, tier 1 is skipped cleanly (1 aux call) and tier 2 commits with no WARNING."""
        import selection
        import summarizer

        older_steps = self._build_inflight_older_tool_steps(12, 1100)
        ctrl_rows: list[dict[str, Any]] = []
        for i in range(20):
            ctrl_rows.append(
                {
                    "role": "user",
                    "content": f"TWOPASS_CHAT_USER_{i:02d}: " + (f"question_{i:02d} " * 300),
                }
            )
            ctrl_rows.append(
                {
                    "role": "assistant",
                    "content": f"TWOPASS_CHAT_ASST_{i:02d}: " + (f"answer_{i:02d} " * 300),
                }
            )
        ctrl_hist_len = len(ctrl_rows)
        ctrl_rows.append({"role": "user", "content": "TWOPASS_TURN_USER: audit modules."})
        ctrl_rows.extend(copy.deepcopy(older_steps))

        latest_cid = "toolu_twopass_latest_00"
        latest_asst: dict[str, Any] = {
            "role": "assistant",
            "content": "TWOPASS_LATEST_STEP: reading module.",
            "reasoning_details": [
                {
                    "type": "thinking",
                    "thinking": "latest step deliberation",
                    "signature": "sig_twopass_latest_00",
                }
            ],
            "tool_calls": [
                {
                    "id": latest_cid,
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": json.dumps({"path": "src/audit/twopass_latest_00.py"}),
                    },
                }
            ],
        }
        latest_tool_template: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": latest_cid,
            "name": "read_file",
            "content": "",
        }

        home_ctrl = self.root / "hermes_home_two_pass_sum_rej_t1_floor"
        with mock.patch.dict(os.environ, self._isolated_env(home_ctrl)):
            home_ctrl.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_ctrl)
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _write_config(
                home_ctrl,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            c_agent = _build_isolated_agent(home_ctrl, self.work_cwd)
            c_eng = c_agent.context_compressor
            c_win_budget = int(c_eng.context_length) - 200
            pf = int(getattr(c_eng, "protect_first_n", 3) or 3)
            c_head_indices: set[int] = set()
            c_non_sys = 0
            for idx, r in enumerate(ctrl_rows[:ctrl_hist_len]):
                if r.get("role") == "system":
                    c_head_indices.add(idx)
                    continue
                if c_non_sys < pf:
                    c_head_indices.add(idx)
                    if r.get("role") != "assistant":
                        c_non_sys += 1
                else:
                    break
            self.assertIn(3, c_head_indices, "gate:two_pass_ctrl_d1_head_includes_row3")
            c_t1_head = [
                r
                for i, r in enumerate(ctrl_rows[:ctrl_hist_len])
                if i in c_head_indices or r.get("role") == "user"
            ]
            # Size latest_tool so tier-2 floor + summary fits threshold_tokens while
            # tier-1 floor (including older_steps) exceeds c_win_budget.
            c_latest_text = self._sized_text_for_token_goal(
                "FILE src/audit/twopass_latest_00.py exit=0\n",
                c_eng.threshold_tokens - 2500,
                c_t1_head + [ctrl_rows[ctrl_hist_len], latest_asst],
                latest_tool_template,
            )
            c_latest_tool = dict(latest_tool_template)
            c_latest_tool["content"] = c_latest_text
            c_inp = copy.deepcopy(ctrl_rows) + [copy.deepcopy(latest_asst), c_latest_tool]
            c_raw_tok = selection.count_messages_tokens(c_inp)[0]
            c_t1_floor = selection.count_messages_tokens(
                c_t1_head + c_inp[ctrl_hist_len:]
            )[0]
            c_summary_stub = "sum " * 900
            c_t2_with_summary = selection.count_messages_tokens(
                c_t1_head
                + [
                    summarizer.make_summary_row(c_summary_stub),
                    c_inp[ctrl_hist_len],
                    latest_asst,
                    c_latest_tool,
                ]
            )[0]
            self.assertGreater(c_t1_floor, c_win_budget, "gate:two_pass_ctrl_t1_floor_over_window")
            self.assertLessEqual(
                c_t2_with_summary,
                c_eng.threshold_tokens,
                "gate:two_pass_ctrl_t2_floor_fits_target",
            )
            c_aux_calls, c_aux_fn = _make_aux_llm_stub(c_summary_stub)
            with (
                self.assertNoLogs("hermes_context_compiler.engine", level="WARNING"),
                mock.patch.object(c_eng._stock, "compress", wraps=c_eng._stock.compress) as c_stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=c_aux_fn),
            ):
                c_out = c_eng.compress(c_inp, current_tokens=c_raw_tok + 200, force=False, bypass_cooldown=False)
                c_stock_calls = c_stock_spy.call_count
            self.assertEqual(c_stock_calls, 0, "gate:two_pass_ctrl_stock_zero")
            self.assertEqual(len(c_aux_calls), 1, "gate:two_pass_ctrl_tier1_skipped_single_aux")
            self.assertIn(
                "OLDER_STEP_00",
                _flatten_rows(c_aux_calls[0]["messages"]),
                "gate:two_pass_ctrl_single_aux_is_tier2",
            )
            self.assertIsNot(c_out, c_inp, "gate:two_pass_ctrl_tier2_committed")
            self.assertLessEqual(
                selection.count_messages_tokens(c_out)[0],
                c_eng.threshold_tokens,
                "gate:two_pass_ctrl_fits_target",
            )
            self.assertIsNone(c_eng.last_compaction_error, "gate:two_pass_ctrl_no_error")
            self._assert_pairs_intact(c_out, gate_prefix="two_pass_ctrl")
            c_out_turn_start = selection._current_turn_start_index(c_out)
            self.assertGreaterEqual(c_out_turn_start, 0, "gate:two_pass_ctrl_turn_start")
            self._assert_turn_rows_have_no_reasoning(
                c_out[c_out_turn_start:],
                gate_prefix="two_pass_ctrl",
            )


if __name__ == "__main__":
    unittest.main()
