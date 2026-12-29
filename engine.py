"""Hermes ContextEngine implementation with auxiliary-model compaction (never stock compaction)."""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import logging
import math
import os
import types
import weakref
from typing import Any, Mapping, Optional

from agent.context_engine import CompactionEnded, ContextEngine, EngineHost, TurnSnapshot

if __package__:
    from . import openviking, selection, session_files, summarizer
else:
    import openviking
    import selection
    import session_files
    import summarizer

logger = logging.getLogger("hermes_context_compiler.engine")
_UNSET = object()

_FORBIDDEN_OPEN_ACCESS_SCOPES = frozenset(
    {"all", "any", "global", "public", "wildcard", "open", "everyone", "world"}
)
_LOCAL_SINGLE_USER_PLATFORMS = frozenset({"cli", "tui", "local"})
_IDENTITY_ALLOWED_KEYS = frozenset({"agent_id", "access_scope", "task", "board", "task_id"})
_IDENTITY_TASK_DICT_KEYS = frozenset({"board", "task_id"})
_ENV_AGENT_ID = "HERMES_CONTEXT_COMPILER_AGENT_ID"
_ENV_ACCESS_SCOPE = "HERMES_CONTEXT_COMPILER_ACCESS_SCOPE"
_ENV_TASK_BOARD = "HERMES_CONTEXT_COMPILER_TASK_BOARD"
_ENV_TASK_ID = "HERMES_CONTEXT_COMPILER_TASK_ID"


def _is_open_or_wildcard_access_scope(value: Any) -> bool:
    if not isinstance(value, str):
        return True
    norm = value.strip().lower()
    if not norm or norm in _FORBIDDEN_OPEN_ACCESS_SCOPES:
        return True
    if "*" in norm or "?" in norm or "," in norm:
        return True
    segments = [seg.strip() for seg in norm.split(":")]
    return any(seg in _FORBIDDEN_OPEN_ACCESS_SCOPES for seg in segments if seg)


def _is_delegate_owner(owner: Any) -> bool:
    if owner is None:
        return False
    depth = getattr(owner, "delegate_depth", 0)
    if isinstance(depth, int) and not isinstance(depth, bool) and depth > 0:
        return True
    role = getattr(owner, "role", None)
    role_val = getattr(role, "value", role)
    if isinstance(role_val, str) and role_val.strip().lower() in (
        "delegate",
        "delegated",
        "subagent",
        "child",
    ):
        return True
    return False


def _parse_config_identity(
    config: Mapping[str, Any] | None,
) -> tuple[str, Any, Any, Any]:
    """Read optional trusted context_compiler.identity from merged read-only config.

    Returns ('none' | 'ok' | 'invalid', agent_id, access_scope, task).
    """
    cfg: Any = config
    if cfg is None:
        try:
            from hermes_cli import config as hcfg  # type: ignore[import-not-found]

            cfg = hcfg.load_config_readonly()
        except Exception:
            return ("none", _UNSET, _UNSET, None)

    if not isinstance(cfg, Mapping):
        return ("invalid", _UNSET, _UNSET, None)
    if isinstance(getattr(cfg, "read_error", None), BaseException):
        return ("invalid", _UNSET, _UNSET, None)

    cc_cfg = cfg.get("context_compiler")
    if cc_cfg is None:
        return ("none", _UNSET, _UNSET, None)
    if not isinstance(cc_cfg, Mapping):
        return ("invalid", _UNSET, _UNSET, None)

    id_cfg = cc_cfg.get("identity")
    if id_cfg is None:
        return ("none", _UNSET, _UNSET, None)
    if not isinstance(id_cfg, Mapping):
        return ("invalid", _UNSET, _UNSET, None)
    if len(id_cfg) == 0:
        return ("none", _UNSET, _UNSET, None)
    if any(not isinstance(k, str) or k not in _IDENTITY_ALLOWED_KEYS for k in id_cfg.keys()):
        return ("invalid", _UNSET, _UNSET, None)

    agent_id = id_cfg.get("agent_id", _UNSET)
    access_scope = id_cfg.get("access_scope", _UNSET)
    if agent_id is _UNSET or access_scope is _UNSET:
        return ("invalid", _UNSET, _UNSET, None)

    has_task = "task" in id_cfg and id_cfg.get("task") is not None
    has_board = "board" in id_cfg and id_cfg.get("board") is not None
    has_tid = "task_id" in id_cfg and id_cfg.get("task_id") is not None

    if has_task and (has_board or has_tid):
        return ("invalid", _UNSET, _UNSET, None)

    task: Any = None
    if has_task:
        raw_task = id_cfg.get("task")
        if isinstance(raw_task, (tuple, list)):
            if len(raw_task) != 2:
                return ("invalid", _UNSET, _UNSET, None)
            task = (raw_task[0], raw_task[1])
        elif isinstance(raw_task, Mapping):
            if set(raw_task.keys()) != _IDENTITY_TASK_DICT_KEYS:
                return ("invalid", _UNSET, _UNSET, None)
            task = (raw_task.get("board"), raw_task.get("task_id"))
        else:
            return ("invalid", _UNSET, _UNSET, None)
    elif has_board or has_tid:
        if not (has_board and has_tid):
            return ("invalid", _UNSET, _UNSET, None)
        task = (id_cfg.get("board"), id_cfg.get("task_id"))

    return ("ok", agent_id, access_scope, task)


def _read_trusted_runtime_env_identity(
    *,
    platform: str,
    had_bound_user: bool,
    is_delegate: bool,
) -> tuple[str, Any, Any, Any]:
    """Read explicit trusted identity from bound session env or local single-user runtime env.

    Returns ('none' | 'ok' | 'invalid', agent_id, access_scope, task).
    Ambient process os.environ is NEVER trusted on messaging surfaces, after bound-user
    turns, or for delegate subagents.
    """
    is_messaging = False
    bound_platform = ""
    bound_agent = ""
    bound_access = ""
    bound_board = ""
    bound_tid = ""

    try:
        from gateway import session_context as _sc  # type: ignore[import-not-found]

        is_messaging = bool(_sc.session_is_messaging_surface())
        bound_platform = str(_sc.bound_session_env("HERMES_SESSION_PLATFORM") or "").strip().lower()
        raw_ba = _sc.bound_session_env(_ENV_AGENT_ID)
        raw_bs = _sc.bound_session_env(_ENV_ACCESS_SCOPE)
        raw_bb = _sc.bound_session_env(_ENV_TASK_BOARD)
        raw_bt = _sc.bound_session_env(_ENV_TASK_ID)
        bound_agent = raw_ba if isinstance(raw_ba, str) else ""
        bound_access = raw_bs if isinstance(raw_bs, str) else ""
        bound_board = raw_bb if isinstance(raw_bb, str) else ""
        bound_tid = raw_bt if isinstance(raw_bt, str) else ""
    except Exception:
        pass

    if bound_agent or bound_access or bound_board or bound_tid:
        if bool(bound_board) != bool(bound_tid):
            return ("invalid", _UNSET, _UNSET, _UNSET)
        task_val: Any = (bound_board, bound_tid) if (bound_board and bound_tid) else _UNSET
        return (
            "ok",
            bound_agent if bound_agent else _UNSET,
            bound_access if bound_access else _UNSET,
            task_val,
        )

    norm_platform = (platform or "").strip().lower()
    if is_delegate or had_bound_user or is_messaging:
        return ("none", _UNSET, _UNSET, _UNSET)
    if norm_platform not in _LOCAL_SINGLE_USER_PLATFORMS:
        return ("none", _UNSET, _UNSET, _UNSET)
    if bound_platform and bound_platform not in _LOCAL_SINGLE_USER_PLATFORMS:
        return ("none", _UNSET, _UNSET, _UNSET)

    env_agent = os.environ.get(_ENV_AGENT_ID, "")
    env_access = os.environ.get(_ENV_ACCESS_SCOPE, "")
    env_board = os.environ.get(_ENV_TASK_BOARD, "")
    env_tid = os.environ.get(_ENV_TASK_ID, "")
    if not (env_agent or env_access or env_board or env_tid):
        return ("none", _UNSET, _UNSET, _UNSET)
    if bool(env_board) != bool(env_tid):
        return ("invalid", _UNSET, _UNSET, _UNSET)
    env_task: Any = (env_board, env_tid) if (env_board and env_tid) else _UNSET
    return (
        "ok",
        env_agent if env_agent else _UNSET,
        env_access if env_access else _UNSET,
        env_task,
    )


def _positive_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _row_digest(row: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        row,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _history_prefix_digests(rows: Any) -> tuple[str, ...]:
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        return ()
    start = 0
    while start < len(rows) and rows[start].get("role") == "system":
        start += 1
    if start >= len(rows):
        start = 0
    return tuple(_row_digest(r) for r in rows[start:])


def _is_prefix(prefix: tuple[str, ...], full: tuple[str, ...]) -> bool:
    return bool(prefix) and len(full) >= len(prefix) and full[: len(prefix)] == prefix


_PERSISTENCE_IDENTITY_KEYS = ("message_uid", "_db_persisted", "_row_id")
# Host overflow recovery (agent/turn_overflow.py) scores progress only when row count
# shrinks or host-rough tokens (agent.model_metadata.estimate_messages_tokens_rough)
# drop by >5%; require >=10% host-rough-token reduction (host_out * 100 <= host_in * 90,
# falling back to engine tokens when the host estimator is unavailable, raises, or returns
# a non-positive or non-int value) before taking the same-row-count provider-overflow direct
# compiled commit so reasoning/media fields cannot trigger compression_exhausted.
_X2_DIRECT_COMMIT_MAX_TOKEN_RATIO_PCT = 90
# Default summary target ratio matching pinned stock ContextCompressor (0.20, clamped
# 0.10..0.80) when no stock delegate is bound (read by host opt-in idle compaction).
_DEFAULT_SUMMARY_TARGET_RATIO = 0.20


def _x2_token_cut_clears_host_margin(
    input_messages: list[dict[str, Any]],
    compiled_rows: list[dict[str, Any]],
    *,
    input_tokens: int,
    compiled_tokens: int,
) -> bool:
    """Return True when compiled_rows cuts >=10% under the host-rough yardstick (falling back to engine tokens when the host estimator is unavailable, raises, or returns a non-positive or non-int value)."""
    try:
        from agent.model_metadata import estimate_messages_tokens_rough  # type: ignore[import-not-found]
    except Exception:
        return compiled_tokens * 100 <= input_tokens * _X2_DIRECT_COMMIT_MAX_TOKEN_RATIO_PCT
    try:
        host_in = estimate_messages_tokens_rough(input_messages)
        host_out = estimate_messages_tokens_rough(compiled_rows)
        if (
            isinstance(host_in, int)
            and not isinstance(host_in, bool)
            and host_in > 0
            and isinstance(host_out, int)
            and not isinstance(host_out, bool)
            and host_out > 0
        ):
            return host_out * 100 <= host_in * _X2_DIRECT_COMMIT_MAX_TOKEN_RATIO_PCT
    except Exception:
        pass
    return compiled_tokens * 100 <= input_tokens * _X2_DIRECT_COMMIT_MAX_TOKEN_RATIO_PCT


def _clears_host_recovery_progress(
    input_messages: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    *,
    input_tokens: int | None,
    candidate_tokens: int,
) -> bool:
    """Return True when candidate_rows makes host-visible recovery progress vs input_messages.

    Satisfied when row count shrinks or when the host-rough token cut is >= 10%
    (falling back to engine tokens when the host estimator is unavailable).
    """
    if len(candidate_rows) < len(input_messages):
        return True
    eff_input_tokens = input_tokens
    if eff_input_tokens is None:
        try:
            counted, _ = selection.count_messages_tokens(input_messages)
            if isinstance(counted, int) and not isinstance(counted, bool) and counted > 0:
                eff_input_tokens = counted
        except Exception:
            eff_input_tokens = None
    if eff_input_tokens is None or eff_input_tokens <= 0:
        return False
    return _x2_token_cut_clears_host_margin(
        input_messages,
        candidate_rows,
        input_tokens=eff_input_tokens,
        compiled_tokens=candidate_tokens,
    )


def _row_has_compaction_state(row: dict[str, Any]) -> bool:
    """Return True only when a row carries a genuine native compaction checkpoint (type == 'compaction')."""
    if row.get("type") == "compaction":
        return True
    for list_key in ("codex_reasoning_items", "reasoning_details"):
        items = row.get(list_key)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, Mapping) and item.get("type") == "compaction":
                    return True
    content = row.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, Mapping) and part.get("type") == "compaction":
                return True
    return False


_OPAQUE_REASONING_ROW_KEYS = frozenset(
    {
        "codex_reasoning_items",
        "reasoning_details",
        "encrypted_content",
        "anthropic_content_blocks",
        "_anthropic_content_blocks",
        "reasoning",
        "reasoning_content",
    }
)
_OPAQUE_REASONING_PART_TYPES = frozenset({"thinking", "redacted_thinking"})


def _part_has_opaque_reasoning(part: Any) -> bool:
    if not isinstance(part, Mapping):
        return False
    if part.get("type") in _OPAQUE_REASONING_PART_TYPES:
        return True
    if part.get("signature") or part.get("encrypted_content"):
        return True
    return False


def _is_compaction_item(item: Any) -> bool:
    return isinstance(item, Mapping) and item.get("type") == "compaction"


def _strip_row_opaque_reasoning(row: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of row with opaque reasoning fields and content blocks removed.

    Genuine native compaction items (``type == "compaction"``) are preserved byte-identically
    in their original order while any other reasoning items, parts, or keys on the same row
    are removed.
    """
    is_tool_row = row.get("role") == "tool"
    is_row_compaction = row.get("type") == "compaction"
    stripped_codex_reasoning = False
    cleaned: dict[str, Any] = {}
    for k, v in row.items():
        if k in _OPAQUE_REASONING_ROW_KEYS:
            if k in ("codex_reasoning_items", "reasoning_details"):
                if isinstance(v, list):
                    kept_compaction = [
                        copy.deepcopy(item) for item in v if _is_compaction_item(item)
                    ]
                    if kept_compaction:
                        cleaned[k] = kept_compaction
                        if k == "codex_reasoning_items" and len(kept_compaction) < len(v):
                            stripped_codex_reasoning = True
                    elif k == "codex_reasoning_items":
                        stripped_codex_reasoning = True
                elif k == "codex_reasoning_items":
                    stripped_codex_reasoning = True
                continue
            if k == "encrypted_content" and is_row_compaction:
                cleaned[k] = copy.deepcopy(v)
                continue
            if (
                is_tool_row
                and k == "_anthropic_content_blocks"
                and isinstance(v, list)
                and not any(_part_has_opaque_reasoning(p) for p in v)
            ):
                cleaned[k] = copy.deepcopy(v)
            continue
        cleaned[k] = copy.deepcopy(v)
    if stripped_codex_reasoning and isinstance(cleaned.get("codex_message_items"), list):
        cleaned["codex_message_items"] = [
            {mk: mv for mk, mv in item.items() if mk != "id"}
            if isinstance(item, dict)
            else item
            for item in cleaned["codex_message_items"]
        ]
    content = cleaned.get("content")
    if isinstance(content, list):
        cleaned["content"] = [
            p for p in content if _is_compaction_item(p) or not _part_has_opaque_reasoning(p)
        ]
    return cleaned


def _strip_opaque_reasoning_for_summarizer(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return copies of non-protected rows with opaque reasoning removed before aux summarization."""
    sanitized: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        cleaned = {
            k: copy.deepcopy(v)
            for k, v in row.items()
            if k not in _OPAQUE_REASONING_ROW_KEYS
        }
        content = cleaned.get("content")
        if isinstance(content, list):
            kept_parts: list[Any] = []
            for part in content:
                if isinstance(part, Mapping):
                    if part.get("type") in _OPAQUE_REASONING_PART_TYPES:
                        continue
                    if part.get("signature") or part.get("encrypted_content"):
                        continue
                kept_parts.append(part)
            cleaned["content"] = kept_parts
        sanitized.append(cleaned)
    return sanitized


def _extract_assistant_prose_without_tools(row: Mapping[str, Any]) -> str:
    """Extract only plain assistant prose from a sanitized row, excluding tool_calls and tool blocks."""
    content = row.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, Mapping):
                if part.get("type") in ("tool_use", "tool_result"):
                    continue
                text = part.get("text")
                if isinstance(text, str) and text.strip():
                    chunks.append(text.strip())
            elif isinstance(part, str) and part.strip():
                chunks.append(part.strip())
        return "\n".join(chunks).strip()
    return ""


def _empty_assistant_row_prose(row: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of an assistant tool-call row with prose emptied and opaque reasoning stripped."""
    cleaned = _strip_row_opaque_reasoning(row)
    cleaned["content"] = ""
    msg_items = cleaned.get("codex_message_items")
    if isinstance(msg_items, list):
        updated_items: list[Any] = []
        for item in msg_items:
            if (
                isinstance(item, dict)
                and item.get("type") == "message"
                and item.get("role", "assistant") == "assistant"
            ):
                continue
            if isinstance(item, dict):
                updated_items.append({k: copy.deepcopy(v) for k, v in item.items() if k != "id"})
            else:
                updated_items.append(copy.deepcopy(item))
        if updated_items:
            cleaned["codex_message_items"] = updated_items
        else:
            cleaned.pop("codex_message_items", None)
    return cleaned


def _apply_rule_trim_to_tool_unit(
    unit: Any,
    candidate: list[dict[str, Any]],
    *,
    empty_assistant_prose: bool,
) -> tuple[list[dict[str, Any]], set[int]]:
    """Apply shared Stage 1 mechanical trimming rules to one non-protected tool_group unit."""
    asst_idx = unit.indices[0]
    asst_row = (
        _empty_assistant_row_prose(candidate[asst_idx])
        if empty_assistant_prose
        else copy.deepcopy(candidate[asst_idx])
    )
    row_by_idx: dict[int, dict[str, Any]] = {
        idx: copy.deepcopy(candidate[idx]) for idx in unit.indices[1:]
    }
    single_line_trimmed: set[int] = set()

    for item in unit.tools:
        trow = row_by_idx.get(item.msg_idx)
        if trow is None:
            continue
        new_content, is_single_line_trim = selection._stage1_tool_replacement(item, trow)
        if new_content is not None and selection._replacement_is_shorter(trow, new_content):
            trow["content"] = new_content
            if is_single_line_trim:
                single_line_trimmed.add(item.msg_idx)

    out_rows = [asst_row] + [row_by_idx[idx] for idx in unit.indices[1:]]
    return out_rows, single_line_trimmed


def _apply_deterministic_stub_to_tool_unit(
    unit: Any,
    trimmed_rows: list[dict[str, Any]],
    *,
    single_line_trimmed: set[int],
) -> list[dict[str, Any]]:
    """Escalate one non-protected tool_group unit from Stage 1 trim to deterministic one-line stubs."""
    asst_row = copy.deepcopy(trimmed_rows[0])
    row_by_idx: dict[int, dict[str, Any]] = {
        idx: copy.deepcopy(trimmed_rows[pos])
        for pos, idx in enumerate(unit.indices[1:], start=1)
    }
    item_by_call_id: dict[str, Any] = {item.tool_call_id: item for item in unit.tools}

    for item in unit.tools:
        if item.msg_idx in single_line_trimmed:
            continue
        trow = row_by_idx.get(item.msg_idx)
        if trow is None:
            continue
        stub = selection._deterministic_tool_stub(item)
        if selection._replacement_is_shorter(trow, stub):
            trow["content"] = stub

    # Compact oversized tool_calls arguments to a valid JSON object holding only key args.
    tool_calls = asst_row.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        args_modified = False
        new_tool_calls: list[Any] = []
        for tc in tool_calls:
            tc_copy = copy.deepcopy(tc)
            if isinstance(tc_copy, dict):
                cid = tc_copy.get("id")
                fn = tc_copy.get("function")
                item = item_by_call_id.get(cid) if isinstance(cid, str) else None
                if item is not None and isinstance(fn, dict):
                    compacted_args = selection._compact_tool_call_arguments(
                        item,
                        fn.get("arguments"),
                    )
                    if compacted_args is not None:
                        fn["arguments"] = compacted_args
                        args_modified = True
            new_tool_calls.append(tc_copy)
        if args_modified:
            asst_row = _strip_row_opaque_reasoning(asst_row)
            asst_row["tool_calls"] = new_tool_calls

    return [asst_row] + [row_by_idx[idx] for idx in unit.indices[1:]]


def _strip_in_turn_reasoning_if_compacted(
    original_messages: list[dict[str, Any]],
    output_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Strip opaque reasoning from all remaining rows of the in-flight turn when any row of that turn was compacted.

    When nothing in the in-flight turn was dropped, summarized, or modified, return output_rows unchanged.
    Genuine native compaction items (``type == "compaction"``) are preserved byte-identically while any
    other reasoning on the same row is removed.
    """
    orig_start = selection._current_turn_start_index(original_messages)
    if orig_start < 0:
        return output_rows
    out_start = selection._current_turn_start_index(output_rows)
    if out_start >= 0 and output_rows[out_start:] == original_messages[orig_start:]:
        return output_rows
    strip_from = out_start if out_start >= 0 else 0
    return [
        copy.deepcopy(row) if idx < strip_from else _strip_row_opaque_reasoning(row)
        for idx, row in enumerate(output_rows)
    ]


def _is_ambiguous_standalone_assistant_unit(
    unit: Any,
    candidate: list[dict[str, Any]],
) -> bool:
    """Return True when unit is a plain standalone assistant row structurally indistinguishable from a replayed summary."""
    if unit.kind != "assistant" or len(unit.indices) != 1:
        return False
    row = candidate[unit.indices[0]]
    if row.get("role") != "assistant" or row.get("type") == "compaction":
        return False
    if row.get("tool_calls"):
        return False
    if not isinstance(row.get("content"), str):
        return False
    if any(k in row for k in _OPAQUE_REASONING_ROW_KEYS):
        return False
    if "codex_message_items" in row:
        return False
    return True


def _tool_group_is_protected_evidence_source(
    unit: Any,
    candidate: list[dict[str, Any]],
    clusters: Mapping[str, Any],
) -> bool:
    """Return True when a tool_group carries protected guidance, native state, comparison, or unresolved/error evidence."""
    if unit.kind != "tool_group":
        return False
    if unit.has_native_state or any(_row_has_compaction_state(candidate[idx]) for idx in unit.indices):
        return True
    for item in unit.tools:
        if (
            item.is_guidance_read
            and not item.is_superseded_guidance_read
            and not item.is_archived_guidance_read
        ):
            return True
        if item.is_comparison_read:
            return True
        if item.has_error_or_diff and not (
            item.test_run is not None and item.test_run.superseded
        ):
            return True
        if (
            item.kind == "test_run"
            and item.test_run is not None
            and not item.test_run.superseded
        ):
            cl = clusters.get(item.test_run.target or "__unknown__")
            if cl is not None and cl.has_unresolved:
                return True
    return False


def _same_turn_associated_prose_units(
    units: list[Any],
    candidate: list[dict[str, Any]],
    clusters: Mapping[str, Any],
    *,
    current_turn_start_unit: int | None = None,
    narrow_active: bool = False,
    older_in_turn_releasable: set[int] | None = None,
) -> tuple[set[int], set[int]]:
    """Identify standalone assistant units and adjacent tool_group units whose prose is structurally associated with a protected tool_group in the same turn.

    Covers both historical turns and the current turn, walking in both directions from each
    hard-protected evidence/guidance/native-state tool_group until the enclosing user/system
    turn boundary: protects adjacent standalone assistant neighbors in both directions and
    immediately adjacent tool_group neighbors while keeping unrelated prose in separate turns
    (and non-adjacent earlier/later tool exchanges) eligible.
    """
    del current_turn_start_unit, narrow_active, older_in_turn_releasable
    associated_assistants: set[int] = set()
    associated_tool_groups: set[int] = set()
    for u in units:
        if u.kind != "tool_group":
            continue
        if not _tool_group_is_protected_evidence_source(u, candidate, clusters):
            continue
        associated_tool_groups.add(u.unit_idx)
        # Walk backward within the same turn to the user/system boundary: protect same-turn
        # preceding standalone assistant neighbors and the nearest preceding prose-bearing
        # tool_group (skipping intervening prose-free tool_groups).
        seen_preceding_prose_tool_group = False
        for prev_ui in range(u.unit_idx - 1, -1, -1):
            prev = units[prev_ui]
            if prev.kind in ("system", "user"):
                break
            if prev.kind == "assistant":
                associated_assistants.add(prev_ui)
            elif prev.kind == "tool_group":
                if (
                    not seen_preceding_prose_tool_group
                    and selection._assistant_row_has_prose(candidate[prev.indices[0]])
                ):
                    associated_tool_groups.add(prev_ui)
                    seen_preceding_prose_tool_group = True
        # Walk forward within the same turn to the user/system boundary: protect same-turn
        # following standalone assistant neighbors and the nearest following prose-bearing
        # tool_group (skipping intervening prose-free tool_groups).
        seen_following_prose_tool_group = False
        for nxt_ui in range(u.unit_idx + 1, len(units)):
            nxt = units[nxt_ui]
            if nxt.kind in ("system", "user"):
                break
            if nxt.kind == "assistant":
                associated_assistants.add(nxt_ui)
            elif nxt.kind == "tool_group":
                if (
                    not seen_following_prose_tool_group
                    and selection._assistant_row_has_prose(candidate[nxt.indices[0]])
                ):
                    associated_tool_groups.add(nxt_ui)
                    seen_following_prose_tool_group = True
    return associated_assistants, associated_tool_groups


def _in_flight_turn_structure(
    candidate: list[dict[str, Any]],
    units: list[Any],
) -> tuple[int | None, int | None, set[int]]:
    """Return (current_turn_start_unit, latest_step_unit, releasable_older_in_turn_units)."""
    current_turn_start = selection._current_turn_start_index(candidate)
    current_turn_start_unit: int | None = None
    if current_turn_start >= 0:
        for u in units:
            if current_turn_start in u.indices:
                current_turn_start_unit = u.unit_idx
                break
    if current_turn_start_unit is None:
        return None, None, set()

    latest_step_unit: int | None = None
    for u in reversed(units):
        if u.unit_idx <= current_turn_start_unit:
            break
        if u.kind in ("tool_group", "assistant"):
            latest_step_unit = u.unit_idx
            break

    older_releasable: set[int] = set()
    if latest_step_unit is not None and latest_step_unit > current_turn_start_unit + 1:
        for u in units:
            if current_turn_start_unit < u.unit_idx < latest_step_unit:
                if u.kind in ("system", "user"):
                    continue
                if u.has_native_state or any(
                    _row_has_compaction_state(candidate[idx]) for idx in u.indices
                ):
                    continue
                older_releasable.add(u.unit_idx)
    return current_turn_start_unit, latest_step_unit, older_releasable


def _is_todo_store(obj: Any) -> bool:
    if obj is None or isinstance(obj, (type, types.ModuleType, str, bytes, int, float, bool)):
        return False
    return callable(getattr(obj, "format_for_injection", None))


def _resolve_host_todo_store(host: Any, stock: Any) -> Any:
    """Resolve the host agent's live todo store from bound EngineHost/stock references."""
    queue: list[tuple[Any, int]] = []
    seen: set[int] = set()

    def _enqueue(candidate: Any, depth: int) -> None:
        if candidate is None or depth > 6 or len(seen) >= 96:
            return
        if isinstance(
            candidate,
            (
                type,
                types.ModuleType,
                str,
                bytes,
                int,
                float,
                bool,
                list,
                dict,
                set,
                frozenset,
                tuple,
            ),
        ):
            return
        oid = id(candidate)
        if oid in seen:
            return
        seen.add(oid)
        queue.append((candidate, depth))

    _enqueue(host, 0)
    _enqueue(stock, 0)

    idx = 0
    while idx < len(queue):
        cur, depth = queue[idx]
        idx += 1

        for attr in ("_todo_store", "todo_store"):
            try:
                store = getattr(cur, attr, None)
            except Exception:
                store = None
            if _is_todo_store(store):
                return store

        if isinstance(cur, weakref.ReferenceType):
            try:
                _enqueue(cur(), depth + 1)
            except Exception:
                pass
            continue

        if isinstance(cur, functools.partial):
            _enqueue(cur.func, depth + 1)
            for arg in cur.args:
                _enqueue(arg, depth + 1)
            if cur.keywords:
                for val in cur.keywords.values():
                    _enqueue(val, depth + 1)

        try:
            bound_self = getattr(cur, "__self__", None)
        except Exception:
            bound_self = None
        if bound_self is not None:
            _enqueue(bound_self, depth + 1)

        try:
            wrapped = getattr(cur, "__wrapped__", None)
        except Exception:
            wrapped = None
        if wrapped is not None:
            _enqueue(wrapped, depth + 1)

        try:
            closure = getattr(cur, "__closure__", None)
        except Exception:
            closure = None
        if isinstance(closure, tuple):
            for cell in closure:
                try:
                    _enqueue(cell.cell_contents, depth + 1)
                except ValueError:
                    pass

        for attr in ("_agent", "agent", "_owner_agent", "_host", "host"):
            try:
                nxt = getattr(cur, attr, None)
            except Exception:
                nxt = None
            if nxt is not None:
                _enqueue(nxt, depth + 1)

        if depth <= 1:
            try:
                obj_vars = vars(cur)
            except TypeError:
                obj_vars = None
            if isinstance(obj_vars, dict):
                for val in obj_vars.values():
                    _enqueue(val, depth + 1)
            for cls in type(cur).__mro__:
                slots = getattr(cls, "__slots__", ())
                if isinstance(slots, str):
                    slots = (slots,)
                for slot in slots:
                    if not isinstance(slot, str) or slot in ("__dict__", "__weakref__"):
                        continue
                    try:
                        _enqueue(getattr(cur, slot, None), depth + 1)
                    except Exception:
                        pass

    return None


def _typed_hashable_key(value: Any) -> tuple[bool, Any]:
    if value is None:
        return (False, None)
    try:
        hash(value)
    except TypeError:
        return (False, None)
    return (True, (type(value), value))


def _apply_persistence_identity_rule(
    input_messages: list[dict[str, Any]],
    output_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep persistence identity keys only on output rows byte-identical (all keys) to their input row."""
    by_uid: dict[Any, list[int]] = {}
    by_row_id: dict[Any, list[int]] = {}
    by_digest: dict[str, list[int]] = {}
    input_digests: list[str] = []

    for idx, row in enumerate(input_messages):
        digest = _row_digest(row)
        input_digests.append(digest)
        by_digest.setdefault(digest, []).append(idx)
        uid_ok, uid_key = _typed_hashable_key(row.get("message_uid"))
        if uid_ok:
            by_uid.setdefault(uid_key, []).append(idx)
        rid_ok, rid_key = _typed_hashable_key(row.get("_row_id"))
        if rid_ok:
            by_row_id.setdefault(rid_key, []).append(idx)

    used_indices: set[int] = set()
    result: list[dict[str, Any]] = []
    for row in output_rows:
        item = copy.deepcopy(row)
        if not any(k in item for k in _PERSISTENCE_IDENTITY_KEYS):
            result.append(item)
            continue

        out_digest = _row_digest(item)
        candidate_idx: int | None = None
        has_uid_field = "message_uid" in item and item["message_uid"] is not None
        has_rid_field = "_row_id" in item and item["_row_id"] is not None

        if has_uid_field or has_rid_field:
            uid_ok, uid_key = _typed_hashable_key(item.get("message_uid"))
            rid_ok, rid_key = _typed_hashable_key(item.get("_row_id"))
            uid_indices = by_uid.get(uid_key, []) if (has_uid_field and uid_ok) else ([] if has_uid_field else None)
            rid_indices = by_row_id.get(rid_key, []) if (has_rid_field and rid_ok) else ([] if has_rid_field else None)
            if uid_indices is not None and rid_indices is not None:
                if len(uid_indices) == 1 and uid_indices == rid_indices:
                    candidate_idx = uid_indices[0]
            elif uid_indices is not None:
                if len(uid_indices) == 1:
                    candidate_idx = uid_indices[0]
            elif rid_indices is not None:
                if len(rid_indices) == 1:
                    candidate_idx = rid_indices[0]
        else:
            for idx in by_digest.get(out_digest, ()):
                if idx not in used_indices:
                    candidate_idx = idx
                    break

        if (
            candidate_idx is not None
            and candidate_idx not in used_indices
            and input_digests[candidate_idx] == out_digest
            and input_messages[candidate_idx] == item
        ):
            used_indices.add(candidate_idx)
        else:
            for key in _PERSISTENCE_IDENTITY_KEYS:
                item.pop(key, None)

        result.append(item)
    return result


class Compiler(ContextEngine):
    """Standalone Hermes context engine projecting outbound requests without rewriting history."""

    def __init__(self, *, config_override: Mapping[str, Any] | None = None) -> None:
        self._config_override: Mapping[str, Any] | None = config_override
        self._host: EngineHost | None = None
        self._stock: ContextEngine | None = None
        self._cache = selection.ProjectionCache()
        self._ov_cache = openviking.OVHintCache()

        # Non-secret model metadata (api_key is never retained).
        self._model: str = ""
        self._base_url: str = ""
        self._provider: str = ""
        self._api_mode: str = ""

        # Session tracking (per-instance, cleared on reset/end, never copied by clone_for_agent).
        self._session_id: str = ""
        self._hermes_home: str = ""
        self._platform: str = ""
        self._agent_id: Any = _UNSET
        self._task: Any = _UNSET
        self._access_scope: Any = _UNSET
        self._had_bound_user: bool = False
        self._pending_update: session_files.WorkStateUpdate | None = None
        self._pending_doc_scope: session_files.DocumentScope | None = None
        self._pending_mode: str = ""
        self._pending_ov_cfg: openviking.OVDocumentConfig | None = None
        self._deferred_compaction_budget: int | None = None
        self._deferred_compaction_scope_key: str = ""
        self._deferred_compaction_prefix: tuple[str, ...] = ()
        self._last_request_budget: tuple[str, tuple[str, ...], int] | None = None
        self.awaiting_real_usage_after_compression: bool = False
        self.last_real_prompt_tokens: int = 0
        self.summary_target_ratio: float = _DEFAULT_SUMMARY_TARGET_RATIO
        self.last_compaction_committed: bool | None = None
        self.last_compaction_error: str | None = None
        self.compaction_events_observed: int = 0
        self.turn_snapshots_observed: int = 0

    @property
    def name(self) -> str:
        return "hermes-context-compiler"

    @property
    def _pending_levels(self) -> dict[str, str]:
        update = self._pending_update
        if update is None or not update.has_content:
            return {}
        out: dict[str, str] = {}
        if update.work_facts:
            out["l2"] = "\n".join(update.work_facts)
        if update.decisions:
            out["task_state"] = "\n".join(update.decisions)
        return out

    def _sync_from_stock(self) -> None:
        stock = self._stock
        if stock is None:
            return
        self.last_prompt_tokens = getattr(stock, "last_prompt_tokens", self.last_prompt_tokens)
        self.last_completion_tokens = getattr(stock, "last_completion_tokens", self.last_completion_tokens)
        self.last_total_tokens = getattr(stock, "last_total_tokens", self.last_total_tokens)
        self.threshold_tokens = getattr(stock, "threshold_tokens", self.threshold_tokens)
        self.threshold_percent = getattr(stock, "threshold_percent", self.threshold_percent)
        self.context_length = getattr(stock, "context_length", self.context_length)
        self.protect_first_n = getattr(stock, "protect_first_n", self.protect_first_n)
        self.protect_last_n = getattr(stock, "protect_last_n", self.protect_last_n)
        stock_ratio = getattr(stock, "summary_target_ratio", None)
        if (
            isinstance(stock_ratio, (int, float))
            and not isinstance(stock_ratio, bool)
            and math.isfinite(stock_ratio)
            and stock_ratio > 0
        ):
            self.summary_target_ratio = float(stock_ratio)
        stock_cc = getattr(stock, "compression_count", 0)
        if isinstance(stock_cc, int) and not isinstance(stock_cc, bool) and stock_cc > self.compression_count:
            self.compression_count = stock_cc

    def bind_host(self, host: EngineHost) -> None:
        self._host = host
        self._stock = host.stock_compressor()
        self._sync_from_stock()

    def update_model(
        self,
        model: str,
        context_length: int,
        base_url: str = "",
        api_key: str = "",
        provider: str = "",
        api_mode: str = "",
    ) -> None:
        # Never store api_key on the engine instance.
        self._model = model or ""
        self._base_url = base_url or ""
        self._provider = provider or ""
        self._api_mode = api_mode or ""
        super().update_model(
            model=model,
            context_length=context_length,
            base_url=base_url,
            api_key="",
            provider=provider,
            api_mode=api_mode,
        )
        if self._host is not None:
            self._stock = self._host.stock_compressor()
            if self._stock is not None and callable(getattr(self._stock, "update_model", None)):
                try:
                    self._stock.update_model(
                        model=model,
                        context_length=context_length,
                        base_url=base_url,
                        api_key=api_key,
                        provider=provider,
                        api_mode=api_mode,
                    )
                except Exception:
                    pass
            self._sync_from_stock()
        self.last_real_prompt_tokens = 0
        self.awaiting_real_usage_after_compression = False
        self._clear_deferred_compaction()
        self._clear_request_budget()
        self._cache.invalidate("model_switch")

    def update_from_response(self, usage: dict[str, Any]) -> None:
        self.awaiting_real_usage_after_compression = False
        if isinstance(usage, Mapping):
            real_pt = _positive_int(usage.get("prompt_tokens"))
            if real_pt is not None:
                self.last_real_prompt_tokens = real_pt
        if self._stock is not None:
            self._stock.update_from_response(usage)
            self._sync_from_stock()
            return
        if isinstance(usage, Mapping):
            self.last_prompt_tokens = int(usage.get("prompt_tokens", self.last_prompt_tokens) or 0)
            self.last_completion_tokens = int(usage.get("completion_tokens", self.last_completion_tokens) or 0)
            self.last_total_tokens = int(usage.get("total_tokens", self.last_total_tokens) or 0)

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        if self._stock is not None:
            return bool(self._stock.should_compress(prompt_tokens))
        tokens = self.last_prompt_tokens if prompt_tokens is None else prompt_tokens
        return bool(self.threshold_tokens and tokens >= self.threshold_tokens)

    def should_compress_info(self, prompt_tokens: int | None = None) -> tuple[bool, str | None]:
        if self._stock is not None and callable(getattr(self._stock, "should_compress_info", None)):
            return self._stock.should_compress_info(prompt_tokens)
        return self.should_compress(prompt_tokens), None

    def _effective_preflight_threshold(self) -> int:
        threshold = _positive_int(self.threshold_tokens)
        if threshold is None and self._stock is not None:
            threshold = _positive_int(getattr(self._stock, "threshold_tokens", None))
        ctx_len = _positive_int(self.context_length)
        if ctx_len is None and self._stock is not None:
            ctx_len = _positive_int(getattr(self._stock, "context_length", None))
        if threshold is not None and ctx_len is not None:
            return min(threshold, ctx_len)
        if threshold is not None:
            return threshold
        if ctx_len is not None:
            return ctx_len
        return 0

    def should_compress_preflight(self, messages: list[dict[str, Any]]) -> bool:
        if not isinstance(messages, list) or not messages:
            return False
        threshold = self._effective_preflight_threshold()
        if threshold > 0:
            try:
                tokens, _ = selection.count_messages_tokens(messages)
            except Exception:
                tokens = 0
            if isinstance(tokens, int) and not isinstance(tokens, bool):
                if self.should_defer_preflight_to_real_usage(tokens):
                    return False
                return tokens >= threshold
        if self._stock is not None and callable(getattr(self._stock, "should_compress_preflight", None)):
            return bool(self._stock.should_compress_preflight(messages))
        return False

    def should_defer_preflight_to_real_usage(self, rough_tokens: int) -> bool:
        if isinstance(rough_tokens, bool) or not isinstance(rough_tokens, int):
            return False
        threshold = self._effective_preflight_threshold()
        if threshold <= 0 or rough_tokens < threshold:
            return False
        if bool(getattr(self, "awaiting_real_usage_after_compression", False)):
            return True
        if self._stock is not None and bool(
            getattr(self._stock, "awaiting_real_usage_after_compression", False)
        ):
            return True
        return False

    def has_content_to_compress(self, messages: list[dict[str, Any]]) -> bool:
        if self._stock is not None and callable(getattr(self._stock, "has_content_to_compress", None)):
            return bool(self._stock.has_content_to_compress(messages))
        return True

    def _partition_compaction_units_with_soft_tail(
        self,
        candidate: list[dict[str, Any]],
        *,
        target_budget: int,
        manual: bool = False,
        require_strict_reduction_below: int | None = None,
        cand_tokens: int | None = None,
        narrow_current_turn: bool = False,
    ) -> tuple[list[Any], set[int], list[int], list[int]] | None:
        """Partition compiled candidate into protected vs non-protected atomic turn units plus remaining soft-tail indices."""
        units, valid_pairs = selection._group_turns(candidate)
        if not valid_pairs or not units:
            return None

        clusters = selection._classify_tools_and_runs(units, candidate)
        selection._assign_priorities(units, candidate, clusters)

        hard_protected: set[int] = set()
        current_turn_start_unit, latest_step_unit, older_in_turn_releasable = (
            _in_flight_turn_structure(candidate, units)
        )
        narrow_active = bool(narrow_current_turn and older_in_turn_releasable)

        for u in units:
            if u.kind in ("system", "user"):
                hard_protected.add(u.unit_idx)
                continue
            if u.has_native_state or any(_row_has_compaction_state(candidate[idx]) for idx in u.indices):
                hard_protected.add(u.unit_idx)
                continue
            # Protect guidance, comparison, error/diff, and unresolved test_run evidence
            # BEFORE tier-2 narrowing so in-turn unresolved/comparison evidence is never released.
            if u.kind == "tool_group" and _tool_group_is_protected_evidence_source(
                u, candidate, clusters
            ):
                hard_protected.add(u.unit_idx)
                continue
            if narrow_active and u.unit_idx in older_in_turn_releasable:
                # Prefer dropping older-history units (priority 3..0) before older in-turn steps.
                u.priority = -1
                continue
            if u.kind == "tool_group" and any(item.is_current_evidence for item in u.tools):
                hard_protected.add(u.unit_idx)
                continue

        if current_turn_start_unit is not None:
            if narrow_active and latest_step_unit is not None:
                hard_protected.add(current_turn_start_unit)
                for u in units:
                    if u.unit_idx >= latest_step_unit:
                        hard_protected.add(u.unit_idx)
            else:
                for u in units:
                    if u.unit_idx >= current_turn_start_unit:
                        hard_protected.add(u.unit_idx)
        else:
            hard_protected.add(units[-1].unit_idx)

        associated_assistants, _associated_tool_groups = _same_turn_associated_prose_units(
            units,
            candidate,
            clusters,
            current_turn_start_unit=current_turn_start_unit,
            narrow_active=narrow_active,
            older_in_turn_releasable=older_in_turn_releasable,
        )
        hard_protected.update(associated_assistants)

        effective_older_releasable = older_in_turn_releasable - hard_protected

        raw_first = getattr(self, "protect_first_n", 3)
        protect_first_n = raw_first if isinstance(raw_first, int) and not isinstance(raw_first, bool) and raw_first >= 0 else 3
        raw_last = getattr(self, "protect_last_n", 6)
        protect_last_n = raw_last if isinstance(raw_last, int) and not isinstance(raw_last, bool) and raw_last >= 1 else 6

        non_sys_head = 0
        for u in units:
            if u.kind == "system":
                hard_protected.add(u.unit_idx)
                continue
            if narrow_active and u.unit_idx in effective_older_releasable:
                break
            if non_sys_head < protect_first_n:
                hard_protected.add(u.unit_idx)
                if not _is_ambiguous_standalone_assistant_unit(u, candidate):
                    non_sys_head += len(u.indices)
            else:
                break

        effective_older_releasable = older_in_turn_releasable - hard_protected

        tail_protected_set: set[int] = set()
        tail_msg_count = 0
        for u in reversed(units):
            if tail_msg_count < protect_last_n:
                tail_protected_set.add(u.unit_idx)
                tail_msg_count += len(u.indices)
            else:
                break

        protected_set = set(hard_protected) | tail_protected_set
        soft_tail_oldest = [
            ui for ui in sorted(tail_protected_set) if ui not in hard_protected
        ]

        if target_budget > 0:
            if manual:
                relax_limit = target_budget
                if cand_tokens is not None and cand_tokens > 0:
                    relax_limit = min(relax_limit, cand_tokens - 1)
                if (
                    require_strict_reduction_below is not None
                    and require_strict_reduction_below > 0
                ):
                    relax_limit = min(relax_limit, require_strict_reduction_below - 1)
                relax_limit = max(0, relax_limit)
                summary_margin = min(
                    summarizer.DEFAULT_SUMMARY_MAX_TOKENS * 2,
                    max(summarizer.DEFAULT_SUMMARY_MAX_TOKENS, relax_limit // 4),
                )
            else:
                relax_limit = target_budget
                summary_margin = (
                    min(512, max(128, target_budget // 16))
                    if target_budget >= 512
                    else min(64, max(16, target_budget // 4))
                )
            if soft_tail_oldest:
                def _protected_token_estimate() -> int:
                    if narrow_active and current_turn_start_unit is not None:
                        prot_rows = [
                            _strip_row_opaque_reasoning(candidate[idx])
                            if u.unit_idx >= current_turn_start_unit
                            else candidate[idx]
                            for u in units
                            if u.unit_idx in protected_set
                            for idx in u.indices
                        ]
                    else:
                        prot_rows = [
                            candidate[idx]
                            for u in units
                            if u.unit_idx in protected_set
                            for idx in u.indices
                        ]
                    return selection.count_messages_tokens(prot_rows)[0]

                prot_tokens = _protected_token_estimate()
                while soft_tail_oldest and (
                    prot_tokens + summary_margin > relax_limit
                    or (
                        narrow_active
                        and bool(effective_older_releasable)
                        and effective_older_releasable.issubset(protected_set)
                    )
                ):
                    relaxed_ui = soft_tail_oldest.pop(0)
                    protected_set.discard(relaxed_ui)
                    if (
                        manual
                        and units[relaxed_ui].kind == "user"
                        and soft_tail_oldest
                        and soft_tail_oldest[0] == relaxed_ui + 1
                        and units[relaxed_ui + 1].kind == "assistant"
                    ):
                        paired_asst_ui = soft_tail_oldest.pop(0)
                        protected_set.discard(paired_asst_ui)
                    prot_tokens = _protected_token_estimate()

        non_protected_indices = [
            u.unit_idx for u in units if u.unit_idx not in protected_set
        ]
        remaining_soft_tail = [ui for ui in soft_tail_oldest if ui in protected_set]
        return units, protected_set, non_protected_indices, remaining_soft_tail

    def _partition_compaction_units(
        self,
        candidate: list[dict[str, Any]],
        *,
        target_budget: int,
        manual: bool = False,
        require_strict_reduction_below: int | None = None,
        cand_tokens: int | None = None,
        narrow_current_turn: bool = False,
    ) -> tuple[list[Any], set[int], list[int]] | None:
        """Partition compiled candidate into protected vs non-protected atomic turn units.

        Never splits tool_call/tool pairs. In tier 1 (``narrow_current_turn=False``), protects
        system rows, genuine native compaction checkpoints (``type == "compaction"`` only;
        opaque reasoning metadata on rows outside the current turn is not hard-protected on
        any leg, and prior HCC summary rows remain summarizer input protected from mechanical
        drop only), original-only guidance reads, active/unresolved evidence, authority
        grants/revocations, the entire current turn's user and assistant/tool chain,
        ``protect_first_n`` head rows, and ``protect_last_n`` tail rows (soft-tail units relax
        oldest-first to fit ``target_budget``, and in manual mode also to leave room below
        ``require_strict_reduction_below`` / ``cand_tokens``).

        In tier 2 (``narrow_current_turn=True``), used only when tier 1 cannot fit because the
        current turn itself is too large, hard protection inside the in-flight turn narrows to
        the turn's starting user row, the latest assistant step (with its tool calls and tool
        results), any genuine native compaction checkpoint, and protected guidance/comparison/
        unresolved evidence; older eligible in-turn steps become summarizable/droppable as whole
        atomic units (dropped after older-history units).
        """
        detailed = self._partition_compaction_units_with_soft_tail(
            candidate,
            target_budget=target_budget,
            manual=manual,
            require_strict_reduction_below=require_strict_reduction_below,
            cand_tokens=cand_tokens,
            narrow_current_turn=narrow_current_turn,
        )
        if detailed is None:
            return None
        units, protected_set, non_protected_indices, _remaining_soft_tail = detailed
        return units, protected_set, non_protected_indices

    def _mechanical_drop_to_budget(
        self,
        candidate: list[dict[str, Any]],
        units: list[Any],
        protected_set: set[int],
        *,
        target_budget: int,
        require_strict_reduction_below: int | None = None,
        original_messages: list[dict[str, Any]] | None = None,
        pre_dropped: set[int] | None = None,
        tool_unit_overrides: Mapping[int, list[dict[str, Any]]] | None = None,
        require_host_progress: bool = False,
        dropped_out: list[int] | None = None,
    ) -> list[dict[str, Any]] | None:
        """Mechanically drop eligible non-protected whole tool pairs oldest-first until budget is met.

        Preserves user rows verbatim and never destructively deletes standalone assistant rows
        (which are structurally indistinguishable from replayed prior summaries).
        """
        dropped: set[int] = set(pre_dropped) if pre_dropped else set()
        droppable = [
            u
            for u in units
            if u.unit_idx not in protected_set
            and u.unit_idx not in dropped
            and u.kind == "tool_group"
        ]
        if not droppable:
            return None

        # Drop eligible tool pairs oldest-first: history tool pairs before older in-turn tool pairs.
        droppable.sort(
            key=lambda u: (0 if u.priority >= 0 else 1, u.unit_idx)
        )
        newly_dropped: list[int] = []
        for unit in droppable:
            dropped.add(unit.unit_idx)
            newly_dropped.append(unit.unit_idx)
            remaining: list[dict[str, Any]] = []
            for u in units:
                if u.unit_idx in dropped:
                    continue
                if tool_unit_overrides is not None and u.unit_idx in tool_unit_overrides:
                    remaining.extend(copy.deepcopy(tool_unit_overrides[u.unit_idx]))
                else:
                    for idx in u.indices:
                        remaining.append(copy.deepcopy(candidate[idx]))
            if not remaining:
                return None
            if original_messages is not None:
                remaining = _strip_in_turn_reasoning_if_compacted(original_messages, remaining)
            rem_tokens, _ = selection.count_messages_tokens(remaining)
            fits_budget = rem_tokens <= target_budget
            fits_strict = (
                require_strict_reduction_below is None
                or rem_tokens < require_strict_reduction_below
            )
            fits_host_progress = (
                not require_host_progress
                or original_messages is None
                or _clears_host_recovery_progress(
                    original_messages,
                    remaining,
                    input_tokens=require_strict_reduction_below,
                    candidate_tokens=rem_tokens,
                )
            )
            if fits_budget and fits_strict and fits_host_progress:
                if dropped_out is not None:
                    dropped_out.extend(newly_dropped)
                return remaining
        return None

    def _compact_partition_pass(
        self,
        messages: list[dict[str, Any]],
        candidate: list[dict[str, Any]],
        partition: tuple[list[Any], set[int], list[int]],
        *,
        cand_tokens: int,
        target_budget: int,
        require_strict_reduction_below: int | None = None,
        focus_topic: Optional[str] = None,
        allow_compiled_fallback: bool = False,
        manual: bool = False,
        require_host_progress: bool = False,
        window_fallback_budget: int | None = None,
        window_fallback_strict_below: int | None = None,
        tier2_fallback_available: bool = False,
        soft_tail_remaining: list[int] | None = None,
    ) -> tuple[list[dict[str, Any]], bool, bool]:
        """Execute one compaction pass for a given partition.

        Returns ``(result_rows, committed, had_summary_text)``.
        """
        units, protected_set, non_protected_indices = partition
        protected_rows = [
            candidate[idx]
            for u in units
            if u.unit_idx in protected_set
            for idx in u.indices
        ]
        protected_tokens, _ = selection.count_messages_tokens(protected_rows)
        non_protected_rows = [
            copy.deepcopy(candidate[idx])
            for ui in non_protected_indices
            for idx in units[ui].indices
        ]
        non_protected_tokens, _ = selection.count_messages_tokens(non_protected_rows)
        protected_unit_count = len(protected_set)
        non_protected_unit_count = len(non_protected_indices)

        if manual:
            logger.info(
                "manual compaction partition: total_units=%d protected_units=%d "
                "non_protected_units=%d cand_tokens=%d protected_tokens=%d "
                "non_protected_tokens=%d target_budget=%d require_strict_reduction_below=%s",
                len(units),
                protected_unit_count,
                non_protected_unit_count,
                cand_tokens,
                protected_tokens,
                non_protected_tokens,
                target_budget,
                require_strict_reduction_below,
            )

        compiled_fits_window = (
            allow_compiled_fallback
            and window_fallback_budget is not None
            and window_fallback_budget > 0
            and cand_tokens <= window_fallback_budget
            and (
                window_fallback_strict_below is None
                or cand_tokens < window_fallback_strict_below
            )
        )

        if not non_protected_indices:
            if (
                allow_compiled_fallback
                and cand_tokens <= target_budget
                and (
                    require_strict_reduction_below is None
                    or cand_tokens < require_strict_reduction_below
                )
                and (
                    not require_host_progress
                    or _clears_host_recovery_progress(
                        messages,
                        candidate,
                        input_tokens=require_strict_reduction_below,
                        candidate_tokens=cand_tokens,
                    )
                )
            ) or compiled_fits_window:
                prepared = _strip_in_turn_reasoning_if_compacted(messages, candidate)
                return _apply_persistence_identity_rule(messages, prepared), True, False
            if cand_tokens > target_budget:
                if tier2_fallback_available:
                    logger.info(
                        "tier-1 protected context exceeds compaction budget "
                        "(tokens=%d budget=%d); narrowing in-turn protection",
                        cand_tokens,
                        target_budget,
                    )
                else:
                    msg = (
                        "protected context alone exceeds compaction budget; "
                        "cannot compact without dropping protected data"
                    )
                    logger.warning("%s (tokens=%d budget=%d)", msg, cand_tokens, target_budget)
                    self.last_compaction_error = msg
            return messages, False, False

        can_commit_compiled = (
            allow_compiled_fallback
            and cand_tokens <= target_budget
            and (
                require_strict_reduction_below is None
                or cand_tokens < require_strict_reduction_below
            )
            and (
                not require_host_progress
                or _clears_host_recovery_progress(
                    messages,
                    candidate,
                    input_tokens=require_strict_reduction_below,
                    candidate_tokens=cand_tokens,
                )
            )
        )
        # Split non-protected units: tool call/result pairs are reduced rule-based only and
        # NEVER sent to the auxiliary summarizer; auxiliary summarizes only eligible prose
        # (including assistant text beside unprotected tool calls unless structurally associated
        # with a protected tool_group in the same turn, without call args).
        current_turn_start_unit, _latest_step_unit, older_in_turn_releasable = (
            _in_flight_turn_structure(candidate, units)
        )
        narrow_active = any(
            ui in older_in_turn_releasable for ui in non_protected_indices
        )
        pass_clusters = selection._build_topic_clusters(
            [
                it.test_run
                for u in units
                if u.kind == "tool_group"
                for it in u.tools
                if it.kind == "test_run" and it.test_run is not None
            ],
            "",
        )
        associated_assistants, associated_prose_tool_units = _same_turn_associated_prose_units(
            units,
            candidate,
            pass_clusters,
            current_turn_start_unit=current_turn_start_unit,
            narrow_active=narrow_active,
            older_in_turn_releasable=older_in_turn_releasable,
        )
        protected_associated_tool_drops = {
            ui
            for ui in associated_prose_tool_units
            if selection._assistant_row_has_prose(candidate[units[ui].indices[0]])
        }
        non_protected_tool_units = [
            ui for ui in non_protected_indices if units[ui].kind == "tool_group"
        ]
        prose_rows_for_aux: list[dict[str, Any]] = []
        first_prose_unit_idx: int | None = None
        tool_units_with_prose: set[int] = set()
        for ui in non_protected_indices:
            u = units[ui]
            if u.kind != "tool_group":
                if ui in associated_assistants:
                    continue
                sanitized_unit_rows = _strip_opaque_reasoning_for_summarizer(
                    [copy.deepcopy(candidate[idx]) for idx in u.indices]
                )
                formatted_rows = [
                    r for r in sanitized_unit_rows if summarizer._format_row_for_summary(r)
                ]
                if formatted_rows:
                    if first_prose_unit_idx is None:
                        first_prose_unit_idx = ui
                    prose_rows_for_aux.extend(formatted_rows)
            else:
                if ui in associated_prose_tool_units:
                    continue
                sanitized_asst = _strip_opaque_reasoning_for_summarizer(
                    [copy.deepcopy(candidate[u.indices[0]])]
                )[0]
                asst_prose = _extract_assistant_prose_without_tools(sanitized_asst)
                if asst_prose:
                    if first_prose_unit_idx is None:
                        first_prose_unit_idx = ui
                    tool_units_with_prose.add(ui)
                    prose_rows_for_aux.append({"role": "assistant", "content": asst_prose})

        summary_text: str | None = None
        summarizer_failure_cause: str | None = None
        if prose_rows_for_aux:
            backend, config_err = summarizer.resolve_summarizer_backend(self._config_override)
            if config_err is not None:
                summarizer_failure_cause = (
                    f"Compaction summarizer configuration error ({config_err})"
                )
                self.last_compaction_error = config_err
            else:
                try:
                    summary_text = summarizer.summarize_rows(
                        prose_rows_for_aux,
                        backend=backend,
                        focus_topic=focus_topic,
                    )
                except summarizer.SummarizerNotImplementedError as exc:
                    summarizer_failure_cause = f"Compaction summarizer not implemented ({exc})"
                    self.last_compaction_error = str(exc)
                except Exception as exc:
                    summarizer_failure_cause = (
                        f"Compaction summarizer unavailable ({type(exc).__name__})"
                    )
                    self.last_compaction_error = f"summarizer unavailable: {type(exc).__name__}"

        def _assemble_rows(
            *,
            summary_row: dict[str, Any] | None,
            tool_unit_rows: dict[int, list[dict[str, Any]]],
            dropped_tool_units: set[int],
            active_protected_set: set[int] | None = None,
        ) -> list[dict[str, Any]]:
            eff_prot = protected_set if active_protected_set is None else active_protected_set
            assembled: list[dict[str, Any]] = []
            inserted = False
            for u in units:
                if u.unit_idx in eff_prot or u.unit_idx in associated_assistants:
                    for idx in u.indices:
                        assembled.append(copy.deepcopy(candidate[idx]))
                    continue
                if (
                    summary_row is not None
                    and not inserted
                    and u.unit_idx == first_prose_unit_idx
                ):
                    assembled.append(summary_row)
                    inserted = True
                if u.kind == "tool_group":
                    if u.unit_idx not in dropped_tool_units:
                        assembled.extend(copy.deepcopy(tool_unit_rows[u.unit_idx]))
                elif summary_row is None:
                    for idx in u.indices:
                        assembled.append(copy.deepcopy(candidate[idx]))
            if summary_row is not None and not inserted:
                assembled.append(summary_row)
            return assembled

        def _escalate_tool_units(
            *,
            summary_row: dict[str, Any] | None,
            check_shorter_than_cand: bool,
        ) -> tuple[
            list[dict[str, Any]] | None,
            list[dict[str, Any]] | None,
            int | None,
            tuple[str, int] | None,
        ]:
            """Apply rule-based tool reduction (trim -> stub -> oldest-first whole-pair drop)."""
            empty_prose = summary_row is not None
            trimmed_map: dict[int, list[dict[str, Any]]] = {}
            trimmed_flags: dict[int, set[int]] = {}
            for ui in non_protected_tool_units:
                t_rows, s1_flags = _apply_rule_trim_to_tool_unit(
                    units[ui],
                    candidate,
                    empty_assistant_prose=empty_prose and (ui in tool_units_with_prose),
                )
                trimmed_map[ui] = t_rows
                trimmed_flags[ui] = s1_flags

            best_rows: list[dict[str, Any]] | None = None
            best_tokens: int | None = None
            last_rejection: tuple[str, int] | None = None

            def _try_candidate(
                raw_rows: list[dict[str, Any]],
            ) -> list[dict[str, Any]] | None:
                nonlocal best_rows, best_tokens, last_rejection
                prepared = _strip_in_turn_reasoning_if_compacted(messages, raw_rows)
                tok, _ = selection.count_messages_tokens(prepared)
                if best_tokens is None or tok < best_tokens:
                    best_rows = prepared
                    best_tokens = tok
                fits_budget = tok <= target_budget
                fits_strict = (
                    require_strict_reduction_below is None
                    or tok < require_strict_reduction_below
                )
                shorter_than_cand = (not check_shorter_than_cand) or (tok < cand_tokens)
                fits_host_progress = (
                    not require_host_progress
                    or _clears_host_recovery_progress(
                        messages,
                        prepared,
                        input_tokens=require_strict_reduction_below,
                        candidate_tokens=tok,
                    )
                )
                if fits_budget and fits_strict and shorter_than_cand and fits_host_progress:
                    return prepared
                failed: list[str] = []
                if not fits_budget:
                    failed.append("fits_budget")
                if not fits_strict:
                    failed.append("fits_strict")
                if not shorter_than_cand:
                    failed.append("shorter_than_candidate")
                if not fits_host_progress:
                    failed.append("host_progress")
                last_rejection = (",".join(failed) or "unknown", tok)
                return None

            # (a) Stage 1/2 mechanical trimming on non-protected tool units.
            cand_trim = _assemble_rows(
                summary_row=summary_row,
                tool_unit_rows=trimmed_map,
                dropped_tool_units=set(),
            )
            if not (manual and non_protected_tool_units):
                accepted = _try_candidate(cand_trim)
                if accepted is not None:
                    return accepted, best_rows, best_tokens, None

            # For non-manual prose-free passes where compiled candidate already meets target & strict
            # reduction, prefer the already-trimmed compiled output before escalating to stubs.
            if (
                not manual
                and summary_row is None
                and not prose_rows_for_aux
                and can_commit_compiled
            ):
                return None, best_rows, best_tokens, last_rejection

            if not non_protected_tool_units:
                return None, best_rows, best_tokens, last_rejection

            # (b) Deterministic one-line stubs replacing remaining non-protected tool outputs.
            stubbed_map: dict[int, list[dict[str, Any]]] = {
                ui: _apply_deterministic_stub_to_tool_unit(
                    units[ui],
                    trimmed_map[ui],
                    single_line_trimmed=trimmed_flags[ui],
                )
                for ui in non_protected_tool_units
            }
            cand_stub = _assemble_rows(
                summary_row=summary_row,
                tool_unit_rows=stubbed_map,
                dropped_tool_units=set(),
            )
            accepted = _try_candidate(cand_stub)
            if accepted is not None:
                return accepted, best_rows, best_tokens, None

            # (c) Whole-pair drop oldest-first (never splitting a pair or dropping protected associated prose).
            dropped_tools: set[int] = set()
            for ui in sorted(non_protected_tool_units):
                if ui in protected_associated_tool_drops:
                    continue
                dropped_tools.add(ui)
                cand_drop = _assemble_rows(
                    summary_row=summary_row,
                    tool_unit_rows=stubbed_map,
                    dropped_tool_units=dropped_tools,
                )
                if not cand_drop:
                    break
                accepted = _try_candidate(cand_drop)
                if accepted is not None:
                    return accepted, best_rows, best_tokens, None

            return None, best_rows, best_tokens, last_rejection

        rejection_details: tuple[str, int] | None = None
        summarized_rows: list[dict[str, Any]] | None = None
        sum_tokens: int | None = None
        if summary_text:
            summary_row = summarizer.make_summary_row(summary_text)
            accepted_rows, summarized_rows, sum_tokens, rejection_details = _escalate_tool_units(
                summary_row=summary_row,
                check_shorter_than_cand=allow_compiled_fallback,
            )
            if accepted_rows is not None:
                self.compression_count += 1
                self.last_compaction_error = None
                return _apply_persistence_identity_rule(messages, accepted_rows), True, True
        elif not prose_rows_for_aux:
            # Prose-free pass: reduce non-protected tool units rule-based only with zero aux calls.
            accepted_rows, summarized_rows, sum_tokens, _ = _escalate_tool_units(
                summary_row=None,
                check_shorter_than_cand=(allow_compiled_fallback and not manual),
            )
            if accepted_rows is not None:
                self.compression_count += 1
                self.last_compaction_error = None
                return _apply_persistence_identity_rule(messages, accepted_rows), True, False

        def _record_summary_fallback(next_action: str, *, non_terminal: bool = False) -> None:
            if rejection_details is not None:
                failed_str, rej_sum_tokens = rejection_details
                msg = (
                    f"auxiliary summary rejected (failed={failed_str}); "
                    f"{next_action} "
                    f"(sum_tokens={rej_sum_tokens} target_budget={target_budget} "
                    f"require_strict_reduction_below={require_strict_reduction_below} "
                    f"cand_tokens={cand_tokens} protected_tokens={protected_tokens} "
                    f"non_protected_tokens={non_protected_tokens} "
                    f"protected_units={protected_unit_count} "
                    f"non_protected_units={non_protected_unit_count})"
                )
            elif summarizer_failure_cause is not None:
                msg = f"{summarizer_failure_cause}; {next_action}"
            else:
                return
            if non_terminal:
                logger.info("%s", msg)
                return
            if self.last_compaction_error is None:
                self.last_compaction_error = msg
            logger.warning("%s", msg)

        # Fallback chain (never stock compaction):
        # 1. If compiled candidate already fits target_budget and reduced tokens, commit it
        # (unless manual mode still has eligible non-protected tool outputs to stub).
        if can_commit_compiled and not (manual and non_protected_tool_units):
            _record_summary_fallback("compiled rows committed")
            self.compression_count += 1
            prepared = _strip_in_turn_reasoning_if_compacted(messages, candidate)
            return _apply_persistence_identity_rule(messages, prepared), True, bool(summary_text)

        # 1b. On automatic over-window legs (including large overhead), if no candidate reached target_budget
        # (< threshold), commit the smallest window-fitting candidate (aux summary / rule-reduced
        # rows or compiled rows) strictly shorter than the input, never exceeding the window and
        # adding no new mechanical-drop path.
        if window_fallback_budget is not None and window_fallback_budget > 0:
            aux_fits_window = (
                summarized_rows is not None
                and sum_tokens is not None
                and sum_tokens <= window_fallback_budget
                and (
                    window_fallback_strict_below is None
                    or sum_tokens < window_fallback_strict_below
                )
            )
            if aux_fits_window and (not compiled_fits_window or sum_tokens < cand_tokens):
                logger.info(
                    "compaction candidate accepted via window fallback "
                    "(sum_tokens=%d target_budget=%d window_fallback_budget=%d cand_tokens=%d)",
                    sum_tokens,
                    target_budget,
                    window_fallback_budget,
                    cand_tokens,
                )
                self.compression_count += 1
                self.last_compaction_error = None
                return _apply_persistence_identity_rule(messages, summarized_rows), True, bool(summary_text)
            if compiled_fits_window:
                _record_summary_fallback("compiled rows committed")
                self.compression_count += 1
                prepared = _strip_in_turn_reasoning_if_compacted(messages, candidate)
                return _apply_persistence_identity_rule(messages, prepared), True, bool(summary_text)

        # 2. No-summary fallback: apply rule-based tool trimming and deterministic stubbing
        # first (without dropping units), relaxing eligible soft-tail tool units with actual
        # unsummarized fallback cost under pressure before escalating to oldest-first whole-pair drop.
        fb_protected_set: set[int] = set(protected_set)
        fb_non_protected_tool_units: list[int] = list(non_protected_tool_units)
        fb_soft_tail_tools: list[int] = [
            ui
            for ui in (soft_tail_remaining or ())
            if ui in fb_protected_set and units[ui].kind == "tool_group"
        ]
        fb_eff_limit = target_budget
        if (
            require_strict_reduction_below is not None
            and require_strict_reduction_below > 0
        ):
            fb_eff_limit = min(fb_eff_limit, require_strict_reduction_below - 1)
        fb_eff_limit = max(0, fb_eff_limit)

        def _accepts_no_summary_candidate(
            raw_rows: list[dict[str, Any]],
        ) -> list[dict[str, Any]] | None:
            prepared = _strip_in_turn_reasoning_if_compacted(messages, raw_rows)
            tok, _ = selection.count_messages_tokens(prepared)
            fits_budget = tok <= target_budget
            fits_strict = (
                require_strict_reduction_below is None
                or tok < require_strict_reduction_below
            )
            fits_host_progress = (
                not require_host_progress
                or _clears_host_recovery_progress(
                    messages,
                    prepared,
                    input_tokens=require_strict_reduction_below,
                    candidate_tokens=tok,
                )
            )
            if fits_budget and fits_strict and fits_host_progress:
                return prepared
            return None

        def _actual_fallback_fixed_tokens(active_prot: set[int]) -> int:
            fixed_rows: list[dict[str, Any]] = []
            for u in units:
                if u.unit_idx in active_prot or u.kind != "tool_group":
                    for idx in u.indices:
                        row = candidate[idx]
                        if (
                            narrow_active
                            and current_turn_start_unit is not None
                            and u.unit_idx >= current_turn_start_unit
                        ):
                            row = _strip_row_opaque_reasoning(row)
                        fixed_rows.append(row)
            return selection.count_messages_tokens(fixed_rows)[0]

        def _build_fb_maps(
            tool_uis: list[int],
        ) -> tuple[dict[int, list[dict[str, Any]]], dict[int, list[dict[str, Any]]]]:
            t_map: dict[int, list[dict[str, Any]]] = {}
            t_flags: dict[int, set[int]] = {}
            for ui in tool_uis:
                t_rows, s1_flags = _apply_rule_trim_to_tool_unit(
                    units[ui],
                    candidate,
                    empty_assistant_prose=False,
                )
                t_map[ui] = t_rows
                t_flags[ui] = s1_flags
            s_map = {
                ui: _apply_deterministic_stub_to_tool_unit(
                    units[ui],
                    t_map[ui],
                    single_line_trimmed=t_flags[ui],
                )
                for ui in tool_uis
            }
            return t_map, s_map

        def _try_fb_trim_or_stub(
            active_prot: set[int],
            tool_uis: list[int],
        ) -> tuple[list[dict[str, Any]] | None, str, dict[int, list[dict[str, Any]]] | None]:
            if not tool_uis:
                return None, "", None
            t_map, s_map = _build_fb_maps(tool_uis)
            fb_cand_trim = _assemble_rows(
                summary_row=None,
                tool_unit_rows=t_map,
                dropped_tool_units=set(),
                active_protected_set=active_prot,
            )
            if not manual:
                accepted_fb_trim = _accepts_no_summary_candidate(fb_cand_trim)
                if accepted_fb_trim is not None:
                    trim_label = (
                        "compiled rows committed"
                        if (fb_cand_trim == candidate and can_commit_compiled)
                        else "falling back to rule-based tool trimming"
                    )
                    return accepted_fb_trim, trim_label, s_map
            fb_cand_stub = _assemble_rows(
                summary_row=None,
                tool_unit_rows=s_map,
                dropped_tool_units=set(),
                active_protected_set=active_prot,
            )
            accepted_fb_stub = _accepts_no_summary_candidate(fb_cand_stub)
            if accepted_fb_stub is not None:
                if fb_cand_stub == candidate and can_commit_compiled:
                    stub_label = "compiled rows committed"
                elif fb_cand_stub == fb_cand_trim:
                    stub_label = "falling back to rule-based tool trimming"
                else:
                    stub_label = "falling back to rule-based tool stubbing"
                return accepted_fb_stub, stub_label, s_map
            return None, "", s_map

        accepted_fb, fb_label, fallback_stubbed_map = _try_fb_trim_or_stub(
            fb_protected_set,
            fb_non_protected_tool_units,
        )
        if accepted_fb is not None:
            _record_summary_fallback(fb_label)
            self.compression_count += 1
            return (
                _apply_persistence_identity_rule(messages, accepted_fb),
                True,
                bool(summary_text),
            )

        # When actual unsummarized fallback fixed cost exceeds budget, relax eligible soft-tail
        # tool units oldest-first before dropping any pairs so stubbing can fit without data loss.
        if fb_soft_tail_tools and _actual_fallback_fixed_tokens(fb_protected_set) > fb_eff_limit:
            while fb_soft_tail_tools:
                relaxed_ui = fb_soft_tail_tools.pop(0)
                fb_protected_set.discard(relaxed_ui)
                fb_non_protected_tool_units.append(relaxed_ui)
                accepted_fb, fb_label, fallback_stubbed_map = _try_fb_trim_or_stub(
                    fb_protected_set,
                    fb_non_protected_tool_units,
                )
                if accepted_fb is not None:
                    _record_summary_fallback(fb_label)
                    self.compression_count += 1
                    return (
                        _apply_persistence_identity_rule(messages, accepted_fb),
                        True,
                        bool(summary_text),
                    )

        dropped_unit_ids: list[int] = []
        dropped_rows = self._mechanical_drop_to_budget(
            candidate,
            units,
            fb_protected_set | protected_associated_tool_drops,
            target_budget=target_budget,
            require_strict_reduction_below=require_strict_reduction_below,
            original_messages=messages,
            tool_unit_overrides=fallback_stubbed_map,
            require_host_progress=require_host_progress,
            dropped_out=dropped_unit_ids,
        )
        while dropped_rows is None and fb_soft_tail_tools:
            relaxed_ui = fb_soft_tail_tools.pop(0)
            fb_protected_set.discard(relaxed_ui)
            fb_non_protected_tool_units.append(relaxed_ui)
            accepted_fb, fb_label, fallback_stubbed_map = _try_fb_trim_or_stub(
                fb_protected_set,
                fb_non_protected_tool_units,
            )
            if accepted_fb is not None:
                _record_summary_fallback(fb_label)
                self.compression_count += 1
                return (
                    _apply_persistence_identity_rule(messages, accepted_fb),
                    True,
                    bool(summary_text),
                )
            dropped_unit_ids = []
            dropped_rows = self._mechanical_drop_to_budget(
                candidate,
                units,
                fb_protected_set | protected_associated_tool_drops,
                target_budget=target_budget,
                require_strict_reduction_below=require_strict_reduction_below,
                original_messages=messages,
                tool_unit_overrides=fallback_stubbed_map,
                require_host_progress=require_host_progress,
                dropped_out=dropped_unit_ids,
            )
        if dropped_rows is not None:
            dropped_only_tools = bool(dropped_unit_ids) and all(
                units[ui].kind == "tool_group" for ui in dropped_unit_ids
            )
            drop_label = (
                "falling back to rule-based tool pair drop"
                if dropped_only_tools
                else "falling back to mechanical drop"
            )
            _record_summary_fallback(drop_label)
            self.compression_count += 1
            return _apply_persistence_identity_rule(messages, dropped_rows), True, bool(summary_text)

        if rejection_details is not None or summarizer_failure_cause is not None:
            if tier2_fallback_available:
                _record_summary_fallback(
                    "mechanical drop could not fit; narrowing in-turn protection",
                    non_terminal=True,
                )
            else:
                _record_summary_fallback(
                    "mechanical drop could not fit; returning input unchanged"
                )
            return messages, False, bool(summary_text)

        if tier2_fallback_available:
            logger.info(
                "tier-1 compaction could not fit within budget after mechanical drop of non-protected rows; "
                "narrowing in-turn protection (tokens=%d budget=%d)",
                cand_tokens,
                target_budget,
            )
            return messages, False, bool(summary_text)

        if cand_tokens <= target_budget:
            msg = (
                "no droppable non-summary non-protected rows reduced context; "
                "returning input unchanged without data loss"
            )
        else:
            msg = (
                "compaction could not fit within budget after mechanical drop of non-protected rows; "
                "stopping without data loss"
            )
        logger.warning("%s (tokens=%d budget=%d)", msg, cand_tokens, target_budget)
        if self.last_compaction_error is None:
            self.last_compaction_error = msg
        return messages, False, bool(summary_text)

    def _compact_with_summarizer_or_drop(
        self,
        messages: list[dict[str, Any]],
        candidate: Any,
        *,
        target_budget: int,
        require_strict_reduction_below: int | None = None,
        focus_topic: Optional[str] = None,
        allow_compiled_fallback: bool = False,
        manual: bool = False,
        require_host_progress: bool = False,
        window_fallback_budget: int | None = None,
        window_fallback_strict_below: int | None = None,
    ) -> list[dict[str, Any]]:
        """Summarize non-protected oldest compiled rows via configured backend, or mechanically drop / fail closed.

        Tier 1 protects the entire current turn byte-identically. Only when tier 1 cannot meet
        the leg's target and older in-turn steps exist does tier 2 narrow in-turn hard protection
        to the user request and the latest assistant/tool step (removing reasoning from all
        remaining rows of that turn). Never delegates to Hermes stock compaction.
        """
        self._clear_deferred_compaction()
        self._clear_request_budget()

        if (
            not isinstance(candidate, list)
            or not candidate
            or not all(isinstance(r, dict) for r in candidate)
        ):
            return messages

        try:
            cand_tokens, _ = selection.count_messages_tokens(candidate)
        except Exception:
            logger.debug("candidate token recount failed during compress; returning input unchanged")
            return messages

        if isinstance(cand_tokens, bool) or not isinstance(cand_tokens, int) or cand_tokens < 0:
            return messages

        if target_budget <= 0:
            msg = "compaction budget exhausted by request overhead; cannot fit safely"
            logger.warning("%s", msg)
            self.last_compaction_error = msg
            return messages

        tier1_detailed = self._partition_compaction_units_with_soft_tail(
            candidate,
            target_budget=target_budget,
            manual=manual,
            require_strict_reduction_below=require_strict_reduction_below,
            cand_tokens=cand_tokens,
            narrow_current_turn=False,
        )
        if tier1_detailed is None:
            msg = "cannot safely partition compiled messages without breaking tool pairs"
            logger.warning("%s", msg)
            self.last_compaction_error = msg
            if allow_compiled_fallback and cand_tokens <= target_budget:
                prepared = _strip_in_turn_reasoning_if_compacted(messages, candidate)
                return _apply_persistence_identity_rule(messages, prepared)
            return messages

        tier1_units, tier1_protected_set, tier1_non_protected, tier1_soft_tail = tier1_detailed
        tier1_partition = (tier1_units, tier1_protected_set, tier1_non_protected)
        _, _, older_in_turn_releasable = _in_flight_turn_structure(candidate, tier1_units)
        has_tier2 = bool(older_in_turn_releasable)

        if not has_tier2:
            result_rows, _committed, _had_summary = self._compact_partition_pass(
                messages,
                candidate,
                tier1_partition,
                cand_tokens=cand_tokens,
                target_budget=target_budget,
                require_strict_reduction_below=require_strict_reduction_below,
                focus_topic=focus_topic,
                allow_compiled_fallback=allow_compiled_fallback,
                manual=manual,
                require_host_progress=require_host_progress,
                window_fallback_budget=window_fallback_budget,
                window_fallback_strict_below=window_fallback_strict_below,
                soft_tail_remaining=tier1_soft_tail,
            )
            return result_rows

        tier1_prot_rows = [
            candidate[idx]
            for u in tier1_units
            if u.unit_idx in tier1_protected_set
            for idx in u.indices
        ]
        tier1_prot_tokens, _ = selection.count_messages_tokens(tier1_prot_rows)
        tier1_max_budget = (
            max(target_budget, window_fallback_budget)
            if (window_fallback_budget is not None and window_fallback_budget > 0)
            else target_budget
        )
        tier1_compiled_ok = (
            allow_compiled_fallback
            and cand_tokens <= target_budget
            and (
                require_strict_reduction_below is None
                or cand_tokens < require_strict_reduction_below
            )
            and (
                not require_host_progress
                or _clears_host_recovery_progress(
                    messages,
                    candidate,
                    input_tokens=require_strict_reduction_below,
                    candidate_tokens=cand_tokens,
                )
            )
        ) or (
            allow_compiled_fallback
            and window_fallback_budget is not None
            and window_fallback_budget > 0
            and cand_tokens <= window_fallback_budget
            and (
                window_fallback_strict_below is None
                or cand_tokens < window_fallback_strict_below
            )
        )
        tier1_impossible = (not tier1_compiled_ok) and (
            (not tier1_non_protected) or tier1_prot_tokens > tier1_max_budget
        )

        if not tier1_impossible:
            tier1_out, tier1_committed, tier1_had_summary = self._compact_partition_pass(
                messages,
                candidate,
                tier1_partition,
                cand_tokens=cand_tokens,
                target_budget=target_budget,
                require_strict_reduction_below=require_strict_reduction_below,
                focus_topic=focus_topic,
                allow_compiled_fallback=allow_compiled_fallback,
                manual=manual,
                require_host_progress=require_host_progress,
                window_fallback_budget=window_fallback_budget,
                window_fallback_strict_below=window_fallback_strict_below,
                tier2_fallback_available=True,
                soft_tail_remaining=tier1_soft_tail,
            )
            if tier1_committed:
                return tier1_out

        self.last_compaction_error = None
        tier2_detailed = self._partition_compaction_units_with_soft_tail(
            candidate,
            target_budget=target_budget,
            manual=manual,
            require_strict_reduction_below=require_strict_reduction_below,
            cand_tokens=cand_tokens,
            narrow_current_turn=True,
        )
        if tier2_detailed is None:
            return messages
        t2_units, t2_prot, t2_nonprot, tier2_soft_tail = tier2_detailed
        tier2_partition = (t2_units, t2_prot, t2_nonprot)
        tier2_out, _tier2_committed, _tier2_had_summary = self._compact_partition_pass(
            messages,
            candidate,
            tier2_partition,
            cand_tokens=cand_tokens,
            target_budget=target_budget,
            require_strict_reduction_below=require_strict_reduction_below,
            focus_topic=focus_topic,
            allow_compiled_fallback=allow_compiled_fallback,
            manual=manual,
            require_host_progress=require_host_progress,
            window_fallback_budget=window_fallback_budget,
            window_fallback_strict_below=window_fallback_strict_below,
            soft_tail_remaining=tier2_soft_tail,
        )
        return tier2_out

    def compress(
        self,
        messages: list[dict[str, Any]],
        current_tokens: Optional[int] = None,
        focus_topic: Optional[str] = None,
        force: bool = False,
        memory_context: str = "",
        bypass_cooldown: bool = False,
    ) -> list[dict[str, Any]]:
        self._clear_pending()
        self.last_compaction_error = None

        try:
            if not isinstance(messages, list) or not messages:
                self._clear_deferred_compaction()
                return messages
            msg_prefix = _history_prefix_digests(messages)
            if not msg_prefix:
                self._clear_deferred_compaction()
                return messages

            mode, ov_doc_cfg, doc_scope, hints, scope_key = self._resolve_compilation_context(
                messages,
                conversation_messages=messages,
            )
            effective_budget = self._effective_compaction_budget(
                scope_key=scope_key,
                history_prefix=msg_prefix,
            )
            if effective_budget <= 0:
                self._clear_deferred_compaction()
                return messages

            outcome = selection.compile_for_budget(
                messages,
                window=effective_budget,
                hints=hints,
                cache=None,
                scope_key=scope_key,
                allow_restart_hint=False,
            )
        except Exception:
            logger.debug("compile_for_budget failed during compress; returning input unchanged")
            self._clear_deferred_compaction()
            return messages

        ctx_len = _positive_int(self.context_length)
        if ctx_len is None and self._stock is not None:
            ctx_len = _positive_int(getattr(self._stock, "context_length", None))
        req_tokens = _positive_int(current_tokens)

        input_tokens: int | None = None
        try:
            counted_in, _ = selection.count_messages_tokens(messages)
            if (
                isinstance(counted_in, int)
                and not isinstance(counted_in, bool)
                and counted_in >= 0
            ):
                input_tokens = counted_in
        except Exception:
            input_tokens = None

        overhead = (
            max(0, req_tokens - input_tokens)
            if (req_tokens is not None and input_tokens is not None)
            else 0
        )

        if outcome.status in ("fit_unchanged", "fit_changed"):
            if (
                outcome.status == "fit_changed"
                and (
                    not isinstance(outcome.rows, list)
                    or not outcome.rows
                    or not all(isinstance(r, dict) for r in outcome.rows)
                )
            ):
                self._clear_deferred_compaction()
                return messages
            if (
                isinstance(outcome.tokens, bool)
                or not isinstance(outcome.tokens, int)
                or outcome.tokens < 0
                or outcome.tokens > effective_budget
            ):
                self._clear_deferred_compaction()
                return messages

            compiled_candidate = (
                outcome.rows
                if outcome.status == "fit_changed" and outcome.rows is not None
                else (outcome.candidate if outcome.candidate is not None else messages)
            )

            live_todo_snapshot = self._has_live_todo_snapshot()

            # Provider-proven overflow recovery (bypass_cooldown=True).
            if bypass_cooldown:
                has_host_visible_progress = (
                    outcome.rows is not None
                    and input_tokens is not None
                    and (
                        len(outcome.rows) < len(messages)
                        or _x2_token_cut_clears_host_margin(
                            messages,
                            outcome.rows,
                            input_tokens=input_tokens,
                            compiled_tokens=outcome.tokens,
                        )
                    )
                )
                if (
                    outcome.status == "fit_changed"
                    and outcome.rows is not None
                    and input_tokens is not None
                    and outcome.tokens < input_tokens
                    and has_host_visible_progress
                    and not live_todo_snapshot
                    and (ctx_len is None or outcome.tokens + overhead <= ctx_len)
                ):
                    self._clear_deferred_compaction()
                    self._clear_request_budget()
                    prepared = _strip_in_turn_reasoning_if_compacted(messages, outcome.rows)
                    return _apply_persistence_identity_rule(messages, prepared)

                x2_budget = (
                    min(effective_budget, max(0, ctx_len - overhead))
                    if ctx_len is not None
                    else effective_budget
                )
                return self._compact_with_summarizer_or_drop(
                    messages,
                    compiled_candidate,
                    target_budget=x2_budget,
                    require_strict_reduction_below=input_tokens,
                    focus_topic=focus_topic,
                    allow_compiled_fallback=False,
                    require_host_progress=True,
                )

            # Manual /compress (force=True) always commits a compiler result even within window.
            if force:
                manual_budget = (
                    min(effective_budget, max(0, ctx_len - overhead))
                    if (ctx_len is not None and req_tokens is not None and req_tokens > ctx_len)
                    else effective_budget
                )
                compiled_shorter = (
                    outcome.status == "fit_changed"
                    and outcome.rows is not None
                    and input_tokens is not None
                    and outcome.tokens < input_tokens
                )
                return self._compact_with_summarizer_or_drop(
                    messages,
                    compiled_candidate,
                    target_budget=manual_budget,
                    require_strict_reduction_below=input_tokens,
                    focus_topic=focus_topic,
                    allow_compiled_fallback=bool(compiled_shorter and outcome.tokens <= manual_budget),
                    manual=True,
                )

            # Automatic over-window (including full-request system/tool overhead leg).
            if ctx_len is not None and req_tokens is not None and req_tokens > ctx_len:
                compiled_fits_window = (
                    outcome.status == "fit_changed"
                    and outcome.rows is not None
                    and (input_tokens is None or outcome.tokens < input_tokens)
                    and outcome.tokens + overhead <= ctx_len
                )
                if effective_budget > overhead + 1:
                    # Host preflight loops until the full request lands strictly below threshold_tokens.
                    x1_budget = effective_budget - overhead - 1
                    if compiled_fits_window and outcome.tokens <= x1_budget and not live_todo_snapshot:
                        self._clear_deferred_compaction()
                        self._clear_request_budget()
                        prepared = _strip_in_turn_reasoning_if_compacted(messages, outcome.rows)
                        return _apply_persistence_identity_rule(messages, prepared)
                    return self._compact_with_summarizer_or_drop(
                        messages,
                        compiled_candidate,
                        target_budget=x1_budget,
                        require_strict_reduction_below=input_tokens,
                        focus_topic=focus_topic,
                        allow_compiled_fallback=compiled_fits_window,
                        window_fallback_budget=max(0, ctx_len - overhead),
                        window_fallback_strict_below=input_tokens,
                    )

                # Overhead alone already meets/exceeds threshold_tokens; best safe target is
                # fitting within context_length (or fail-closed when overhead >= ctx_len).
                if compiled_fits_window and not live_todo_snapshot:
                    self._clear_deferred_compaction()
                    self._clear_request_budget()
                    prepared = _strip_in_turn_reasoning_if_compacted(messages, outcome.rows)
                    return _apply_persistence_identity_rule(messages, prepared)
                x1_budget = max(0, ctx_len - overhead)
                return self._compact_with_summarizer_or_drop(
                    messages,
                    compiled_candidate,
                    target_budget=x1_budget,
                    require_strict_reduction_below=input_tokens,
                    focus_topic=focus_topic,
                    allow_compiled_fallback=False,
                )

            # Automatic in-window deferral path (unchanged).
            self._stage_pending(
                messages,
                outcome.levels,
                mode=mode,
                ov_doc_cfg=ov_doc_cfg,
                doc_scope=doc_scope,
            )
            self._deferred_compaction_budget = effective_budget
            self._deferred_compaction_scope_key = scope_key
            self._deferred_compaction_prefix = msg_prefix
            return messages

        if outcome.status != "overflow":
            self._clear_deferred_compaction()
            return messages

        # True-overflow leg: summarize non-protected oldest compiled rows via aux (or drop / fail closed).
        overflow_budget = (
            min(effective_budget, max(0, ctx_len - overhead))
            if (ctx_len is not None and overhead > 0)
            else effective_budget
        )
        is_auto_over_window = (
            not bypass_cooldown
            and not force
            and ctx_len is not None
            and req_tokens is not None
            and req_tokens > ctx_len
        )
        auto_window_fallback = (
            max(0, ctx_len - overhead)
            if is_auto_over_window and max(0, ctx_len - overhead) > overflow_budget
            else None
        )
        return self._compact_with_summarizer_or_drop(
            messages,
            outcome.candidate,
            target_budget=overflow_budget,
            require_strict_reduction_below=input_tokens if (bypass_cooldown or force) else None,
            focus_topic=focus_topic,
            allow_compiled_fallback=False,
            manual=bool(force and not bypass_cooldown),
            require_host_progress=bool(bypass_cooldown),
            window_fallback_budget=auto_window_fallback,
            window_fallback_strict_below=input_tokens if auto_window_fallback is not None else None,
        )

    def _current_session_id(self) -> str:
        if self._host is not None:
            try:
                owner = self._host.owner()
                if isinstance(owner.session_id, str) and owner.session_id:
                    return owner.session_id
            except Exception:
                pass
        return self._session_id

    def _resolve_current_scope(self) -> session_files.Scope | None:
        sid = self._current_session_id()
        if not sid or not self._hermes_home:
            return None
        scope, observed_bound = session_files.resolve_scope(
            hermes_home=self._hermes_home,
            session_id=sid,
            platform=self._platform,
            had_bound_user=self._had_bound_user,
        )
        if observed_bound:
            self._had_bound_user = True
        return scope

    def _resolve_document_scope(self) -> session_files.DocumentScope | None:
        sid = self._session_id
        agent_id: Any = _UNSET
        task: Any = _UNSET
        access_scope: Any = _UNSET
        owner: Any = None
        owner_has_identity = False

        if self._host is not None:
            try:
                owner = self._host.owner()
            except Exception:
                return None
            owner_sid = getattr(owner, "session_id", None)
            if isinstance(owner_sid, str) and owner_sid:
                sid = owner_sid
            if hasattr(owner, "agent_id"):
                agent_id = getattr(owner, "agent_id")
                owner_has_identity = True
            if hasattr(owner, "task"):
                task = getattr(owner, "task")
                owner_has_identity = True
            if hasattr(owner, "access_scope"):
                access_scope = getattr(owner, "access_scope")
                owner_has_identity = True

        start_has_identity = (
            self._agent_id is not _UNSET
            or self._access_scope is not _UNSET
            or self._task is not _UNSET
        )

        if owner_has_identity or start_has_identity:
            if agent_id is _UNSET:
                agent_id = self._agent_id
            if access_scope is _UNSET:
                access_scope = self._access_scope
            if task is _UNSET:
                task = None if self._task is _UNSET else self._task
        else:
            is_delegate = _is_delegate_owner(owner)
            cfg_status, cfg_agent, cfg_access, cfg_task = (
                ("none", _UNSET, _UNSET, None)
                if is_delegate
                else _parse_config_identity(self._config_override)
            )
            if cfg_status == "invalid":
                return None
            env_status, env_agent, env_access, env_task = _read_trusted_runtime_env_identity(
                platform=self._platform,
                had_bound_user=self._had_bound_user,
                is_delegate=is_delegate,
            )
            if env_status == "invalid":
                return None

            if cfg_status == "ok" and env_status == "ok":
                if env_agent is not _UNSET and env_agent != cfg_agent:
                    return None
                if env_access is not _UNSET and env_access != cfg_access:
                    return None
                if env_task is not _UNSET and cfg_task is not None and env_task != cfg_task:
                    return None
                agent_id = cfg_agent
                access_scope = cfg_access
                task = cfg_task if cfg_task is not None else (
                    None if env_task is _UNSET else env_task
                )
            elif cfg_status == "ok":
                agent_id = cfg_agent
                access_scope = cfg_access
                task = cfg_task
            elif env_status == "ok":
                agent_id = env_agent
                access_scope = env_access
                task = None if env_task is _UNSET else env_task
            else:
                return None

        if not sid or not self._hermes_home:
            return None
        if agent_id is _UNSET or access_scope is _UNSET:
            return None
        if _is_open_or_wildcard_access_scope(access_scope):
            return None

        doc_scope, observed_bound = session_files.resolve_document_scope(
            hermes_home=self._hermes_home,
            session_id=sid,
            agent_id=agent_id,
            access_scope=access_scope,
            task=task,
            platform=self._platform,
            had_bound_user=self._had_bound_user,
        )
        if observed_bound:
            self._had_bound_user = True
        return doc_scope

    def _ov_mode(self) -> str:
        return openviking.detect_ov_mode(self._config_override)

    def _clear_pending(self) -> None:
        self._pending_update = None
        self._pending_doc_scope = None
        self._pending_mode = ""
        self._pending_ov_cfg = None

    def _has_live_todo_snapshot(self) -> bool:
        """Return True when the host todo store currently formats a non-empty snapshot."""
        store = _resolve_host_todo_store(self._host, self._stock)
        if store is None:
            return False
        try:
            snapshot = store.format_for_injection()
        except Exception:
            return False
        return isinstance(snapshot, str) and bool(snapshot.strip())

    def _clear_deferred_compaction(self) -> None:
        self._deferred_compaction_budget = None
        self._deferred_compaction_scope_key = ""
        self._deferred_compaction_prefix = ()

    def _clear_request_budget(self) -> None:
        self._last_request_budget = None

    def _resolve_compilation_context(
        self,
        rows: list[dict[str, Any]],
        *,
        conversation_messages: list[dict[str, Any]] | None = None,
    ) -> tuple[
        str,
        openviking.OVDocumentConfig | None,
        session_files.DocumentScope | None,
        tuple[Any, ...],
        str,
    ]:
        mode, ov_doc_cfg = openviking.inspect_ov_config(self._config_override)
        doc_scope = self._resolve_document_scope()
        legacy_scope = self._resolve_current_scope()
        hints_list: list[Any] = []

        if ov_doc_cfg is not None:
            if doc_scope is not None:
                loaded = openviking.load_ov_documents(ov_doc_cfg, doc_scope)
                if loaded.has_content:
                    hints_list.extend(session_files.documents_to_hints(loaded, doc_scope))
        elif openviking.allows_session_files(mode):
            if doc_scope is not None:
                loaded = session_files.load_scoped_documents(doc_scope)
                if loaded.has_content:
                    hints_list.extend(session_files.documents_to_hints(loaded, doc_scope))

        if (
            mode == "enabled"
            and legacy_scope is not None
            and isinstance(conversation_messages, list)
        ):
            wm = self._ov_cache.get_latest(legacy_scope)
            if wm is not None:
                verified = openviking.covered_hint(
                    legacy_scope,
                    conversation_messages,
                    wm,
                    assembled_rows=rows,
                )
                if verified is not None:
                    hints_list.append(verified[0])

        if doc_scope is not None:
            scope_key = doc_scope.scope_key
        elif legacy_scope is not None:
            scope_key = f"{legacy_scope[0]}|{legacy_scope[1]}|{legacy_scope[2]}"
        else:
            scope_key = f"ephemeral|{self._current_session_id() or 'none'}"
        return mode, ov_doc_cfg, doc_scope, tuple(hints_list), scope_key

    def _stage_pending(
        self,
        rows: list[dict[str, Any]],
        levels: dict[str, str],
        *,
        mode: str,
        ov_doc_cfg: openviking.OVDocumentConfig | None,
        doc_scope: session_files.DocumentScope | None,
    ) -> None:
        if doc_scope is None:
            return
        if ov_doc_cfg is None and not openviking.allows_session_files(mode):
            return
        update = session_files.extract_work_state_update(
            rows,
            levels,
            is_task=(doc_scope.task is not None),
        )
        if not update.has_content:
            return
        self._pending_update = update
        self._pending_doc_scope = doc_scope
        self._pending_mode = mode
        self._pending_ov_cfg = ov_doc_cfg

    def _effective_compaction_budget(
        self,
        *,
        scope_key: str,
        history_prefix: tuple[str, ...],
    ) -> int:
        candidates: list[int] = []
        threshold = _positive_int(self.threshold_tokens)
        if threshold is None and self._stock is not None:
            threshold = _positive_int(getattr(self._stock, "threshold_tokens", None))
        if threshold is not None:
            candidates.append(threshold)

        ctx_len = _positive_int(self.context_length)
        if ctx_len is None and self._stock is not None:
            ctx_len = _positive_int(getattr(self._stock, "context_length", None))
        if ctx_len is not None:
            candidates.append(ctx_len)

        if self._last_request_budget is not None and history_prefix:
            req_scope, req_prefix, req_budget = self._last_request_budget
            if req_scope == scope_key and req_prefix == history_prefix:
                candidates.append(req_budget)

        return min(candidates) if candidates else 0

    def _take_pending(
        self,
    ) -> tuple[
        session_files.WorkStateUpdate | None,
        session_files.DocumentScope | None,
        str,
        openviking.OVDocumentConfig | None,
    ]:
        update = self._pending_update
        doc_scope = self._pending_doc_scope
        mode = self._pending_mode
        ov_cfg = self._pending_ov_cfg
        self._clear_pending()
        return update, doc_scope, mode, ov_cfg

    def _persist_pending(self, *, expected_session_id: str | None = None) -> None:
        update, pending_scope, pending_mode, pending_ov_cfg = self._take_pending()
        if update is None or not update.has_content or pending_scope is None:
            return
        if (
            isinstance(expected_session_id, str)
            and expected_session_id
            and expected_session_id != pending_scope.session_id
        ):
            return
        live_mode, live_ov_cfg = openviking.inspect_ov_config(self._config_override)
        if live_mode != pending_mode or live_ov_cfg != pending_ov_cfg:
            return
        live_scope = self._resolve_document_scope()
        if live_scope is None or live_scope != pending_scope:
            return
        if live_ov_cfg is not None:
            openviking.save_ov_documents(live_ov_cfg, live_scope, update)
        elif openviking.allows_session_files(live_mode):
            session_files.save_scoped_documents(live_scope, update)

    def submit_ov_working_memory(
        self, ticket_epoch: int, ticket_scope: session_files.Scope, working_memory: object
    ) -> bool:
        """Accept an async OV working_memory result only if owner epoch and scope still match."""
        live_scope = self._resolve_current_scope()
        if live_scope is None or live_scope != ticket_scope:
            return False
        return self._ov_cache.deliver_async(ticket_epoch, ticket_scope, working_memory)

    def select_context(
        self,
        request_messages: list[dict[str, Any]],
        *,
        conversation_messages: list[dict[str, Any]] | None = None,
        incoming_message: dict[str, Any] | None = None,
        budget_tokens: int = 0,
    ) -> list[dict[str, Any]] | None:
        """Project the assembled request copy without mutating inputs or calling compress()."""
        self._clear_pending()
        self._clear_request_budget()
        try:
            if not isinstance(request_messages, list) or not request_messages:
                return None
            if isinstance(budget_tokens, bool):
                return None
            explicit_budget = _positive_int(budget_tokens)
            if budget_tokens and explicit_budget is None:
                return None
            window = explicit_budget if explicit_budget is not None else (_positive_int(self.context_length) or 0)
            if window <= 0:
                return None

            mode, ov_doc_cfg, doc_scope, hints, scope_key = self._resolve_compilation_context(
                request_messages,
                conversation_messages=conversation_messages,
            )

            conv_prefix = (
                _history_prefix_digests(conversation_messages)
                if isinstance(conversation_messages, list) and conversation_messages
                else ()
            )
            req_prefix = _history_prefix_digests(request_messages)
            match_prefix = conv_prefix or req_prefix

            if explicit_budget is not None and match_prefix:
                self._last_request_budget = (scope_key, match_prefix, explicit_budget)

            effective_window = window
            if (
                self._deferred_compaction_budget is not None
                and self._deferred_compaction_scope_key == scope_key
                and (
                    _is_prefix(self._deferred_compaction_prefix, conv_prefix)
                    or _is_prefix(self._deferred_compaction_prefix, req_prefix)
                )
            ):
                effective_window = min(window, self._deferred_compaction_budget)

            selected, levels = selection.project(
                request_messages,
                window=effective_window,
                hints=hints,
                cache=self._cache,
                scope_key=scope_key,
            )
            self._stage_pending(
                request_messages,
                levels,
                mode=mode,
                ov_doc_cfg=ov_doc_cfg,
                doc_scope=doc_scope,
            )
            return selected
        except Exception:
            logger.debug("select_context failed; falling back to unmodified request")
            return None

    def on_turn_snapshot(self, turn: TurnSnapshot) -> None:
        """Observe finalized turns once (without overriding on_turn_complete)."""
        self.turn_snapshots_observed += 1
        self._clear_request_budget()
        try:
            turn_sid = getattr(turn, "session_id", None)
            expected_sid = turn_sid if isinstance(turn_sid, str) and turn_sid else None
            self._persist_pending(expected_session_id=expected_sid)
        except Exception:
            logger.debug("on_turn_snapshot state save skipped cleanly")

    def on_session_start(self, session_id: str, **kwargs: Any) -> None:
        prev_sid = self._session_id
        self._session_id = session_id or ""
        hermes_home = kwargs.get("hermes_home")
        if isinstance(hermes_home, str) and hermes_home:
            self._hermes_home = hermes_home
        platform = kwargs.get("platform")
        if isinstance(platform, str) and platform:
            self._platform = platform
        ctx_len = kwargs.get("context_length")
        if isinstance(ctx_len, int) and ctx_len > 0 and self.context_length <= 0:
            self.context_length = ctx_len

        boundary_reason = kwargs.get("boundary_reason")
        old_sid = kwargs.get("old_session_id")
        is_same_continuation = boundary_reason == "compression" and old_sid == self._session_id
        if not is_same_continuation or prev_sid != self._session_id:
            self._had_bound_user = False
            self._agent_id = kwargs.get("agent_id", _UNSET)
            self._task = kwargs.get("task", _UNSET)
            self._access_scope = kwargs.get("access_scope", _UNSET)
        else:
            if "agent_id" in kwargs:
                self._agent_id = kwargs["agent_id"]
            if "task" in kwargs:
                self._task = kwargs["task"]
            if "access_scope" in kwargs:
                self._access_scope = kwargs["access_scope"]

        if boundary_reason != "compression":
            self.awaiting_real_usage_after_compression = False
        self._clear_pending()
        self._clear_deferred_compaction()
        self._clear_request_budget()
        self._cache.invalidate("session_start")
        scope = self._resolve_current_scope()
        self._ov_cache.begin_session(scope)

    def on_session_reset(self) -> None:
        super().on_session_reset()
        if self._stock is not None:
            self._stock.on_session_reset()
            self._sync_from_stock()
        self.last_real_prompt_tokens = 0
        self.awaiting_real_usage_after_compression = False
        self.last_compaction_error = None
        self._clear_pending()
        self._clear_deferred_compaction()
        self._clear_request_budget()
        self._had_bound_user = False
        self._agent_id = _UNSET
        self._task = _UNSET
        self._access_scope = _UNSET
        self._cache.invalidate("session_reset")
        self._ov_cache.reset()

    def on_session_end(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        try:
            expected_sid = session_id if isinstance(session_id, str) and session_id else None
            self._persist_pending(expected_session_id=expected_sid)
        except Exception:
            pass
        finally:
            self.last_real_prompt_tokens = 0
            self.awaiting_real_usage_after_compression = False
            self.last_compaction_error = None
            self._clear_pending()
            self._clear_deferred_compaction()
            self._clear_request_budget()
            self._agent_id = _UNSET
            self._task = _UNSET
            self._access_scope = _UNSET
            self._cache.invalidate("session_end")
            self._ov_cache.end()

    def on_compaction_ended(self, event: CompactionEnded) -> None:
        self.compaction_events_observed += 1
        self.last_compaction_committed = bool(event.committed)
        if event.committed:
            self._clear_pending()
            self._clear_deferred_compaction()
            self._clear_request_budget()
            self._cache.invalidate("compaction_committed")
            self._ov_cache.reset()

    def clone_for_agent(self) -> "Compiler":
        clone = Compiler(config_override=self._config_override)
        clone.threshold_percent = self.threshold_percent
        clone.protect_first_n = self.protect_first_n
        clone.protect_last_n = self.protect_last_n
        clone.summary_target_ratio = self.summary_target_ratio
        if hasattr(self, "model_thresholds"):
            clone.model_thresholds = copy.deepcopy(getattr(self, "model_thresholds"))
        return clone
