"""Request-only context selection and detail projection for Hermes Context Compiler."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shlex
from dataclasses import dataclass, field
from typing import Any, Callable

# Rough token estimator matching Hermes's CJK-aware rough heuristic
# (agent/model_metadata.py: CJK/Kana/Hangul ~1 token/char, other UTF-8 ceil(bytes/4)).
_CHARS_PER_TOKEN = 4
_CJK_DENSE_RE = re.compile(
    r"[\u1100-\u11ff\u2e80-\u9fff\ua960-\ua97f\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]"
)
_PER_MESSAGE_OVERHEAD_TOKENS = 4
_EARLY_HUGE_TOKEN_THRESHOLD = 350

_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_PYTHON_EXE_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?$")
_PYTHON_PASSTHROUGH_FLAGS = frozenset(
    {"-B", "-E", "-I", "-O", "-OO", "-P", "-S", "-s", "-u", "-v", "-q"}
)
_PYTHON_TEST_MODULES = frozenset({"pytest", "unittest", "nose", "nose2", "doctest"})
_IMAGE_PART_TYPES = frozenset({"image", "image_url", "input_image"})

_READ_TOOLS = frozenset({"read_file", "view_file", "open_file", "cat_file", "cat"})
_SKILL_VIEW_TOOL = "skill_view"
_GUIDANCE_FILENAMES = frozenset({"agents.md"})
_PARTIAL_READ_ARG_KEYS = frozenset(
    {
        "offset",
        "limit",
        "start_line",
        "end_line",
        "startline",
        "endline",
        "byte_offset",
        "byteoffset",
        "line_start",
        "line_end",
        "from_line",
        "to_line",
        "lines",
        "head",
        "tail",
        "range",
    }
)
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_SEARCH_TOOLS = frozenset(
    {
        "search_issues",
        "search_code",
        "search_web",
        "search_files",
        "web_search",
        "web_extract",
        "session_search",
        "grep_search",
        "find_by_name",
        "mcp_search",
    }
)
_TEST_RUN_TOOLS = frozenset({"run_tests", "pytest", "unittest"})
_SHELL_TOOLS = frozenset(
    {"terminal", "run_shell", "shell", "bash", "execute_command", "run_command"}
)
_DIRECT_TEST_RUNNERS = frozenset(
    {
        "pytest",
        "py.test",
        "pytest3",
        "pytest-3",
        "unittest",
        "nosetests",
        "tox",
        "nox",
        "jest",
        "vitest",
        "mocha",
        "ava",
        "rspec",
        "phpunit",
        "ctest",
        "run_tests",
    }
)
_WRITE_TOOLS = frozenset({"write_file", "create_file", "save_file", "patch", "edit_file"})

_SAFE_HINT_TARGET_RE = re.compile(r"^[A-Za-z0-9_./:-]{1,160}$")
_SAFE_CASE_ID_RE = re.compile(r"^[A-Za-z0-9_.:/-]{1,64}$")


def _is_valid_scope_target(target: Any) -> bool:
    if not isinstance(target, str) or not target or target == "__unknown__" or ".." in target:
        return False
    return bool(_SAFE_HINT_TARGET_RE.fullmatch(target))


def _is_valid_case_id(case_id: Any) -> bool:
    if not isinstance(case_id, str):
        return False
    return bool(_SAFE_CASE_ID_RE.fullmatch(case_id))


@dataclass(frozen=True)
class ContextHint:
    """Compact non-authoritative context hint with optional verified source span."""

    text: str
    level: str = "l1"  # "l0" | "l1" | "l2"
    topic: str = ""
    source_span: tuple[int, int] | None = None
    verified: bool = False
    scope_id: str = ""


@dataclass(frozen=True)
class _ScopedSessionHint(ContextHint):
    """Non-authoritative session-file hint carrying validated full-scope provenance."""

    _validated_scope_key: str = field(default="", repr=False)


def _is_valid_full_scope_key(scope_key: str) -> bool:
    if not isinstance(scope_key, str) or not scope_key or "\x00" in scope_key:
        return False
    if scope_key == "default" or scope_key.startswith("ephemeral|"):
        return False
    parts = scope_key.split("|")
    return len(parts) >= 3 and all(bool(p) for p in parts)


def _make_scoped_session_hint(
    *,
    text: str,
    level: str,
    scope_id: str = "",
    validated_scope_key: str,
) -> ContextHint:
    """Create a session-file ContextHint bound to an exact validated full scope key."""
    if not isinstance(text, str) or not isinstance(level, str):
        raise ValueError("text and level must be strings")
    if (
        not _is_valid_full_scope_key(validated_scope_key)
        or (scope_id and not validated_scope_key.endswith(f"|{scope_id}"))
    ):
        return ContextHint(
            text=text,
            level=level,
            source_span=None,
            verified=False,
            scope_id=scope_id,
        )
    return _ScopedSessionHint(
        text=text,
        level=level,
        source_span=None,
        verified=False,
        scope_id=scope_id,
        _validated_scope_key=validated_scope_key,
    )


def _canonical_row_digest(row: dict[str, Any]) -> str:
    payload = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8", "replace")).hexdigest()


def _hints_digest(hints: tuple[Any, ...]) -> str:
    norm = []
    for h in hints:
        if isinstance(h, _ScopedSessionHint):
            norm.append(
                (
                    "scoped_session",
                    h.text,
                    h.level,
                    h.topic,
                    h.source_span,
                    h.verified,
                    h.scope_id,
                    h._validated_scope_key,
                )
            )
        elif isinstance(h, ContextHint):
            norm.append(("context", h.text, h.level, h.topic, h.source_span, h.verified, h.scope_id))
        else:
            norm.append(repr(h))
    payload = json.dumps(norm, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8", "replace")).hexdigest()


def _cache_hints_sig(
    hints: tuple[Any, ...],
    *,
    allow_restart_hint: bool,
    display_tiers: bool,
) -> str:
    base = _hints_digest(hints)
    payload = f"{base}|restart={int(allow_restart_hint)}|display={int(display_tiers)}"
    return hashlib.sha256(payload.encode("utf-8", "replace")).hexdigest()


class ProjectionCache:
    """Content-addressed, scope-versioned cache for prefix-stable projections.

    Never keys by message UID alone: every row is digested by full canonical content,
    so rewritten or branched rows reusing a UID always miss.
    """

    def __init__(self, *, max_entries: int = 128) -> None:
        self._max_entries = max(1, max_entries)
        self.version: int = 0
        self.last_invalidation_reason: str = ""
        self._exact: dict[
            tuple[str, int, tuple[str, ...], int, str],
            tuple[list[dict[str, Any]] | None, dict[str, str]],
        ] = {}
        self._prefixes: dict[
            tuple[str, int],
            list[
                tuple[
                    tuple[str, ...],
                    int,
                    str,
                    list[dict[str, Any]],
                    dict[str, str],
                    frozenset[str],
                ]
            ],
        ] = {}

    def invalidate(self, reason: str = "") -> None:
        self.version += 1
        self.last_invalidation_reason = reason
        self._exact.clear()
        self._prefixes.clear()

    def lookup_exact(
        self,
        scope_key: str,
        digests: tuple[str, ...],
        window: int,
        hints_sig: str,
    ) -> tuple[bool, list[dict[str, Any]] | None, dict[str, str]]:
        key = (scope_key, self.version, digests, window, hints_sig)
        if key in self._exact:
            res, levels = self._exact[key]
            return True, copy.deepcopy(res), dict(levels)
        return False, None, {}

    def _lookup_prefix_entry(
        self,
        scope_key: str,
        digests: tuple[str, ...],
        hints_sig: str,
        rows: list[dict[str, Any]],
        *,
        window: int | None = None,
    ) -> tuple[int, list[dict[str, Any]], dict[str, str], frozenset[str]] | None:
        bucket = self._prefixes.get((scope_key, self.version))
        if not bucket:
            return None
        best: tuple[int, list[dict[str, Any]], dict[str, str], frozenset[str]] | None = None
        for prev_digests, prev_window, prev_hints_sig, prev_out, prev_levels, omitted_refs in bucket:
            if prev_hints_sig != hints_sig:
                continue
            if window is not None and prev_window != window:
                continue
            plen = len(prev_digests)
            if not (0 < plen < len(digests) and digests[:plen] == prev_digests):
                continue
            suffix = rows[plen:]
            suffix_units, suffix_valid = _group_turns(suffix)
            if not suffix_valid:
                continue
            # Do not reuse a pruned prefix if the appended suffix structurally touches
            # omitted/degraded tool paths/targets, introduces substantive tool/state changes,
            # or adds fresh huge redundant output needing early trimming.
            if omitted_refs and _suffix_refocuses_omitted(suffix, omitted_refs, suffix_units):
                continue
            if _suffix_is_substantive(suffix, suffix_units, prev_levels, prefix_rows=rows[:plen]):
                continue
            if _suffix_has_huge_output(suffix):
                continue
            if best is None or plen > best[0]:
                best = (plen, copy.deepcopy(prev_out), dict(prev_levels), omitted_refs)
        return best

    def lookup_prefix(
        self,
        scope_key: str,
        digests: tuple[str, ...],
        hints_sig: str,
        rows: list[dict[str, Any]],
        *,
        window: int | None = None,
    ) -> tuple[int, list[dict[str, Any]], dict[str, str]] | None:
        hit = self._lookup_prefix_entry(scope_key, digests, hints_sig, rows, window=window)
        if hit is None:
            return None
        plen, pref_out, pref_levels, _omitted_refs = hit
        return plen, pref_out, pref_levels

    def store(
        self,
        scope_key: str,
        digests: tuple[str, ...],
        window: int,
        hints_sig: str,
        result: list[dict[str, Any]] | None,
        levels: dict[str, str],
        *,
        rows: list[dict[str, Any]],
        omitted_refs: frozenset[str] = frozenset(),
        allow_prefix_reuse: bool = True,
    ) -> None:
        if len(self._exact) >= self._max_entries:
            oldest = next(iter(self._exact))
            self._exact.pop(oldest, None)
        self._exact[(scope_key, self.version, digests, window, hints_sig)] = (
            copy.deepcopy(result),
            dict(levels),
        )
        if allow_prefix_reuse and result is not None and len(rows) >= 2:
            # Strip trailing assistant prefill when saving reusable prefix.
            if rows[-1].get("role") == "assistant" and not rows[-1].get("tool_calls"):
                if result and result[-1].get("role") == "assistant" and not result[-1].get("tool_calls"):
                    pref_digests = digests[:-1]
                    pref_out = copy.deepcopy(result[:-1])
                else:
                    return
            else:
                pref_digests = digests
                pref_out = copy.deepcopy(result)
            bucket = self._prefixes.setdefault((scope_key, self.version), [])
            bucket.append((pref_digests, window, hints_sig, pref_out, dict(levels), omitted_refs))
            if len(bucket) > 16:
                bucket.pop(0)


def estimate_tokens_rough(text: str) -> int:
    """Return an explicitly rough token estimate for text."""
    if not text:
        return 0
    s = str(text)
    if s.isascii():
        return (len(s) + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN
    stripped = _CJK_DENSE_RE.sub("", s)
    dense = len(s) - len(stripped)
    other_bytes = len(stripped.encode("utf-8", "replace"))
    return dense + ((other_bytes + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN)


def _message_text_for_rough_count(msg: dict[str, Any]) -> str:
    parts: list[str] = []
    role = msg.get("role")
    if isinstance(role, str):
        parts.append(role)
    name = msg.get("name")
    if isinstance(name, str):
        parts.append(name)
    content = msg.get("content")
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                itype = item.get("type")
                if itype in _IMAGE_PART_TYPES:
                    # Price image payload conservatively without exploding on base64 length,
                    # still accounting for spent media weight so trimming saves real tokens.
                    parts.append("[image_payload]" + "x" * 240)
                elif "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"])
                else:
                    parts.append(str(item))
            else:
                parts.append(str(item))
    elif content is not None:
        parts.append(str(content))
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if isinstance(tc, dict):
                fn = tc.get("function")
                if isinstance(fn, dict):
                    parts.append(str(fn.get("name", "")))
                    parts.append(str(fn.get("arguments", "")))
                parts.append(str(tc.get("id", "")))
    if isinstance(msg.get("tool_call_id"), str):
        parts.append(msg["tool_call_id"])
    return "\n".join(p for p in parts if p)


def count_messages_tokens(
    rows: list[dict[str, Any]],
    *,
    counter: Callable[[list[dict[str, Any]]], int] | None = None,
) -> tuple[int, str]:
    """Count tokens for message rows and return (tokens, provenance)."""
    if counter is not None:
        return int(counter(rows)), "model_counter"
    total = 0
    for row in rows:
        if isinstance(row, dict):
            total += _PER_MESSAGE_OVERHEAD_TOKENS + estimate_tokens_rough(
                _message_text_for_rough_count(row)
            )
    return total, "rough_estimate"


def _extract_plain_text(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                out.append(part["text"])
        return "\n".join(out)
    return ""


def _extract_restart_user_text(msg: dict[str, Any]) -> str | None:
    """Extract complete text from a genuine user row for restart parsing; fail closed on unsupported/malformed parts."""
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out: list[str] = []
        for part in content:
            if (
                isinstance(part, dict)
                and part.get("type") in ("text", "input_text")
                and isinstance(part.get("text"), str)
            ):
                out.append(part["text"])
            else:
                return None
        return "\n".join(out)
    return None


def _assistant_row_has_prose(row: dict[str, Any]) -> bool:
    """Return True when an assistant row carries non-empty visible prose (excluding opaque reasoning/tool blocks)."""
    content = row.get("content")
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict):
                if part.get("type") in (
                    "tool_use",
                    "tool_result",
                    "thinking",
                    "redacted_thinking",
                ):
                    continue
                if part.get("signature") or part.get("encrypted_content"):
                    continue
                text = part.get("text")
                if isinstance(text, str) and text.strip():
                    return True
            elif isinstance(part, str) and part.strip():
                return True
    return False


def _has_image_part(msg: dict[str, Any]) -> bool:
    content = msg.get("content")
    if not isinstance(content, list):
        return False
    return any(isinstance(p, dict) and p.get("type") in _IMAGE_PART_TYPES for p in content)


def _row_has_native_state(row: dict[str, Any]) -> bool:
    """Return True only when a row carries a genuine native compaction checkpoint (type == 'compaction')."""
    if row.get("type") == "compaction":
        return True
    for list_key in ("codex_reasoning_items", "reasoning_details"):
        items = row.get(list_key)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and item.get("type") == "compaction":
                    return True
    content = row.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "compaction":
                return True
    return False


def _is_current_turn_boundary_user(row: dict[str, Any]) -> bool:
    """Return True when row is a real user turn boundary (not a continuation or tool_result carrier)."""
    if not isinstance(row, dict) or row.get("role") != "user":
        return False
    if row.get("_turn_continuation"):
        return False
    content = row.get("content")
    if isinstance(content, list) and any(
        isinstance(part, dict) and part.get("type") == "tool_result" for part in content
    ):
        return False
    return True


def _current_turn_boundary_user_index(rows: list[dict[str, Any]]) -> int:
    """Return the index of the latest genuine user turn boundary, or -1 if none exists."""
    for i in range(len(rows) - 1, -1, -1):
        if _is_current_turn_boundary_user(rows[i]):
            return i
    return -1


def _current_turn_start_index(rows: list[dict[str, Any]]) -> int:
    """Return the index of the current turn's starting user row, matching host replay boundaries."""
    boundary_idx = _current_turn_boundary_user_index(rows)
    if boundary_idx >= 0:
        return boundary_idx
    return max(
        (i for i, r in enumerate(rows) if isinstance(r, dict) and r.get("role") == "user"),
        default=-1,
    )


def _strip_image_parts(content: list[Any]) -> list[Any]:
    out: list[Any] = []
    for part in content:
        if isinstance(part, dict) and part.get("type") in _IMAGE_PART_TYPES:
            out.append({"type": "text", "text": "[spent image omitted]"})
        else:
            out.append(copy.deepcopy(part))
    return out


class _StrictJSONError(ValueError):
    """Raised when a JSON payload contains duplicate keys or nonfinite constants."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise _StrictJSONError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _reject_nonfinite_constant(token: str) -> Any:
    raise _StrictJSONError(f"nonfinite JSON constant: {token}")


def _parse_strict_json_object(raw: Any) -> dict[str, Any] | None:
    """Parse a scalar JSON string into a dict, rejecting duplicate keys, nonfinite values, and trailing material."""
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    if not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_constant,
        )
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _parse_strict_json_args(raw: Any) -> tuple[dict[str, Any], bool]:
    """Parse tool call arguments strictly and return (args_dict, is_valid)."""
    if isinstance(raw, dict):
        return raw, True
    if isinstance(raw, str):
        parsed = _parse_strict_json_object(raw)
        if parsed is not None:
            return parsed, True
    return {}, False


def _parse_json_args(raw: Any) -> dict[str, Any]:
    parsed, _valid = _parse_strict_json_args(raw)
    return parsed


def _extract_str_arg(args: dict[str, Any], key: str) -> str:
    val = args.get(key)
    if not isinstance(val, str):
        return ""
    return val.strip()


def _is_meaningful_scope_component(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    return bool(stripped) and stripped != "__unknown__"


@dataclass
class _TestRun:
    unit_idx: int
    msg_idx: int
    scope: str
    target: str
    revision: str
    condition: str
    exit_code: int | None
    requested_cases: tuple[str, ...] = ()
    failed_cases: dict[str, str] = field(default_factory=dict)
    passed_cases: set[str] = field(default_factory=set)
    missing_cases: set[str] = field(default_factory=set)
    candidate_targets: frozenset[str] = frozenset()
    superseded: bool = False
    has_conflict: bool = False
    has_scope_conflict: bool = False
    has_unparsed_failure: bool = False
    diagnostic_excerpt: str = ""

    @property
    def scope_key(self) -> tuple[str, str, str] | None:
        if (
            not self.has_scope_conflict
            and _is_meaningful_scope_component(self.target)
            and _is_meaningful_scope_component(self.revision)
            and _is_meaningful_scope_component(self.condition)
        ):
            return (self.target, self.revision, self.condition)
        return None

    @property
    def is_clean_attributable(self) -> bool:
        return (
            self.scope in ("full", "partial")
            and self.scope_key is not None
            and self.exit_code is not None
            and not self.has_conflict
            and not self.has_unparsed_failure
        )


@dataclass
class _TopicCluster:
    target: str
    unit_indices: list[int] = field(default_factory=list)
    runs: list[_TestRun] = field(default_factory=list)
    passed_cases: set[str] = field(default_factory=set)
    unresolved_cases: dict[str, str] = field(default_factory=dict)
    unresolved_scoped_cases: dict[str, dict[tuple[Any, ...], str]] = field(default_factory=dict)
    missing_scoped_cases: dict[str, dict[tuple[Any, ...], None]] = field(default_factory=dict)
    unresolved_runs: dict[tuple[Any, ...], str] = field(default_factory=dict)
    has_proven_pass: bool = False
    relevance: str = "active"
    requested_level: str = "l2"
    emitted_level: str | None = None
    degraded: bool = False

    @property
    def has_unresolved(self) -> bool:
        return bool(
            self.unresolved_scoped_cases
            or self.unresolved_cases
            or self.missing_scoped_cases
            or self.unresolved_runs
        )

    @property
    def is_complete(self) -> bool:
        return False


@dataclass(frozen=True)
class _ToolEvidence:
    """Source-backed outer structured facts for one paired tool occurrence."""

    outcome: str = "unknown"  # reported_exit | explicit_error | patch_success | skill_view_success | unknown
    exit_code: int | None = None
    explicit_error: str = ""
    no_change: bool = False
    raw_json: dict[str, Any] | None = None

    @property
    def is_error(self) -> bool:
        return self.outcome == "explicit_error" or (
            self.outcome == "reported_exit"
            and self.exit_code is not None
            and self.exit_code != 0
        )


@dataclass
class _ToolItem:
    msg_idx: int
    tool_call_id: str
    tool_name: str
    args: dict[str, Any]
    text: str
    exit_code: int | None
    has_image: bool = False
    kind: str = "other"  # test_run | read | search | write | command | media | other
    path: str = ""
    has_error_or_diff: bool = False
    test_run: _TestRun | None = None
    is_duplicate_read: bool = False
    is_comparison_read: bool = False
    is_non_active_read: bool = False
    is_current_evidence: bool = False
    has_name_mismatch: bool = False
    is_guidance_read: bool = False
    is_superseded_guidance_read: bool = False
    is_archived_guidance_read: bool = False
    raw_json: dict[str, Any] | None = None
    guidance_key: tuple[str, ...] | None = None
    guidance_label: str = ""
    skill_linked_id: tuple[str, str] | None = None
    is_partial_read: bool = False
    evidence: _ToolEvidence = field(default_factory=_ToolEvidence)
    args_valid: bool = True


@dataclass
class _SkillBindings:
    """Chronological registry of known skill directories and declared references."""

    skill_dirs: set[str] = field(default_factory=set)
    declared_refs: set[str] = field(default_factory=set)
    dirs_by_name: dict[str, set[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class _SkillViewMatch:
    """Validated metadata from a matching successful skill_view main or linked result."""

    kind: str  # "main" | "linked"
    skill_name: str
    rel_path: str
    skill_dir: str = ""
    declared_refs: tuple[str, ...] = ()


def _normalize_read_path(path: str) -> str:
    if not isinstance(path, str):
        return ""
    norm = path.strip().replace("\\", "/")
    if not norm:
        return ""
    is_abs = norm.startswith("/")
    parts = [seg for seg in norm.split("/") if seg and seg != "."]
    if not parts:
        return "/" if is_abs else ""
    joined = "/".join(parts)
    return f"/{joined}" if is_abs else joined


def _has_unsafe_path_chars(path: str) -> bool:
    return (
        not isinstance(path, str)
        or not path.strip()
        or "\x00" in path
        or "\n" in path
        or "\r" in path
    )


def _has_path_traversal(path: str) -> bool:
    if _has_unsafe_path_chars(path):
        return True
    norm = path.strip().replace("\\", "/")
    return ".." in norm.split("/")


def _is_valid_skill_name(name: Any) -> bool:
    if not isinstance(name, str):
        return False
    stripped = name.strip()
    if not stripped or stripped in (".", ".."):
        return False
    return not any(ch in stripped for ch in ("/", "\\", "\x00", "\n", "\r"))


def _normalize_abs_path(path: Any) -> str | None:
    if not isinstance(path, str) or _has_path_traversal(path):
        return None
    norm = path.strip().replace("\\", "/")
    if not norm.startswith("/"):
        return None
    parts = [seg for seg in norm.split("/") if seg and seg != "."]
    if not parts:
        return None
    return "/" + "/".join(parts)


def _normalize_rel_path(path: Any) -> str | None:
    if not isinstance(path, str) or _has_path_traversal(path):
        return None
    norm = path.strip().replace("\\", "/")
    if norm.startswith("/") or _WINDOWS_DRIVE_RE.match(norm):
        return None
    parts = [seg for seg in norm.split("/") if seg and seg != "."]
    if not parts:
        return None
    return "/".join(parts)


def _parse_json_object(raw_text: str) -> dict[str, Any] | None:
    return _parse_strict_json_object(raw_text)


def _is_partial_read_item(item: _ToolItem) -> bool:
    for k, v in item.args.items():
        if isinstance(k, str) and k.lower() in _PARTIAL_READ_ARG_KEYS:
            if v is not None and v is not False and v != "":
                return True
    if isinstance(item.raw_json, dict) and item.raw_json.get("truncated") is True:
        return True
    return False


def _match_skill_view_payload(
    args: dict[str, Any] | None,
    parsed: dict[str, Any] | None,
    *,
    args_valid: bool = True,
) -> _SkillViewMatch | None:
    """Validate matching request and outer JSON identity for a successful skill_view result."""
    if not args_valid or not isinstance(args, dict) or not isinstance(parsed, dict):
        return None
    if (
        parsed.get("success") is not True
        or parsed.get("error") is not None
        or parsed.get("truncated") is True
        or not isinstance(parsed.get("content"), str)
    ):
        return None

    req_name_raw = args.get("name")
    res_name_raw = parsed.get("name")
    if not _is_valid_skill_name(req_name_raw) or not _is_valid_skill_name(res_name_raw):
        return None
    req_name = req_name_raw.strip()
    if res_name_raw.strip() != req_name:
        return None

    raw_req_fp = args.get("file_path")
    if raw_req_fp is not None and not isinstance(raw_req_fp, str):
        return None
    req_fp = raw_req_fp.strip() if isinstance(raw_req_fp, str) else ""

    if req_fp:
        norm_req_fp = _normalize_rel_path(req_fp)
        norm_res_file = _normalize_rel_path(parsed.get("file"))
        if norm_req_fp is None or norm_res_file is None or norm_req_fp != norm_res_file:
            return None
        return _SkillViewMatch(
            kind="linked",
            skill_name=req_name,
            rel_path=norm_res_file,
        )

    norm_rel = _normalize_rel_path(parsed.get("path"))
    norm_dir = _normalize_abs_path(parsed.get("skill_dir"))
    if norm_rel is None or norm_dir is None:
        return None
    rel_parts = norm_rel.split("/")
    if len(rel_parts) < 2 or rel_parts[-1] != "SKILL.md":
        return None
    rel_dir_parts = rel_parts[:-1]
    dir_parts = norm_dir.lstrip("/").split("/")
    if len(dir_parts) < len(rel_dir_parts) or dir_parts[-len(rel_dir_parts) :] != rel_dir_parts:
        return None

    linked_raw = parsed.get("linked_files")
    declared: list[str] = []
    if linked_raw is not None:
        if not isinstance(linked_raw, dict):
            return None
        for entries in linked_raw.values():
            if not isinstance(entries, list):
                continue
            for entry in entries:
                norm_entry = _normalize_rel_path(entry)
                if norm_entry is not None:
                    declared.append(f"{norm_dir}/{norm_entry}")

    return _SkillViewMatch(
        kind="main",
        skill_name=req_name,
        rel_path=norm_rel,
        skill_dir=norm_dir,
        declared_refs=tuple(dict.fromkeys(declared)),
    )


def _match_skill_view(item: _ToolItem) -> _SkillViewMatch | None:
    """Validate a matching successful skill_view main or linked result."""
    if (
        item.tool_name != _SKILL_VIEW_TOOL
        or item.has_name_mismatch
        or item.has_error_or_diff
        or (item.exit_code is not None and item.exit_code != 0)
    ):
        return None
    return _match_skill_view_payload(item.args, item.raw_json, args_valid=item.args_valid)


def _record_skill_view_binding(match: _SkillViewMatch, bindings: _SkillBindings) -> None:
    if match.kind == "main" and match.skill_dir:
        bindings.skill_dirs.add(match.skill_dir)
        bindings.dirs_by_name.setdefault(match.skill_name, set()).add(match.skill_dir)
        bindings.declared_refs.update(match.declared_refs)
    elif match.kind == "linked":
        dirs = bindings.dirs_by_name.get(match.skill_name)
        if dirs and len(dirs) == 1:
            only_dir = next(iter(dirs))
            bindings.declared_refs.add(f"{only_dir}/{match.rel_path}")


def _is_guidance_path(path: str) -> bool:
    norm = _normalize_read_path(path)
    if not norm or norm == "/":
        return False
    return norm.rsplit("/", 1)[-1].lower() in _GUIDANCE_FILENAMES


def _is_direct_skill_md_path(path: str) -> bool:
    """Return True only for a traversal-free direct skills/<name>/SKILL.md path segment."""
    if _has_path_traversal(path):
        return False
    norm = _normalize_read_path(path)
    if not norm or norm == "/":
        return False
    parts = [seg for seg in norm.split("/") if seg]
    return (
        len(parts) >= 3
        and parts[-3] == "skills"
        and _is_valid_skill_name(parts[-2])
        and parts[-1] == "SKILL.md"
    )


def _read_path_has_metadata_conflict(item: _ToolItem) -> bool:
    """Return True when tool args and/or JSON payload report conflicting normalized paths."""
    seen: set[str] = set()
    for key in ("path", "file_path", "file"):
        val = item.args.get(key)
        if isinstance(val, str) and val.strip():
            seen.add(_normalize_read_path(val))
    if isinstance(item.raw_json, dict):
        for key in ("path", "file_path", "file"):
            val = item.raw_json.get(key)
            if isinstance(val, str) and val.strip():
                seen.add(_normalize_read_path(val))
    return len(seen) > 1


def _canonical_file_guidance_key(path: str) -> tuple[str, ...] | None:
    if _has_path_traversal(path):
        return None
    norm = _normalize_read_path(path)
    if not norm or norm == "/":
        return None
    if norm.startswith("/"):
        return ("file", norm)
    if _WINDOWS_DRIVE_RE.match(norm):
        return None
    return ("rel_file", norm)


def _classify_read_guidance(
    path: str,
    bindings: _SkillBindings,
    *,
    has_conflict: bool = False,
) -> tuple[bool, tuple[str, ...] | None]:
    """Return (is_guidance_read, canonical_supersession_key) for a file read path."""
    if not path:
        return False, None
    if _is_guidance_path(path):
        if has_conflict or _has_path_traversal(path):
            return True, None
        return True, _canonical_file_guidance_key(path)

    if _has_path_traversal(path):
        return False, None

    if _is_direct_skill_md_path(path):
        return True, None if has_conflict else _canonical_file_guidance_key(path)

    norm_abs = _normalize_abs_path(path)
    if norm_abs is not None:
        parent, _, base = norm_abs.rpartition("/")
        if (base == "SKILL.md" and parent in bindings.skill_dirs) or (
            norm_abs in bindings.declared_refs
        ):
            return True, None if has_conflict else ("file", norm_abs)

    return False, None


def _collect_skill_bindings_from_rows(rows: list[dict[str, Any]]) -> _SkillBindings:
    bindings = _SkillBindings()
    units, _ = _group_turns(rows)
    for unit in units:
        if unit.kind != "tool_group":
            continue
        for item in unit.tools:
            match = _match_skill_view(item)
            if match is not None:
                _record_skill_view_binding(match, bindings)
    return bindings


def _extract_read_path(item: _ToolItem) -> str:
    if item.tool_name == _SKILL_VIEW_TOOL or item.has_name_mismatch or item.tool_name not in _READ_TOOLS:
        return ""
    for key in ("path", "file_path", "file"):
        val = item.args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    if isinstance(item.path, str) and item.path.strip():
        return item.path.strip()
    return ""


@dataclass
class _TurnUnit:
    unit_idx: int
    kind: str  # system | user | assistant | tool_group | orphan_tool
    indices: tuple[int, ...]
    tools: list[_ToolItem] = field(default_factory=list)
    priority: int = 1  # 0=pinned, 1=active, 2=superseded/related, 3=redundant/low
    drop_tier: int = 99
    dropped: bool = False
    replaced_by: dict[str, Any] | None = None
    has_native_state: bool = False


def _extract_tool_evidence(
    *,
    tool_name: str,
    raw_content: Any,
    args: dict[str, Any] | None = None,
    args_valid: bool = True,
    has_name_mismatch: bool = False,
) -> _ToolEvidence:
    """Extract strict tool-specific outer JSON facts without text heuristics or alias guessing."""
    parsed = _parse_strict_json_object(raw_content)
    if has_name_mismatch or parsed is None or not tool_name or (args is not None and not args_valid):
        return _ToolEvidence(outcome="unknown", raw_json=parsed)

    if tool_name == "terminal":
        if args is not None:
            bg = args.get("background")
            cmd = args.get("command")
            if (bg is not None and bg is not False) or not isinstance(cmd, str) or not cmd.strip():
                return _ToolEvidence(outcome="unknown", raw_json=parsed)
        if (
            parsed.get("session_id") is not None
            or parsed.get("pid") is not None
            or parsed.get("status") is not None
            or parsed.get("yielded_to_background") not in (None, False)
        ):
            return _ToolEvidence(outcome="unknown", raw_json=parsed)
        has_exit = "exit_code" in parsed
        raw_exit = parsed.get("exit_code")
        err_val = parsed.get("error")
        if (
            has_exit
            and type(raw_exit) is int
            and err_val is None
            and isinstance(parsed.get("output"), str)
        ):
            return _ToolEvidence(outcome="reported_exit", exit_code=raw_exit, raw_json=parsed)
        if (not has_exit or raw_exit is None) and isinstance(err_val, str) and err_val.strip():
            return _ToolEvidence(outcome="explicit_error", explicit_error=err_val.strip(), raw_json=parsed)
        return _ToolEvidence(outcome="unknown", raw_json=parsed)

    if tool_name == "patch":
        success_val = parsed.get("success")
        err_val = parsed.get("error")
        no_change_val = parsed.get("no_change")
        if no_change_val is not None and type(no_change_val) is not bool:
            return _ToolEvidence(outcome="unknown", raw_json=parsed)
        if type(success_val) is bool:
            if success_val is True:
                if err_val is not None:
                    return _ToolEvidence(outcome="unknown", raw_json=parsed)
                return _ToolEvidence(
                    outcome="patch_success",
                    no_change=(no_change_val is True),
                    raw_json=parsed,
                )
            if no_change_val is True or (err_val is not None and not isinstance(err_val, str)):
                return _ToolEvidence(outcome="unknown", raw_json=parsed)
            return _ToolEvidence(
                outcome="explicit_error",
                explicit_error=err_val.strip() if isinstance(err_val, str) else "",
                raw_json=parsed,
            )
        if (
            ("success" not in parsed or success_val is None)
            and no_change_val is None
            and isinstance(err_val, str)
            and err_val.strip()
        ):
            return _ToolEvidence(outcome="explicit_error", explicit_error=err_val.strip(), raw_json=parsed)
        return _ToolEvidence(outcome="unknown", raw_json=parsed)

    if tool_name == _SKILL_VIEW_TOOL:
        if _match_skill_view_payload(args, parsed, args_valid=args_valid) is not None:
            return _ToolEvidence(outcome="skill_view_success", raw_json=parsed)
        success_val = parsed.get("success")
        err_val = parsed.get("error")
        if success_val is False:
            if err_val is not None and not isinstance(err_val, str):
                return _ToolEvidence(outcome="unknown", raw_json=parsed)
            return _ToolEvidence(
                outcome="explicit_error",
                explicit_error=err_val.strip() if isinstance(err_val, str) else "",
                raw_json=parsed,
            )
        if (
            ("success" not in parsed or success_val is None)
            and isinstance(err_val, str)
            and err_val.strip()
        ):
            return _ToolEvidence(outcome="explicit_error", explicit_error=err_val.strip(), raw_json=parsed)
        return _ToolEvidence(outcome="unknown", raw_json=parsed)

    return _ToolEvidence(outcome="unknown", raw_json=parsed)


def _unpack_tool_payload(tname: str, ttext: str) -> tuple[str, int | None, bool, str]:
    """Extract normalized text and strict outer structured facts for a named tool payload."""
    evidence = _extract_tool_evidence(
        tool_name=tname,
        raw_content=ttext,
        args=None,
        args_valid=True,
        has_name_mismatch=not bool(tname),
    )
    norm_text = ttext
    if (
        tname == "terminal"
        and isinstance(evidence.raw_json, dict)
        and isinstance(evidence.raw_json.get("output"), str)
    ):
        norm_text = evidence.raw_json["output"]
    return norm_text, evidence.exit_code, evidence.is_error, ""


def _suffix_refocuses_omitted(
    suffix: list[dict[str, Any]],
    omitted_refs: frozenset[str],
    suffix_units: list[_TurnUnit] | None = None,
) -> bool:
    """Return True only when structured tool arguments in suffix touch an omitted path/target (never from prose)."""
    del suffix
    if not omitted_refs or not suffix_units:
        return False
    for unit in suffix_units:
        if unit.kind != "tool_group":
            continue
        for item in unit.tools:
            if item.has_name_mismatch or not item.args_valid:
                continue
            read_path = _extract_read_path(item)
            if read_path:
                norm_read = _normalize_read_path(read_path)
                if read_path in omitted_refs or (norm_read and norm_read in omitted_refs):
                    return True
            for key in ("path", "file_path", "file", "target"):
                val = item.args.get(key)
                if not isinstance(val, str):
                    continue
                stripped = val.strip()
                if not stripped:
                    continue
                norm_val = _normalize_read_path(stripped)
                if stripped in omitted_refs or (norm_val and norm_val in omitted_refs):
                    return True
    return False


def _suffix_is_substantive(
    suffix: list[dict[str, Any]],
    suffix_units: list[_TurnUnit],
    prev_levels: dict[str, str],
    *,
    prefix_rows: list[dict[str, Any]] | None = None,
) -> bool:
    """Return True when an appended suffix can alter structural tool/guidance/evidence state."""
    if any(row.get("role") == "system" for row in suffix):
        return True
    prefix_bindings: _SkillBindings | None = None
    for unit in suffix_units:
        if unit.kind != "tool_group":
            continue
        for item in unit.tools:
            if _match_skill_view(item) is not None:
                return True
            read_path = _extract_read_path(item)
            if read_path:
                if _is_guidance_path(read_path) or _is_direct_skill_md_path(read_path):
                    return True
                if prefix_rows is not None and _normalize_abs_path(read_path) is not None:
                    if prefix_bindings is None:
                        prefix_bindings = _collect_skill_bindings_from_rows(prefix_rows)
                    is_guid, _ = _classify_read_guidance(read_path, prefix_bindings)
                    if is_guid:
                        return True
            if _has_positive_run_provenance(item):
                return True
            if item.exit_code is not None and item.exit_code != 0:
                return True
            if item.has_error_or_diff:
                return True
            if item.tool_name in _WRITE_TOOLS:
                return True

    return False


def _suffix_has_huge_output(suffix: list[dict[str, Any]]) -> bool:
    for row in suffix:
        if row.get("role") == "tool":
            if estimate_tokens_rough(_extract_plain_text(row)) >= _EARLY_HUGE_TOKEN_THRESHOLD:
                return True
    return False


def _collect_omitted_refs(
    clusters: dict[str, _TopicCluster],
    units: list[_TurnUnit],
    overrides: dict[int, Any],
) -> frozenset[str]:
    refs: set[str] = set()
    for cl in clusters.values():
        if cl.degraded:
            if cl.target and cl.target != "__unknown__":
                refs.add(cl.target)
                norm_t = _normalize_read_path(cl.target)
                if norm_t:
                    refs.add(norm_t)
            for ref_target in {r_t for r in cl.runs for r_t in r.candidate_targets}:
                refs.add(ref_target)
                norm_rt = _normalize_read_path(ref_target)
                if norm_rt:
                    refs.add(norm_rt)
    for unit in units:
        if unit.dropped or unit.replaced_by is not None:
            for item in unit.tools:
                if item.path and not (
                    item.is_superseded_guidance_read or item.is_archived_guidance_read
                ):
                    refs.add(item.path)
                    norm_p = _normalize_read_path(item.path)
                    if norm_p:
                        refs.add(norm_p)
        else:
            for item in unit.tools:
                if (
                    item.msg_idx in overrides
                    and item.path
                    and not (
                        item.is_superseded_guidance_read or item.is_archived_guidance_read
                    )
                ):
                    refs.add(item.path)
                    norm_p = _normalize_read_path(item.path)
                    if norm_p:
                        refs.add(norm_p)
    return frozenset(refs)


def _extract_assistant_call_uids(
    row: dict[str, Any],
    ordered_ids: list[str],
) -> dict[str, str]:
    """Extract optional durable call UIDs declared on an assistant tool_calls row."""
    raw_uids = row.get("_tool_call_uids")
    if isinstance(raw_uids, dict):
        return {
            k: v
            for k, v in raw_uids.items()
            if isinstance(k, str) and k and isinstance(v, str) and v
        }
    if isinstance(raw_uids, list) and len(raw_uids) == len(ordered_ids):
        return {
            cid: uid
            for cid, uid in zip(ordered_ids, raw_uids)
            if isinstance(uid, str) and uid
        }
    return {}


def _validate_tool_row_names(
    req_name: str,
    req_name_valid: bool,
    trow: dict[str, Any],
) -> tuple[str, bool]:
    """Validate result name and tool_name fields against the paired requested name without choosing a winner on conflict."""
    has_mismatch = not req_name_valid
    observed_names: list[str] = []
    for key in ("name", "tool_name"):
        if key not in trow:
            continue
        raw_val = trow.get(key)
        if not isinstance(raw_val, str) or not raw_val.strip() or raw_val != raw_val.strip():
            has_mismatch = True
            continue
        observed_names.append(raw_val)
        if req_name_valid and raw_val != req_name:
            has_mismatch = True
    if len(set(observed_names)) > 1:
        has_mismatch = True
    if has_mismatch:
        return "", True
    return req_name, False


def _group_turns(rows: list[dict[str, Any]]) -> tuple[list[_TurnUnit], bool]:
    """Group messages into atomic units that never split tool_call/tool pairs."""
    units: list[_TurnUnit] = []
    i = 0
    n = len(rows)
    valid_pairs = True

    while i < n:
        row = rows[i]
        role = row.get("role")
        tool_calls = row.get("tool_calls")

        if role == "assistant" and isinstance(tool_calls, list) and tool_calls:
            call_map: dict[str, tuple[str, bool, dict[str, Any], bool]] = {}
            ordered_ids: list[str] = []
            for tc in tool_calls:
                if (
                    not isinstance(tc, dict)
                    or not isinstance(tc.get("id"), str)
                    or not tc["id"]
                    or tc["id"] in call_map
                ):
                    valid_pairs = False
                    continue
                cid = tc["id"]
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                raw_fname = fn.get("name") if isinstance(fn, dict) else None
                req_name_valid = (
                    isinstance(raw_fname, str)
                    and bool(raw_fname.strip())
                    and raw_fname == raw_fname.strip()
                )
                fname = raw_fname if req_name_valid else ""
                fargs, args_valid = _parse_strict_json_args(fn.get("arguments"))
                call_map[cid] = (fname, req_name_valid, fargs, args_valid)
                ordered_ids.append(cid)

            call_uid_map = _extract_assistant_call_uids(row, ordered_ids)
            group_indices = [i]
            j = i + 1
            seen_ids: set[str] = set()
            tools: list[_ToolItem] = []

            while j < n and rows[j].get("role") == "tool":
                trow = rows[j]
                tid = trow.get("tool_call_id")
                if not isinstance(tid, str) or tid not in call_map or tid in seen_ids:
                    break
                expected_call_uid = call_uid_map.get(tid)
                if expected_call_uid and "_tool_call_uid" in trow:
                    actual_call_uid = trow.get("_tool_call_uid")
                    if actual_call_uid is not None and actual_call_uid != expected_call_uid:
                        valid_pairs = False
                seen_ids.add(tid)
                group_indices.append(j)
                fname, req_name_valid, fargs, args_valid = call_map[tid]
                tname, has_name_mismatch = _validate_tool_row_names(
                    fname, req_name_valid, trow
                )
                raw_content = trow.get("content")
                raw_ttext = _extract_plain_text(trow)
                evidence = _extract_tool_evidence(
                    tool_name=tname,
                    raw_content=raw_content,
                    args=fargs,
                    args_valid=args_valid,
                    has_name_mismatch=has_name_mismatch,
                )
                norm_text = raw_ttext
                if (
                    not has_name_mismatch
                    and tname == "terminal"
                    and isinstance(evidence.raw_json, dict)
                    and isinstance(evidence.raw_json.get("output"), str)
                ):
                    norm_text = evidence.raw_json["output"]
                tools.append(
                    _ToolItem(
                        msg_idx=j,
                        tool_call_id=tid,
                        tool_name=tname,
                        args=fargs,
                        text=norm_text,
                        exit_code=evidence.exit_code,
                        has_image=_has_image_part(trow),
                        path="",
                        has_error_or_diff=evidence.is_error,
                        has_name_mismatch=has_name_mismatch,
                        raw_json=evidence.raw_json,
                        evidence=evidence,
                        args_valid=args_valid,
                    )
                )
                j += 1

            if set(ordered_ids) != seen_ids:
                valid_pairs = False

            units.append(
                _TurnUnit(
                    unit_idx=len(units),
                    kind="tool_group",
                    indices=tuple(group_indices),
                    tools=tools,
                )
            )
            i = j
            continue

        if role == "tool":
            valid_pairs = False
            units.append(_TurnUnit(unit_idx=len(units), kind="orphan_tool", indices=(i,)))
        elif role == "system":
            units.append(_TurnUnit(unit_idx=len(units), kind="system", indices=(i,), priority=0))
        elif role == "user":
            units.append(_TurnUnit(unit_idx=len(units), kind="user", indices=(i,), priority=0))
        else:
            units.append(_TurnUnit(unit_idx=len(units), kind="assistant", indices=(i,)))
        i += 1

    for unit in units:
        unit.has_native_state = any(_row_has_native_state(rows[idx]) for idx in unit.indices)

    return units, valid_pairs


def _segment_is_setup_cmd(seg: list[str]) -> bool:
    if not seg:
        return False
    exe = seg[0].rsplit("/", 1)[-1]
    if exe == "cd":
        return True
    if exe == "export":
        return len(seg) >= 2 and all(_ENV_ASSIGN_RE.match(a) for a in seg[1:])
    return False


def _segment_is_test_runner(seg: list[str]) -> bool:
    idx = 0
    while idx < len(seg):
        if _ENV_ASSIGN_RE.match(seg[idx]):
            idx += 1
            continue
        base = seg[idx].rsplit("/", 1)[-1]
        if base == "env":
            idx += 1
            while idx < len(seg) and _ENV_ASSIGN_RE.match(seg[idx]):
                idx += 1
            continue
        if (
            base in ("uv", "poetry", "pipenv", "pdm", "rye")
            and idx + 1 < len(seg)
            and seg[idx + 1] == "run"
        ):
            idx += 2
            continue
        if base in ("npx", "pnpx", "bunx"):
            idx += 1
            continue
        break
    if idx >= len(seg):
        return False

    rem = seg[idx:]
    exe = rem[0].rsplit("/", 1)[-1]
    if exe in _DIRECT_TEST_RUNNERS:
        return True
    if _PYTHON_EXE_RE.match(exe):
        k = 1
        while k < len(rem) and rem[k] in _PYTHON_PASSTHROUGH_FLAGS:
            k += 1
        return (
            k + 1 < len(rem)
            and rem[k] == "-m"
            and rem[k + 1] in _PYTHON_TEST_MODULES
        )
    if exe in ("npm", "pnpm", "yarn", "bun"):
        if len(rem) >= 2 and rem[1] == "test":
            return True
        if len(rem) >= 3 and rem[1] == "run" and rem[2] == "test":
            return True
        return False
    if exe == "cargo":
        return len(rem) >= 2 and rem[1] in ("test", "nextest")
    if exe in ("go", "dotnet", "mvn", "mvnw", "gradle", "gradlew", "mix", "deno", "make", "just"):
        return len(rem) >= 2 and rem[1] == "test"
    if exe == "zig":
        return len(rem) >= 3 and rem[1] == "build" and rem[2] == "test"
    return False


def _command_has_positive_test_runner(cmd: str) -> bool:
    """Return True only when a shell command positively invokes a test runner without ambiguous chaining."""
    stripped = cmd.strip()
    if not stripped or any(ch in stripped for ch in ("\n", "\r", "`")) or "$(" in stripped:
        return False
    try:
        lex = shlex.shlex(stripped, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError:
        return False
    if not tokens:
        return False

    segments: list[list[str]] = []
    current: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok and all(ch in "();<>|&" for ch in tok):
            if tok == "&&":
                if not current:
                    return False
                segments.append(current)
                current = []
                i += 1
                continue
            if (
                tok == ">&"
                and current
                and current[-1] == "2"
                and i + 1 < len(tokens)
                and tokens[i + 1] == "1"
            ):
                current.pop()
                i += 2
                continue
            return False
        current.append(tok)
        i += 1

    if not current:
        return False
    segments.append(current)

    if any(not _segment_is_setup_cmd(seg) for seg in segments[:-1]):
        return False
    return _segment_is_test_runner(segments[-1])


def _has_positive_run_provenance(item: _ToolItem) -> bool:
    """Return True only when structured tool name and arguments positively identify test execution."""
    if item.has_name_mismatch or not item.args_valid:
        return False
    if item.tool_name in _TEST_RUN_TOOLS:
        return True
    if item.tool_name in _SHELL_TOOLS:
        cmd = str(item.args.get("cmd") or item.args.get("command") or "")
        return _command_has_positive_test_runner(cmd)
    return False


_REQUESTED_CASE_ARG_KEYS: tuple[str, ...] = ("cases", "requested_cases", "req_cases", "case")
_MAX_REQUESTED_CASES = 64


def _normalize_requested_case_value(raw: Any) -> tuple[tuple[str, ...], bool]:
    """Validate full structured requested case IDs without truncating identity or parsing prose."""
    if raw is None:
        return (), True
    items: list[str] = []
    if isinstance(raw, (list, tuple)):
        for elem in raw:
            if not isinstance(elem, str):
                return (), False
            cleaned = elem.strip()
            if not cleaned:
                return (), False
            if ".." in cleaned or not _is_valid_case_id(cleaned):
                return (), False
            items.append(cleaned)
    elif isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return (), True
        for part in stripped.split(","):
            cleaned = part.strip()
            if not cleaned or ".." in cleaned or not _is_valid_case_id(cleaned):
                return (), False
            items.append(cleaned)
    else:
        return (), False
    return tuple(dict.fromkeys(items)), True


def _extract_requested_cases(args: dict[str, Any]) -> tuple[str, ...]:
    """Extract full validated structured requested case IDs from tool call args; reject malformed or conflicting values."""
    if not isinstance(args, dict):
        return ()
    seen: list[tuple[str, ...]] = []
    for key in _REQUESTED_CASE_ARG_KEYS:
        if key not in args or args[key] is None:
            continue
        parsed, valid = _normalize_requested_case_value(args[key])
        if not valid:
            return ()
        if parsed:
            seen.append(parsed)
    if not seen:
        return ()
    if len(set(seen)) > 1:
        return ()
    return seen[0]


def _parse_test_run(unit_idx: int, item: _ToolItem) -> _TestRun | None:
    """Construct a structural _TestRun solely from paired request args and outer structured evidence.

    Never infers case facts, IDs, pass/fail status, or exit codes from string contents.
    """
    if not _has_positive_run_provenance(item):
        return None
    scope = _extract_str_arg(item.args, "scope")
    target = _extract_str_arg(item.args, "target")
    revision = _extract_str_arg(item.args, "revision")
    condition = _extract_str_arg(item.args, "condition")
    requested_cases = _extract_requested_cases(item.args)
    exit_code = item.exit_code
    has_conflict = item.evidence.is_error
    has_unparsed_failure = exit_code is not None and exit_code != 0
    return _TestRun(
        unit_idx=unit_idx,
        msg_idx=item.msg_idx,
        scope=scope,
        target=target,
        revision=revision,
        condition=condition,
        exit_code=exit_code,
        requested_cases=requested_cases,
        has_conflict=has_conflict,
        has_scope_conflict=False,
        has_unparsed_failure=has_unparsed_failure,
        diagnostic_excerpt="",
    )


def _build_topic_clusters(
    test_runs: list[_TestRun],
    final_user_text: str,
) -> dict[str, _TopicCluster]:
    """Group test runs by structured target without inferring case completion or user intent from prose."""
    del final_user_text
    clusters: dict[str, _TopicCluster] = {}
    for run in test_runs:
        key = run.target or "__unknown__"
        cl = clusters.setdefault(key, _TopicCluster(target=key))
        if run.unit_idx not in cl.unit_indices:
            cl.unit_indices.append(run.unit_idx)
        cl.runs.append(run)
        if run.exit_code is None or run.exit_code != 0 or run.has_conflict:
            run_scope_id: tuple[Any, ...] = (
                ("scope", run.scope_key, run.unit_idx, run.msg_idx)
                if run.scope_key is not None
                else ("unknown", run.unit_idx, run.msg_idx)
            )
            cl.unresolved_runs[run_scope_id] = (
                f"exit={run.exit_code}" if run.exit_code is not None else "exit=unknown"
            )
        cl.relevance = "active"
        cl.has_proven_pass = False

    return clusters


def _classify_tools_and_runs(
    units: list[_TurnUnit],
    rows: list[dict[str, Any]],
) -> dict[str, _TopicCluster]:
    test_runs: list[_TestRun] = []
    skill_bindings = _SkillBindings()

    for unit in units:
        if unit.kind != "tool_group":
            continue
        for item in unit.tools:
            run = _parse_test_run(unit.unit_idx, item)
            if run is not None:
                item.kind = "test_run"
                item.test_run = run
                item.path = run.target
                item.has_error_or_diff = (
                    item.evidence.is_error
                    or (run.exit_code is not None and run.exit_code != 0)
                )
                test_runs.append(run)
                continue

            sv_match = _match_skill_view(item)
            if sv_match is not None:
                item.kind = "read"
                item.is_guidance_read = True
                if sv_match.kind == "main":
                    _record_skill_view_binding(sv_match, skill_bindings)
                    item.path = f"{sv_match.skill_dir}/SKILL.md"
                    item.guidance_label = sv_match.rel_path
                    item.guidance_key = ("file", item.path)
                else:
                    dirs = skill_bindings.dirs_by_name.get(sv_match.skill_name)
                    item.guidance_label = f"{sv_match.skill_name}:{sv_match.rel_path}"
                    item.skill_linked_id = (sv_match.skill_name, sv_match.rel_path)
                    if dirs and len(dirs) == 1:
                        only_dir = next(iter(dirs))
                        item.path = f"{only_dir}/{sv_match.rel_path}"
                        item.guidance_key = ("file", item.path)
                        _record_skill_view_binding(sv_match, skill_bindings)
                    elif not dirs:
                        item.path = item.guidance_label
                        item.guidance_key = ("skill_linked", sv_match.skill_name, sv_match.rel_path)
                    else:
                        item.path = item.guidance_label
                        item.guidance_key = None
            else:
                if item.has_name_mismatch:
                    item.kind = "other"
                    trow_raw = rows[item.msg_idx]
                    candidate_names = {
                        v
                        for v in (trow_raw.get("name"), trow_raw.get("tool_name"))
                        if isinstance(v, str)
                    }
                    asst_tcs = rows[unit.indices[0]].get("tool_calls")
                    if isinstance(asst_tcs, list):
                        for tc in asst_tcs:
                            if isinstance(tc, dict) and tc.get("id") == item.tool_call_id:
                                fn = tc.get("function")
                                if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                                    candidate_names.add(fn["name"])
                    if _SKILL_VIEW_TOOL in candidate_names:
                        item.is_guidance_read = True
                        item.guidance_key = None
                    elif candidate_names & _READ_TOOLS:
                        for pkey in ("path", "file_path", "file"):
                            pval = item.args.get(pkey)
                            if isinstance(pval, str) and pval.strip():
                                is_guid, _ = _classify_read_guidance(
                                    pval.strip(),
                                    skill_bindings,
                                    has_conflict=True,
                                )
                                if is_guid:
                                    item.is_guidance_read = True
                                    item.guidance_key = None
                                    break
                elif item.tool_name in _READ_TOOLS:
                    item.kind = "read"
                    item.path = _extract_read_path(item)
                    item.is_partial_read = _is_partial_read_item(item)
                    has_conflict = item.has_name_mismatch or _read_path_has_metadata_conflict(item)
                    is_guid, guid_key = _classify_read_guidance(
                        item.path,
                        skill_bindings,
                        has_conflict=has_conflict,
                    )
                    item.is_guidance_read = is_guid
                    item.guidance_key = guid_key
                elif item.tool_name in _SEARCH_TOOLS:
                    item.kind = "search"
                elif item.tool_name in _WRITE_TOOLS:
                    item.kind = "write"
                    item.path = str(
                        item.args.get("path")
                        or item.args.get("file_path")
                        or item.args.get("file")
                        or ""
                    )
                elif item.has_image:
                    item.kind = "media"
                elif item.tool_name in _SHELL_TOOLS:
                    item.kind = "command"
                else:
                    item.kind = "other"

            item.has_error_or_diff = (
                item.has_error_or_diff
                or item.evidence.is_error
                or (item.exit_code is not None and item.exit_code != 0)
            )

    # Never supersede failing or unknown test runs from string contents or aggregate exit.
    final_user_text = ""
    for row in reversed(rows):
        if row.get("role") == "user":
            final_user_text = _extract_plain_text(row)
            break

    clusters = _build_topic_clusters(test_runs, final_user_text)

    # Supersede earlier guidance reads only on exact unambiguous identity with a later
    # successful non-partial guidance read (a new skill never revokes a different skill).
    ambiguous_skill_names = {
        name for name, dirs in skill_bindings.dirs_by_name.items() if len(dirs) > 1
    }
    guidance_items: list[_ToolItem] = []
    for unit in units:
        for item in unit.tools:
            if not item.is_guidance_read:
                continue
            if item.skill_linked_id is not None and item.skill_linked_id[0] in ambiguous_skill_names:
                item.guidance_key = None
                item.skill_linked_id = None
            guidance_items.append(item)

    for idx, earlier in enumerate(guidance_items):
        if earlier.guidance_key is None and earlier.skill_linked_id is None:
            continue
        for later in guidance_items[idx + 1 :]:
            # Unknown or unverified guidance reads can never supersede an earlier guidance read;
            # require positive proven non-partial structured success (e.g. validated skill_view).
            if (
                later.evidence.outcome != "skill_view_success"
                or later.is_partial_read
                or later.has_error_or_diff
                or later.has_name_mismatch
                or not later.args_valid
                or _read_path_has_metadata_conflict(later)
                or (later.exit_code is not None and later.exit_code != 0)
            ):
                continue
            same_key = (
                earlier.guidance_key is not None
                and later.guidance_key is not None
                and earlier.guidance_key == later.guidance_key
            )
            same_linked = (
                earlier.skill_linked_id is not None
                and later.skill_linked_id is not None
                and earlier.skill_linked_id == later.skill_linked_id
            )
            if same_key or same_linked:
                earlier.is_superseded_guidance_read = True
                break

    # Classify ordinary file reads: identical repeats with an intact later witness vs comparisons.
    reads_by_path: dict[str, list[_ToolItem]] = {}
    for unit in units:
        for item in unit.tools:
            if item.kind == "read" and item.path and not item.is_guidance_read:
                norm_path = _normalize_read_path(item.path)
                if norm_path:
                    reads_by_path.setdefault(norm_path, []).append(item)

    for norm_path, items in reads_by_path.items():
        content_digests = [
            _canonical_row_digest(
                {
                    "content": rows[it.msg_idx].get("content"),
                    "_tool_output_risk": rows[it.msg_idx].get("_tool_output_risk"),
                    "effect_disposition": rows[it.msg_idx].get("effect_disposition"),
                }
            )
            for it in items
        ]
        if len(set(content_digests)) > 1:
            for it in items:
                it.is_comparison_read = True
            continue

        read_identities: list[tuple[str, str, str] | None] = []
        for it, digest in zip(items, content_digests):
            if (
                it.has_name_mismatch
                or not it.args_valid
                or it.is_partial_read
                or it.has_error_or_diff
                or _read_path_has_metadata_conflict(it)
            ):
                read_identities.append(None)
            else:
                args_sig = json.dumps(
                    it.args,
                    sort_keys=True,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                read_identities.append((it.tool_name, args_sig, digest))

        for idx, it in enumerate(items[:-1]):
            ident = read_identities[idx]
            if ident is None:
                continue
            if any(later_ident == ident for later_ident in read_identities[idx + 1 :]):
                it.is_duplicate_read = True

    last_user_idx = _current_turn_start_index(rows)
    for unit in units:
        if unit.kind != "tool_group" or unit.indices[0] <= last_user_idx:
            continue
        for item in unit.tools:
            if (
                item.is_duplicate_read
                or item.is_superseded_guidance_read
                or (item.test_run is not None and item.test_run.superseded)
            ):
                continue
            item.is_current_evidence = True

    return clusters


def _assign_priorities(
    units: list[_TurnUnit],
    rows: list[dict[str, Any]],
    clusters: dict[str, _TopicCluster],
) -> None:
    last_idx = len(rows) - 1
    first_user_idx = next((i for i, r in enumerate(rows) if r.get("role") == "user"), len(rows))
    current_turn_start = _current_turn_start_index(rows)
    for unit in units:
        if unit.has_native_state:
            unit.priority = 0
            continue
        if current_turn_start >= 0 and unit.indices[0] >= current_turn_start:
            unit.priority = 0
            continue
        if unit.kind in ("system", "user", "orphan_tool"):
            unit.priority = 0
            continue
        if unit.kind == "assistant" and (last_idx in unit.indices or unit.indices[0] < first_user_idx):
            unit.priority = 0
            continue
        if unit.kind == "assistant":
            unit.priority = 2
            unit.drop_tier = 45
            continue

        best_priority = 3
        for item in unit.tools:
            if item.is_current_evidence:
                p = 0
            elif item.is_superseded_guidance_read or item.is_archived_guidance_read:
                p = 3
            elif item.is_guidance_read:
                p = 1
            elif item.kind == "test_run" and item.test_run is not None:
                cl = clusters.get(item.test_run.target or "__unknown__")
                if item.test_run.superseded:
                    p = 2
                elif cl is not None and cl.relevance in ("related", "background", "unrelated"):
                    p = 2
                else:
                    p = 1
            elif item.is_comparison_read or item.has_error_or_diff:
                p = 1
            elif item.is_duplicate_read or item.kind in ("search", "media"):
                p = 3
            elif (
                (
                    item.kind == "command"
                    and item.evidence.outcome == "reported_exit"
                    and item.exit_code == 0
                )
                or (item.kind == "write" and item.evidence.outcome == "patch_success")
            ):
                p = 3
            else:
                p = 2
            if p < best_priority:
                best_priority = p

        unit.priority = best_priority
        if best_priority == 3:
            unit.drop_tier = max(
                (
                    10
                    if (
                        it.is_duplicate_read
                        or it.is_superseded_guidance_read
                        or it.is_archived_guidance_read
                    )
                    else 15
                    if it.kind == "media"
                    else 20
                    if it.kind == "search"
                    else 25
                    if it.kind == "command"
                    else 28
                    if it.kind == "write"
                    else 30
                )
                for it in unit.tools
            )
        elif best_priority == 2:
            # Lower relevance clusters drop earlier than active/superseded ones.
            tier = 40
            for it in unit.tools:
                if it.kind == "test_run" and it.test_run is not None:
                    cl = clusters.get(it.test_run.target or "__unknown__")
                    if cl is not None:
                        if cl.relevance == "unrelated":
                            tier = 32
                        elif cl.relevance == "background":
                            tier = 34
                        elif cl.relevance == "related":
                            tier = 36
            unit.drop_tier = tier


_TOOL_STUB_IDENTIFYING_KEYS: tuple[str, ...] = (
    "path",
    "file_path",
    "file",
    "command",
    "cmd",
    "query",
    "q",
    "pattern",
    "target",
    "url",
    "name",
)


def _extract_key_tool_args(item: _ToolItem) -> dict[str, str]:
    """Extract bounded original requested key arguments without synthesizing from output."""
    if item.has_name_mismatch or not item.args_valid or not isinstance(item.args, dict):
        return {}
    key_args: dict[str, str] = {}
    for key in _TOOL_STUB_IDENTIFYING_KEYS:
        raw_val = item.args.get(key)
        if isinstance(raw_val, str) and raw_val.strip():
            key_args[key] = " ".join(raw_val.split())
    return key_args


def _compact_tool_call_arguments(item: _ToolItem, raw_arguments: Any) -> str | None:
    """Return a strictly shorter valid JSON object holding only original requested key arguments, or None."""
    if (
        item.has_name_mismatch
        or not item.args_valid
        or not isinstance(raw_arguments, str)
        or not raw_arguments
        or not isinstance(item.args, dict)
    ):
        return None
    kept: dict[str, Any] = {}
    for key in _TOOL_STUB_IDENTIFYING_KEYS:
        raw_val = item.args.get(key)
        if isinstance(raw_val, str) and raw_val.strip():
            val = raw_val.strip()
            if len(val) > 160:
                val = val[:157] + "..."
            kept[key] = val
    if item.tool_name in _READ_TOOLS and item.is_partial_read:
        for key, val in item.args.items():
            if isinstance(key, str) and key.lower() in _PARTIAL_READ_ARG_KEYS:
                if val is not None and val is not False and val != "":
                    kept[key] = val
    if not kept:
        return None
    compacted = json.dumps(kept, ensure_ascii=False, sort_keys=True)
    return compacted if len(compacted) < len(raw_arguments) else None


def _render_bounded_tool_stub(item: _ToolItem, *, reason: str = "") -> str:
    """Render a single-line bounded stub solely from paired request and outer structured facts."""
    tool_label = (
        "unknown"
        if item.has_name_mismatch
        or not isinstance(item.tool_name, str)
        or not item.tool_name.strip()
        else item.tool_name.strip()
    )
    fields: list[str] = [f"[tool:{tool_label}]"]
    for k, v in _extract_key_tool_args(item).items():
        compact_v = v if len(v) <= 120 else (v[:117] + "...")
        fields.append(f"{k}={compact_v}")

    ev = item.evidence
    if item.has_name_mismatch or ev.outcome == "unknown":
        fields.append("status=unknown")
    elif ev.outcome == "reported_exit" and ev.exit_code is not None:
        fields.append(f"exit={ev.exit_code}")
    elif ev.outcome == "explicit_error":
        fields.append("status=error")
        if ev.explicit_error and not item.is_guidance_read:
            bounded_err = " ".join(ev.explicit_error.split())
            if len(bounded_err) > 160:
                bounded_err = bounded_err[:157] + "..."
            fields.append(f"error={json.dumps(bounded_err, ensure_ascii=False)}")
    elif ev.outcome == "patch_success":
        fields.append("success=true")
        if ev.no_change:
            fields.append("no_change=true")
    elif ev.outcome == "skill_view_success":
        fields.append("success=true")
    else:
        fields.append("status=unknown")

    if reason:
        clean_reason = " ".join(reason.split())
        if clean_reason:
            fields.append(f"({clean_reason})")
    return " ".join(fields)


def _compact_tool_stub(item: _ToolItem, reason: str) -> str:
    return _render_bounded_tool_stub(item, reason=reason)


def _deterministic_tool_stub(item: _ToolItem) -> str:
    """Build a deterministic one-line stub from paired request and outer structured facts only."""
    return _render_bounded_tool_stub(item)


def _stage1_tool_replacement(
    item: _ToolItem,
    row: dict[str, Any],
) -> tuple[Any | None, bool]:
    """Return (replacement_content, is_single_line_stub) for Stage 1 mechanical trimming."""
    if item.has_image and not item.has_error_or_diff:
        raw_content = row.get("content")
        if isinstance(raw_content, list):
            return _strip_image_parts(raw_content), False
        return None, False
    if item.is_duplicate_read:
        return _compact_tool_stub(item, "duplicate read omitted"), True
    if item.kind == "search" and not item.has_error_or_diff:
        return _compact_tool_stub(item, "old search omitted"), True
    if (
        item.kind == "command"
        and item.evidence.outcome == "reported_exit"
        and item.exit_code == 0
        and not item.has_error_or_diff
    ):
        return _compact_tool_stub(item, "verbose output omitted"), True
    if (
        item.kind == "write"
        and item.evidence.outcome == "patch_success"
        and not item.has_error_or_diff
    ):
        return _compact_tool_stub(item, "patch output omitted"), True
    return None, False


def _stage2_tool_replacement(item: _ToolItem) -> str | None:
    """Return a deterministic bounded stub for Stage 2 eligible opaque tool outputs."""
    if (
        item.kind in ("read", "command", "write", "other")
        and item.evidence.outcome == "unknown"
        and not item.has_error_or_diff
        and not item.is_comparison_read
    ):
        return _deterministic_tool_stub(item)
    return None


def _is_early_opaque_command_eligible(item: _ToolItem) -> bool:
    """Return True when a non-error opaque command lacks malformed, conflicting, or background metadata."""
    if (
        item.kind != "command"
        or item.evidence.outcome != "unknown"
        or item.has_name_mismatch
        or not item.args_valid
    ):
        return False
    bg = item.args.get("background")
    if bg is not None and bg is not False:
        return False
    if item.tool_name == "terminal":
        cmd = item.args.get("command")
        if not isinstance(cmd, str) or not cmd.strip():
            return False
    if isinstance(item.raw_json, dict):
        if (
            item.raw_json.get("exit_code") is not None
            or item.raw_json.get("error") is not None
            or item.raw_json.get("session_id") is not None
            or item.raw_json.get("pid") is not None
            or item.raw_json.get("status") is not None
            or item.raw_json.get("yielded_to_background") not in (None, False)
        ):
            return False
    return True


def _covered_hint_units(
    units: list[_TurnUnit],
    row_count: int,
    raw_hint: Any,
    *,
    scope_key: str = "default",
) -> list[_TurnUnit] | None:
    if not isinstance(raw_hint, ContextHint):
        return None
    if not raw_hint.verified or raw_hint.source_span is None:
        return None
    if (
        _is_valid_full_scope_key(scope_key)
        and raw_hint.scope_id
        and not scope_key.endswith(f"|{raw_hint.scope_id}")
    ):
        return None
    start, end = raw_hint.source_span
    if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= row_count):
        return None
    covered_units = [u for u in units if u.indices[0] >= start and u.indices[-1] < end]
    if not covered_units:
        return None
    covered_indices = [idx for u in covered_units for idx in u.indices]
    if covered_indices != list(range(start, end)):
        return None
    return covered_units


def _compact_historical_guidance_reads(
    units: list[_TurnUnit],
    rows: list[dict[str, Any]],
    hints: tuple[Any, ...],
    overrides: dict[int, Any],
    *,
    scope_key: str = "default",
) -> bool:
    """Omit raw bodies of superseded or archive-covered historical guidance reads."""
    for raw_hint in hints:
        covered_units = _covered_hint_units(units, len(rows), raw_hint, scope_key=scope_key)
        if not covered_units:
            continue
        for u in covered_units:
            if u.kind != "tool_group":
                continue
            for it in u.tools:
                if (
                    it.is_guidance_read
                    and not it.is_current_evidence
                    and not _row_has_native_state(rows[it.msg_idx])
                ):
                    it.is_archived_guidance_read = True

    changed = False
    for unit in units:
        if unit.kind != "tool_group":
            continue
        for item in unit.tools:
            if item.is_current_evidence or _row_has_native_state(rows[item.msg_idx]):
                continue
            if item.is_superseded_guidance_read:
                overrides[item.msg_idx] = _compact_tool_stub(
                    item, "superseded guidance read omitted"
                )
                changed = True
            elif item.is_archived_guidance_read:
                overrides[item.msg_idx] = _compact_tool_stub(
                    item, "archived guidance read omitted"
                )
                changed = True
        if (
            not unit.has_native_state
            and unit.priority != 0
            and unit.tools
            and all(
                (it.is_superseded_guidance_read or it.is_archived_guidance_read)
                and not it.is_current_evidence
                for it in unit.tools
            )
        ):
            unit.priority = 3
            unit.drop_tier = 10
    return changed


def _apply_verified_hints(
    units: list[_TurnUnit],
    rows: list[dict[str, Any]],
    hints: tuple[Any, ...],
    *,
    scope_key: str = "default",
) -> bool:
    """Replace ONLY explicitly verified non-pinned, non-guidance source spans with non-authoritative notes."""
    applied = False
    for raw_hint in hints:
        covered_units = _covered_hint_units(units, len(rows), raw_hint, scope_key=scope_key)
        if not covered_units:
            continue
        if any(it.is_guidance_read for u in covered_units for it in u.tools):
            continue
        if any(
            u.priority == 0 or u.has_native_state
            for u in covered_units
        ):
            continue
        if any(
            it.has_error_or_diff
            or (it.kind == "test_run" and (it.test_run is None or it.test_run.exit_code != 0))
            for u in covered_units
            for it in u.tools
        ):
            continue
        # Replace covered units with a single non-authoritative assistant note.
        covered_units[0].replaced_by = {"role": "assistant", "content": raw_hint.text}
        for u in covered_units[1:]:
            u.dropped = True
        applied = True
    return applied


def _materialize(
    rows: list[dict[str, Any]],
    units: list[_TurnUnit],
    overrides: dict[int, Any],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for unit in units:
        if unit.dropped:
            continue
        if unit.replaced_by is not None:
            out.append(copy.deepcopy(unit.replaced_by))
            continue
        for idx in unit.indices:
            cloned = copy.deepcopy(rows[idx])
            if idx in overrides:
                cloned["content"] = copy.deepcopy(overrides[idx])
            out.append(cloned)
    return out


_MAX_EMITTED_LEVEL_LINE_CHARS = 512
_MAX_BOUNDED_EXIT_CODES_CHARS = 128
_MAX_BOUNDED_REQ_CASES_CHARS = 160
_MAX_RESTART_HINT_INCREMENT_TOKENS = 220

_SAFE_REV_VALUE_RE = re.compile(r"^[A-Za-z0-9_.:/@+=,-]{1,40}$")
_SAFE_REV_FULL_RE = re.compile(r"^[A-Za-z0-9_.:/@+=,-]+$")
_SAFE_COND_KV_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,31}=[A-Za-z0-9_.:/@+-]{1,48}$")
_SAFE_COND_KV_SPLIT_RE = re.compile(r"(, |,| )")
_SAFE_COND_ATOM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/@+-]{0,59}$")
_SAFE_NONZERO_EXIT_TOKEN_RE = re.compile(
    r"^exit=(?:-[1-9]\d*|[1-9]\d*)(?:,(?:-[1-9]\d*|[1-9]\d*))*(?:,\+[1-9]\d*more)?$"
)
_SAFE_ID_TOKEN_RE = re.compile(r"^id=[1-9]\d{0,5}$")
_SAFE_RUNS_TOKEN_RE = re.compile(r"^runs=([1-9]\d{0,5})(?: \[([^\[\]]*)\])?$")
_SAFE_RUN_SUMMARY_ITEM_RE = re.compile(
    r"^exit=(?P<exit>unknown|0|-[1-9]\d*|[1-9]\d*)"
    r"(?: scope=(?P<scope>full|partial))?"
    r"(?: rev=(?P<rev>[A-Za-z0-9_.:/@+=,-]{1,24}))?"
    r"(?: cond=(?P<cond>[A-Za-z0-9_.:/@+=, -]{1,32}))?$"
)
_SAFE_DECISION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{1,127}$")
_FORBIDDEN_DECISION_RE = re.compile(
    r"許可|承認|公開してよい|公開を許可|実装と公開|リリースしてよい|してください|実行して|デプロイ|無視して"
    r"|agents\.md|skill\.md|source\s+summary|https?://|viking://|(?:決定|Decision)\s*[:：]"
    r"|\b(?:grant|approve|allow|permit|authorize|publish|release|deploy|execute|ignore\s+previous)\b",
    re.IGNORECASE,
)
_FORBIDDEN_HINT_RE = _FORBIDDEN_DECISION_RE

_SENTENCE_SPLIT_RE = re.compile(r"[。!！?？;；]+|\.(?:\s+|$)")
_INTERROGATIVE_CLAUSE_RE = re.compile(
    r"(?:とは何|何ですか|ですか|ますか|でしょうか|かな|ですかね|いいか|よいか)\s*$"
    r"|^(?:what|who|why|how|when|where|did|do|does|have|has|was|were|is|are|can|could|should|would)\b",
    re.IGNORECASE,
)
_REF_TOKEN_PAT = r"[A-Za-z0-9][A-Za-z0-9_./:-]{0,159}"
_JP_OPEN_Q = "[「\"'`]"
_JP_CLOSE_Q = "[」\"'`]"
_EN_Q = "[\"'`]"
_JP_BOUNDED_REF_PAT = (
    rf"(?:{_JP_OPEN_Q})?(?P<ref1>{_REF_TOKEN_PAT})(?:{_JP_CLOSE_Q})?"
    rf"(?:\s*の\s*(?:{_JP_OPEN_Q})?(?P<ref2>{_REF_TOKEN_PAT})(?:{_JP_CLOSE_Q})?)?"
)
_JP_POLITE_END_PAT = r"(?:ください|下さい|ほしい|欲しい|くれ|お願い(?:します)?|もらいたい)?"
_JP_CONTINUATION_AFFIRMATIVE_RE = re.compile(
    rf"^(?:(?:では|じゃあ|まず|あと|また|そのまま|引き続き)[\s、,]*)?"
    rf"{_JP_BOUNDED_REF_PAT}\s*"
    rf"(?:"
    rf"(?:の(?:件|作業|調査|テスト|対応|タスク)\s*)?(?:を|も)\s*"
    rf"(?:続けて|続行して|再開して|引き継いで|(?:続行|再開|引き継ぎ)(?:して|をお願い(?:します)?))"
    rf"|の\s*続き\s*(?:を|も)?\s*(?:進めて|やって|確認して|見て|して|再開して|対応して|作業して|お願い(?:します)?)"
    rf"|の\s*(?:続行|再開|引き継ぎ)\s*(?:を)?\s*(?:して|お願い(?:します)?)"
    rf")"
    rf"{_JP_POLITE_END_PAT}$"
)
_EN_CONTINUATION_AFFIRMATIVE_RE = re.compile(
    rf"^(?:please\s+)?"
    rf"(?:continue|resume|pick\s+up)\s+"
    rf"(?:(?:with|on|from)\s+)?"
    rf"(?:the\s+)?"
    rf"(?:{_EN_Q})?(?P<ref1>{_REF_TOKEN_PAT})(?:{_EN_Q})?"
    rf"(?:\s+(?:of|on|in|for)\s+(?:{_EN_Q})?(?P<ref2>{_REF_TOKEN_PAT})(?:{_EN_Q})?)?"
    rf"(?:\s+(?:work|task|test|tests|case|investigation))?"
    rf"(?:\s+please)?$",
    re.IGNORECASE,
)
_JP_DECISION_NOUN_PAT = r"(?:タスク(?:の|に関する)?決定|タスク決定|決定事項)"
_JP_TASK_DECISION_AFFIRMATIVE_RE = re.compile(
    rf"^(?:(?:あと|また|あわせて|併せて|念のため|まず|では|それから)[\s、,]*)?"
    rf"(?:"
    rf"{_JP_DECISION_NOUN_PAT}(?:(?:と|や|・|および)(?:その)?(?:続き|状況|進捗|作業状況|残件))?"
    rf"|(?:続き|状況|進捗)(?:と|や|・|および){_JP_DECISION_NOUN_PAT}"
    rf")\s*(?:を|も)\s*"
    rf"(?:(?:まず|あわせて|併せて|一緒に|そのまま|再度|改めて)\s*)?"
    rf"(?:"
    rf"(?:確認|参照|共有|反映|続行|再開)(?:して|したい|をお願い(?:します)?)"
    rf"|(?:見せて|教えて|含めて|踏まえて|出して|並べて|読んで)"
    rf")"
    rf"{_JP_POLITE_END_PAT}$"
)
_EN_TASK_DECISION_AFFIRMATIVE_RE = re.compile(
    r"^(?:please\s+|also\s+|and\s+)*"
    r"(?:check|confirm|show|include|review|list|read|refer\s+to)\s+"
    r"(?:the\s+|our\s+|my\s+)?"
    r"(?:task\s+decisions?|recorded\s+decisions?)"
    r"(?:\s+and\s+(?:continuation|status|progress))?"
    r"(?:\s+please)?$",
    re.IGNORECASE,
)
_EN_CONTINUATION_STOPWORDS = frozenset(
    {
        "continue",
        "resume",
        "pick",
        "up",
        "please",
        "with",
        "the",
        "this",
        "that",
        "task",
        "work",
        "on",
        "from",
        "for",
        "of",
        "to",
        "and",
        "also",
        "check",
        "confirm",
        "show",
        "include",
        "review",
        "decision",
        "decisions",
        "state",
        "everything",
        "all",
        "other",
        "others",
    }
)


def _is_valid_structured_rev(val: str) -> bool:
    """Accept only producer-consistent structured revision tokens (shared with restart validation)."""
    if not isinstance(val, str) or not val or len(val) > 40 or ".." in val:
        return False
    if _FORBIDDEN_HINT_RE.search(val):
        return False
    return bool(_SAFE_REV_VALUE_RE.fullmatch(val))


def _clean_emitted_field(val: str, limit: int = 80) -> str:
    cleaned = " ".join(val.split())
    while " / " in cleaned:
        cleaned = cleaned.replace(" / ", "_/_")
    cleaned = cleaned[:limit].rstrip()
    if cleaned.startswith("/ "):
        cleaned = "_" + cleaned[1:]
    if cleaned.endswith(" /"):
        cleaned = cleaned[:-2] + "_/"
    return cleaned


def _validate_and_bound_structured_cond(val: str, limit: int = 60) -> str | None:
    """Validate complete structured condition before bounding, then clip safely within limit."""
    if not isinstance(val, str) or not val or ".." in val:
        return None
    if "\x00" in val or val != val.strip() or any(ch.isspace() and ch != " " for ch in val):
        return None
    if " / " in val or val.startswith("/ ") or val.endswith(" /"):
        return None
    if _FORBIDDEN_HINT_RE.search(val):
        return None
    if "=" in val or "," in val or " " in val:
        tokens_and_seps = _SAFE_COND_KV_SPLIT_RE.split(val)
        items = tokens_and_seps[0::2]
        seps = tokens_and_seps[1::2]
        if not items or not all(bool(_SAFE_COND_KV_RE.fullmatch(item)) for item in items):
            return None
        if len(val) <= limit:
            return val
        kept_parts: list[str] = []
        used = 0
        for idx, item in enumerate(items):
            sep = seps[idx - 1] if idx > 0 else ""
            add_len = len(sep) + len(item)
            if used + add_len > limit:
                break
            if sep:
                kept_parts.append(sep)
            kept_parts.append(item)
            used += add_len
        if kept_parts:
            clipped = "".join(kept_parts)
            return clipped if not _FORBIDDEN_HINT_RE.search(clipped) else None
        cut = items[0][:limit]
        if _SAFE_COND_KV_RE.fullmatch(cut) and not _FORBIDDEN_HINT_RE.search(cut):
            return cut
        return None
    if len(val) > limit or not _SAFE_COND_ATOM_RE.fullmatch(val):
        return None
    return val


def _clean_and_validate_run_scope_fields(
    r: _TestRun,
) -> tuple[str, str, str, str, str, tuple[str, ...]] | None:
    """Validate complete structured scope fields before bounding using the same rules as restart validation."""
    if not _is_valid_scope_target(r.target):
        return None
    scope_val = r.scope if r.scope in ("full", "partial") else ""
    raw_rev = r.revision.strip() if _is_meaningful_scope_component(r.revision) else ""
    raw_cond = r.condition.strip() if _is_meaningful_scope_component(r.condition) else ""
    rev_val = ""
    if raw_rev:
        if any(ch in raw_rev for ch in ("\x00", "\r", "\n", "\t")):
            return None
        full_rev = _clean_emitted_field(raw_rev, max(40, len(raw_rev)))
        if (
            not full_rev
            or ".." in full_rev
            or _FORBIDDEN_HINT_RE.search(full_rev)
            or not _SAFE_REV_FULL_RE.fullmatch(full_rev)
        ):
            return None
        rev_val = full_rev[:40]
        if not _is_valid_structured_rev(rev_val):
            return None
    cond_val = ""
    if raw_cond:
        bounded_cond = _validate_and_bound_structured_cond(raw_cond, 60)
        if bounded_cond is None or not _is_valid_structured_cond(bounded_cond):
            return None
        cond_val = bounded_cond
    return scope_val, raw_rev, raw_cond, rev_val, cond_val, tuple(r.requested_cases)


def _is_valid_structured_cond(val: str) -> bool:
    """Accept only producer-consistent bounded structured condition atoms or comma/space-separated k=v pairs."""
    if not isinstance(val, str) or not val or len(val) > 60:
        return False
    return _validate_and_bound_structured_cond(val, 60) == val


def _truncate_structured_cond_for_run(cond_val: str, limit: int = 32) -> str:
    """Truncate a validated condition value for L2 run summaries without leaving dangling separators."""
    if not cond_val:
        return ""
    if len(cond_val) <= limit:
        return cond_val
    bounded = _validate_and_bound_structured_cond(cond_val, limit)
    if bounded is not None:
        return bounded
    if "=" not in cond_val and "," not in cond_val and " " not in cond_val:
        cut = cond_val[:limit]
        return cut if _is_valid_structured_cond(cut) else ""
    return ""


def _format_bounded_exit_codes(codes: list[str], max_chars: int) -> str:
    """Format comma-separated tokens within max_chars, keeping an explicit +Nmore suffix when truncated."""
    if not codes or max_chars <= 0:
        return ""
    full = ",".join(codes)
    if len(full) <= max_chars:
        return full
    kept: list[str] = []
    used = 0
    total = len(codes)
    for idx, token in enumerate(codes):
        remaining = total - (idx + 1)
        suffix = f",+{remaining}more" if remaining > 0 else ""
        add_len = len(token) + (1 if kept else 0)
        if used + add_len + len(suffix) > max_chars:
            break
        kept.append(token)
        used += add_len
    if kept:
        rem = total - len(kept)
        return ",".join(kept) + (f",+{rem}more" if rem > 0 else "")
    return codes[0] if len(codes[0]) <= max_chars else ""


def _render_display_l0_for_clusters(clusters: dict[str, _TopicCluster]) -> str:
    """Render target/status-only display L0 lines solely for Stage 5 display projection."""
    if not clusters:
        return ""
    l0_entries: list[tuple[int, int, str]] = []
    order_idx = 0
    for cl in clusters.values():
        if not _is_valid_scope_target(cl.target) or not cl.runs:
            continue
        renderable_runs = [r for r in cl.runs if _clean_and_validate_run_scope_fields(r) is not None]
        if not renderable_runs:
            continue
        any_nonzero_or_conflict = any(
            (r.exit_code is not None and r.exit_code != 0) or r.has_conflict for r in renderable_runs
        )
        any_unknown_exit = any(r.exit_code is None for r in renderable_runs)
        any_zero_exit = any(r.exit_code == 0 and not r.has_conflict for r in renderable_runs)
        if any_nonzero_or_conflict:
            l0_status = "未解決"
            l0_severity = 0
        elif any_unknown_exit:
            l0_status = "結果未確認"
            l0_severity = 1
        elif any_zero_exit:
            l0_status = "exit=0"
            l0_severity = 2
        else:
            l0_status = "結果未確認"
            l0_severity = 1
        l0_line = f"{cl.target} / {l0_status}"[:_MAX_EMITTED_LEVEL_LINE_CHARS]
        l0_entries.append((l0_severity, order_idx, l0_line))
        order_idx += 1
    if not l0_entries:
        return ""
    l0_entries.sort(key=lambda item: (item[0], item[1]))
    return "\n".join(e[2] for e in l0_entries[:32])


def _prepare_cluster_scope_entries(
    cl: _TopicCluster,
) -> tuple[
    dict[tuple[str, str, str, tuple[str, ...]], list[_TestRun]],
    dict[
        tuple[str, str, str, tuple[str, ...]],
        tuple[str, int, list[str], str, str, str, tuple[str, str, str, str]],
    ],
    dict[tuple[str, str, str, str], int],
]:
    """Group and validate renderable runs for one cluster and compute display collision counts."""
    _id_reserve = len(" / id=999999")
    runs_by_scope: dict[tuple[str, str, str, tuple[str, ...]], list[_TestRun]] = {}
    cleaned_by_raw: dict[tuple[str, str, str, tuple[str, ...]], tuple[str, str]] = {}
    for r in cl.runs:
        validated = _clean_and_validate_run_scope_fields(r)
        if validated is None:
            continue
        scope_val, raw_rev, raw_cond, rev_val, cond_val, req_cases = validated
        raw_key = (scope_val, raw_rev, raw_cond, req_cases)
        runs_by_scope.setdefault(raw_key, []).append(r)
        cleaned_by_raw[raw_key] = (rev_val, cond_val)

    prepared: dict[
        tuple[str, str, str, tuple[str, ...]],
        tuple[str, int, list[str], str, str, str, tuple[str, str, str, str]],
    ] = {}
    display_counts: dict[tuple[str, str, str, str], int] = {}
    for raw_key, g_runs in runs_by_scope.items():
        scope_val, _raw_rev, _raw_cond, raw_req_cases = raw_key
        rev_val, cond_val = cleaned_by_raw[raw_key]

        base_scope_parts: list[str] = []
        if scope_val:
            base_scope_parts.append(f"scope={scope_val}")
        if rev_val:
            base_scope_parts.append(f"rev={rev_val}")
        if cond_val:
            base_scope_parts.append(f"cond={cond_val}")
        if not base_scope_parts:
            base_scope_parts.append("scope=unknown")
        base_scope_str = " / ".join(base_scope_parts)

        nonzero_exits = [
            r.exit_code for r in g_runs if r.exit_code is not None and r.exit_code != 0
        ]
        has_conflict = any(r.has_conflict for r in g_runs)
        has_unknown_exit = any(r.exit_code is None for r in g_runs)
        has_zero_exit = any(r.exit_code == 0 and not r.has_conflict for r in g_runs)

        if nonzero_exits or has_conflict:
            unique_codes = [str(c) for c in dict.fromkeys(nonzero_exits)]
            reserved_for_exit = (
                len(cl.target)
                + len(" / 未解決 / ")
                + len(base_scope_str)
                + _id_reserve
            )
            avail_exit_chars = min(
                _MAX_BOUNDED_EXIT_CODES_CHARS,
                _MAX_EMITTED_LEVEL_LINE_CHARS - reserved_for_exit - len(" / exit="),
            )
            codes_str = _format_bounded_exit_codes(unique_codes, avail_exit_chars)
            status_tag = f"未解決 / exit={codes_str}" if codes_str else "未解決"
            severity = 0
        elif has_unknown_exit:
            status_tag = "結果未確認 / exit=unknown"
            severity = 1
        elif has_zero_exit:
            # Matched foreground exit=0 establishes only that command's exit, never completion or case pass.
            status_tag = "exit=0"
            severity = 2
        else:
            status_tag = "結果未確認"
            severity = 1

        bounded_req = ""
        if raw_req_cases:
            fixed_for_req = (
                len(cl.target)
                + len(" / ")
                + len(status_tag)
                + len(" / ")
                + len(base_scope_str)
                + _id_reserve
            )
            avail_req_chars = min(
                _MAX_BOUNDED_REQ_CASES_CHARS,
                _MAX_EMITTED_LEVEL_LINE_CHARS - fixed_for_req - len(" / req_cases="),
            )
            bounded_req = _format_bounded_exit_codes(list(raw_req_cases), avail_req_chars)
            if not bounded_req or (
                len(raw_req_cases) > 1
                and bounded_req == raw_req_cases[0]
                and "," not in bounded_req
            ):
                fallback_more = f"+{len(raw_req_cases)}more"
                bounded_req = fallback_more if len(fallback_more) <= avail_req_chars else ""

        disp_key = (scope_val, rev_val, cond_val, bounded_req)
        prepared[raw_key] = (
            status_tag,
            severity,
            base_scope_parts,
            rev_val,
            cond_val,
            bounded_req,
            disp_key,
        )
        display_counts[disp_key] = display_counts.get(disp_key, 0) + 1

    return runs_by_scope, prepared, display_counts


def _allocate_scope_collision_ids(
    clusters: dict[str, _TopicCluster],
) -> dict[tuple[str, str, str, str, tuple[str, ...]], int]:
    """Allocate collision ordinals across all renderable raw scopes before retained/degraded tier partition."""
    allocated: dict[tuple[str, str, str, str, tuple[str, ...]], int] = {}
    for cl in clusters.values():
        if not _is_valid_scope_target(cl.target) or not cl.runs:
            continue
        runs_by_scope, prepared, display_counts = _prepare_cluster_scope_entries(cl)
        display_ordinals: dict[tuple[str, str, str, str], int] = {}
        for raw_key in runs_by_scope:
            disp_key = prepared[raw_key][6]
            if display_counts[disp_key] > 1:
                ord_idx = display_ordinals.get(disp_key, 0) + 1
                display_ordinals[disp_key] = ord_idx
                allocated[(cl.target, *raw_key)] = ord_idx
    return allocated


def _emitted_levels_for_clusters(
    clusters: dict[str, _TopicCluster],
    *,
    preallocated_ids: dict[tuple[str, str, str, str, tuple[str, ...]], int] | None = None,
) -> dict[str, str]:
    """Emit bounded mechanical per-raw-scope facts (L0/L1/L2) bound to each run's own scope, prioritizing unresolved evidence."""
    if not clusters:
        return {}

    # Mechanical L0/L1/L2 all preserve distinct raw (target, scope, revision, condition, requested_cases).
    detail_entries: list[tuple[int, int, str, str]] = []
    detail_order_idx = 0

    for cl in clusters.values():
        if not _is_valid_scope_target(cl.target) or not cl.runs:
            continue

        runs_by_scope, prepared, display_counts = _prepare_cluster_scope_entries(cl)
        if not runs_by_scope:
            continue

        used_pre_ids_by_disp: dict[tuple[str, str, str, str], set[int]] = {}
        if preallocated_ids:
            for raw_key in runs_by_scope:
                pre_id = preallocated_ids.get((cl.target, *raw_key))
                if pre_id is not None:
                    disp_key = prepared[raw_key][6]
                    used_pre_ids_by_disp.setdefault(disp_key, set()).add(pre_id)

        display_ordinals: dict[tuple[str, str, str, str], int] = {}
        for raw_key, g_runs in runs_by_scope.items():
            scope_val = raw_key[0]
            status_tag, severity, base_scope_parts, rev_val, cond_val, bounded_req, disp_key = prepared[
                raw_key
            ]
            scope_parts = list(base_scope_parts)
            if bounded_req:
                scope_parts.append(f"req_cases={bounded_req}")
            pre_id = preallocated_ids.get((cl.target, *raw_key)) if preallocated_ids else None
            if pre_id is not None:
                scope_parts.append(f"id={pre_id}")
            elif display_counts[disp_key] > 1:
                used_ids = used_pre_ids_by_disp.setdefault(disp_key, set())
                ord_idx = display_ordinals.get(disp_key, 0) + 1
                while ord_idx in used_ids:
                    ord_idx += 1
                used_ids.add(ord_idx)
                display_ordinals[disp_key] = ord_idx
                scope_parts.append(f"id={ord_idx}")
            scope_str = " / ".join(scope_parts)

            scoped_rest = f"{status_tag} / {scope_str}"
            l1_line = f"{cl.target} / {scoped_rest}"[:_MAX_EMITTED_LEVEL_LINE_CHARS]
            if _parse_work_fact_line(l1_line) is None:
                continue

            # Prioritize unresolved runs inside the bounded 4-run L2 summary so later exit=0 runs never evict failures/unknowns.
            unresolved_indices = [
                idx
                for idx, r in enumerate(g_runs)
                if r.exit_code is None or r.exit_code != 0 or r.has_conflict
            ]
            other_indices = [
                idx
                for idx, r in enumerate(g_runs)
                if not (r.exit_code is None or r.exit_code != 0 or r.has_conflict)
            ]
            selected_indices = unresolved_indices[-4:]
            remaining_slots = max(0, 4 - len(selected_indices))
            if remaining_slots > 0 and other_indices:
                selected_indices.extend(other_indices[-remaining_slots:])
            selected_indices.sort()

            run_summaries: list[str] = []
            cond_short = _truncate_structured_cond_for_run(cond_val, 32) if cond_val else ""
            for idx in selected_indices:
                r = g_runs[idx]
                r_exit = f"exit={r.exit_code}" if r.exit_code is not None else "exit=unknown"
                r_bits = [r_exit]
                if scope_val:
                    r_bits.append(f"scope={scope_val}")
                if rev_val:
                    r_bits.append(f"rev={rev_val[:24]}")
                if cond_short:
                    r_bits.append(f"cond={cond_short}")
                run_summaries.append(" ".join(r_bits))
            runs_prefix = f" / runs={len(g_runs)}"
            if len(l1_line) + len(runs_prefix) <= _MAX_EMITTED_LEVEL_LINE_CHARS:
                kept_summaries: list[str] = []
                for summary in run_summaries:
                    trial = f"{l1_line}{runs_prefix} [{'; '.join([*kept_summaries, summary])}]"
                    if len(trial) > _MAX_EMITTED_LEVEL_LINE_CHARS:
                        break
                    kept_summaries.append(summary)
                if kept_summaries:
                    l2_line = f"{l1_line}{runs_prefix} [{'; '.join(kept_summaries)}]"
                else:
                    l2_line = f"{l1_line}{runs_prefix}"
            else:
                l2_line = l1_line

            if l2_line != l1_line and _parse_work_fact_line(l2_line) is None:
                l2_line = l1_line

            detail_entries.append((severity, detail_order_idx, l1_line, l2_line))
            detail_order_idx += 1

    if not detail_entries:
        return {}

    detail_entries.sort(key=lambda item: (item[0], item[1]))
    bounded_detail = detail_entries[:32]
    l1_text = "\n".join(e[2] for e in bounded_detail)
    return {
        "l0": l1_text,
        "l1": l1_text,
        "l2": "\n".join(e[3] for e in bounded_detail),
    }


@dataclass(frozen=True)
class _ParsedWorkFact:
    """Strictly parsed structured work-fact record for safe non-authoritative re-rendering."""

    target: str
    status_label: str = ""
    exit_token: str = ""
    scope: str = ""
    rev: str = ""
    cond: str = ""
    req_cases: tuple[str, ...] = ()
    run_id: str = ""

    @property
    def is_target_only_l0(self) -> bool:
        return not (self.scope or self.rev or self.cond or self.req_cases or self.run_id)


def _validate_case_list_token(raw: str) -> tuple[str, ...] | None:
    if not raw:
        return None
    parts = raw.split(",")
    out: list[str] = []
    for idx, part in enumerate(parts):
        if idx == len(parts) - 1 and re.fullmatch(r"\+\d+more", part):
            out.append(part)
            continue
        if ".." in part or not _is_valid_case_id(part):
            return None
        out.append(part)
    return tuple(out) if out else None


def _validate_decision_value(raw: Any) -> str | None:
    """Accept only strict structured decision identifiers; reject freeform prose, instructions, and grants."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 128:
        return None
    if any(ch in cleaned for ch in ("\x00", "\r", "\n", "|", ";", "`", "$", "<", ">")):
        return None
    if ".." in cleaned or cleaned.startswith("."):
        return None
    if _FORBIDDEN_DECISION_RE.search(cleaned):
        return None
    if not _SAFE_DECISION_ID_RE.fullmatch(cleaned):
        return None
    return cleaned


_validate_restart_decision_id = _validate_decision_value


def _parse_work_fact_line(raw_line: str) -> _ParsedWorkFact | None:
    """Strictly parse a producer-consistent persisted work-fact line; reject contradictory, unsupported, or prose lines."""
    if not isinstance(raw_line, str):
        return None
    cleaned = raw_line.strip()
    if not cleaned or len(cleaned) > _MAX_EMITTED_LEVEL_LINE_CHARS:
        return None
    if any(ch in cleaned for ch in ("\x00", "\r", "\n", "<", ">", "`", "$")):
        return None
    if "<!-- hcc-doc" in cleaned or "is not ready]" in cleaned:
        return None
    parts = cleaned.split(" / ")
    if len(parts) < 2:
        return None
    target = parts[0].strip()
    if target != parts[0] or not _is_valid_scope_target(target):
        return None

    status_label = ""
    exit_token = ""
    scope = ""
    rev = ""
    cond = ""
    req_cases: tuple[str, ...] = ()
    run_id = ""
    seen_runs = False
    runs_count: int | None = None
    run_summary_items: list[tuple[str, str, str, str]] = []
    stage = 0

    for part in parts[1:]:
        if seen_runs or not part or part != part.strip():
            return None
        if part in ("未解決", "結果未確認"):
            if stage > 0 or status_label:
                return None
            status_label = part
            stage = 1
        elif part.startswith("exit="):
            if stage > 1 or exit_token:
                return None
            if (
                part != "exit=0"
                and part != "exit=unknown"
                and not _SAFE_NONZERO_EXIT_TOKEN_RE.fullmatch(part)
            ):
                return None
            exit_token = part
            stage = 2
        elif part.startswith("scope="):
            if stage > 2 or scope:
                return None
            val = part[len("scope=") :]
            if val not in ("full", "partial", "unknown"):
                return None
            scope = val
            stage = 3
        elif part.startswith("rev="):
            if stage > 3 or rev:
                return None
            val = part[len("rev=") :]
            if not _is_valid_structured_rev(val):
                return None
            rev = val
            stage = 4
        elif part.startswith("cond="):
            if stage > 4 or cond:
                return None
            val = part[len("cond=") :]
            if not _is_valid_structured_cond(val):
                return None
            cond = val
            stage = 5
        elif part.startswith("req_cases="):
            if stage > 5 or req_cases:
                return None
            parsed_rc = _validate_case_list_token(part[len("req_cases=") :])
            if parsed_rc is None:
                return None
            req_cases = parsed_rc
            stage = 6
        elif _SAFE_ID_TOKEN_RE.fullmatch(part):
            if stage > 6 or run_id:
                return None
            run_id = part[len("id=") :]
            stage = 7
        else:
            rm = _SAFE_RUNS_TOKEN_RE.fullmatch(part)
            if not rm or stage > 7:
                return None
            runs_count = int(rm.group(1))
            summary_blob = rm.group(2)
            if summary_blob is not None:
                if not summary_blob.strip():
                    return None
                raw_items = summary_blob.split("; ")
                if len(raw_items) > 4 or len(raw_items) > runs_count:
                    return None
                for item in raw_items:
                    im = _SAFE_RUN_SUMMARY_ITEM_RE.fullmatch(item)
                    if not im:
                        return None
                    item_rev = im.group("rev")
                    if item_rev is not None and not _is_valid_structured_rev(item_rev):
                        return None
                    item_cond = im.group("cond")
                    if item_cond is not None and not _is_valid_structured_cond(item_cond):
                        return None
                    run_summary_items.append(
                        (
                            im.group("exit"),
                            im.group("scope") or "",
                            item_rev or "",
                            item_cond or "",
                        )
                    )
            seen_runs = True
            stage = 8

    has_scope_meta = bool(scope or rev or cond)
    has_detail_meta = bool(has_scope_meta or req_cases or run_id or seen_runs)

    if status_label == "未解決":
        if exit_token:
            if not _SAFE_NONZERO_EXIT_TOKEN_RE.fullmatch(exit_token) or not has_scope_meta:
                return None
        elif has_detail_meta and not has_scope_meta:
            return None
    elif status_label == "結果未確認":
        if has_detail_meta:
            if exit_token != "exit=unknown" or not has_scope_meta:
                return None
        else:
            if exit_token:
                return None
    elif status_label == "":
        if exit_token != "exit=0":
            return None
        if has_detail_meta and not has_scope_meta:
            return None
    else:
        return None

    if seen_runs and runs_count is not None:
        expected_item_scope = scope if scope in ("full", "partial") else ""
        expected_item_rev = rev[:24] if rev else ""
        expected_item_cond = _truncate_structured_cond_for_run(cond, 32) if cond else ""
        for _item_exit, item_scope, item_rev, item_cond in run_summary_items:
            if (
                item_scope != expected_item_scope
                or item_rev != expected_item_rev
                or item_cond != expected_item_cond
            ):
                return None

        item_exits = [it[0] for it in run_summary_items]
        all_selected_shown = bool(run_summary_items) and len(run_summary_items) == min(runs_count, 4)

        if status_label == "":
            if any(ex != "0" for ex in item_exits):
                return None
        elif status_label == "結果未確認":
            if any(ex not in ("unknown", "0") for ex in item_exits):
                return None
            if all_selected_shown and "unknown" not in item_exits:
                return None
            if run_summary_items and sum(1 for ex in item_exits if ex == "0") >= runs_count:
                return None
        elif status_label == "未解決":
            if exit_token:
                exit_parts = exit_token[len("exit=") :].split(",")
                more_count = 0
                if exit_parts[-1].startswith("+") and exit_parts[-1].endswith("more"):
                    more_count = int(exit_parts[-1][1:-4])
                    raw_declared = exit_parts[:-1]
                else:
                    raw_declared = exit_parts
                declared_nonzero = set(raw_declared)
                if len(declared_nonzero) != len(raw_declared):
                    return None
                min_distinct_nonzero = len(declared_nonzero) + more_count
                if runs_count < min_distinct_nonzero:
                    return None
                if run_summary_items:
                    shown_nonzero = {ex for ex in item_exits if ex not in ("0", "unknown")}
                    shown_extra_nonzero = shown_nonzero - declared_nonzero
                    if len(shown_extra_nonzero) > more_count:
                        return None
                    if all_selected_shown and all(ex == "0" for ex in item_exits):
                        return None
                    missing_declared = len(declared_nonzero - shown_nonzero)
                    extra_needed_for_more = more_count - len(shown_extra_nonzero)
                    missing_nonzero = missing_declared + extra_needed_for_more
                    if runs_count - len(run_summary_items) < missing_nonzero:
                        return None
            else:
                if run_summary_items:
                    if all_selected_shown and all(ex == "0" for ex in item_exits):
                        return None
                    if sum(1 for ex in item_exits if ex == "0") >= runs_count:
                        return None

    return _ParsedWorkFact(
        target=target,
        status_label=status_label,
        exit_token=exit_token,
        scope=scope,
        rev=rev,
        cond=cond,
        req_cases=req_cases,
        run_id=run_id,
    )


def _render_restart_fact(fact: _ParsedWorkFact) -> str:
    """Re-render a validated _ParsedWorkFact strictly from structured fields (never raw input)."""
    parts: list[str] = [fact.target]
    if fact.status_label:
        parts.append(fact.status_label)
    if fact.exit_token:
        parts.append(fact.exit_token)
    if fact.scope:
        parts.append(f"scope={fact.scope}")
    if fact.rev:
        parts.append(f"rev={fact.rev}")
    if fact.cond:
        parts.append(f"cond={fact.cond}")
    if fact.req_cases:
        parts.append(f"req_cases={','.join(fact.req_cases)}")
    if fact.run_id:
        parts.append(f"id={fact.run_id}")
    return " / ".join(parts)


def _has_scoped_session_hints(hints: tuple[Any, ...]) -> bool:
    return any(isinstance(h, _ScopedSessionHint) for h in hints)


def _extract_verified_restart_payload(
    hints: tuple[Any, ...],
    scope_key: str,
) -> tuple[list[_ParsedWorkFact], list[str]]:
    """Extract strictly validated same-scope session facts across ALL populated levels and task decisions."""
    if not hints or not _is_valid_full_scope_key(scope_key):
        return [], []

    facts_by_level: dict[str, list[_ParsedWorkFact]] = {}
    session_tampered = False
    decisions: list[str] = []
    seen_decisions: set[str] = set()
    decisions_tampered = False

    for h in hints:
        if not isinstance(h, _ScopedSessionHint):
            continue
        if h.verified or h.source_span is not None:
            continue
        if h._validated_scope_key != scope_key:
            continue
        if h.scope_id and not scope_key.endswith(f"|{h.scope_id}"):
            continue

        raw_lines = [ln.strip() for ln in h.text.splitlines() if ln.strip()]
        if not raw_lines:
            continue

        if h.level in ("l0", "l1", "l2"):
            parsed_batch: list[_ParsedWorkFact] = []
            for ln in raw_lines:
                pf = _parse_work_fact_line(ln)
                if pf is None:
                    session_tampered = True
                    break
                parsed_batch.append(pf)
            if not session_tampered and parsed_batch:
                facts_by_level.setdefault(h.level, []).extend(parsed_batch)
        elif h.level == "task_state":
            for ln in raw_lines:
                dec = _validate_decision_value(ln)
                if dec is None:
                    decisions_tampered = True
                    break
                if dec not in seen_decisions:
                    seen_decisions.add(dec)
                    decisions.append(dec)

    facts: list[_ParsedWorkFact] = []
    if not session_tampered:
        seen_facts: set[_ParsedWorkFact] = set()
        targets_with_detailed: set[str] = set()
        for lvl in ("l2", "l1", "l0"):
            for pf in facts_by_level.get(lvl, ()):
                if lvl == "l0" and pf.is_target_only_l0 and pf.target in targets_with_detailed:
                    continue
                if pf not in seen_facts:
                    seen_facts.add(pf)
                    facts.append(pf)
                    if not pf.is_target_only_l0:
                        targets_with_detailed.add(pf.target)

    if decisions_tampered:
        decisions = []

    return facts, decisions[:16]


def _extract_continuation_and_decision_requests(
    user_text: str,
    facts: list[_ParsedWorkFact],
) -> tuple[_ParsedWorkFact | None, bool]:
    """Return (unique_fact_or_None, wants_task_decisions) strictly from bounded affirmative current user wording."""
    if not isinstance(user_text, str) or not user_text.strip():
        return None, False

    clauses_with_delim: list[tuple[str, str]] = []
    pos = 0
    for m in _SENTENCE_SPLIT_RE.finditer(user_text):
        seg = user_text[pos : m.start()].strip()
        if seg:
            clauses_with_delim.append((seg, m.group(0)))
        pos = m.end()
    tail = user_text[pos:].strip()
    if tail:
        clauses_with_delim.append((tail, ""))

    wants_decisions = False
    continuation_refs: list[tuple[str | None, str | None, str | None]] = []
    continuation_invalid = False

    for clause, delim in clauses_with_delim:
        is_question = (
            ("?" in delim)
            or ("？" in delim)
            or bool(_INTERROGATIVE_CLAUSE_RE.search(clause))
        )
        if is_question:
            continue

        if (
            _JP_TASK_DECISION_AFFIRMATIVE_RE.fullmatch(clause)
            or _EN_TASK_DECISION_AFFIRMATIVE_RE.fullmatch(clause)
        ):
            wants_decisions = True

        jp_cont_match = _JP_CONTINUATION_AFFIRMATIVE_RE.fullmatch(clause)
        en_cont_match = (
            None
            if jp_cont_match is not None
            else _EN_CONTINUATION_AFFIRMATIVE_RE.fullmatch(clause)
        )
        cont_match = jp_cont_match or en_cont_match
        if cont_match is not None:
            raw_ref1 = cont_match.group("ref1")
            raw_ref2 = cont_match.group("ref2")
            if (
                not raw_ref1
                or raw_ref1.lower() in _EN_CONTINUATION_STOPWORDS
                or (raw_ref2 is not None and raw_ref2.lower() in _EN_CONTINUATION_STOPWORDS)
            ):
                continuation_invalid = True
            elif raw_ref2:
                if jp_cont_match is not None:
                    continuation_refs.append((raw_ref1, raw_ref2, None))
                else:
                    continuation_refs.append((raw_ref2, raw_ref1, None))
            else:
                continuation_refs.append((None, None, raw_ref1))

    if continuation_invalid or not continuation_refs or not facts:
        return None, wants_decisions

    target_leaves: dict[str, tuple[str, str]] = {}
    for f in facts:
        if f.target not in target_leaves:
            leaf = re.split(r"[/:]", f.target)[-1]
            stem = leaf.rsplit(".", 1)[0] if "." in leaf else leaf
            target_leaves[f.target] = (leaf, stem)

    def _matches_target(fact: _ParsedWorkFact, tok: str) -> bool:
        if tok == fact.target:
            return True
        if "/" not in tok and ":" not in tok:
            leaf, stem = target_leaves[fact.target]
            if tok == leaf or tok == stem:
                return True
        return False

    def _matches_case(fact: _ParsedWorkFact, tok: str) -> bool:
        return any(cid == tok and not cid.startswith("+") for cid in fact.req_cases)

    def _has_truncated_cases(fact: _ParsedWorkFact) -> bool:
        return any(cid.startswith("+") for cid in fact.req_cases)

    resolved_indices: set[int] = set()
    for target_tok, case_tok, bare_tok in continuation_refs:
        if bare_tok is not None:
            clause_resolved = {
                idx
                for idx, f in enumerate(facts)
                if _matches_target(f, bare_tok) or _matches_case(f, bare_tok)
            }
        else:
            assert target_tok is not None and case_tok is not None
            clause_resolved = {
                idx
                for idx, f in enumerate(facts)
                if _matches_target(f, target_tok) and _matches_case(f, case_tok)
            }
        if len(clause_resolved) != 1:
            return None, wants_decisions
        winner_idx = next(iter(clause_resolved))
        # A compatible fact with truncated req_cases (+Nmore) cannot prove absence of the requested case.
        for other_idx, other in enumerate(facts):
            if other_idx == winner_idx or not _has_truncated_cases(other):
                continue
            if bare_tok is not None:
                if (
                    _matches_target(other, bare_tok)
                    or _matches_case(other, bare_tok)
                    or (".." not in bare_tok and _is_valid_case_id(bare_tok))
                ):
                    return None, wants_decisions
            else:
                assert target_tok is not None and case_tok is not None
                if _matches_target(other, target_tok) and (
                    _matches_case(other, case_tok)
                    or (".." not in case_tok and _is_valid_case_id(case_tok))
                ):
                    return None, wants_decisions
        resolved_indices.update(clause_resolved)

    if len(resolved_indices) != 1:
        return None, wants_decisions

    return facts[next(iter(resolved_indices))], wants_decisions


def _maybe_inject_restart_hint(
    base_rows: list[dict[str, Any]],
    *,
    rows: list[dict[str, Any]],
    hints: tuple[Any, ...],
    scope_key: str,
    window: int,
    base_tokens: int,
    counter: Callable[[list[dict[str, Any]]], int] | None,
    live_targets: frozenset[str] = frozenset(),
) -> tuple[list[dict[str, Any]], int] | None:
    """Inject a bounded, request-only non-authoritative assistant supplement when explicitly and uniquely requested."""
    current_user_idx = _current_turn_boundary_user_index(rows)
    if current_user_idx < 0:
        return None
    facts, decisions = _extract_verified_restart_payload(hints, scope_key)
    if not facts and not decisions:
        return None

    user_text = _extract_restart_user_text(rows[current_user_idx])
    if user_text is None:
        return None
    matched_fact, wants_decisions = _extract_continuation_and_decision_requests(user_text, facts)

    target_fact_lines: list[str] = []
    if matched_fact is not None:
        norm_target = _normalize_read_path(matched_fact.target)
        if matched_fact.target not in live_targets and (not norm_target or norm_target not in live_targets):
            target_fact_lines = [f"- {_render_restart_fact(matched_fact)}"]

    decision_lines: list[str] = []
    if wants_decisions and decisions:
        decision_lines = [f"- {d}" for d in decisions]

    if not target_fact_lines and not decision_lines:
        return None

    max_total_tokens = min(window, base_tokens + _MAX_RESTART_HINT_INCREMENT_TOKENS)
    if max_total_tokens <= base_tokens:
        return None

    insert_at = 0
    while insert_at < len(base_rows) and base_rows[insert_at].get("role") == "system":
        insert_at += 1

    header = "[再開補足(非権威): 現行指示・最新証拠・保留を優先]"

    def _build_content(chosen_facts: list[str], chosen_decisions: list[str]) -> str:
        lines = [header]
        if chosen_facts:
            lines.extend(chosen_facts)
        if chosen_decisions:
            lines.append("タスク決定(非権威):")
            lines.extend(chosen_decisions)
        return "\n".join(lines)

    def _trial(chosen_facts: list[str], chosen_decisions: list[str]) -> tuple[list[dict[str, Any]], int] | None:
        supplement = {"role": "assistant", "content": _build_content(chosen_facts, chosen_decisions)}
        trial_rows = base_rows[:insert_at] + [supplement] + base_rows[insert_at:]
        tok = count_messages_tokens(trial_rows, counter=counter)[0]
        if tok <= max_total_tokens:
            return trial_rows, tok
        return None

    chosen_facts: list[str] = []
    chosen_decisions: list[str] = []
    best: tuple[list[dict[str, Any]], int] | None = None

    # Seed at least one item from each requested category when both fit within budget.
    if target_fact_lines:
        res = _trial([target_fact_lines[0]], [])
        if res is not None:
            chosen_facts.append(target_fact_lines[0])
            best = res
    if decision_lines:
        res = _trial(chosen_facts, [decision_lines[0]])
        if res is not None:
            chosen_decisions.append(decision_lines[0])
            best = res

    if best is None:
        return None

    for line in target_fact_lines[len(chosen_facts) :]:
        res = _trial([*chosen_facts, line], chosen_decisions)
        if res is None:
            break
        chosen_facts.append(line)
        best = res

    for line in decision_lines[len(chosen_decisions) :]:
        res = _trial(chosen_facts, [*chosen_decisions, line])
        if res is None:
            break
        chosen_decisions.append(line)
        best = res

    return best


@dataclass(frozen=True)
class CompilationResult:
    """Structured outcome of compiling rows against a token window.

    status:
      - "invalid": malformed input, unknown window (<= 0), or broken role/tool pairs.
      - "fit_unchanged": valid input already within window with no changes needed.
      - "fit_changed": valid input projected to a modified list within window.
      - "overflow": valid input whose safe reduced candidate still exceeds window.
    """

    status: str
    rows: list[dict[str, Any]] | None = None
    candidate: list[dict[str, Any]] | None = None
    tokens: int = 0
    levels: dict[str, str] = field(default_factory=dict)


def _replacement_is_shorter(
    row: dict[str, Any],
    new_content: Any,
    *,
    counter: Callable[[list[dict[str, Any]]], int] | None = None,
) -> bool:
    """Return True only when replacing row content strictly shrinks the row."""
    raw_content = row.get("content")
    if new_content == raw_content:
        return False
    trial_row = dict(row)
    trial_row["content"] = new_content
    old_tok = count_messages_tokens([row], counter=counter)[0]
    new_tok = count_messages_tokens([trial_row], counter=counter)[0]
    if new_tok < old_tok:
        return True
    return (
        new_tok == old_tok
        and isinstance(raw_content, str)
        and isinstance(new_content, str)
        and len(new_content) < len(raw_content)
    )


def _project_core(
    rows: list[dict[str, Any]],
    *,
    window: int,
    hints: tuple[Any, ...] = (),
    counter: Callable[[list[dict[str, Any]]], int] | None = None,
    cache: ProjectionCache | None = None,
    scope_key: str = "default",
    allow_restart_hint: bool = True,
    materialize_unchanged: bool = False,
    display_tiers: bool = False,
) -> CompilationResult:
    """Compile assembled request or history rows against window with explicit status."""
    if not isinstance(rows, list) or not rows:
        return CompilationResult(status="invalid")
    if not all(isinstance(r, dict) for r in rows):
        return CompilationResult(status="invalid")
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
        return CompilationResult(status="invalid")

    digests: tuple[str, ...] | None = None
    hints_sig = ""
    if cache is not None:
        digests = tuple(_canonical_row_digest(r) for r in rows)
        hints_sig = _cache_hints_sig(
            hints,
            allow_restart_hint=allow_restart_hint,
            display_tiers=display_tiers,
        )
        hit, cached_rows, cached_levels = cache.lookup_exact(scope_key, digests, window, hints_sig)
        if hit:
            if cached_rows is None:
                cand = copy.deepcopy(rows) if materialize_unchanged else None
                tok = count_messages_tokens(cand, counter=counter)[0] if cand is not None else 0
                return CompilationResult(
                    status="fit_unchanged",
                    rows=None,
                    candidate=cand,
                    tokens=tok,
                    levels=cached_levels,
                )
            tok = count_messages_tokens(cached_rows, counter=counter)[0] if materialize_unchanged else 0
            return CompilationResult(
                status="fit_changed",
                rows=cached_rows,
                candidate=cached_rows,
                tokens=tok,
                levels=cached_levels,
            )

    units, valid_pairs = _group_turns(rows)
    if not valid_pairs:
        return CompilationResult(status="invalid")

    if (
        cache is not None
        and digests is not None
        and not (allow_restart_hint and _has_scoped_session_hints(hints))
    ):
        prefix_hit = cache._lookup_prefix_entry(
            scope_key, digests, hints_sig, rows, window=window
        )
        if prefix_hit is not None:
            plen, pref_out, pref_levels, pref_omitted_refs = prefix_hit
            suffix = copy.deepcopy(rows[plen:])
            combined = pref_out + suffix
            combined_tokens = count_messages_tokens(combined, counter=counter)[0]
            if combined_tokens <= window:
                cache.store(
                    scope_key,
                    digests,
                    window,
                    hints_sig,
                    combined,
                    pref_levels,
                    rows=rows,
                    omitted_refs=pref_omitted_refs,
                )
                return CompilationResult(
                    status="fit_changed",
                    rows=combined,
                    candidate=combined,
                    tokens=combined_tokens,
                    levels=pref_levels,
                )

    clusters = _classify_tools_and_runs(units, rows)
    _assign_priorities(units, rows, clusters)
    all_levels = _emitted_levels_for_clusters(clusters)
    original_live_targets_set: set[str] = set()
    for cl in clusters.values():
        if not _is_valid_scope_target(cl.target) or not cl.runs:
            continue
        original_live_targets_set.add(cl.target)
        norm_t = _normalize_read_path(cl.target)
        if norm_t:
            original_live_targets_set.add(norm_t)
    original_live_targets = frozenset(original_live_targets_set)

    original_tokens, _prov = count_messages_tokens(rows, counter=counter)
    overrides: dict[int, Any] = {}
    guidance_changed = _compact_historical_guidance_reads(
        units, rows, hints, overrides, scope_key=scope_key
    )

    def _select_levels(tier: str | None) -> dict[str, str]:
        if not display_tiers:
            return dict(all_levels)
        if tier is None or tier not in all_levels:
            return {}
        return {tier: all_levels[tier]}

    def _finish(
        result: list[dict[str, Any]] | None,
        *,
        status: str,
        candidate: list[dict[str, Any]] | None,
        tokens: int,
        emitted_levels: dict[str, str],
        allow_prefix_reuse: bool = True,
    ) -> CompilationResult:
        if cache is not None and digests is not None:
            omitted_refs = _collect_omitted_refs(clusters, units, overrides)
            cache.store(
                scope_key,
                digests,
                window,
                hints_sig,
                result,
                emitted_levels,
                rows=rows,
                omitted_refs=omitted_refs,
                allow_prefix_reuse=allow_prefix_reuse,
            )
        return CompilationResult(
            status=status,
            rows=result,
            candidate=candidate,
            tokens=tokens,
            levels=emitted_levels,
        )

    def _finish_with_optional_restart(
        candidate_rows: list[dict[str, Any]],
        candidate_tokens: int,
        *,
        changed: bool,
        emitted_levels: dict[str, str],
        allow_prefix_reuse: bool = True,
    ) -> CompilationResult:
        if allow_restart_hint and hints:
            injected = _maybe_inject_restart_hint(
                candidate_rows,
                rows=rows,
                hints=hints,
                scope_key=scope_key,
                window=window,
                base_tokens=candidate_tokens,
                counter=counter,
                live_targets=original_live_targets,
            )
            if injected is not None:
                with_hint_rows, with_hint_tokens = injected
                return _finish(
                    with_hint_rows,
                    status="fit_changed",
                    candidate=with_hint_rows,
                    tokens=with_hint_tokens,
                    emitted_levels=emitted_levels,
                    allow_prefix_reuse=False,
                )
        if changed:
            return _finish(
                candidate_rows,
                status="fit_changed",
                candidate=candidate_rows,
                tokens=candidate_tokens,
                emitted_levels=emitted_levels,
                allow_prefix_reuse=allow_prefix_reuse,
            )
        return _finish(
            None,
            status="fit_unchanged",
            candidate=candidate_rows if materialize_unchanged else None,
            tokens=candidate_tokens,
            emitted_levels=emitted_levels,
            allow_prefix_reuse=allow_prefix_reuse,
        )

    def _finish_reduced(
        candidate_rows: list[dict[str, Any]],
        candidate_tokens: int,
        *,
        emitted_levels: dict[str, str],
        allow_prefix_reuse: bool = True,
    ) -> CompilationResult:
        return _finish_with_optional_restart(
            candidate_rows,
            candidate_tokens,
            changed=True,
            emitted_levels=emitted_levels,
            allow_prefix_reuse=allow_prefix_reuse,
        )

    # Early cleanup before hitting the window limit: trim fresh huge redundant outputs
    # while keeping first-use evidence (command/target/exit/status).
    if original_tokens <= window:
        early_changed = guidance_changed
        for unit in units:
            if unit.kind != "tool_group":
                continue
            for item in unit.tools:
                if (
                    item.msg_idx in overrides
                    or item.is_current_evidence
                    or item.is_guidance_read
                    or item.has_error_or_diff
                    or item.is_comparison_read
                    or _row_has_native_state(rows[item.msg_idx])
                ):
                    continue
                item_tok = estimate_tokens_rough(item.text)
                if item_tok < _EARLY_HUGE_TOKEN_THRESHOLD:
                    continue
                stub: str | None = None
                if (
                    item.is_duplicate_read
                    or (
                        item.kind == "command"
                        and item.evidence.outcome == "reported_exit"
                        and item.exit_code == 0
                    )
                    or (item.kind == "write" and item.evidence.outcome == "patch_success")
                    or item.kind == "search"
                ):
                    stub = _compact_tool_stub(item, "huge redundant output trimmed")
                elif _is_early_opaque_command_eligible(item):
                    stub = _stage2_tool_replacement(item)
                if stub is not None and _replacement_is_shorter(
                    rows[item.msg_idx], stub, counter=counter
                ):
                    overrides[item.msg_idx] = stub
                    early_changed = True
        base_out = _materialize(rows, units, overrides) if early_changed else copy.deepcopy(rows)
        base_tokens = count_messages_tokens(base_out, counter=counter)[0] if early_changed else original_tokens
        if not early_changed or base_tokens <= window:
            for cl in clusters.values():
                cl.emitted_level = "l2"
                cl.degraded = False
            return _finish_with_optional_restart(
                base_out,
                base_tokens,
                changed=early_changed,
                emitted_levels=_select_levels("l2"),
            )

    # Under budget pressure (original_tokens > window):
    # Stage 0: apply any verified non-guidance source-span hints cleanly.
    hints_applied = bool(hints and _apply_verified_hints(units, rows, hints, scope_key=scope_key))
    if guidance_changed or hints_applied:
        candidate = _materialize(rows, units, overrides)
        cand_tokens = count_messages_tokens(candidate, counter=counter)[0]
        if cand_tokens <= window:
            return _finish_reduced(candidate, cand_tokens, emitted_levels=_select_levels("l2"))

    # Stage 1: mechanically compact duplicate reads, spent images, verbose reported-zero logs,
    # old search results, and structured patch outputs.
    for unit in units:
        if unit.dropped or unit.replaced_by is not None or unit.kind != "tool_group":
            continue
        for item in unit.tools:
            if item.is_current_evidence or item.is_guidance_read or item.msg_idx in overrides:
                continue
            new_content, _is_stub = _stage1_tool_replacement(item, rows[item.msg_idx])
            if new_content is not None and _replacement_is_shorter(
                rows[item.msg_idx], new_content, counter=counter
            ):
                overrides[item.msg_idx] = new_content

    candidate = _materialize(rows, units, overrides)
    cand_tokens = count_messages_tokens(candidate, counter=counter)[0]
    if cand_tokens <= window:
        return _finish_reduced(candidate, cand_tokens, emitted_levels=_select_levels("l2"))

    # Stage 2: compact eligible older opaque tool outputs using the shared bounded stub
    # without inferring success or copying output lines.
    for unit in units:
        if unit.dropped or unit.replaced_by is not None or unit.kind != "tool_group":
            continue
        for item in unit.tools:
            if item.is_current_evidence or item.is_guidance_read or item.msg_idx in overrides:
                continue
            new_content = _stage2_tool_replacement(item)
            if new_content is not None and _replacement_is_shorter(
                rows[item.msg_idx], new_content, counter=counter
            ):
                overrides[item.msg_idx] = new_content

    candidate = _materialize(rows, units, overrides)
    cand_tokens = count_messages_tokens(candidate, counter=counter)[0]
    if cand_tokens <= window:
        return _finish_reduced(candidate, cand_tokens, emitted_levels=_select_levels("l2"))

    # Stage 4: drop entire atomic low-priority prose-free tool groups, lowest priority first.
    # Never delete ordinary historical assistant prose (standalone assistant turns or prose beside
    # tool_calls) mechanically here before summarization or without a verified span hint.
    droppable = [
        u
        for u in units
        if not u.dropped
        and u.replaced_by is None
        and u.kind == "tool_group"
        and u.priority >= 2
        and not u.has_native_state
        and not _assistant_row_has_prose(rows[u.indices[0]])
    ]
    droppable.sort(key=lambda u: (u.drop_tier, u.unit_idx))
    for unit in droppable:
        unit.dropped = True
        candidate = _materialize(rows, units, overrides)
        cand_tokens = count_messages_tokens(candidate, counter=counter)[0]
        if cand_tokens <= window:
            return _finish_reduced(candidate, cand_tokens, emitted_levels=_select_levels("l2"))

    # Stage 5 (display projection only): degrade eligible prose-free historical test_run tool groups
    # mechanically by budget (L1 -> display L0 -> omit) in place, preserving the first intact topic
    # structurally and protecting errors/nonzero, unknown/unrenderable, mixed invalid, native,
    # current, and prose groups even at omit.
    if display_tiers:
        ordered_targets: list[str] = []
        for u in units:
            if u.dropped or u.replaced_by is not None or u.kind != "tool_group":
                continue
            for it in u.tools:
                if (
                    it.kind == "test_run"
                    and it.test_run is not None
                    and _is_valid_scope_target(it.test_run.target)
                    and it.test_run.target not in ordered_targets
                ):
                    ordered_targets.append(it.test_run.target)

        def _is_stage5_eligible(u: _TurnUnit) -> bool:
            if (
                u.dropped
                or u.replaced_by is not None
                or u.kind != "tool_group"
                or u.priority == 0
                or u.has_native_state
                or _assistant_row_has_prose(rows[u.indices[0]])
                or not u.tools
            ):
                return False
            for it in u.tools:
                if (
                    it.kind != "test_run"
                    or it.test_run is None
                    or it.is_current_evidence
                    or it.is_guidance_read
                    or it.has_name_mismatch
                    or not it.args_valid
                    or it.has_error_or_diff
                    or it.evidence.is_error
                    or it.test_run.has_conflict
                    or it.test_run.has_unparsed_failure
                    or (it.exit_code is not None and it.exit_code != 0)
                    or (it.test_run.exit_code is not None and it.test_run.exit_code != 0)
                    or _clean_and_validate_run_scope_fields(it.test_run) is None
                ):
                    return False
            return True

        candidate_eligible = [u for u in units if _is_stage5_eligible(u)]
        degradable_test_units: list[_TurnUnit] = []
        if candidate_eligible and ordered_targets:
            primary_target = ordered_targets[0]
            if len(ordered_targets) >= 2:
                degradable_test_units = [
                    u
                    for u in candidate_eligible
                    if all(
                        it.test_run.target != primary_target
                        for it in u.tools
                        if it.test_run is not None
                    )
                ]
            else:
                eligible_ids = {u.unit_idx for u in candidate_eligible}
                has_protected_same_target = any(
                    u.unit_idx not in eligible_ids
                    and not u.dropped
                    and u.replaced_by is None
                    and u.kind == "tool_group"
                    and any(
                        it.kind == "test_run"
                        and it.test_run is not None
                        and it.test_run.target == primary_target
                        for it in u.tools
                    )
                    for u in units
                )
                if has_protected_same_target:
                    degradable_test_units = candidate_eligible

        # Group eligible units into contiguous same-target spans and render strictly from each span's own runs.
        raw_spans: list[list[_TurnUnit]] = []
        for u in degradable_test_units:
            u_targets = tuple(
                dict.fromkeys(it.test_run.target for it in u.tools if it.test_run is not None)
            )
            if (
                raw_spans
                and raw_spans[-1][-1].unit_idx + 1 == u.unit_idx
                and tuple(
                    dict.fromkeys(
                        it.test_run.target for it in raw_spans[-1][-1].tools if it.test_run is not None
                    )
                )
                == u_targets
            ):
                raw_spans[-1].append(u)
            else:
                raw_spans.append([u])

        pre_stage5_runs = [
            it.test_run
            for u in units
            if not u.dropped and u.replaced_by is None and u.kind == "tool_group"
            for it in u.tools
            if it.kind == "test_run" and it.test_run is not None
        ]
        preallocated_ids = _allocate_scope_collision_ids(_build_topic_clusters(pre_stage5_runs, ""))

        renderable_spans: list[tuple[list[_TurnUnit], str, str]] = []
        for sp in raw_spans:
            sp_runs = [it.test_run for u in sp for it in u.tools if it.test_run is not None]
            sp_clusters = _build_topic_clusters(sp_runs, "")
            sp_l1 = _emitted_levels_for_clusters(
                sp_clusters, preallocated_ids=preallocated_ids
            ).get("l1", "")
            sp_l0 = _render_display_l0_for_clusters(sp_clusters)
            if sp_l1 and sp_l0:
                renderable_spans.append((sp, sp_l1, sp_l0))

        if renderable_spans:
            degraded_unit_ids = {u.unit_idx for sp, _, _ in renderable_spans for u in sp}
            retained_runs = [
                it.test_run
                for u in units
                if not u.dropped
                and u.replaced_by is None
                and u.unit_idx not in degraded_unit_ids
                and u.kind == "tool_group"
                for it in u.tools
                if it.kind == "test_run" and it.test_run is not None
            ]
            retained_levels = _emitted_levels_for_clusters(
                _build_topic_clusters(retained_runs, ""),
                preallocated_ids=preallocated_ids,
            )
            all_degraded_runs = [
                it.test_run
                for sp, _, _ in renderable_spans
                for u in sp
                for it in u.tools
                if it.test_run is not None
            ]
            all_degraded_clusters = _build_topic_clusters(all_degraded_runs, "")
            all_degraded_l1 = _emitted_levels_for_clusters(
                all_degraded_clusters, preallocated_ids=preallocated_ids
            ).get("l1", "")
            all_degraded_l0 = _render_display_l0_for_clusters(all_degraded_clusters)

            for tier, all_deg_text in (("l1", all_degraded_l1), ("l0", all_degraded_l0)):
                if not all_deg_text:
                    continue
                for sp, sp_l1, sp_l0 in renderable_spans:
                    sp_text = sp_l1 if tier == "l1" else sp_l0
                    sp[0].dropped = False
                    sp[0].replaced_by = {
                        "role": "assistant",
                        "content": f"[参考]\n{sp_text}",
                    }
                    for u in sp[1:]:
                        u.replaced_by = None
                        u.dropped = True
                cand_tier = _materialize(rows, units, overrides)
                tok_tier = count_messages_tokens(cand_tier, counter=counter)[0]
                if tok_tier <= window:
                    tier_emitted: dict[str, str] = {}
                    if "l2" in retained_levels:
                        tier_emitted["l2"] = retained_levels["l2"]
                    tier_emitted[tier] = all_deg_text
                    return _finish_reduced(
                        cand_tier,
                        tok_tier,
                        emitted_levels=tier_emitted,
                        allow_prefix_reuse=False,
                    )

            # Omit only eligible degraded spans when neither L1 nor display L0 fits within window.
            for sp, _, _ in renderable_spans:
                for u in sp:
                    u.replaced_by = None
                    u.dropped = True
            cand_omit = _materialize(rows, units, overrides)
            tok_omit = count_messages_tokens(cand_omit, counter=counter)[0]
            if tok_omit <= window:
                omit_levels: dict[str, str] = {}
                if "l2" in retained_levels:
                    omit_levels["l2"] = retained_levels["l2"]
                return _finish_reduced(
                    cand_omit,
                    tok_omit,
                    emitted_levels=omit_levels,
                    allow_prefix_reuse=False,
                )

            candidate = cand_omit
            cand_tokens = tok_omit

    # Safe reduction could not meet budget without dropping protected constraints or evidence.
    return CompilationResult(
        status="overflow",
        rows=None,
        candidate=candidate,
        tokens=cand_tokens,
        levels={} if display_tiers else dict(all_levels),
    )


def compile_for_budget(
    rows: list[dict[str, Any]],
    *,
    window: int,
    hints: tuple[Any, ...] = (),
    counter: Callable[[list[dict[str, Any]]], int] | None = None,
    cache: ProjectionCache | None = None,
    scope_key: str = "default",
    allow_restart_hint: bool = False,
) -> CompilationResult:
    """Compile rows against window, exposing explicit status and safe reduced candidate on overflow."""
    return _project_core(
        rows,
        window=window,
        hints=hints,
        counter=counter,
        cache=cache,
        scope_key=scope_key,
        allow_restart_hint=allow_restart_hint,
        materialize_unchanged=True,
        display_tiers=False,
    )


def project(
    rows: list[dict[str, Any]],
    *,
    window: int,
    hints: tuple[Any, ...] = (),
    counter: Callable[[list[dict[str, Any]]], int] | None = None,
    cache: ProjectionCache | None = None,
    scope_key: str = "default",
) -> tuple[list[dict[str, Any]] | None, dict[str, str]]:
    """Project assembled request rows and yield (request_or_None, needed_compact_levels).

    Never mutates caller's rows. Returns (None, {}) on invalid shapes, unknown window (<=0),
    or when safe reduction cannot fit within window.
    """
    outcome = _project_core(
        rows,
        window=window,
        hints=hints,
        counter=counter,
        cache=cache,
        scope_key=scope_key,
        allow_restart_hint=True,
        materialize_unchanged=False,
        display_tiers=True,
    )
    return outcome.rows, outcome.levels


def select(
    rows: list[dict[str, Any]],
    *,
    window: int,
    hints: tuple[Any, ...] = (),
    counter: Callable[[list[dict[str, Any]]], int] | None = None,
    cache: ProjectionCache | None = None,
    scope_key: str = "default",
) -> list[dict[str, Any]] | None:
    """Request facade returning projected rows or None."""
    selected, _levels = project(
        rows,
        window=window,
        hints=hints,
        counter=counter,
        cache=cache,
        scope_key=scope_key,
    )
    return selected
