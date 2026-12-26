"""Request-only context selection and detail projection for Hermes Context Compiler."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shlex
from dataclasses import dataclass, field
from typing import Any, Callable

if __package__:
    from .summarizer import SUMMARY_MARKER
else:
    from summarizer import SUMMARY_MARKER

# Rough token estimator matching Hermes's CJK-aware rough heuristic
# (agent/model_metadata.py: CJK/Kana/Hangul ~1 token/char, other UTF-8 ceil(bytes/4)).
_CHARS_PER_TOKEN = 4
_CJK_DENSE_RE = re.compile(
    r"[\u1100-\u11ff\u2e80-\u9fff\ua960-\ua97f\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]"
)
_PER_MESSAGE_OVERHEAD_TOKENS = 4
_EARLY_HUGE_TOKEN_THRESHOLD = 350

_PATH_RE = re.compile(r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]+")
_RUN_HEADER_RE = re.compile(
    r"^[ \t]*RUN_RESULT\s+scope=(?P<scope>\S+)\s+target=(?P<target>\S+)\s+"
    r"revision=(?P<rev>\S+)\s+condition=(?P<cond>.+?)\s+exit=(?P<exit>-?\d+)(?=\s|$)",
    re.MULTILINE,
)
_SUMMARY_FAILED_RE = re.compile(r"^[ \t]*SUMMARY\b.*\bfailed=(\d+)", re.MULTILINE)
_DIAG_PRIORITY_RE = re.compile(
    r"traceback|exception|error|fatal|abort|segfault|killed|timeout|assert|fail",
    re.IGNORECASE,
)
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_PYTHON_EXE_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?$")
_PYTHON_PASSTHROUGH_FLAGS = frozenset(
    {"-B", "-E", "-I", "-O", "-OO", "-P", "-S", "-s", "-u", "-v", "-q"}
)
_PYTHON_TEST_MODULES = frozenset({"pytest", "unittest", "nose", "nose2", "doctest"})
_EXIT_CODE_RE = re.compile(
    r'(?:\bexit(?:_code)?\s*[:=]\s*|"(?:exit_code|returncode)"\s*:\s*)(-?\d+)',
    re.IGNORECASE,
)
_FAIL_LINE_RE = re.compile(
    r"^\s*(?:FAIL|FAILED|ERROR)\s+([A-Za-z0-9_./:-]+?)\s*(?:[:\-]\s+|\s+-\s+)(.+)$",
    re.MULTILINE,
)
_PASS_LINE_RE = re.compile(
    r"^\s*(?:PASS|PASSED)\s+([A-Za-z0-9_./:-]+)(?:\s*[:\-]\s*(.*))?$",
    re.MULTILINE,
)
_FILE_HEADER_RE = re.compile(r"^FILE\s+(\S+)", re.MULTILINE)
_ERROR_OR_DIFF_RE = re.compile(
    r"(?:^|\b)(?:FAIL|FAILED|ERROR|WARNING|Traceback|Exception|AssertionError|diff --git|@@\s)"
    r"|未確認|未解決|未再検証|失敗|不一致|想定→|エラー|警告",
    re.MULTILINE,
)
_ERROR_ONLY_RE = re.compile(
    r"(?:^|\b)(?:FAIL|FAILED|ERROR|Traceback|Exception|AssertionError)"
    r"|失敗|不一致|想定→|エラー",
    re.MULTILINE,
)
_DIFF_HUNK_HDR_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@")
_DIFF_FILE_HDR_RE = re.compile(
    r"^(?:diff --git\s|index\s+[0-9a-f]+\.\.[0-9a-f]+|---\s|\+\+\+\s|"
    r"old mode\s|new mode\s|new file mode\s|deleted file mode\s|rename\s|similarity\s|Binary files\s)"
)
_RATIONALE_RE = re.compile(
    r"却下|採用しない|不要|理由|条件|前提|ため、|ので|未確認|未解決|保留|比較"
)
_PROGRESS_INTENT_RE = re.compile(r"進捗|状況|ステータス|概要|経過")
_RELEVANCE_ONLY_RE = re.compile(r"関連有無|関連だけ|関連のみ|影響だけ|他.*だけ分かれば")
_INVESTIGATE_INTENT_RE = re.compile(r"調査|原因|詳しく|デバッグ|集中|確認")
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

_MAX_RESTART_HINT_TOKENS = 180
_MAX_STRUCT_FIELD_CHARS = 64
_MAX_STRUCT_FIELDS_PER_CASE = 4

_SECRET_PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_SECRET_AUTH_SCHEME_RE = re.compile(
    r"\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}",
    re.IGNORECASE,
)
_SECRET_JWT_RE = re.compile(
    r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{6,}\b"
)
_SECRET_KV_RE = re.compile(
    r"\b(?:x-api-key|api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|"
    r"id[_-]?token|session[_-]?token|secret[_-]?key|client[_-]?secret|private[_-]?key|"
    r"authorization|password|passwd|pwd|token|secret)\s*[:=]\s*"
    r"(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s,;]+)",
    re.IGNORECASE,
)
_SECRET_PREFIX_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9_-]{8,}|"
    r"gh[pousr]_[A-Za-z0-9]{12,}|github_pat_[A-Za-z0-9_]{16,}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{20,})\b"
)
_SECRET_URL_USERINFO_RE = re.compile(
    r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s:@]+:[^/\s@]+)@"
)

_DIAG_STATUS_LABEL_ALT = "|".join(
    re.escape(lbl)
    for lbl in sorted(
        (
            "期限切れ時",
            "期限切れ",
            "未認証時",
            "認証失敗時",
            "権限不足時",
            "署名不正時",
            "署名不一致時",
            "検証失敗時",
            "タイムアウト時",
            "競合時",
            "不正入力時",
            "トークン失効時",
            "失効時",
            "expired",
            "unauthenticated",
            "unauthorized",
            "forbidden",
            "timeout",
            "conflict",
            "invalid",
            "status",
            "http",
            "exit",
        ),
        key=len,
        reverse=True,
    )
)
_STRUCT_JP_STATUS_RE = re.compile(
    rf"^(?:(?:{_DIAG_STATUS_LABEL_ALT})\s*)?-?\d{{1,4}}想定(?:→|->)-?\d{{1,4}}$"
)
_STRUCT_ASCII_STATUS_RE = re.compile(
    rf"^(?:(?:{_DIAG_STATUS_LABEL_ALT})\s*[:=]?\s*)?"
    r"(?:(?:expected|exp)\s*[:=]\s*-?\d{1,4}\s*(?:->|→|/|vs|,|\s+)\s*(?:actual|got|act)\s*[:=]\s*-?\d{1,4}"
    r"|(?:expected|exp)\s+-?\d{1,4}\s*(?:->|→)\s*-?\d{1,4}"
    r"|-?\d{1,4}\s*(?:->|→)\s*-?\d{1,4})$",
    re.IGNORECASE,
)
_STRUCT_INCIDENT_ID_RE = re.compile(
    r"^[A-Za-z][A-Za-z0-9]*(?:[_-][A-Za-z0-9]+)*[_-][0-9]{2,8}$"
)
_SAFE_HINT_TARGET_RE = re.compile(r"^[A-Za-z0-9_./:-]{1,160}$")
_SAFE_CASE_ID_RE = re.compile(r"^[A-Za-z0-9_.:/-]{1,64}$")
_SAFE_HEX_REVISION_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_SAFE_OS_IDENTIFIERS = frozenset(
    {
        "linux",
        "mac",
        "macos",
        "darwin",
        "windows",
        "win32",
        "freebsd",
        "openbsd",
        "netbsd",
        "android",
        "ios",
    }
)
_SAFE_OS_CONDITION_RE = re.compile(r"^os=([a-z0-9]{2,16})$")
_SCOPE_TAG_PREFIX_RE = re.compile(
    r"^\[rev=(?P<rev>[^,\]]+),(?P<cond>[^,\]]+)\]:(?P<detail>.*)$"
)
_L2_UNRESOLVED_LINE_RE = re.compile(
    r"^(?P<target>\S+)\s+/\s+(?:PASS:.+?\s+/\s+)?未再検証:(?P<cases>\S+)\s+/\s+(?P<rest>.+)$"
)


def _is_valid_scope_target(target: str) -> bool:
    return bool(
        isinstance(target, str)
        and target
        and target != "__unknown__"
        and ".." not in target
        and _SAFE_HINT_TARGET_RE.fullmatch(target)
    )


def _is_valid_case_id(case_id: str) -> bool:
    return bool(isinstance(case_id, str) and _SAFE_CASE_ID_RE.fullmatch(case_id))


def _is_valid_scope_revision(revision: str) -> bool:
    return bool(isinstance(revision, str) and _SAFE_HEX_REVISION_RE.fullmatch(revision))


def _is_valid_scope_condition(condition: str) -> bool:
    if not isinstance(condition, str):
        return False
    m = _SAFE_OS_CONDITION_RE.fullmatch(condition)
    return bool(m and m.group(1) in _SAFE_OS_IDENTIFIERS)


def _validate_scope_metadata_values(
    revision: str, condition: str
) -> tuple[str, str] | None:
    if _is_valid_scope_revision(revision) and _is_valid_scope_condition(condition):
        return (revision, condition)
    return None


def _validated_scope_metadata(scope_id: tuple[Any, ...]) -> tuple[str, str] | None:
    if len(scope_id) != 2 or scope_id[0] != "scope":
        return None
    scope_tuple = scope_id[1]
    if not isinstance(scope_tuple, tuple) or len(scope_tuple) != 3:
        return None
    target, revision, condition = scope_tuple
    if not _is_valid_scope_target(target):
        return None
    return _validate_scope_metadata_values(revision, condition)


def _format_case_detail(
    case_id: str, scope_meta: tuple[str, str] | None, detail: str
) -> str:
    if scope_meta is not None:
        validated = _validate_scope_metadata_values(scope_meta[0], scope_meta[1])
        if validated is not None and _is_valid_case_id(case_id):
            return f"{case_id}[rev={validated[0]},{validated[1]}]:{detail}"
    return f"{case_id}:{detail}"
_QUOTED_TEXT_RE = re.compile(r"「[^」]*」|\"[^\"]*\"")
_CONT_JP_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])(?P<case>[A-Za-z0-9_.:/-]{1,64})"
    r"\s*(?:を\s*(?:続け|継続|再開|引き継)|の\s*(?:続き|継続|再開))"
)
_CONT_EN_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])(?:continue|resume)\s+(?:(?:case|test)\s+)?"
    r"(?P<case>[A-Za-z0-9_.:/-]{1,64})(?![A-Za-z0-9_./:-])",
    re.IGNORECASE,
)
_TASK_DECISION_INTENT_RE = re.compile(
    r"(?:タスク|作業|以前|前回)の?決定|決定(?:事項|内容)?(?:を|も)(?:確認|教えて|見て|引き継)|方針(?:を|も)確認"
    r"|\b(?:task\s+decision|retained\s+decision|prior\s+decision|confirm\s+(?:the\s+)?decision)\b",
    re.IGNORECASE,
)
_NEXT_WORK_INTENT_RE = re.compile(
    r"次に何を確認すべき|次に確認すべき|未解決(?:の)?作業(?:を)?確認"
    r"|\b(?:what\s+should\s+(?:i|we)\s+check\s+next|next\s+unresolved\s+work)\b",
    re.IGNORECASE,
)
_SAFE_DECISION_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{1,127}$")
_MAX_RESTART_TASK_DECISIONS = 8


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
            list[tuple[tuple[str, ...], str, list[dict[str, Any]], dict[str, str], frozenset[str]]],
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
    ) -> tuple[int, list[dict[str, Any]], dict[str, str], frozenset[str]] | None:
        bucket = self._prefixes.get((scope_key, self.version))
        if not bucket:
            return None
        best: tuple[int, list[dict[str, Any]], dict[str, str], frozenset[str]] | None = None
        for prev_digests, prev_hints_sig, prev_out, prev_levels, omitted_refs in bucket:
            if prev_hints_sig != hints_sig:
                continue
            plen = len(prev_digests)
            if not (0 < plen < len(digests) and digests[:plen] == prev_digests):
                continue
            suffix = rows[plen:]
            suffix_units, suffix_valid = _group_turns(suffix)
            if not suffix_valid:
                continue
            # Do not reuse a pruned prefix if the appended suffix refocuses on omitted/degraded
            # topics/paths, introduces substantive tool/state/intent changes, or adds fresh huge
            # redundant output needing early trimming.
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
    ) -> tuple[int, list[dict[str, Any]], dict[str, str]] | None:
        hit = self._lookup_prefix_entry(scope_key, digests, hints_sig, rows)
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
            bucket.append((pref_digests, hints_sig, pref_out, dict(levels), omitted_refs))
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


def _current_turn_start_index(rows: list[dict[str, Any]]) -> int:
    """Return the index of the current turn's starting user row, matching host replay boundaries."""
    for i in range(len(rows) - 1, -1, -1):
        if _is_current_turn_boundary_user(rows[i]):
            return i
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


def _parse_json_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, TypeError):
            return {}
    return {}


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
    relevance: str = "active"  # active | related | background | unrelated
    requested_level: str = "l2"  # l2 | l1 | l0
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
        return (not self.has_unresolved) and self.has_proven_pass

    def _unresolved_case_keys(self) -> list[str]:
        if self.unresolved_scoped_cases:
            return sorted(self.unresolved_scoped_cases)
        return sorted(self.unresolved_cases)

    def _validated_compact_scoped_details(
        self, *, require_lossless: bool
    ) -> list[str] | None:
        if not _is_valid_scope_target(self.target):
            return None if require_lossless else []
        if require_lossless and self.unresolved_runs:
            return None
        entries: list[str] = []
        for cid in sorted(self.unresolved_scoped_cases):
            scope_map = self.unresolved_scoped_cases[cid]
            if not scope_map:
                continue
            if not _is_valid_case_id(cid):
                if require_lossless:
                    return None
                continue
            for run_scope_id, raw_detail in scope_map.items():
                scope_meta = _validated_scope_metadata(run_scope_id)
                if scope_meta is None:
                    if require_lossless:
                        return None
                    continue
                cause = (
                    _lossless_structured_cause(raw_detail)
                    if require_lossless
                    else _extract_structured_cause([raw_detail])
                )
                if not cause:
                    if require_lossless:
                        return None
                    continue
                entries.append(_format_case_detail(cid, scope_meta, cause))
        if require_lossless and self.unresolved_scoped_cases and not entries:
            return None
        return entries

    def _validated_missing_scoped_details(
        self, *, require_lossless: bool
    ) -> list[str] | None:
        if not self.missing_scoped_cases:
            return []
        if require_lossless and not _is_valid_scope_target(self.target):
            return None
        entries: list[str] = []
        for cid in sorted(self.missing_scoped_cases):
            scopes = self.missing_scoped_cases[cid]
            if not scopes:
                continue
            if not _is_valid_case_id(cid):
                if require_lossless:
                    return None
                continue
            added_unscoped = False
            for run_scope_id in scopes:
                scope_meta = _validated_scope_metadata(run_scope_id)
                if scope_meta is not None:
                    entries.append(f"{cid}[rev={scope_meta[0]},{scope_meta[1]}]")
                else:
                    if require_lossless:
                        return None
                    if not added_unscoped:
                        entries.append(cid)
                        added_unscoped = True
        if require_lossless and not entries:
            return None
        return entries

    def _render_l1_with_details(
        self,
        compact_details: list[str],
        missing_details: list[str] | None = None,
    ) -> str:
        parts = [self.target]
        if self.passed_cases:
            parts.append(f"PASS:{','.join(sorted(self.passed_cases))}")
        case_keys = self._unresolved_case_keys()
        if case_keys:
            parts.append(f"未再検証:{','.join(case_keys)}")
            if compact_details:
                parts.append("; ".join(compact_details))
        if missing_details:
            parts.append(f"結果未確認:{'; '.join(missing_details)}")
        if self.unresolved_runs:
            parts.append("未解決実行")
        if not self.has_unresolved:
            parts.append("完了" if self.is_complete else "未確認")
        return " / ".join(parts)

    def render_l2(self) -> str:
        parts = [self.target]
        if self.passed_cases:
            parts.append(f"PASS:{','.join(sorted(self.passed_cases))}")
        case_keys = self._unresolved_case_keys()
        if case_keys:
            parts.append(f"未再検証:{','.join(case_keys)}")
            detail_items: list[str] = []
            if self.unresolved_scoped_cases:
                for cid in case_keys:
                    scope_map = self.unresolved_scoped_cases.get(cid, {})
                    for run_scope_id, detail in scope_map.items():
                        scope_meta = _validated_scope_metadata(run_scope_id)
                        detail_items.append(_format_case_detail(cid, scope_meta, detail))
            else:
                detail_items = [f"{c}:{self.unresolved_cases[c]}" for c in case_keys]
            parts.append("; ".join(detail_items))
        missing_details = self._validated_missing_scoped_details(require_lossless=False) or []
        if missing_details:
            parts.append(f"結果未確認:{'; '.join(missing_details)}")
        if self.unresolved_runs:
            parts.append("未解決実行")
            parts.append("; ".join(self.unresolved_runs.values()))
        if not self.has_unresolved:
            parts.append("完了" if self.is_complete else "未確認")
        return " / ".join(parts)

    def render_l1(self) -> str:
        compact_details = (
            self._validated_compact_scoped_details(require_lossless=False) or []
            if self.unresolved_scoped_cases
            else []
        )
        missing_details = self._validated_missing_scoped_details(require_lossless=False) or []
        return self._render_l1_with_details(compact_details, missing_details)

    def render_l1_for_reduction(self) -> str | None:
        if not self.has_unresolved:
            return self.render_l1()
        if self.unresolved_runs:
            return None
        if not self.unresolved_scoped_cases and not self.missing_scoped_cases:
            return None
        compact_details: list[str] = []
        if self.unresolved_scoped_cases:
            validated_details = self._validated_compact_scoped_details(require_lossless=True)
            if not validated_details:
                return None
            compact_details = validated_details
        missing_details: list[str] = []
        if self.missing_scoped_cases:
            validated_missing = self._validated_missing_scoped_details(require_lossless=True)
            if not validated_missing:
                return None
            missing_details = validated_missing
        return self._render_l1_with_details(compact_details, missing_details)

    def render_l0(self) -> str:
        if self.has_unresolved:
            status = "未解決あり"
        elif self.is_complete:
            status = "完了"
        else:
            status = "未確認"
        return f"{self.target} / {status}"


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
    stripped = raw_text.lstrip()
    if not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(stripped)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _is_partial_read_item(item: _ToolItem) -> bool:
    for k, v in item.args.items():
        if isinstance(k, str) and k.lower() in _PARTIAL_READ_ARG_KEYS:
            if v is not None and v is not False and v != "":
                return True
    if isinstance(item.raw_json, dict) and item.raw_json.get("truncated") is True:
        return True
    return False


def _match_skill_view(item: _ToolItem) -> _SkillViewMatch | None:
    """Validate a matching successful skill_view main or linked result."""
    if item.tool_name != _SKILL_VIEW_TOOL or item.has_name_mismatch:
        return None
    if item.has_error_or_diff or (item.exit_code is not None and item.exit_code != 0):
        return None
    parsed = item.raw_json
    if not isinstance(parsed, dict):
        return None
    if parsed.get("success") is not True or parsed.get("error"):
        return None
    if not isinstance(parsed.get("content"), str):
        return None

    req_name_raw = item.args.get("name")
    res_name_raw = parsed.get("name")
    if not _is_valid_skill_name(req_name_raw) or not _is_valid_skill_name(res_name_raw):
        return None
    req_name = req_name_raw.strip()
    if res_name_raw.strip() != req_name:
        return None

    raw_req_fp = item.args.get("file_path")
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
    if item.tool_name == _SKILL_VIEW_TOOL:
        return ""
    file_hdr = _FILE_HEADER_RE.search(item.text)
    if item.tool_name not in _READ_TOOLS and not file_hdr:
        return ""
    for key in ("path", "file_path", "file"):
        val = item.args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    if isinstance(item.path, str) and item.path.strip():
        return item.path.strip()
    if file_hdr:
        return file_hdr.group(1).strip()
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


def _unpack_tool_payload(tname: str, ttext: str) -> tuple[str, int | None, bool, str]:
    """Extract normalized text, exit code, explicit error flag, and path from plain or JSON Hermes tool output."""
    exit_code: int | None = None
    explicit_error = False
    json_path = ""
    norm_text = ttext

    stripped = ttext.lstrip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except (ValueError, TypeError):
            parsed = None
        if isinstance(parsed, dict):
            for k in ("exit_code", "returncode", "exit"):
                v = parsed.get(k)
                if isinstance(v, int) and not isinstance(v, bool):
                    exit_code = v
                    break
            if parsed.get("error"):
                explicit_error = True
            for k in ("path", "file_path", "file"):
                v = parsed.get(k)
                if isinstance(v, str) and v:
                    json_path = v
                    break
            if exit_code is None and not explicit_error and tname in _WRITE_TOOLS:
                if (
                    parsed.get("status") in ("ok", "success")
                    or parsed.get("success") is True
                    or parsed.get("ok") is True
                ):
                    exit_code = 0
            text_chunks: list[str] = []
            for k in ("output", "stdout", "stderr", "content", "error"):
                v = parsed.get(k)
                if isinstance(v, str) and v:
                    text_chunks.append(v)
            if text_chunks:
                norm_text = "\n".join(text_chunks)

    if exit_code is None:
        exit_m = _EXIT_CODE_RE.search(ttext)
        if exit_m:
            exit_code = int(exit_m.group(1))
    return norm_text, exit_code, explicit_error, json_path


def _suffix_refocuses_omitted(
    suffix: list[dict[str, Any]],
    omitted_refs: frozenset[str],
    suffix_units: list[_TurnUnit] | None = None,
) -> bool:
    for row in suffix:
        if row.get("role") != "user":
            continue
        txt = _extract_plain_text(row)
        if any(ref in txt for ref in omitted_refs):
            return True
    if suffix_units:
        for unit in suffix_units:
            if unit.kind != "tool_group":
                continue
            for item in unit.tools:
                if item.path and any(ref in item.path for ref in omitted_refs):
                    return True
                file_hdr = _FILE_HEADER_RE.search(item.text)
                if file_hdr and any(ref in file_hdr.group(1) for ref in omitted_refs):
                    return True
                for arg_val in item.args.values():
                    if isinstance(arg_val, str) and any(ref in arg_val for ref in omitted_refs):
                        return True
    return False


def _suffix_is_substantive(
    suffix: list[dict[str, Any]],
    suffix_units: list[_TurnUnit],
    prev_levels: dict[str, str],
    *,
    prefix_rows: list[dict[str, Any]] | None = None,
) -> bool:
    """Return True when an appended suffix can alter run/evidence/cluster state or detail level."""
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
            if _has_positive_run_provenance(item) or _parse_test_run(unit.unit_idx, item) is not None:
                return True
            if item.exit_code is not None and item.exit_code != 0:
                return True
            if item.has_error_or_diff or _ERROR_OR_DIFF_RE.search(item.text):
                return True
            if item.tool_name in _WRITE_TOOLS:
                return True
            if (
                _RUN_HEADER_RE.search(item.text)
                or _FAIL_LINE_RE.search(item.text)
                or _PASS_LINE_RE.search(item.text)
            ):
                return True

    if prev_levels:
        last_user_text = ""
        for row in reversed(suffix):
            if row.get("role") == "user":
                last_user_text = _extract_plain_text(row)
                break
        if last_user_text:
            has_progress = bool(_PROGRESS_INTENT_RE.search(last_user_text))
            has_rel_only = bool(_RELEVANCE_ONLY_RE.search(last_user_text))
            has_investigate = bool(_INVESTIGATE_INTENT_RE.search(last_user_text))
            if has_rel_only and not has_investigate and ("l0" not in prev_levels or "l2" in prev_levels or "l1" in prev_levels):
                return True
            if has_progress and not has_investigate and ("l1" not in prev_levels or "l2" in prev_levels):
                return True
            if has_investigate and "l2" not in prev_levels:
                return True
            prev_levels_text = "\n".join(prev_levels.values())
            for path in _PATH_RE.findall(last_user_text):
                if path not in prev_levels_text:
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
    generic_parts = frozenset(
        {"src", "lib", "pkg", "app", "bin", "cmd", "internal", "test", "tests", "py", "js", "ts", "go", "rs", "md", "txt", "json", "yaml", "yml"}
    )
    refs: set[str] = set()
    for cl in clusters.values():
        if cl.degraded:
            ref_targets = {r_t for r in cl.runs for r_t in r.candidate_targets}
            if cl.target and cl.target != "__unknown__":
                ref_targets.add(cl.target)
            for ref_target in ref_targets:
                refs.add(ref_target)
                for tok in re.split(r"[/._-]", ref_target):
                    if len(tok) >= 3 and tok.lower() not in generic_parts:
                        refs.add(tok)
            refs.update(c for c in cl.unresolved_cases if len(c) >= 2)
            refs.update(c for c in cl.missing_scoped_cases if len(c) >= 2)
    for unit in units:
        if unit.dropped or unit.replaced_by is not None:
            for item in unit.tools:
                if item.path and not (
                    item.is_superseded_guidance_read or item.is_archived_guidance_read
                ):
                    refs.add(item.path)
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
    return frozenset(refs)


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
            call_map: dict[str, tuple[str, dict[str, Any]]] = {}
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
                fname = str(fn.get("name", ""))
                fargs = _parse_json_args(fn.get("arguments"))
                call_map[cid] = (fname, fargs)
                ordered_ids.append(cid)

            group_indices = [i]
            j = i + 1
            seen_ids: set[str] = set()
            tools: list[_ToolItem] = []

            while j < n and rows[j].get("role") == "tool":
                trow = rows[j]
                tid = trow.get("tool_call_id")
                if not isinstance(tid, str) or tid not in call_map or tid in seen_ids:
                    break
                seen_ids.add(tid)
                group_indices.append(j)
                fname, fargs = call_map[tid]
                raw_tname = trow.get("name")
                has_name_mismatch = False
                if raw_tname is not None:
                    if not isinstance(raw_tname, str) or raw_tname != fname:
                        has_name_mismatch = True
                    tname = raw_tname if isinstance(raw_tname, str) and raw_tname else fname
                else:
                    tname = fname
                raw_ttext = _extract_plain_text(trow)
                raw_json = _parse_json_object(raw_ttext)
                norm_text, exit_code, explicit_error, json_path = _unpack_tool_payload(
                    "" if has_name_mismatch else tname, raw_ttext
                )
                tools.append(
                    _ToolItem(
                        msg_idx=j,
                        tool_call_id=tid,
                        tool_name=tname,
                        args=fargs,
                        text=norm_text,
                        exit_code=exit_code,
                        has_image=_has_image_part(trow),
                        path=json_path,
                        has_error_or_diff=explicit_error,
                        has_name_mismatch=has_name_mismatch,
                        raw_json=raw_json,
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
    """Return True only when tool provenance positively identifies actual test execution."""
    if item.has_name_mismatch:
        return False
    stripped = item.text.lstrip()
    if stripped.startswith("SEARCH_RESULT"):
        return False
    if item.tool_name in _TEST_RUN_TOOLS:
        return True
    if item.tool_name in _SHELL_TOOLS:
        if _FILE_HEADER_RE.match(stripped):
            return False
        cmd = str(item.args.get("cmd") or item.args.get("command") or "")
        return _command_has_positive_test_runner(cmd)
    return False


def _extract_run_diagnostic(text: str, exit_code: int | None) -> str:
    """Extract concise causal diagnostic evidence for nonzero/unknown/unparsed runs."""
    body_lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _RUN_HEADER_RE.match(raw) or _PASS_LINE_RE.match(raw) or line.startswith("SUMMARY"):
            continue
        body_lines.append(line)
    chosen = ""
    for line in body_lines:
        if _DIAG_PRIORITY_RE.search(line):
            chosen = line
            break
    if not chosen and body_lines:
        chosen = body_lines[0]
    exit_label = f"exit={exit_code}" if exit_code is not None else "exit=unknown"
    if not chosen:
        return exit_label
    excerpt = chosen[:200]
    if exit_label in excerpt:
        return excerpt
    return f"{exit_label}: {excerpt}"


def _parse_test_run(unit_idx: int, item: _ToolItem) -> _TestRun | None:
    if not _has_positive_run_provenance(item):
        return None
    text = item.text
    hdrs = list(_RUN_HEADER_RE.finditer(text))
    has_conflict = item.has_error_or_diff
    has_scope_conflict = False
    has_target_conflict = False
    candidate_targets: set[str] = set()
    if hdrs:
        if len(hdrs) > 1:
            has_conflict = True
            has_scope_conflict = True
            hdr_targets = {h.group("target").strip() for h in hdrs if h.group("target").strip()}
            if len(hdr_targets) > 1:
                has_target_conflict = True
                candidate_targets.update(hdr_targets)
        hdr = hdrs[0]
        scope = hdr.group("scope").strip()
        target = hdr.group("target").strip()
        revision = hdr.group("rev").strip()
        condition = hdr.group("cond").strip()
        hdr_exit = int(hdr.group("exit"))
        exit_code: int | None = hdr_exit
        if item.exit_code is not None and item.exit_code != hdr_exit:
            has_conflict = True
            if item.exit_code != 0:
                exit_code = item.exit_code
        for arg_key, hdr_val in (
            ("scope", scope),
            ("target", target),
            ("revision", revision),
            ("condition", condition),
        ):
            if arg_key not in item.args:
                continue
            raw_arg = item.args[arg_key]
            if not isinstance(raw_arg, str):
                has_conflict = True
                if arg_key in ("target", "revision", "condition"):
                    has_scope_conflict = True
                if arg_key == "target":
                    has_target_conflict = True
                    if hdr_val:
                        candidate_targets.add(hdr_val)
                continue
            arg_val = raw_arg.strip()
            if arg_val and hdr_val and arg_val != hdr_val:
                has_conflict = True
                if arg_key in ("target", "revision", "condition"):
                    has_scope_conflict = True
                if arg_key == "target":
                    has_target_conflict = True
                    candidate_targets.add(arg_val)
                    candidate_targets.add(hdr_val)
        if has_target_conflict:
            target = ""
    elif (
        item.tool_name in _TEST_RUN_TOOLS
        or _FAIL_LINE_RE.search(text)
        or _PASS_LINE_RE.search(text)
        or (item.exit_code is not None and item.exit_code != 0)
    ):
        scope = _extract_str_arg(item.args, "scope")
        target = _extract_str_arg(item.args, "target")
        revision = _extract_str_arg(item.args, "revision")
        condition = _extract_str_arg(item.args, "condition")
        exit_code = item.exit_code
        if not (
            scope
            or target
            or revision
            or _FAIL_LINE_RE.search(text)
            or _PASS_LINE_RE.search(text)
            or (item.tool_name in _TEST_RUN_TOOLS and exit_code is not None)
            or (exit_code is not None and exit_code != 0)
        ):
            return None
    else:
        return None

    failed: dict[str, str] = {}
    passed: set[str] = set()
    for m in _FAIL_LINE_RE.finditer(text):
        cid = m.group(1).strip()
        detail = m.group(2).strip()
        if cid in failed:
            if detail and detail not in failed[cid]:
                failed[cid] = f"{failed[cid]}; {detail}"
        else:
            failed[cid] = detail
    for m in _PASS_LINE_RE.finditer(text):
        cid = m.group(1).rstrip(":-").strip()
        if cid:
            passed.add(cid)

    summary_failed: int | None = None
    for sm in _SUMMARY_FAILED_RE.finditer(text):
        val = int(sm.group(1))
        summary_failed = val if summary_failed is None else max(summary_failed, val)

    requested_cases: set[str] = set()
    raw_cases = item.args.get("cases")
    if isinstance(raw_cases, str):
        requested_cases = {c.strip() for c in raw_cases.split(",") if c.strip()}
    elif isinstance(raw_cases, (list, tuple)):
        requested_cases = {c.strip() for c in raw_cases if isinstance(c, str) and c.strip()}

    summary_cases: set[str] = set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line.startswith("SUMMARY"):
            continue
        for tok in line.split():
            if tok.startswith("cases="):
                summary_cases.update(c.strip() for c in tok[6:].split(",") if c.strip())

    reported_cases = passed | set(failed.keys())
    missing_cases: set[str] = set()
    if summary_cases:
        if reported_cases - summary_cases:
            has_conflict = True
        unobserved_summary = summary_cases - reported_cases
        if unobserved_summary:
            missing_cases.update(unobserved_summary)
            if exit_code == 0:
                has_conflict = True
    if requested_cases:
        if (reported_cases | summary_cases) - requested_cases:
            has_conflict = True
        unobserved_requested = requested_cases - reported_cases
        if unobserved_requested:
            missing_cases.update(unobserved_requested)
            if exit_code == 0:
                has_conflict = True

    if passed & set(failed.keys()):
        has_conflict = True
    if exit_code == 0 and (failed or (summary_failed is not None and summary_failed > 0)):
        has_conflict = True
    has_unparsed_failure = (
        (exit_code is not None and exit_code != 0 and not failed)
        or (summary_failed is not None and summary_failed > len(failed))
    )
    diagnostic_excerpt = (
        _extract_run_diagnostic(text, exit_code)
        if (exit_code is None or has_unparsed_failure or has_conflict)
        else ""
    )

    return _TestRun(
        unit_idx=unit_idx,
        msg_idx=item.msg_idx,
        scope=scope,
        target=target,
        revision=revision,
        condition=condition,
        exit_code=exit_code,
        failed_cases=failed,
        passed_cases=passed,
        missing_cases=missing_cases,
        candidate_targets=frozenset(candidate_targets),
        has_conflict=has_conflict,
        has_scope_conflict=has_scope_conflict,
        has_unparsed_failure=has_unparsed_failure,
        diagnostic_excerpt=diagnostic_excerpt,
    )


def _build_topic_clusters(
    test_runs: list[_TestRun],
    final_user_text: str,
) -> dict[str, _TopicCluster]:
    """Group test runs by target and determine each cluster's relevance to the final user turn."""
    clusters: dict[str, _TopicCluster] = {}
    for run in test_runs:
        key = run.target or "__unknown__"
        cl = clusters.setdefault(key, _TopicCluster(target=key))
        if run.unit_idx not in cl.unit_indices:
            cl.unit_indices.append(run.unit_idx)
        cl.runs.append(run)

    for cl in clusters.values():
        unresolved_by_case: dict[str, dict[tuple[Any, ...], str]] = {}
        missing_cases_by_scope: dict[tuple[Any, ...], set[str]] = {}
        full_recovery_needed: dict[tuple[Any, ...], set[str]] = {}
        scopes_needing_full_pass: set[tuple[Any, ...]] = set()
        proven_full_scopes: set[tuple[Any, ...]] = set()
        for r in cl.runs:
            run_scope_id: tuple[Any, ...] = (
                ("scope", r.scope_key)
                if r.scope_key is not None
                else ("unknown", r.unit_idx, r.msg_idx)
            )
            for cid, detail in r.failed_cases.items():
                case_map = unresolved_by_case.setdefault(cid, {})
                prev = case_map.get(run_scope_id)
                if r.has_conflict and prev and detail not in prev:
                    case_map[run_scope_id] = f"{prev}; {detail}"
                else:
                    case_map[run_scope_id] = detail
                if run_scope_id in missing_cases_by_scope:
                    missing_cases_by_scope[run_scope_id].discard(cid)
                    if not missing_cases_by_scope[run_scope_id]:
                        missing_cases_by_scope.pop(run_scope_id, None)
                full_recovery_needed.setdefault(run_scope_id, set()).add(cid)
                proven_full_scopes.discard(run_scope_id)
                cl.passed_cases.discard(cid)

            if r.missing_cases:
                missing_cases_by_scope.setdefault(run_scope_id, set()).update(r.missing_cases)
                recovery_cases = set(r.missing_cases)
                if r.has_unparsed_failure or r.has_conflict:
                    recovery_cases.update(r.passed_cases)
                full_recovery_needed.setdefault(run_scope_id, set()).update(recovery_cases)
                scopes_needing_full_pass.add(run_scope_id)
                proven_full_scopes.discard(run_scope_id)

            if r.exit_code is None or r.has_unparsed_failure or (r.has_conflict and not r.failed_cases):
                cl.unresolved_runs[run_scope_id] = r.diagnostic_excerpt
                scopes_needing_full_pass.add(run_scope_id)
                proven_full_scopes.discard(run_scope_id)

            # Only attributable, noncontradictory actual run evidence may resolve a failure.
            if not r.is_clean_attributable:
                continue
            for cid in r.passed_cases:
                if cid in r.failed_cases:
                    continue
                if cid in unresolved_by_case:
                    case_map = unresolved_by_case[cid]
                    if run_scope_id in case_map:
                        case_map.pop(run_scope_id, None)
                        if not case_map:
                            unresolved_by_case.pop(cid, None)
                            cl.passed_cases.add(cid)
                else:
                    cl.passed_cases.add(cid)

            if (
                r.scope == "full"
                and r.exit_code == 0
                and not r.failed_cases
                and not r.missing_cases
                and r.passed_cases
            ):
                missing_cases = missing_cases_by_scope.get(run_scope_id)
                if missing_cases is not None:
                    missing_cases.difference_update(r.passed_cases)
                    if not missing_cases:
                        missing_cases_by_scope.pop(run_scope_id, None)
                needed_cases = full_recovery_needed.get(run_scope_id)
                if needed_cases is not None:
                    needed_cases.difference_update(r.passed_cases)
                    if not needed_cases:
                        full_recovery_needed.pop(run_scope_id, None)
                if (
                    run_scope_id not in missing_cases_by_scope
                    and run_scope_id not in full_recovery_needed
                ):
                    cl.unresolved_runs.pop(run_scope_id, None)
                    scopes_needing_full_pass.discard(run_scope_id)
                scope_still_unresolved = (
                    run_scope_id in cl.unresolved_runs
                    or run_scope_id in missing_cases_by_scope
                    or run_scope_id in full_recovery_needed
                    or any(run_scope_id in cm for cm in unresolved_by_case.values())
                )
                if not scope_still_unresolved:
                    proven_full_scopes.add(run_scope_id)
            elif r.scope == "partial" and run_scope_id not in proven_full_scopes:
                scopes_needing_full_pass.add(run_scope_id)

        cl.unresolved_scoped_cases = {
            cid: dict(details)
            for cid, details in unresolved_by_case.items()
            if details
        }
        cl.unresolved_cases = {
            cid: "; ".join(details.values())
            for cid, details in cl.unresolved_scoped_cases.items()
        }
        missing_by_case: dict[str, dict[tuple[Any, ...], None]] = {}
        for run_scope_id, mcases in missing_cases_by_scope.items():
            for cid in sorted(mcases):
                missing_by_case.setdefault(cid, {})[run_scope_id] = None
        cl.missing_scoped_cases = missing_by_case
        cl.has_proven_pass = (
            bool(proven_full_scopes)
            and not scopes_needing_full_pass
            and not full_recovery_needed
            and not missing_cases_by_scope
            and bool(cl.passed_cases)
        )

    ambiguous_unresolved_targets: set[str] = set()
    for cl in clusters.values():
        if not cl.has_unresolved:
            continue
        for r in cl.runs:
            if r.candidate_targets and _run_contributes_unresolved(r, cl):
                ambiguous_unresolved_targets.update(r.candidate_targets)
    for cand_target in ambiguous_unresolved_targets:
        cand_cl = clusters.get(cand_target)
        if cand_cl is not None:
            cand_cl.has_proven_pass = False

    if len(clusters) <= 1:
        has_progress = bool(_PROGRESS_INTENT_RE.search(final_user_text))
        has_rel_only = bool(_RELEVANCE_ONLY_RE.search(final_user_text))
        has_investigate = bool(_INVESTIGATE_INTENT_RE.search(final_user_text))
        for cl in clusters.values():
            cl.relevance = "active"
            if has_rel_only and not has_investigate:
                cl.requested_level = "l0"
            elif has_progress and not has_investigate:
                cl.requested_level = "l1"
            else:
                cl.requested_level = "l2"
        return clusters

    # Multiple topic clusters exist: determine relevance from the current user prompt.
    generic_path_parts = frozenset(
        {"src", "lib", "pkg", "app", "bin", "cmd", "internal", "test", "tests", "py", "js", "ts", "go", "rs", "md", "txt", "json", "yaml", "yml"}
    )
    # Split on clause punctuation without splitting dots inside filenames, decimals, or versions.
    clauses = [
        c.strip()
        for c in re.split(r"(?:[、。!！?？\n]|,\s+|\.(?:\s+|$)|つつ|一方|ただし)", final_user_text)
        if c.strip()
    ]
    wants_rel_only = bool(_RELEVANCE_ONLY_RE.search(final_user_text))

    for target, cl in clusters.items():
        match_targets: set[str] = set()
        if target and target != "__unknown__":
            match_targets.add(target)
        for r in cl.runs:
            match_targets.update(r.candidate_targets)
        path_tokens = {
            tok
            for mt in match_targets
            for tok in re.split(r"[/._-]", mt)
            if len(tok) >= 3 and tok.lower() not in generic_path_parts
        }
        case_tokens = (
            set(cl.unresolved_cases.keys())
            | set(cl.missing_scoped_cases.keys())
            | set(cl.passed_cases)
        )

        # Find clauses referencing this cluster (skip clauses that explicitly name only a different path).
        matched_clauses: list[str] = []
        for clause in clauses:
            clause_paths = set(_PATH_RE.findall(clause))
            if clause_paths and not (clause_paths & match_targets):
                continue
            if any(mt in clause for mt in match_targets):
                matched_clauses.append(clause)
            elif any(tok in clause for tok in path_tokens):
                matched_clauses.append(clause)
            elif any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(c)}(?![A-Za-z0-9_])", clause) for c in case_tokens):
                matched_clauses.append(clause)

        if matched_clauses:
            joined = " ".join(matched_clauses)
            has_progress = bool(_PROGRESS_INTENT_RE.search(joined))
            has_investigate = bool(_INVESTIGATE_INTENT_RE.search(joined))
            if has_progress and not has_investigate:
                cl.relevance = "related"
            else:
                cl.relevance = "active"
        else:
            cl.relevance = "background" if wants_rel_only else "unrelated"

    # If none matched explicitly, keep all active so nothing is dropped blindly.
    if not any(cl.relevance == "active" for cl in clusters.values()):
        for cl in clusters.values():
            cl.relevance = "active"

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
                    bool(run.failed_cases)
                    or bool(run.missing_cases)
                    or run.exit_code is None
                    or run.exit_code != 0
                    or run.has_conflict
                    or run.has_unparsed_failure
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
                file_hdr = (
                    None
                    if item.tool_name == _SKILL_VIEW_TOOL
                    else _FILE_HEADER_RE.search(item.text)
                )
                if item.tool_name in _READ_TOOLS or file_hdr:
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
                elif (
                    item.tool_name in _SEARCH_TOOLS
                    or item.text.startswith("SEARCH_RESULT")
                ):
                    item.kind = "search"
                elif item.tool_name in _WRITE_TOOLS:
                    item.kind = "write"
                    item.path = str(
                        item.args.get("path")
                        or item.args.get("file_path")
                        or item.args.get("file")
                        or item.path
                        or ""
                    )
                elif item.has_image:
                    item.kind = "media"
                else:
                    item.kind = "command"

            item.has_error_or_diff = (
                item.has_error_or_diff
                or (item.exit_code is not None and item.exit_code != 0)
                or (not item.is_guidance_read and bool(_ERROR_OR_DIFF_RE.search(item.text)))
            )

    # Superseding rule: a failing/nonzero run is superseded ONLY when a later
    # attributable, noncontradictory full run on the exact same non-empty
    # (target, revision, condition) succeeds with exit==0 and explicitly passes
    # every previously failed case without introducing failures or contradictions.
    for idx, old_run in enumerate(test_runs):
        needs_resolution = (
            bool(old_run.failed_cases)
            or bool(old_run.missing_cases)
            or (old_run.exit_code is not None and old_run.exit_code != 0)
        )
        if not needs_resolution or old_run.scope_key is None:
            continue
        for later_run in test_runs[idx + 1 :]:
            if later_run.scope_key != old_run.scope_key:
                continue
            if (
                not later_run.is_clean_attributable
                or later_run.scope != "full"
                or later_run.exit_code != 0
                or later_run.failed_cases
                or later_run.missing_cases
            ):
                continue
            if old_run.failed_cases or old_run.missing_cases:
                required_cases = set(old_run.failed_cases) | old_run.missing_cases
                if old_run.has_unparsed_failure or old_run.has_conflict:
                    required_cases.update(old_run.passed_cases)
                if all(case in later_run.passed_cases for case in required_cases):
                    old_run.superseded = True
                    break
            elif later_run.passed_cases:
                old_run.superseded = True
                break

    final_user_text = ""
    for row in reversed(rows):
        if row.get("role") == "user":
            final_user_text = _extract_plain_text(row)
            break

    clusters = _build_topic_clusters(test_runs, final_user_text)

    # Active paths referenced by user messages or non-superseded active error/test outputs.
    active_paths: set[str] = set()
    for row in rows:
        if row.get("role") == "user":
            active_paths.update(_PATH_RE.findall(_extract_plain_text(row)))
    for unit in units:
        for item in unit.tools:
            if item.kind == "test_run" and item.test_run is not None:
                if item.test_run.target:
                    active_paths.add(item.test_run.target)
                if not item.test_run.superseded and item.has_error_or_diff:
                    active_paths.update(_PATH_RE.findall(item.text))
            elif item.has_error_or_diff:
                if item.path:
                    active_paths.add(item.path)
                active_paths.update(_PATH_RE.findall(item.text))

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
            if (
                later.is_partial_read
                or later.has_error_or_diff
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

    # Classify ordinary file reads: identical repeats vs comparisons (different content on same path).
    reads_by_path: dict[str, list[_ToolItem]] = {}
    for unit in units:
        for item in unit.tools:
            if item.kind == "read" and item.path and not item.is_guidance_read:
                reads_by_path.setdefault(item.path, []).append(item)

    for path, items in reads_by_path.items():
        distinct_contents = {it.text for it in items}
        if len(distinct_contents) > 1:
            for it in items:
                it.is_comparison_read = True
        else:
            for it in items[:-1]:
                it.is_duplicate_read = True
            latest = items[-1]
            if path not in active_paths and not latest.has_error_or_diff:
                latest.is_non_active_read = True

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
            item.is_non_active_read = False

    return clusters


def _row_is_summary_row(row: dict[str, Any]) -> bool:
    """Return True when a row's plain text starts with the HCC compacted summary marker."""
    return _extract_plain_text(row).lstrip().startswith(SUMMARY_MARKER)


def _unit_has_summary_row(unit: _TurnUnit, rows: list[dict[str, Any]]) -> bool:
    """Return True when any row in an atomic turn unit is an HCC compacted summary row."""
    return any(_row_is_summary_row(rows[idx]) for idx in unit.indices)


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
        if _unit_has_summary_row(unit, rows):
            unit.priority = 1
            continue
        if unit.kind in ("system", "user", "orphan_tool"):
            unit.priority = 0
            continue
        if unit.kind == "assistant" and (last_idx in unit.indices or unit.indices[0] < first_user_idx):
            unit.priority = 0
            continue
        if unit.kind == "assistant":
            text = _extract_plain_text(rows[unit.indices[0]])
            if _RATIONALE_RE.search(text) or _ERROR_OR_DIFF_RE.search(text):
                unit.priority = 1
            else:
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
            elif item.kind in ("command", "write") and item.exit_code == 0:
                p = 3
            elif item.is_non_active_read:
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


def _compact_tool_stub(item: _ToolItem, reason: str) -> str:
    exit_part = f" exit={item.exit_code}" if item.exit_code is not None else ""
    if item.kind == "test_run" and item.test_run is not None:
        r = item.test_run
        cases = ",".join(sorted(r.failed_cases.keys()))
        missing = ",".join(sorted(r.missing_cases))
        prior = (
            f"prior_failed={cases}"
            if cases
            else f"prior_missing={missing}"
            if missing
            else f"prior_exit={r.exit_code}"
        )
        return (
            f"RUN_SUMMARY superseded target={r.target} revision={r.revision} "
            f"condition={r.condition} {prior} ({reason})"
        )
    if item.tool_name == _SKILL_VIEW_TOOL and (item.guidance_label or item.path):
        return f"SKILL {item.guidance_label or item.path}{exit_part} ({reason})"
    if item.kind == "read" and item.path:
        return f"FILE {item.path}{exit_part} ({reason})"
    if item.kind == "search":
        q = item.args.get("query") or item.args.get("q") or ""
        return f"SEARCH {q}{exit_part} ({reason})".strip()
    if item.kind == "command":
        cmd = item.args.get("cmd") or item.args.get("command") or item.tool_name
        return f"COMMAND {cmd}{exit_part}: OK ({reason})"
    if item.kind == "write" and item.path:
        return f"WRITE {item.path}{exit_part}: OK ({reason})"
    return f"{item.tool_name}{exit_part} ({reason})"


_TOOL_STUB_KEY_ARG_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("path", ("path", "file_path", "file")),
    ("command", ("command", "cmd")),
    ("query", ("query", "q", "pattern")),
    ("target", ("target",)),
    ("url", ("url",)),
)
_TRACEBACK_HEADER_RE = re.compile(
    r"^Traceback\s*\(most recent call last\):?\s*$",
    re.IGNORECASE,
)
_TRACEBACK_FRAME_RE = re.compile(r'^File\s+"[^"]+",\s+line\s+\d+')


def _extract_key_tool_args(item: _ToolItem) -> dict[str, str]:
    """Extract deterministic key argument strings for a tool item."""
    key_args: dict[str, str] = {}
    args = item.args if isinstance(item.args, dict) else {}
    for canonical_key, aliases in _TOOL_STUB_KEY_ARG_GROUPS:
        for alias in aliases:
            raw_val = args.get(alias)
            if isinstance(raw_val, str) and raw_val.strip():
                key_args[canonical_key] = " ".join(raw_val.split())
                break
    if "path" not in key_args and isinstance(item.path, str) and item.path.strip():
        key_args["path"] = " ".join(item.path.split())
    return key_args


def _compact_tool_call_arguments(item: _ToolItem, raw_arguments: Any) -> str | None:
    """Return a strictly shorter valid JSON object holding only key arguments, or None."""
    if not isinstance(raw_arguments, str) or not raw_arguments:
        return None
    args = item.args if isinstance(item.args, dict) else {}
    kept: dict[str, Any] = {}
    for _canonical_key, aliases in _TOOL_STUB_KEY_ARG_GROUPS:
        for alias in aliases:
            raw_val = args.get(alias)
            if isinstance(raw_val, str) and raw_val.strip():
                val = raw_val.strip()
                if len(val) > 160:
                    val = val[:157] + "..."
                kept[alias] = val
                break
    if not kept and isinstance(item.path, str) and item.path.strip():
        kept["path"] = item.path.strip()[:160]
    if not kept:
        return None
    compacted = json.dumps(kept, ensure_ascii=False, sort_keys=True)
    return compacted if len(compacted) < len(raw_arguments) else None


def _extract_error_lines_for_stub(
    text: str,
    *,
    exit_code: int | None = None,
    max_lines: int = 2,
    max_chars: int = 200,
) -> str:
    """Extract up to max_lines deterministic error line(s) for a one-line tool stub."""
    lines = [" ".join(ln.split()) for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    specific: list[str] = []
    fallback: list[str] = []
    for ln in lines:
        if _TRACEBACK_HEADER_RE.match(ln) or _TRACEBACK_FRAME_RE.match(ln):
            fallback.append(ln)
            continue
        if (
            _FAIL_LINE_RE.match(ln)
            or _ERROR_OR_DIFF_RE.search(ln)
            or _DIAG_PRIORITY_RE.search(ln)
        ):
            specific.append(ln)
    chosen_pool = specific or fallback
    if not chosen_pool and exit_code is not None and exit_code != 0:
        chosen_pool = [lines[-1]]
    if not chosen_pool:
        return ""
    dedup: list[str] = []
    seen: set[str] = set()
    for ln in chosen_pool:
        if ln not in seen:
            seen.add(ln)
            dedup.append(ln)
    selected = dedup if len(dedup) <= max_lines else [dedup[0], dedup[-1]]
    joined = " | ".join(selected)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 3] + "..."
    return joined


def _item_has_error_signal(item: _ToolItem) -> bool:
    """Return True when a tool item indicates an actual error/failure (not diff markers alone)."""
    if item.exit_code is not None and item.exit_code != 0:
        return True
    if item.test_run is not None:
        r = item.test_run
        if (
            r.failed_cases
            or r.missing_cases
            or r.has_conflict
            or r.has_unparsed_failure
            or (r.exit_code is not None and r.exit_code != 0)
        ):
            return True
    return bool(
        item.has_error_or_diff
        and not item.is_guidance_read
        and _ERROR_ONLY_RE.search(item.text)
    )


def _deterministic_tool_stub(item: _ToolItem) -> str:
    """Build a deterministic one-line stub with tool name, key args, status/exit, and error line(s)."""
    tool_name = (item.tool_name or "tool").strip() or "tool"
    key_args = _extract_key_tool_args(item)
    arg_parts: list[str] = []
    for k, v in key_args.items():
        compact_v = v if len(v) <= 120 else (v[:117] + "...")
        arg_parts.append(f"{k}={compact_v}")

    is_error = _item_has_error_signal(item)
    status_part = "status=error" if is_error else "status=ok"
    exit_part = f"exit={item.exit_code}" if item.exit_code is not None else ""
    err_part = ""
    if is_error:
        err_excerpt = _extract_error_lines_for_stub(
            item.text,
            exit_code=item.exit_code,
        )
        if err_excerpt:
            err_part = f"error={err_excerpt}"

    fields = [f"[tool:{tool_name}]", *arg_parts, status_part]
    if exit_part:
        fields.append(exit_part)
    if err_part:
        fields.append(err_part)
    return " ".join(fields)


def _extract_error_neighborhood(text: str, *, radius: int = 2) -> str:
    """Keep header + +-radius context around error/diff/warning/uncertainty lines,
    preserving complete unified diff headers and hunk bodies."""
    lines = text.splitlines()
    if len(lines) <= 10:
        return text
    keep_idx: set[int] = {0}
    in_diff_header = False
    in_hunk = False
    for i, line in enumerate(lines):
        if line.startswith("diff --git "):
            in_diff_header = True
            in_hunk = False
            for k in range(max(0, i - radius), min(len(lines), i + radius + 1)):
                keep_idx.add(k)
            continue
        if _DIFF_HUNK_HDR_RE.match(line):
            in_diff_header = False
            in_hunk = True
            for k in range(max(0, i - radius), min(len(lines), i + radius + 1)):
                keep_idx.add(k)
            continue
        if in_diff_header:
            if _DIFF_FILE_HDR_RE.match(line):
                keep_idx.add(i)
                continue
            in_diff_header = False
        if in_hunk:
            if line.startswith((" ", "+", "-", "\\")):
                keep_idx.add(i)
                continue
            if line == "" and i + 1 < len(lines) and lines[i + 1].startswith((" ", "+", "-", "\\")):
                keep_idx.add(i)
                continue
            in_hunk = False

        if (
            _RUN_HEADER_RE.search(line)
            or _FAIL_LINE_RE.match(line)
            or _PASS_LINE_RE.match(line)
            or line.startswith("SUMMARY")
            or _ERROR_OR_DIFF_RE.search(line)
        ):
            for k in range(max(0, i - radius), min(len(lines), i + radius + 1)):
                keep_idx.add(k)
    kept = [lines[i] for i in sorted(keep_idx)]
    return "\n".join(kept) if kept else text


def _compact_active_run_text(text: str) -> str:
    kept: list[str] = []
    for line in text.splitlines():
        if (
            _RUN_HEADER_RE.search(line)
            or _FAIL_LINE_RE.match(line)
            or _PASS_LINE_RE.match(line)
            or line.startswith("SUMMARY")
            or _ERROR_OR_DIFF_RE.search(line)
        ):
            kept.append(line)
    return "\n".join(kept) if kept else text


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
            if u.kind != "tool_group" or _unit_has_summary_row(u, rows):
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
        if unit.kind != "tool_group" or _unit_has_summary_row(unit, rows):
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
            u.priority == 0 or u.has_native_state or _unit_has_summary_row(u, rows)
            for u in covered_units
        ):
            continue
        if any(
            it.has_error_or_diff and not (it.test_run and it.test_run.superseded)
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


def _redact_secrets(text: str) -> str:
    """Redact credentials, tokens, private keys, and secret assignments."""
    if not text:
        return text
    out = _SECRET_PEM_RE.sub("[REDACTED]", text)
    out = _SECRET_URL_USERINFO_RE.sub(r"\1[REDACTED]@", out)
    out = _SECRET_AUTH_SCHEME_RE.sub("[REDACTED]", out)
    out = _SECRET_JWT_RE.sub("[REDACTED]", out)
    out = _SECRET_KV_RE.sub("[REDACTED]", out)
    out = _SECRET_PREFIX_RE.sub("[REDACTED]", out)
    return out


def _is_structured_diagnostic_field(text: str) -> bool:
    if not text or len(text) < 4 or len(text) > _MAX_STRUCT_FIELD_CHARS:
        return False
    if _SECRET_PREFIX_RE.fullmatch(text):
        return False
    return bool(
        _STRUCT_JP_STATUS_RE.fullmatch(text)
        or _STRUCT_ASCII_STATUS_RE.fullmatch(text)
        or _STRUCT_INCIDENT_ID_RE.fullmatch(text)
    )


def _lossless_structured_cause(raw_detail: str) -> str | None:
    """Return structured cause only when every segment is strictly structured without loss."""
    if not isinstance(raw_detail, str):
        return None
    stripped = raw_detail.strip()
    if not stripped or _redact_secrets(stripped) != stripped:
        return None
    segments = [seg.strip() for seg in re.split(r"\s+/\s+", stripped)]
    if not segments or len(segments) > _MAX_STRUCT_FIELDS_PER_CASE:
        return None
    if any(not _is_structured_diagnostic_field(seg) for seg in segments):
        return None
    return " / ".join(segments)


def _extract_structured_cause(chunks: list[str]) -> str:
    """Extract strict full-match structured diagnostic fields only; omit unsupported details."""
    fields: list[str] = []
    seen: set[str] = set()
    for raw_chunk in chunks:
        cleaned = _redact_secrets(raw_chunk).strip()
        if not cleaned:
            continue
        for seg in re.split(r"\s+/\s+", cleaned):
            seg = seg.strip()
            if not seg:
                continue
            if _is_structured_diagnostic_field(seg):
                if seg not in seen:
                    seen.add(seg)
                    fields.append(seg)
            else:
                for tok in seg.split():
                    if _is_structured_diagnostic_field(tok):
                        if tok not in seen:
                            seen.add(tok)
                            fields.append(tok)
                    else:
                        break
            if len(fields) >= _MAX_STRUCT_FIELDS_PER_CASE:
                return " / ".join(fields)
    return " / ".join(fields)


def _parse_scoped_l2_cases(
    hints: tuple[Any, ...],
    scope_key: str,
) -> tuple[dict[str, dict[str, dict[tuple[str, str] | None, str]]], set[tuple[str, str]]]:
    """Parse validated same-scope l2/l1 session hints into {case_id: {target: {scope_meta: cause}}}."""
    if not _is_valid_full_scope_key(scope_key):
        return {}, set()

    cases_by_id: dict[str, dict[str, dict[tuple[str, str] | None, str]]] = {}
    conflicted_pairs: set[tuple[str, str]] = set()

    for h in hints:
        if not isinstance(h, _ScopedSessionHint):
            continue
        if h.verified or h.source_span is not None or h.level not in ("l2", "l1"):
            continue
        if not _is_valid_full_scope_key(h._validated_scope_key):
            continue
        if h._validated_scope_key != scope_key:
            continue
        if h.scope_id and not scope_key.endswith(f"|{h.scope_id}"):
            continue

        for raw_line in h.text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            m = _L2_UNRESOLVED_LINE_RE.match(line)
            if not m:
                continue
            target = m.group("target").strip()
            if not _is_valid_scope_target(target):
                continue
            declared = [c.strip() for c in m.group("cases").split(",") if c.strip()]
            if not declared or any(not _is_valid_case_id(c) for c in declared):
                continue
            declared_ordered = sorted(set(declared), key=len, reverse=True)
            rest = re.split(
                r"\s+/\s+(?:結果未確認:|未解決実行(?:\s|$))",
                m.group("rest"),
                maxsplit=1,
            )[0].strip()
            if not rest:
                continue

            chunks_by_entry: dict[tuple[str, tuple[str, str] | None], list[str]] = {}
            current_entry: tuple[str, tuple[str, str] | None] | None = None
            for piece in re.split(r"\s*;\s*", rest):
                piece = piece.strip()
                if not piece:
                    continue
                matched = False
                for cid in declared_ordered:
                    if piece.startswith(f"{cid}:"):
                        matched = True
                        current_entry = (cid, None)
                        detail_part = piece[len(cid) + 1 :].strip()
                        if detail_part:
                            chunks_by_entry.setdefault(current_entry, []).append(detail_part)
                        break
                    if piece.startswith(f"{cid}["):
                        matched = True
                        tag_m = _SCOPE_TAG_PREFIX_RE.fullmatch(piece[len(cid) :])
                        if not tag_m:
                            conflicted_pairs.add((target, cid))
                            current_entry = None
                            break
                        scope_meta = _validate_scope_metadata_values(
                            tag_m.group("rev"), tag_m.group("cond")
                        )
                        if scope_meta is None:
                            conflicted_pairs.add((target, cid))
                            current_entry = None
                            break
                        current_entry = (cid, scope_meta)
                        detail_part = tag_m.group("detail").strip()
                        if detail_part:
                            chunks_by_entry.setdefault(current_entry, []).append(detail_part)
                        break
                if not matched and current_entry is not None:
                    chunks_by_entry.setdefault(current_entry, []).append(piece)

            for (cid, scope_meta), chunks in chunks_by_entry.items():
                if (target, cid) in conflicted_pairs:
                    continue
                structured = _extract_structured_cause(chunks)
                if not structured:
                    continue
                by_target = cases_by_id.setdefault(cid, {})
                by_scope = by_target.setdefault(target, {})
                prev = by_scope.get(scope_meta)
                if prev is not None and prev != structured:
                    conflicted_pairs.add((target, cid))
                else:
                    by_scope[scope_meta] = structured

    return cases_by_id, conflicted_pairs


def _final_user_index_and_text(rows: list[dict[str, Any]]) -> tuple[int | None, str]:
    for idx in range(len(rows) - 1, -1, -1):
        if rows[idx].get("role") == "user":
            return idx, _extract_plain_text(rows[idx])
    return None, ""


def _extract_continuation_cases(final_user_text: str) -> list[str]:
    if not final_user_text:
        return []
    unquoted = _QUOTED_TEXT_RE.sub("", final_user_text)
    found: list[str] = []
    seen: set[str] = set()
    for pat in (_CONT_JP_RE, _CONT_EN_RE):
        for m in pat.finditer(unquoted):
            cid = m.group("case").strip()
            if cid and cid not in seen:
                seen.add(cid)
                found.append(cid)
    return found


def _has_task_decision_intent(final_user_text: str) -> bool:
    if not final_user_text:
        return False
    unquoted = _QUOTED_TEXT_RE.sub("", final_user_text)
    return bool(_TASK_DECISION_INTENT_RE.search(unquoted))


def _has_next_work_intent(final_user_text: str) -> bool:
    if not final_user_text:
        return False
    unquoted = _QUOTED_TEXT_RE.sub("", final_user_text)
    return bool(_NEXT_WORK_INTENT_RE.search(unquoted))


def _has_explicit_restart_intent(final_user_text: str) -> bool:
    return bool(
        _extract_continuation_cases(final_user_text)
        or _has_task_decision_intent(final_user_text)
        or _has_next_work_intent(final_user_text)
    )


def _parse_scoped_task_decisions(
    hints: tuple[Any, ...],
    scope_key: str,
) -> list[str]:
    """Parse verified structured task decision IDs strictly bound to scope_key."""
    if not _is_valid_full_scope_key(scope_key):
        return []
    decisions: list[str] = []
    seen: set[str] = set()
    for h in hints:
        if not isinstance(h, _ScopedSessionHint):
            continue
        if h.verified or h.source_span is not None or h.level != "task_state":
            continue
        if not _is_valid_full_scope_key(h._validated_scope_key):
            continue
        if h._validated_scope_key != scope_key:
            continue
        if h.scope_id and not scope_key.endswith(f"|{h.scope_id}"):
            continue
        for raw_line in h.text.splitlines():
            token = raw_line.strip()
            if (
                not token
                or ".." in token
                or token.startswith(".")
                or _redact_secrets(token) != token
                or not _SAFE_DECISION_TOKEN_RE.fullmatch(token)
            ):
                continue
            if token not in seen:
                seen.add(token)
                decisions.append(token)
                if len(decisions) >= _MAX_RESTART_TASK_DECISIONS:
                    return decisions
    return decisions


def _live_tool_cases(rows: list[dict[str, Any]]) -> set[str]:
    cases: set[str] = set()
    for row in rows:
        if row.get("role") != "tool":
            continue
        txt = _extract_plain_text(row)
        for m in _FAIL_LINE_RE.finditer(txt):
            cid = m.group(1).strip()
            if cid:
                cases.add(cid)
        for m in _PASS_LINE_RE.finditer(txt):
            cid = m.group(1).rstrip(":-").strip()
            if cid:
                cases.add(cid)
    return cases


def _build_restart_hint_note(
    rows: list[dict[str, Any]],
    clusters: dict[str, _TopicCluster],
    hints: tuple[Any, ...],
    scope_key: str,
) -> dict[str, Any] | None:
    """Build a non-authoritative assistant note for explicit, unambiguous continuation or task decisions."""
    if not hints:
        return None
    final_user_idx, final_user_text = _final_user_index_and_text(rows)
    if final_user_idx is None or not final_user_text:
        return None
    requested_cases = _extract_continuation_cases(final_user_text)
    wants_decisions = _has_task_decision_intent(final_user_text)
    wants_next_work = (not requested_cases) and _has_next_work_intent(final_user_text)
    if not requested_cases and not wants_decisions and not wants_next_work:
        return None

    explicit_paths = set(_PATH_RE.findall(_QUOTED_TEXT_RE.sub("", final_user_text)))
    live_targets = {t for t in clusters if t and t != "__unknown__"}
    live_cases = _live_tool_cases(rows)
    for cl in clusters.values():
        live_cases.update(cl.passed_cases)
        live_cases.update(cl.unresolved_cases.keys())
        live_cases.update(cl.missing_scoped_cases.keys())

    lines: list[str] = []
    if requested_cases or wants_next_work:
        cases_by_id, conflicted_pairs = _parse_scoped_l2_cases(hints, scope_key)
        if requested_cases and cases_by_id:
            for cid in requested_cases:
                if cid in live_cases:
                    continue
                by_target = cases_by_id.get(cid)
                if not by_target:
                    continue
                candidates = list(by_target.items())
                if explicit_paths:
                    candidates = [(t, d) for t, d in candidates if t in explicit_paths]
                if len(candidates) != 1:
                    continue
                target, by_scope = candidates[0]
                if (target, cid) in conflicted_pairs or target in live_targets:
                    continue
                entries: list[str] = []
                ordered_scopes = sorted(
                    by_scope.items(),
                    key=lambda kv: (kv[0] is None, kv[0] or ("", "")),
                )
                for scope_meta, cause in ordered_scopes:
                    if scope_meta is not None and _validate_scope_metadata_values(scope_meta[0], scope_meta[1]) is None:
                        continue
                    entries.append(_format_case_detail(cid, scope_meta, cause))
                if not entries:
                    continue
                lines.append(f"{target} / 未再検証:{cid} / {'; '.join(entries)}")
        elif wants_next_work and cases_by_id and not explicit_paths and not live_targets and not live_cases:
            for cid in sorted(cases_by_id):
                for target in sorted(cases_by_id[cid]):
                    if (target, cid) in conflicted_pairs:
                        continue
                    by_scope = cases_by_id[cid][target]
                    entries = []
                    ordered_scopes = sorted(
                        by_scope.items(),
                        key=lambda kv: (kv[0] is None, kv[0] or ("", "")),
                    )
                    for scope_meta, cause in ordered_scopes:
                        if scope_meta is not None and _validate_scope_metadata_values(scope_meta[0], scope_meta[1]) is None:
                            continue
                        entries.append(_format_case_detail(cid, scope_meta, cause))
                    if entries:
                        lines.append(f"{target} / 未再検証:{cid} / {'; '.join(entries)}")

    if wants_decisions:
        decisions = _parse_scoped_task_decisions(hints, scope_key)
        if decisions:
            live_blob = "\n".join(_extract_plain_text(r) for r in rows if isinstance(r, dict))
            for dec in decisions:
                if dec not in live_blob:
                    lines.append(f"task_decision: {dec}")

    if not lines:
        return None

    content = "[non-authoritative prior session hint; unverified]\n" + "\n".join(lines)
    return {"role": "assistant", "content": content}


def _insert_restart_hint_if_fits(
    base_rows: list[dict[str, Any]],
    note_row: dict[str, Any] | None,
    *,
    window: int,
    counter: Callable[[list[dict[str, Any]]], int] | None,
) -> list[dict[str, Any]] | None:
    if note_row is None:
        return None
    insert_idx: int | None = None
    for idx in range(len(base_rows) - 1, -1, -1):
        if base_rows[idx].get("role") == "user":
            insert_idx = idx
            break
    if insert_idx is None:
        return None
    base_tok = count_messages_tokens(base_rows, counter=counter)[0]
    candidate = base_rows[:insert_idx] + [copy.deepcopy(note_row)] + base_rows[insert_idx:]
    cand_tok = count_messages_tokens(candidate, counter=counter)[0]
    if cand_tok > window or (cand_tok - base_tok) > _MAX_RESTART_HINT_TOKENS:
        return None
    return candidate


def _emitted_levels_for_clusters(clusters: dict[str, _TopicCluster]) -> dict[str, str]:
    """Emit ONLY the compact level texts actually needed after projection/degradation."""
    if not clusters:
        return {}
    buckets: dict[str, list[str]] = {}
    for cl in clusters.values():
        if cl.relevance == "unrelated":
            continue
        if cl.degraded:
            lvl = cl.emitted_level
        elif cl.relevance == "active":
            lvl = cl.requested_level
        elif cl.relevance == "related":
            lvl = "l1"
        else:
            lvl = cl.emitted_level
        if lvl == "l2":
            buckets.setdefault("l2", []).append(_redact_secrets(cl.render_l2()))
        elif lvl == "l1":
            buckets.setdefault("l1", []).append(_redact_secrets(cl.render_l1()))
        elif lvl == "l0":
            buckets.setdefault("l0", []).append(_redact_secrets(cl.render_l0()))
    return {k: "\n".join(v) for k, v in buckets.items() if v}


def _unit_belongs_solely_to_cluster(unit: _TurnUnit, target: str) -> bool:
    if unit.kind != "tool_group" or not unit.tools or unit.has_native_state or unit.priority == 0:
        return False
    if any(it.is_current_evidence for it in unit.tools):
        return False
    return all(
        it.kind == "test_run"
        and it.test_run is not None
        and (it.test_run.target or "__unknown__") == target
        for it in unit.tools
    )


def _run_contributes_unresolved(run: _TestRun, cl: _TopicCluster) -> bool:
    run_scope_id: tuple[Any, ...] = (
        ("scope", run.scope_key)
        if run.scope_key is not None
        else ("unknown", run.unit_idx, run.msg_idx)
    )
    if run_scope_id in cl.unresolved_runs:
        return True
    if any(
        run_scope_id in cl.unresolved_scoped_cases.get(cid, {})
        for cid in run.failed_cases
    ):
        return True
    return any(
        run_scope_id in cl.missing_scoped_cases.get(cid, ())
        for cid in run.missing_cases
    )


def _item_is_protected_related_unresolved(
    item: _ToolItem,
    clusters: dict[str, _TopicCluster],
    *,
    unrepresentable_only: bool = False,
) -> bool:
    if (
        item.kind != "test_run"
        or item.test_run is None
        or item.test_run.superseded
        or not item.has_error_or_diff
    ):
        return False
    cl = clusters.get(item.test_run.target or "__unknown__")
    if cl is None or cl.relevance != "related" or not cl.has_unresolved:
        return False
    if not _run_contributes_unresolved(item.test_run, cl):
        return False
    if unrepresentable_only:
        return cl.render_l1_for_reduction() is None
    return True


def _unit_has_protected_related_unresolved(
    unit: _TurnUnit,
    clusters: dict[str, _TopicCluster],
) -> bool:
    if unit.kind != "tool_group":
        return False
    return any(
        _item_is_protected_related_unresolved(it, clusters)
        for it in unit.tools
    )


def _degrade_secondary_clusters(
    units: list[_TurnUnit],
    rows: list[dict[str, Any]],
    clusters: dict[str, _TopicCluster],
    overrides: dict[int, Any],
    *,
    target_relevance: str,
    to_level: str,
) -> bool:
    """Degrade secondary topic clusters to L1, L0, or dropped ('none') cleanly.

    Pure cluster units are replaced/dropped atomically; mixed parallel tool groups keep
    their active siblings and parallel call/result pairs intact while compacting only the
    secondary cluster's tool result in place.
    """
    changed = False
    for cl in clusters.values():
        if cl.relevance != target_relevance:
            continue
        cl_units = [
            units[idx]
            for idx in cl.unit_indices
            if not units[idx].dropped and not _unit_has_summary_row(units[idx], rows)
        ]
        if not cl_units:
            continue
        pure_units = [u for u in cl_units if _unit_belongs_solely_to_cluster(u, cl.target)]
        mixed_units = [u for u in cl_units if not _unit_belongs_solely_to_cluster(u, cl.target)]

        cluster_changed = False
        if to_level == "none":
            for u in pure_units:
                u.dropped = True
                cluster_changed = True
            for u in mixed_units:
                for it in u.tools:
                    if (
                        not it.is_current_evidence
                        and it.kind == "test_run"
                        and it.test_run is not None
                        and (it.test_run.target or "__unknown__") == cl.target
                    ):
                        overrides[it.msg_idx] = "[unrelated tool output omitted]"
                        cluster_changed = True
            if cluster_changed:
                cl.degraded = True
                cl.emitted_level = None
                changed = True
            continue

        if to_level == "l1":
            if target_relevance == "related":
                summary_opt = cl.render_l1_for_reduction()
                if summary_opt is None:
                    continue
                summary = summary_opt
                if cl.has_unresolved:
                    if pure_units:
                        orig_pure_rows = [rows[idx] for u in pure_units for idx in u.indices]
                        orig_pure_tok = count_messages_tokens(orig_pure_rows)[0]
                        repl_tok = count_messages_tokens(
                            [{"role": "assistant", "content": summary}]
                        )[0]
                        if repl_tok >= orig_pure_tok:
                            continue
                    if mixed_units:
                        mixed_over = any(
                            estimate_tokens_rough(summary) >= estimate_tokens_rough(it.text)
                            for u in mixed_units
                            for it in u.tools
                            if not it.is_current_evidence
                            and it.kind == "test_run"
                            and it.test_run is not None
                            and (it.test_run.target or "__unknown__") == cl.target
                        )
                        if mixed_over:
                            continue
            else:
                summary = cl.render_l1()
        else:
            summary = cl.render_l0()
        if pure_units:
            first = pure_units[0]
            first.replaced_by = {"role": "assistant", "content": summary}
            for extra_u in pure_units[1:]:
                extra_u.dropped = True
            cluster_changed = True
        for u in mixed_units:
            for it in u.tools:
                if (
                    not it.is_current_evidence
                    and it.kind == "test_run"
                    and it.test_run is not None
                    and (it.test_run.target or "__unknown__") == cl.target
                ):
                    overrides[it.msg_idx] = summary
                    cluster_changed = True
        if cluster_changed:
            cl.degraded = True
            cl.emitted_level = to_level
            changed = True
    return changed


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
    has_scoped_hints = _is_valid_full_scope_key(scope_key) and any(
        isinstance(h, _ScopedSessionHint) and h._validated_scope_key == scope_key
        for h in hints
    )
    if cache is not None:
        digests = tuple(_canonical_row_digest(r) for r in rows)
        hints_sig = _hints_digest(hints)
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

    if cache is not None and digests is not None:
        _uidx, _utext = _final_user_index_and_text(rows)
        skip_prefix = has_scoped_hints and _has_explicit_restart_intent(_utext)
        prefix_hit = None if skip_prefix else cache._lookup_prefix_entry(scope_key, digests, hints_sig, rows)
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

    original_tokens, _prov = count_messages_tokens(rows, counter=counter)
    overrides: dict[int, Any] = {}
    guidance_changed = _compact_historical_guidance_reads(
        units, rows, hints, overrides, scope_key=scope_key
    )
    restart_note = (
        _build_restart_hint_note(rows, clusters, hints, scope_key)
        if allow_restart_hint
        else None
    )

    def _finish(
        result: list[dict[str, Any]] | None,
        *,
        status: str,
        candidate: list[dict[str, Any]] | None,
        tokens: int,
        allow_prefix_reuse: bool = True,
    ) -> CompilationResult:
        emitted_levels = _emitted_levels_for_clusters(clusters)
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

    def _finish_reduced(
        candidate_rows: list[dict[str, Any]],
        candidate_tokens: int,
    ) -> CompilationResult:
        with_hint = _insert_restart_hint_if_fits(
            candidate_rows, restart_note, window=window, counter=counter
        )
        if with_hint is not None:
            with_hint_tokens = count_messages_tokens(with_hint, counter=counter)[0]
            return _finish(
                with_hint,
                status="fit_changed",
                candidate=with_hint,
                tokens=with_hint_tokens,
                allow_prefix_reuse=False,
            )
        return _finish(
            candidate_rows,
            status="fit_changed",
            candidate=candidate_rows,
            tokens=candidate_tokens,
        )

    # Early cleanup before hitting the window limit: trim fresh huge redundant outputs
    # while keeping first-use evidence (command/target/exit/status).
    if original_tokens <= window:
        early_changed = guidance_changed
        for unit in units:
            if unit.kind != "tool_group" or _unit_has_summary_row(unit, rows):
                continue
            for item in unit.tools:
                if (
                    item.msg_idx in overrides
                    or item.is_current_evidence
                    or item.has_error_or_diff
                    or item.is_comparison_read
                ):
                    continue
                item_tok = estimate_tokens_rough(item.text)
                if item_tok >= _EARLY_HUGE_TOKEN_THRESHOLD and (
                    item.is_duplicate_read
                    or (item.kind == "command" and item.exit_code == 0)
                    or (item.kind == "write" and item.exit_code == 0)
                    or item.kind == "search"
                ):
                    overrides[item.msg_idx] = _compact_tool_stub(item, "huge redundant output trimmed")
                    early_changed = True
        base_out = _materialize(rows, units, overrides) if early_changed else copy.deepcopy(rows)
        base_tokens = count_messages_tokens(base_out, counter=counter)[0] if early_changed else original_tokens
        if not early_changed or base_tokens <= window:
            with_hint = _insert_restart_hint_if_fits(
                base_out, restart_note, window=window, counter=counter
            )
            if with_hint is not None:
                with_hint_tokens = count_messages_tokens(with_hint, counter=counter)[0]
                return _finish(
                    with_hint,
                    status="fit_changed",
                    candidate=with_hint,
                    tokens=with_hint_tokens,
                    allow_prefix_reuse=False,
                )
            if early_changed:
                return _finish(
                    base_out,
                    status="fit_changed",
                    candidate=base_out,
                    tokens=base_tokens,
                )
            return _finish(
                None,
                status="fit_unchanged",
                candidate=base_out if materialize_unchanged else None,
                tokens=original_tokens,
            )

    # Under budget pressure (original_tokens > window):
    # Stage 0: apply any verified non-guidance source-span hints cleanly.
    hints_applied = bool(hints and _apply_verified_hints(units, rows, hints, scope_key=scope_key))
    if guidance_changed or hints_applied:
        candidate = _materialize(rows, units, overrides)
        cand_tokens = count_messages_tokens(candidate, counter=counter)[0]
        if cand_tokens <= window:
            return _finish_reduced(candidate, cand_tokens)

    # Stage 1: mechanically compact duplicate reads, spent images, verbose pure-success logs,
    # old search results, completed writes, and superseded failing runs.
    for unit in units:
        if (
            unit.dropped
            or unit.replaced_by is not None
            or unit.kind != "tool_group"
            or _unit_has_summary_row(unit, rows)
        ):
            continue
        for item in unit.tools:
            if item.is_current_evidence or item.msg_idx in overrides:
                continue
            if item.has_image and not item.has_error_or_diff:
                raw_content = rows[item.msg_idx].get("content")
                if isinstance(raw_content, list):
                    overrides[item.msg_idx] = _strip_image_parts(raw_content)
            elif item.is_duplicate_read:
                overrides[item.msg_idx] = _compact_tool_stub(item, "duplicate read omitted")
            elif item.kind == "search" and not item.has_error_or_diff:
                overrides[item.msg_idx] = _compact_tool_stub(item, "old search omitted")
            elif item.kind == "command" and item.exit_code == 0 and not item.has_error_or_diff:
                overrides[item.msg_idx] = _compact_tool_stub(item, "verbose success omitted")
            elif item.kind == "write" and item.exit_code == 0 and not item.has_error_or_diff:
                overrides[item.msg_idx] = _compact_tool_stub(item, "completed write omitted")
            elif item.kind == "test_run" and item.test_run is not None and item.test_run.superseded:
                overrides[item.msg_idx] = _compact_tool_stub(item, "cleared by matching full pass")

    candidate = _materialize(rows, units, overrides)
    cand_tokens = count_messages_tokens(candidate, counter=counter)[0]
    if cand_tokens <= window:
        return _finish_reduced(candidate, cand_tokens)

    # Stage 2: compact unreferenced non-active file reads & tighten verbose padding around
    # exit=0 errors/diffs (always keeping the error/diff neighborhood!).
    for unit in units:
        if (
            unit.dropped
            or unit.replaced_by is not None
            or unit.kind != "tool_group"
            or _unit_has_summary_row(unit, rows)
        ):
            continue
        for item in unit.tools:
            if item.is_current_evidence or item.msg_idx in overrides:
                continue
            if item.is_non_active_read:
                overrides[item.msg_idx] = _compact_tool_stub(item, "non-active read omitted")
            elif (
                item.kind != "test_run"
                and item.exit_code == 0
                and item.has_error_or_diff
                and not item.is_comparison_read
            ):
                trimmed = _extract_error_neighborhood(item.text, radius=2)
                if len(trimmed) < len(item.text):
                    overrides[item.msg_idx] = trimmed

    candidate = _materialize(rows, units, overrides)
    cand_tokens = count_messages_tokens(candidate, counter=counter)[0]
    if cand_tokens <= window:
        return _finish_reduced(candidate, cand_tokens)

    # Stage 3: degrade lower-priority secondary topic clusters progressively by relevance
    # (unrelated -> L1 -> L0 -> None; background -> L0; related -> L1) BEFORE touching active work.
    degrade_plan = (
        ("unrelated", "l1"),
        ("background", "l0"),
        ("related", "l1"),
        ("unrelated", "l0"),
        ("unrelated", "none"),
        ("background", "none"),
    )
    for rel, target_lvl in degrade_plan:
        if _degrade_secondary_clusters(
            units, rows, clusters, overrides, target_relevance=rel, to_level=target_lvl
        ):
            candidate = _materialize(rows, units, overrides)
            cand_tokens = count_messages_tokens(candidate, counter=counter)[0]
            if cand_tokens <= window:
                return _finish_reduced(candidate, cand_tokens)

    # Stage 4: drop entire atomic low-priority tool groups / superseded turns, lowest priority first.
    droppable = [
        u
        for u in units
        if not u.dropped
        and u.replaced_by is None
        and u.priority >= 2
        and not u.has_native_state
        and not _unit_has_summary_row(u, rows)
        and not _unit_has_protected_related_unresolved(u, clusters)
    ]
    droppable.sort(key=lambda u: (u.drop_tier, u.unit_idx))
    for unit in droppable:
        unit.dropped = True
        candidate = _materialize(rows, units, overrides)
        cand_tokens = count_messages_tokens(candidate, counter=counter)[0]
        if cand_tokens <= window:
            return _finish_reduced(candidate, cand_tokens)

    # Stage 5: tighten verbose non-error lines inside active test runs without losing
    # scope headers, FAIL evidence, PASS progress, or error lines. Never strip lines
    # from runs with unknown/nonzero/contradictory/unparsed state where causal lines
    # cannot be safely separated; fail back to original if budget cannot be met safely.
    for unit in units:
        if (
            unit.dropped
            or unit.replaced_by is not None
            or unit.kind != "tool_group"
            or _unit_has_summary_row(unit, rows)
        ):
            continue
        for item in unit.tools:
            if item.is_current_evidence or item.msg_idx in overrides:
                continue
            if _item_is_protected_related_unresolved(
                item, clusters, unrepresentable_only=True
            ):
                continue
            if item.kind == "test_run" and item.test_run is not None:
                r = item.test_run
                if r.exit_code is None or r.has_conflict or r.has_unparsed_failure or r.missing_cases:
                    continue
                compacted = _compact_active_run_text(item.text)
                if r.failed_cases and not all(d in compacted for d in r.failed_cases.values()):
                    continue
                if (
                    item.exit_code is not None
                    and not _RUN_HEADER_RE.search(compacted)
                    and not _EXIT_CODE_RE.search(compacted)
                ):
                    compacted = f"exit={item.exit_code}\n{compacted}"
                raw_text = _extract_plain_text(rows[item.msg_idx])
                if len(compacted) < len(raw_text):
                    overrides[item.msg_idx] = compacted

    candidate = _materialize(rows, units, overrides)
    cand_tokens = count_messages_tokens(candidate, counter=counter)[0]
    if cand_tokens <= window:
        return _finish_reduced(candidate, cand_tokens)

    # Safe reduction could not meet budget without dropping protected constraints or evidence.
    return CompilationResult(
        status="overflow",
        rows=None,
        candidate=candidate,
        tokens=cand_tokens,
        levels={},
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
