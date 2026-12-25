"""OpenViking (OV) mode detection, strict coverage verification, and non-blocking hint cache.

Rules:
- Determine OV mode from Hermes merged read-only config, never from service reachability.
- Enabled, ambiguous, or failed detection NEVER enters session-file mode.
- Replace an old span ONLY when working_memory proves exact (profile, principal, session),
  non-empty archive revision, and exact contiguous (message_uid, content_sha256) membership
  that does not split tool_call/tool pairs or touch pinned/active turns.
- Never await OV generation in select_context; drop any delayed response whose owner epoch
  no longer matches after reset/end/session switch (even with a reused session label).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping

if __package__:
    from . import selection as _selection
    from . import session_files as _session_files
    from .selection import ContextHint
    from .session_files import Scope

    try:
        from . import state_paths as _state_paths
    except ImportError:
        import state_paths as _state_paths  # type: ignore[no-redef]
else:
    import selection as _selection
    import session_files as _session_files
    from selection import ContextHint
    from session_files import Scope
    import state_paths as _state_paths

logger = logging.getLogger("hermes_context_compiler.openviking")

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_MD_HEADING_RE = re.compile(r"^\s*#+\s+.*$", re.MULTILINE)
_DEFAULT_OV_NAMESPACE = "hermes-context-compiler"
_DEFAULT_OV_TIMEOUT_SECONDS = 3.0
_MAX_OV_TIMEOUT_SECONDS = 30.0
_MAX_HTTP_RESPONSE_BYTES = 262_144
_MAX_SUMMARY_BYTES = 65_536
_SUMMARY_ALLOWED_KINDS = frozenset({"abstract", "overview"})
_SUMMARY_ALLOWED_DOC_KINDS = frozenset({"session_detail", "task_state"})
_SUMMARY_HEADER_RE = re.compile(
    r"^<!-- hcc-summary v=1 "
    r"kind=(?P<kind>abstract|overview) "
    r"doc_kind=(?P<doc_kind>session_detail|task_state) "
    r"scope=(?P<scope>[0-9a-f]{64}) "
    r"source_ver=(?P<source_ver>[^\s>]{1,256}) "
    r"source_sha256=(?P<source_sha>[0-9a-f]{64}) "
    r"sha256=(?P<sha>[0-9a-f]{64}) -->$"
)


@dataclass(frozen=True)
class OVDocumentConfig:
    """Validated compiler-owned OpenViking document store configuration."""

    base_url: str
    namespace: str
    defer_processing: bool = False
    timeout_seconds: float = _DEFAULT_OV_TIMEOUT_SECONDS


def _normalize_ov_base_url(raw_url: Any) -> str | None:
    if not isinstance(raw_url, str):
        return None
    cleaned = raw_url.strip()
    if not cleaned or any(ch in cleaned for ch in ("\x00", "\r", "\n")):
        return None
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https"):
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.query or parsed.fragment:
        return None
    if parsed.path not in ("", "/"):
        return None
    host = parsed.hostname
    if not host:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    formatted_host = f"[{host}]" if ":" in host else host
    if port is not None:
        if not (1 <= port <= 65535):
            return None
        return f"{parsed.scheme}://{formatted_host}:{port}"
    return f"{parsed.scheme}://{formatted_host}"


def _parse_compiler_ov_section(ov_cfg: Mapping[str, Any]) -> tuple[str, OVDocumentConfig | None] | None:
    """Inspect context_compiler.openviking independently of Hermes OV plugin/provider."""
    if "enabled" not in ov_cfg:
        if len(ov_cfg) == 0:
            return None
        return ("ambiguous", None)

    enabled = ov_cfg.get("enabled")
    if not isinstance(enabled, bool):
        return ("ambiguous", None)
    if not enabled:
        return None

    base_url = _normalize_ov_base_url(ov_cfg.get("base_url"))
    if base_url is None:
        return ("ambiguous", None)

    if "namespace" in ov_cfg:
        try:
            namespace = _state_paths.validate_namespace(ov_cfg.get("namespace"))
        except (ValueError, TypeError):
            return ("ambiguous", None)
    else:
        namespace = _DEFAULT_OV_NAMESPACE

    defer_processing = False
    if "defer_processing" in ov_cfg:
        raw_defer = ov_cfg.get("defer_processing")
        if not isinstance(raw_defer, bool):
            return ("ambiguous", None)
        defer_processing = raw_defer

    timeout_seconds = _DEFAULT_OV_TIMEOUT_SECONDS
    if "timeout_seconds" in ov_cfg:
        raw_timeout = ov_cfg.get("timeout_seconds")
        if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)):
            return ("ambiguous", None)
        if raw_timeout <= 0 or raw_timeout > _MAX_OV_TIMEOUT_SECONDS:
            return ("ambiguous", None)
        timeout_seconds = float(raw_timeout)

    return (
        "enabled",
        OVDocumentConfig(
            base_url=base_url,
            namespace=namespace,
            defer_processing=defer_processing,
            timeout_seconds=timeout_seconds,
        ),
    )


def _normalize_disabled_plugins(plugins_cfg: Any) -> set[str]:
    out: set[str] = set()
    if not isinstance(plugins_cfg, Mapping):
        return out
    raw = plugins_cfg.get("disabled")
    if isinstance(raw, (list, tuple, set, frozenset)):
        for item in raw:
            if isinstance(item, str) and item.strip():
                out.add(item.strip().lower())
    return out


def inspect_ov_config(
    config: Mapping[str, Any] | None = None,
) -> tuple[str, OVDocumentConfig | None]:
    """Return (mode, optional compiler OVDocumentConfig) without mutating cached config.

    Explicit ``context_compiler.openviking`` is evaluated first and is completely
    independent of Hermes's ``memory.provider`` and ``plugins.disabled`` settings.
    Local session files are allowed ONLY when mode == 'disabled' (and OVDocumentConfig is None).
    """
    cfg: Any = config
    if cfg is None:
        try:
            from hermes_cli import config as hcfg  # type: ignore[import-not-found]

            cfg = hcfg.load_config_readonly()
        except Exception:
            logger.debug("openviking mode detection failed: config unavailable")
            return ("ambiguous", None)

    if not isinstance(cfg, Mapping):
        return ("ambiguous", None)
    if isinstance(getattr(cfg, "read_error", None), BaseException):
        return ("ambiguous", None)

    cc_cfg = cfg.get("context_compiler")
    if cc_cfg is not None:
        if not isinstance(cc_cfg, Mapping):
            return ("ambiguous", None)
        ov_cfg = cc_cfg.get("openviking")
        if ov_cfg is not None:
            if not isinstance(ov_cfg, Mapping):
                return ("ambiguous", None)
            parsed = _parse_compiler_ov_section(ov_cfg)
            if parsed is not None:
                return parsed

    memory_cfg = cfg.get("memory")
    if memory_cfg is None:
        return ("disabled", None)
    if not isinstance(memory_cfg, Mapping):
        return ("ambiguous", None)

    provider = memory_cfg.get("provider", "")
    if provider is None:
        provider = ""
    if not isinstance(provider, str):
        return ("ambiguous", None)

    norm = provider.strip().lower()
    if norm != "openviking":
        # MCP-only config (mcp_servers.openviking) without memory.provider == 'openviking'
        # does not activate the OV memory provider.
        return ("disabled", None)

    disabled = _normalize_disabled_plugins(cfg.get("plugins"))
    if "openviking" in disabled:
        return ("disabled", None)
    return ("enabled", None)


def resolve_ov_document_config(
    config: Mapping[str, Any] | None = None,
) -> OVDocumentConfig | None:
    """Return validated compiler-owned OVDocumentConfig when explicitly enabled, else None."""
    _mode, ov_cfg = inspect_ov_config(config)
    return ov_cfg


def detect_ov_mode(config: Mapping[str, Any] | None = None) -> str:
    """Return 'enabled', 'disabled', or 'ambiguous' without mutating cached config."""
    mode, _ov_cfg = inspect_ov_config(config)
    return mode


def allows_session_files(mode: str) -> bool:
    """Return True ONLY when OV is provably disabled/unconfigured."""
    return mode == "disabled"


def canonical_row_content_sha256(row: Mapping[str, Any]) -> str:
    """Stable SHA256 digest of a message row's role, content, and tool calls/IDs.

    Excludes persistence-only metadata (message_uid, _row_id, etc.) so canonical history
    rows and stripped assembled request rows share the exact same content digest.
    """
    payload = {
        "role": row.get("role"),
        "name": row.get("name"),
        "content": row.get("content"),
        "tool_call_id": row.get("tool_call_id"),
        "tool_calls": row.get("tool_calls"),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()


def _field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _compact_overview_text(raw_text: str) -> str:
    """Select compact model-facing facts from a human-prose archive overview."""
    cleaned = _MD_HEADING_RE.sub("", raw_text)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    return " / ".join(lines)


def _span_splits_tool_group(rows: list[dict[str, Any]], start: int, end: int) -> bool:
    """Reject any span that partially overlaps an assistant(tool_calls)+tool group."""
    i = 0
    n = len(rows)
    while i < n:
        r = rows[i]
        if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list) and r.get("tool_calls"):
            j = i + 1
            while j < n and rows[j].get("role") == "tool":
                j += 1
            # Group covers [i, j). Partial overlap if it intersects [start, end) without being contained.
            intersects = i < end and j > start
            contained = i >= start and j <= end
            if intersects and not contained:
                return True
            i = j
            continue
        i += 1
    return False


def _match_unique_span(
    history: list[dict[str, Any]],
    covered_rows: list[Any],
) -> tuple[int, int] | None:
    expected: list[tuple[str, str]] = []
    for entry in covered_rows:
        uid = _field(entry, "message_uid")
        digest = _field(entry, "content_sha256")
        if not isinstance(uid, str) or not uid.strip():
            return None
        if not isinstance(digest, str) or not _HEX64_RE.match(digest):
            return None
        expected.append((uid, digest))

    if not expected or len(expected) > len(history):
        return None

    hist_sigs = [
        (r.get("message_uid") if isinstance(r, Mapping) else None, canonical_row_content_sha256(r) if isinstance(r, Mapping) else "")
        for r in history
    ]
    k = len(expected)
    matches: list[tuple[int, int]] = []
    for start in range(0, len(history) - k + 1):
        if hist_sigs[start : start + k] == expected:
            matches.append((start, start + k))
    if len(matches) != 1:
        return None
    span = matches[0]
    if _span_splits_tool_group(history, span[0], span[1]):
        return None
    return span


def _map_span_to_assembled(
    history: list[dict[str, Any]],
    hist_span: tuple[int, int],
    assembled_rows: list[dict[str, Any]],
) -> tuple[int, int] | None:
    start, end = hist_span
    target_sigs = [
        (history[i].get("role"), canonical_row_content_sha256(history[i]))
        for i in range(start, end)
    ]
    asm_sigs = [
        (r.get("role") if isinstance(r, Mapping) else None, canonical_row_content_sha256(r) if isinstance(r, Mapping) else "")
        for r in assembled_rows
    ]
    k = len(target_sigs)
    matches: list[tuple[int, int]] = []
    for i in range(0, len(assembled_rows) - k + 1):
        if asm_sigs[i : i + k] == target_sigs:
            matches.append((i, i + k))
    if len(matches) != 1:
        return None
    span = matches[0]
    if _span_splits_tool_group(assembled_rows, span[0], span[1]):
        return None
    return span


def covered_hint(
    scope: Scope,
    history: list[dict[str, Any]],
    working_memory: object,
    *,
    assembled_rows: list[dict[str, Any]] | None = None,
) -> tuple[ContextHint, tuple[int, int]] | None:
    """Verify scope and exact archive coverage before admitting any span replacement."""
    if not isinstance(scope, tuple) or len(scope) != 3:
        return None
    home, principal, session_id = scope
    if not (isinstance(home, str) and home and isinstance(principal, str) and principal and isinstance(session_id, str) and session_id):
        return None
    if not isinstance(history, list) or not history:
        return None
    if working_memory is None or isinstance(working_memory, (str, bytes, int, float, bool, list, tuple)):
        return None

    wm_home = _field(working_memory, "profile_home")
    wm_principal = _field(working_memory, "principal")
    if wm_principal is None:
        wm_principal = _field(working_memory, "user_id")
    wm_session = _field(working_memory, "session_id")

    if not (isinstance(wm_home, str) and wm_home and isinstance(wm_principal, str) and wm_principal and isinstance(wm_session, str) and wm_session):
        logger.debug("openviking hint rejected: incomplete scope fields")
        return None

    if os.path.realpath(wm_home) != os.path.realpath(home):
        logger.debug("openviking hint rejected: profile mismatch")
        return None
    if wm_principal != principal or wm_session != session_id:
        logger.debug("openviking hint rejected: identity or session mismatch")
        return None

    archive = _field(working_memory, "latest_archive_overview")
    if archive is None or isinstance(archive, (str, bytes, int, float, bool, list, tuple)):
        return None

    archive_rev = _field(archive, "archive_revision")
    if not isinstance(archive_rev, str) or not archive_rev.strip():
        return None

    raw_overview = _field(archive, "overview")
    if raw_overview is None:
        raw_overview = _field(archive, "summary")
    if not isinstance(raw_overview, str) or not raw_overview.strip():
        return None

    covered_rows = _field(archive, "covered_rows")
    if not isinstance(covered_rows, list) or not covered_rows:
        return None

    hist_span = _match_unique_span(history, covered_rows)
    if hist_span is None:
        logger.debug("openviking hint rejected: unverified or ambiguous history span")
        return None

    target_span = hist_span
    if assembled_rows is not None:
        mapped = _map_span_to_assembled(history, hist_span, assembled_rows)
        if mapped is None:
            logger.debug("openviking hint rejected: assembled request mapping ambiguous")
            return None
        target_span = mapped

    compact = _compact_overview_text(raw_overview)
    if not compact:
        return None

    hint = ContextHint(
        text=compact,
        level="l1",
        source_span=target_span,
        verified=True,
        scope_id=session_id,
    )
    return hint, target_span


class OVHintCache:
    """Transient per-session OV working_memory cache with epoch-gated async delivery.

    Every reset, session end, or session start increments ``_epoch``, guaranteeing a
    delayed async response from a prior session can never attach to a new owner even
    when the same session label is reused.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._epoch: int = 0
        self._active_scope: Scope | None = None
        self._latest_wm: object | None = None

    def begin_session(self, scope: Scope | None) -> int:
        with self._lock:
            self._epoch += 1
            self._active_scope = scope
            self._latest_wm = None
            return self._epoch

    def reset(self) -> None:
        with self._lock:
            self._epoch += 1
            self._active_scope = None
            self._latest_wm = None

    def end(self) -> None:
        self.reset()

    def current_ticket(self) -> tuple[int, Scope | None]:
        with self._lock:
            return self._epoch, self._active_scope

    def deliver_async(self, ticket_epoch: int, ticket_scope: Scope, working_memory: object) -> bool:
        with self._lock:
            if ticket_epoch != self._epoch or self._active_scope is None or ticket_scope != self._active_scope:
                return False
            self._latest_wm = working_memory
            return True

    def get_latest(self, scope: Scope) -> object | None:
        with self._lock:
            if self._active_scope is None or scope != self._active_scope:
                return None
            return self._latest_wm


# ---------------------------------------------------------------------------
# Compiler-owned OpenViking scoped work-state document HTTP client
# ---------------------------------------------------------------------------


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP 3xx redirects on direct OV API calls."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise urllib.error.HTTPError(req.full_url, code, f"redirect refused ({code})", headers, fp)


def _direct_http_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirectHandler(),
    )


def ov_document_uri(
    cfg: OVDocumentConfig,
    doc_scope: _session_files.DocumentScope,
    rel_path: str,
) -> str:
    """Build deterministic scoped OV document URI matching local relative layout."""
    ns = _state_paths.validate_namespace(cfg.namespace)
    u_seg, p_seg, a_seg = doc_scope.root_segments
    cleaned = rel_path.lstrip("/")
    return f"viking://resources/{ns}/context-compiler/{u_seg}/{p_seg}/{a_seg}/{cleaned}"


def _ov_http_request_json(
    cfg: OVDocumentConfig,
    method: str,
    endpoint: str,
    *,
    query: Mapping[str, str] | None = None,
    body_obj: Mapping[str, Any] | None = None,
) -> tuple[int | None, dict[str, Any] | None]:
    url = f"{cfg.base_url}{endpoint}"
    if query:
        url = f"{url}?{urllib.parse.urlencode(query)}"
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    if body_obj is not None:
        data = json.dumps(body_obj, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = _direct_http_opener()
    try:
        with opener.open(req, timeout=cfg.timeout_seconds) as resp:
            raw = resp.read(_MAX_HTTP_RESPONSE_BYTES + 1)
            if len(raw) > _MAX_HTTP_RESPONSE_BYTES:
                return None, None
            text = raw.decode("utf-8", errors="strict")
            payload = json.loads(text) if text else None
            return int(resp.status), payload if isinstance(payload, dict) else None
    except urllib.error.HTTPError as err:
        code = int(err.code)
        try:
            raw = err.read(_MAX_HTTP_RESPONSE_BYTES)
            text = raw.decode("utf-8", errors="replace")
            payload = json.loads(text) if text else None
        except Exception:
            payload = None
        finally:
            err.close()
        return code, payload if isinstance(payload, dict) else None
    except Exception:
        logger.debug("openviking document HTTP request failed")
        return None, None


def _ov_stat(cfg: OVDocumentConfig, uri: str) -> tuple[str, Any]:
    """GET /api/v1/fs/stat -> ('ok', timestamp_version) | ('missing', None) | ('error', None)."""
    status, payload = _ov_http_request_json(cfg, "GET", "/api/v1/fs/stat", query={"uri": uri})
    if status == 404:
        return "missing", None
    if status != 200 or not isinstance(payload, dict) or payload.get("status") != "ok":
        return "error", None
    result = payload.get("result")
    if not isinstance(result, dict):
        return "error", None
    ts_version = result.get("timestamp_version")
    if isinstance(ts_version, bool) or not isinstance(ts_version, (str, int, float)):
        return "error", None
    if not str(ts_version).strip():
        return "error", None
    return "ok", ts_version


def _ov_read(cfg: OVDocumentConfig, uri: str) -> tuple[str, str | None]:
    """GET /api/v1/content/read -> ('ok', content_str) | ('missing', None) | ('transport_error', None) | ('error', None)."""
    status, payload = _ov_http_request_json(cfg, "GET", "/api/v1/content/read", query={"uri": uri})
    if status is None:
        return "transport_error", None
    if status == 404:
        return "missing", None
    if status != 200 or not isinstance(payload, dict) or payload.get("status") != "ok":
        return "error", None
    content = payload.get("result")
    if not isinstance(content, str) or not content.strip():
        return "error", None
    if content.lstrip().startswith("[Directory") or "is not ready]" in content:
        return "error", None
    return "ok", content


def _ov_scope_root_uri(
    cfg: OVDocumentConfig,
    doc_scope: _session_files.DocumentScope,
) -> str:
    ns = _state_paths.validate_namespace(cfg.namespace)
    u_seg, p_seg, a_seg = doc_scope.root_segments
    return f"viking://resources/{ns}/context-compiler/{u_seg}/{p_seg}/{a_seg}"


def _ov_parent_dir_uri(
    cfg: OVDocumentConfig,
    doc_scope: _session_files.DocumentScope,
    uri: str,
) -> str | None:
    """Derive immediate parent directory URI strictly inside doc_scope's u_/p_/a_ root."""
    if not isinstance(uri, str) or not uri or "\x00" in uri or ".." in uri or uri.endswith("/"):
        return None
    try:
        scope_root = _ov_scope_root_uri(cfg, doc_scope)
    except (ValueError, TypeError):
        return None
    prefix = f"{scope_root}/"
    if not uri.startswith(prefix):
        return None
    rel = uri[len(prefix) :]
    if "/" not in rel:
        return None
    parent_rel, filename = rel.rsplit("/", 1)
    if not parent_rel or not filename or not filename.endswith(".md"):
        return None
    parent_uri = f"{scope_root}/{parent_rel}"
    if not parent_uri.startswith(prefix):
        return None
    return parent_uri


def _ov_mkdir(cfg: OVDocumentConfig, dir_uri: str) -> str:
    """POST /api/v1/fs/mkdir -> 'ok' | 'error' (200 or 409 already-exists are both ok)."""
    status, payload = _ov_http_request_json(
        cfg,
        "POST",
        "/api/v1/fs/mkdir",
        body_obj={"uri": dir_uri},
    )
    if status == 409:
        return "ok"
    if status is None or not (200 <= status < 300):
        return "error"
    if isinstance(payload, dict) and payload.get("status") not in (None, "ok"):
        return "error"
    return "ok"


def _ov_create_if_absent(
    cfg: OVDocumentConfig,
    doc_scope: _session_files.DocumentScope,
    uri: str,
    content: str,
) -> str:
    """Atomic create via POST /api/v1/content/batch-write with root_uri and if_absent=True.

    If root_uri does not exist yet (HTTP 404), creates missing scoped ancestor dirs via
    POST /api/v1/fs/mkdir (200 or 409 already-exists) and retries batch-write once.
    Returns 'ok' | 'conflict' | 'error'.
    """
    parent_uri = _ov_parent_dir_uri(cfg, doc_scope, uri)
    if parent_uri is None:
        return "error"

    body: dict[str, Any] = {
        "root_uri": parent_uri,
        "operations": [
            {
                "uri": uri,
                "content": content,
                "mode": "create",
                "if_absent": True,
            }
        ],
        "wait": False,
        "defer_processing": cfg.defer_processing,
    }

    status, payload = _ov_http_request_json(
        cfg, "POST", "/api/v1/content/batch-write", body_obj=body
    )
    if status == 404:
        if _ov_mkdir(cfg, parent_uri) != "ok":
            return "error"
        status, payload = _ov_http_request_json(
            cfg, "POST", "/api/v1/content/batch-write", body_obj=body
        )

    if status == 409:
        logger.debug("openviking document create skipped due to 409 conflict")
        return "conflict"
    if status is None or not (200 <= status < 300):
        return "error"
    if not isinstance(payload, dict) or payload.get("status") != "ok":
        return "error"
    return "ok"


def _ov_write(
    cfg: OVDocumentConfig,
    uri: str,
    content: str,
    *,
    mode: str,
    expected_timestamp_version: Any = None,
) -> str:
    """POST /api/v1/content/write (CAS replace only) -> 'ok' | 'conflict' | 'error'."""
    if mode != "replace" or expected_timestamp_version is None:
        return "error"
    body: dict[str, Any] = {
        "uri": uri,
        "content": content,
        "mode": "replace",
        "expected_timestamp_version": expected_timestamp_version,
        "wait": False,
        "defer_processing": cfg.defer_processing,
    }

    status, payload = _ov_http_request_json(cfg, "POST", "/api/v1/content/write", body_obj=body)
    if status == 409:
        logger.debug("openviking document write skipped due to 409 conflict")
        return "conflict"
    if status is None or not (200 <= status < 300):
        return "error"
    if isinstance(payload, dict) and payload.get("status") not in (None, "ok"):
        return "error"
    return "ok"


def delete_ov_document(cfg: OVDocumentConfig, uri: str) -> str:
    """DELETE /api/v1/fs?uri=...&recursive=false&wait=false -> 'ok' | 'missing' | 'error'."""
    if (
        not isinstance(uri, str)
        or not uri.startswith("viking://resources/")
        or "\x00" in uri
        or ".." in uri
    ):
        return "error"
    status, payload = _ov_http_request_json(
        cfg,
        "DELETE",
        "/api/v1/fs",
        query={"uri": uri, "recursive": "false", "wait": "false"},
    )
    if status == 404:
        return "missing"
    if status is None or not (200 <= status < 300):
        return "error"
    if isinstance(payload, dict) and payload.get("status") not in (None, "ok"):
        return "error"
    return "ok"


def _ov_save_one(
    cfg: OVDocumentConfig,
    doc_scope: _session_files.DocumentScope,
    uri: str,
    build_content: Callable[[str | None], str | None],
) -> str:
    """Stat, verify/merge, and CAS-create/replace a single OV document with one bounded retry.

    Returns 'ok' | 'skip' | 'conflict' | 'error'.
    """
    st, ts_version = _ov_stat(cfg, uri)
    if st == "error":
        return "error"
    if st == "missing":
        new_text = build_content(None)
        if new_text is None:
            return "skip"
        res = _ov_create_if_absent(cfg, doc_scope, uri, new_text)
    else:
        rd_st, existing = _ov_read(cfg, uri)
        if rd_st != "ok" or existing is None:
            return "error"
        new_text = build_content(existing)
        if new_text is None:
            return "skip"
        if new_text == existing:
            return "ok"
        res = _ov_write(
            cfg,
            uri,
            new_text,
            mode="replace",
            expected_timestamp_version=ts_version,
        )

    if res != "conflict":
        return res

    # Single bounded retry on create conflict or stale replace 409:
    # re-stat + re-read, verify scope/integrity and merge via build_content, CAS replace.
    retry_st, retry_ts = _ov_stat(cfg, uri)
    if retry_st != "ok" or retry_ts is None:
        return "error"
    retry_rd, retry_existing = _ov_read(cfg, uri)
    if retry_rd != "ok" or retry_existing is None:
        return "error"
    merged_text = build_content(retry_existing)
    if merged_text is None:
        return "skip"
    if merged_text == retry_existing:
        return "ok"
    retry_res = _ov_write(
        cfg,
        uri,
        merged_text,
        mode="replace",
        expected_timestamp_version=retry_ts,
    )
    if retry_res == "conflict":
        logger.debug("openviking document CAS retry conflicted; dropping update to preserve peer state")
    return retry_res


@dataclass(frozen=True)
class OVSummaryFetchResult:
    """Explicit outcome of a bounded non-blocking OV abstract/overview fetch.

    status:
      - "ok": non-empty, non-placeholder summary text returned by OV
      - "not_ready": HTTP 404, missing, empty, or OV placeholder ([Directory ... is not ready])
      - "rejected_scope": URI rejected before HTTP (mixed-access parent or foreign scope)
      - "transport_error": network/timeout/oversized failure
      - "error": unexpected HTTP/protocol error
    """

    status: str
    kind: str  # "abstract" | "overview"
    uri: str
    text: str | None = None


@dataclass(frozen=True)
class OVVerifiedSummaryResult:
    """Result of fetching and verifying an OV generated summary against live document state.

    status:
      - "verified": fresh, same-scope, sanitized summary verified against live document stat & digest
      - "not_ready": summary endpoint returned 404, empty, or OV placeholder ([Directory ... is not ready])
      - "rejected_scope": URI is a mixed-access parent or outside doc_scope (never requested)
      - "stale": target document is missing/deleted, timestamp_version drifted, or source_sha256 mismatched
      - "unproven": summary lacks valid same-scope provenance & freshness binding metadata
      - "unsafe": summary failed sanitization (grants, instructions, AGENTS/skills, secrets, invalid lines)
      - "transport_error": network/timeout failure
      - "error": protocol/stat error
    """

    status: str
    kind: str  # "abstract" | "overview"
    uri: str
    lines: tuple[str, ...] = ()


def _is_ov_not_ready_placeholder(text: str) -> bool:
    if not isinstance(text, str):
        return True
    stripped = text.strip()
    if not stripped:
        return True
    lowered = stripped.lower()
    return stripped.startswith("[Directory") or "is not ready]" in lowered


def _encode_source_version(version: Any) -> str | None:
    if isinstance(version, bool) or not isinstance(version, (str, int, float)):
        return None
    raw = str(version).strip()
    if not raw or "\x00" in raw or "\r" in raw or "\n" in raw:
        return None
    encoded = urllib.parse.quote(raw, safe=".:-_T+")
    if not encoded or len(encoded) > 256:
        return None
    return encoded


def _summary_body_sha256(
    *,
    kind: str,
    doc_kind: str,
    scope_digest: str,
    encoded_source_ver: str,
    source_sha256: str,
    body: str,
) -> str:
    payload = (
        f"hcc-summary-v1\nkind={kind}\ndoc_kind={doc_kind}\n"
        f"scope={scope_digest}\nsource_ver={encoded_source_ver}\n"
        f"source_sha256={source_sha256}\n\n{body}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def is_allowed_summary_uri(
    cfg: OVDocumentConfig,
    doc_scope: _session_files.DocumentScope,
    uri: Any,
) -> str | None:
    """Return allowed doc_kind ('session_detail' | 'task_state') iff uri is an exact same-scope leaf URI.

    Strictly rejects any parent directory URI (including u_*, p_*, a_*, agents/, tasks/,
    tasks/<board>/) and any foreign user/profile/access/agent/task/session URI so mixed-access
    parent summaries are never requested or consumed.
    """
    if not isinstance(uri, str) or not uri or "\x00" in uri or ".." in uri or uri.endswith("/"):
        return None
    try:
        detail_uri = ov_document_uri(cfg, doc_scope, doc_scope.session_rel_path)
    except (ValueError, TypeError):
        return None
    if uri == detail_uri:
        return "session_detail"
    if doc_scope.task is not None and doc_scope.task_state_rel_path is not None:
        try:
            task_uri = ov_document_uri(cfg, doc_scope, doc_scope.task_state_rel_path)
        except (ValueError, TypeError):
            return None
        if uri == task_uri:
            return "task_state"
    return None


_OV_NOT_READY_ERROR_TOKENS = (
    "not found",
    "not_found",
    "not ready",
    "not_ready",
    "does not exist",
    "no such file",
    "not a directory",
    "only for director",
    "only supported for director",
)


def _payload_indicates_not_ready(payload: Any) -> bool:
    if not isinstance(payload, Mapping):
        return False
    parts = [
        payload.get("error"),
        payload.get("detail"),
        payload.get("message"),
        payload.get("code"),
    ]
    blob = " ".join(str(p) for p in parts if p is not None).lower()
    if not blob:
        return False
    return any(tok in blob for tok in _OV_NOT_READY_ERROR_TOKENS)


def _ov_fetch_summary_raw(
    cfg: OVDocumentConfig,
    uri: str,
    *,
    kind: str,
) -> OVSummaryFetchResult:
    """Direct bounded GET /api/v1/content/{abstract,overview} (no proxy, no redirect, non-blocking)."""
    if kind == "abstract":
        endpoint = "/api/v1/content/abstract"
    elif kind == "overview":
        endpoint = "/api/v1/content/overview"
    else:
        return OVSummaryFetchResult(status="error", kind=kind, uri=uri, text=None)

    status, payload = _ov_http_request_json(cfg, "GET", endpoint, query={"uri": uri})
    if status is None:
        return OVSummaryFetchResult(status="transport_error", kind=kind, uri=uri, text=None)
    if status == 404:
        return OVSummaryFetchResult(status="not_ready", kind=kind, uri=uri, text=None)
    if status != 200:
        if status in (400, 422, 500) and _payload_indicates_not_ready(payload):
            return OVSummaryFetchResult(status="not_ready", kind=kind, uri=uri, text=None)
        return OVSummaryFetchResult(status="error", kind=kind, uri=uri, text=None)
    if not isinstance(payload, dict):
        return OVSummaryFetchResult(status="error", kind=kind, uri=uri, text=None)
    if payload.get("status") != "ok":
        if _payload_indicates_not_ready(payload):
            return OVSummaryFetchResult(status="not_ready", kind=kind, uri=uri, text=None)
        return OVSummaryFetchResult(status="error", kind=kind, uri=uri, text=None)
    content = payload.get("result")
    if content is None:
        return OVSummaryFetchResult(status="not_ready", kind=kind, uri=uri, text=None)
    if not isinstance(content, str):
        return OVSummaryFetchResult(status="error", kind=kind, uri=uri, text=None)
    if _is_ov_not_ready_placeholder(content):
        return OVSummaryFetchResult(status="not_ready", kind=kind, uri=uri, text=None)
    return OVSummaryFetchResult(status="ok", kind=kind, uri=uri, text=content)


def fetch_ov_abstract(
    cfg: OVDocumentConfig,
    doc_scope: _session_files.DocumentScope,
    uri: str,
) -> OVSummaryFetchResult:
    """Bounded non-blocking GET /api/v1/content/abstract for a strictly scoped leaf URI only."""
    if is_allowed_summary_uri(cfg, doc_scope, uri) is None:
        return OVSummaryFetchResult(status="rejected_scope", kind="abstract", uri=str(uri), text=None)
    return _ov_fetch_summary_raw(cfg, uri, kind="abstract")


def fetch_ov_overview(
    cfg: OVDocumentConfig,
    doc_scope: _session_files.DocumentScope,
    uri: str,
) -> OVSummaryFetchResult:
    """Bounded non-blocking GET /api/v1/content/overview for a strictly scoped leaf URI only."""
    if is_allowed_summary_uri(cfg, doc_scope, uri) is None:
        return OVSummaryFetchResult(status="rejected_scope", kind="overview", uri=str(uri), text=None)
    return _ov_fetch_summary_raw(cfg, uri, kind="overview")


def _sanitize_summary_lines(body: str, *, doc_kind: str) -> tuple[str, ...] | None:
    """Strictly validate summary lines; reject transcripts, grants, instructions, AGENTS/skills, and secrets."""
    if not isinstance(body, str) or not body.strip():
        return None
    if _is_ov_not_ready_placeholder(body):
        return None
    if "<!-- hcc-summary" in body or "<!-- hcc-doc" in body:
        return None
    if _selection._redact_secrets(body) != body:
        return None

    out: list[str] = []
    seen: set[str] = set()
    limit = (
        _session_files._MAX_WORK_FACTS
        if doc_kind == "session_detail"
        else _session_files._MAX_TASK_DECISIONS
    )

    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            # Allow only fixed neutral structural headings without forbidden content.
            if _session_files._FORBIDDEN_DECISION_RE.search(line):
                return None
            if line not in ("# Summary", "## Work Facts", "## Decisions"):
                return None
            continue
        item = line[2:].strip() if line.startswith("- ") else line
        if not item:
            return None
        if doc_kind == "session_detail":
            if _session_files._FORBIDDEN_DECISION_RE.search(item):
                return None
            cleaned = _session_files._sanitize_work_fact_line(item)
            if cleaned is None:
                return None
            if cleaned != item:
                return None
            if cleaned not in seen:
                seen.add(cleaned)
                out.append(cleaned)
        elif doc_kind == "task_state":
            dec = _session_files._validate_decision_value(item)
            if dec is None:
                return None
            if dec not in seen:
                seen.add(dec)
                out.append(dec)
        else:
            return None
        if len(out) > limit:
            return None

    return tuple(out) if out else None


def render_verified_ov_summary(
    doc_scope: _session_files.DocumentScope,
    *,
    kind: str,
    doc_kind: str,
    source_version: Any,
    source_doc_text: str,
    lines: tuple[str, ...] | list[str],
) -> str:
    """Render a provenance- and freshness-bound summary envelope for a verified live OV document."""
    if kind not in _SUMMARY_ALLOWED_KINDS:
        raise ValueError(f"invalid summary kind: {kind!r}")
    if doc_kind not in _SUMMARY_ALLOWED_DOC_KINDS:
        raise ValueError(f"invalid summary doc_kind: {doc_kind!r}")
    if doc_kind == "session_detail":
        rel_path = doc_scope.session_rel_path
    else:
        if doc_scope.task is None or doc_scope.task_state_rel_path is None:
            raise ValueError("task_state summary requires a task scope")
        rel_path = doc_scope.task_state_rel_path

    encoded_ver = _encode_source_version(source_version)
    if encoded_ver is None:
        raise ValueError("invalid source_version")
    if not isinstance(source_doc_text, str) or not source_doc_text.strip():
        raise ValueError("invalid source_doc_text")
    source_sha = hashlib.sha256(source_doc_text.encode("utf-8")).hexdigest()

    body_lines = [f"- {ln}" for ln in lines]
    body = "\n".join(body_lines) + "\n"
    if _sanitize_summary_lines(body, doc_kind=doc_kind) is None:
        raise ValueError("summary lines failed strict sanitization")

    scope_digest = _session_files._doc_scope_digest(doc_scope, doc_kind, rel_path)
    body_sha = _summary_body_sha256(
        kind=kind,
        doc_kind=doc_kind,
        scope_digest=scope_digest,
        encoded_source_ver=encoded_ver,
        source_sha256=source_sha,
        body=body,
    )
    header = (
        f"<!-- hcc-summary v=1 kind={kind} doc_kind={doc_kind} "
        f"scope={scope_digest} source_ver={encoded_ver} "
        f"source_sha256={source_sha} sha256={body_sha} -->"
    )
    return f"{header}\n{body}"


def verify_ov_summary(
    raw_text: str,
    doc_scope: _session_files.DocumentScope,
    *,
    kind: str,
    doc_kind: str,
    uri: str,
    live_version: Any,
    live_doc_text: str | None,
) -> OVVerifiedSummaryResult:
    """Verify same-scope provenance, freshness against live doc version/digest, and sanitization."""
    if kind not in _SUMMARY_ALLOWED_KINDS or doc_kind not in _SUMMARY_ALLOWED_DOC_KINDS:
        return OVVerifiedSummaryResult(status="error", kind=kind, uri=uri)
    if _is_ov_not_ready_placeholder(raw_text):
        return OVVerifiedSummaryResult(status="not_ready", kind=kind, uri=uri)
    if len(raw_text.encode("utf-8", "replace")) > _MAX_SUMMARY_BYTES:
        return OVVerifiedSummaryResult(status="unsafe", kind=kind, uri=uri)

    encoded_live_ver = _encode_source_version(live_version)
    if encoded_live_ver is None or not isinstance(live_doc_text, str) or not live_doc_text.strip():
        return OVVerifiedSummaryResult(status="stale", kind=kind, uri=uri)

    if doc_kind == "session_detail":
        rel_path = doc_scope.session_rel_path
        if _session_files.parse_session_detail_doc(live_doc_text, doc_scope) is None:
            return OVVerifiedSummaryResult(status="stale", kind=kind, uri=uri)
    else:
        if doc_scope.task is None or doc_scope.task_state_rel_path is None:
            return OVVerifiedSummaryResult(status="rejected_scope", kind=kind, uri=uri)
        rel_path = doc_scope.task_state_rel_path
        if _session_files.parse_task_state_doc(live_doc_text, doc_scope) is None:
            return OVVerifiedSummaryResult(status="stale", kind=kind, uri=uri)

    nl = raw_text.find("\n")
    if nl <= 0:
        return OVVerifiedSummaryResult(status="unproven", kind=kind, uri=uri)
    header_line = raw_text[:nl]
    body = raw_text[nl + 1 :]
    if not body.strip() or "<!-- hcc-summary" in body or "<!-- hcc-doc" in body:
        return OVVerifiedSummaryResult(status="unproven", kind=kind, uri=uri)

    m = _SUMMARY_HEADER_RE.fullmatch(header_line)
    if not m:
        return OVVerifiedSummaryResult(status="unproven", kind=kind, uri=uri)
    if m.group("kind") != kind or m.group("doc_kind") != doc_kind:
        return OVVerifiedSummaryResult(status="unproven", kind=kind, uri=uri)

    expected_scope = _session_files._doc_scope_digest(doc_scope, doc_kind, rel_path)
    if m.group("scope") != expected_scope:
        return OVVerifiedSummaryResult(status="unproven", kind=kind, uri=uri)

    recorded_ver = m.group("source_ver")
    recorded_source_sha = m.group("source_sha")
    recorded_sha = m.group("sha")
    expected_sha = _summary_body_sha256(
        kind=kind,
        doc_kind=doc_kind,
        scope_digest=expected_scope,
        encoded_source_ver=recorded_ver,
        source_sha256=recorded_source_sha,
        body=body,
    )
    if recorded_sha != expected_sha:
        return OVVerifiedSummaryResult(status="unproven", kind=kind, uri=uri)

    live_source_sha = hashlib.sha256(live_doc_text.encode("utf-8")).hexdigest()
    if recorded_ver != encoded_live_ver or recorded_source_sha != live_source_sha:
        return OVVerifiedSummaryResult(status="stale", kind=kind, uri=uri)

    sanitized = _sanitize_summary_lines(body, doc_kind=doc_kind)
    if sanitized is None:
        return OVVerifiedSummaryResult(status="unsafe", kind=kind, uri=uri)

    return OVVerifiedSummaryResult(status="verified", kind=kind, uri=uri, lines=sanitized)


def load_verified_ov_summary(
    cfg: OVDocumentConfig,
    doc_scope: _session_files.DocumentScope,
    uri: str,
    *,
    kind: str = "overview",
    live_version: Any = None,
    live_doc_text: str | None = None,
) -> OVVerifiedSummaryResult:
    """Fetch and strictly verify a same-scope OV abstract/overview summary without blocking.

    Never requests mixed-access parent URIs, cleanly omits not-ready/placeholder responses,
    and rejects stale, post-deletion, unproven, or unsafe summaries.
    """
    if kind not in _SUMMARY_ALLOWED_KINDS:
        return OVVerifiedSummaryResult(status="error", kind=kind, uri=str(uri))
    doc_kind = is_allowed_summary_uri(cfg, doc_scope, uri)
    if doc_kind is None:
        return OVVerifiedSummaryResult(status="rejected_scope", kind=kind, uri=str(uri))

    fetched = _ov_fetch_summary_raw(cfg, uri, kind=kind)
    if fetched.status != "ok" or fetched.text is None:
        return OVVerifiedSummaryResult(status=fetched.status, kind=kind, uri=uri)

    cur_version = live_version
    if cur_version is None:
        st, ts_ver = _ov_stat(cfg, uri)
        if st == "missing":
            return OVVerifiedSummaryResult(status="stale", kind=kind, uri=uri)
        if st != "ok":
            return OVVerifiedSummaryResult(status="error", kind=kind, uri=uri)
        cur_version = ts_ver

    cur_doc_text = live_doc_text
    if cur_doc_text is None:
        rd_st, raw_doc = _ov_read(cfg, uri)
        if rd_st == "missing":
            return OVVerifiedSummaryResult(status="stale", kind=kind, uri=uri)
        if rd_st == "transport_error":
            return OVVerifiedSummaryResult(status="transport_error", kind=kind, uri=uri)
        if rd_st != "ok" or raw_doc is None:
            return OVVerifiedSummaryResult(status="error", kind=kind, uri=uri)
        cur_doc_text = raw_doc

    return verify_ov_summary(
        fetched.text,
        doc_scope,
        kind=kind,
        doc_kind=doc_kind,
        uri=uri,
        live_version=cur_version,
        live_doc_text=cur_doc_text,
    )


def _merge_verified_summary_lines(
    primary: tuple[str, ...],
    verified: OVVerifiedSummaryResult,
    *,
    limit: int,
) -> tuple[str, ...]:
    if verified.status != "verified" or not verified.lines:
        return primary
    out = list(primary)
    seen = set(out)
    for line in verified.lines:
        if line not in seen and len(out) < limit:
            seen.add(line)
            out.append(line)
    return tuple(out)


def load_ov_documents(
    cfg: OVDocumentConfig,
    doc_scope: _session_files.DocumentScope,
) -> _session_files.LoadedDocuments:
    """Direct known reads of scoped OV work-state documents; never falls back to local files.

    Optionally consumes a same-scope OV overview summary ONLY when it passes strict
    non-blocking provenance, freshness (matching live timestamp_version & digest), and
    sanitization checks; not-ready, stale, unproven, or unsafe summaries are omitted cleanly.
    """
    session_facts: tuple[str, ...] = ()
    task_decisions: tuple[str, ...] = ()

    detail_uri = ov_document_uri(cfg, doc_scope, doc_scope.session_rel_path)
    st_d, raw_d = _ov_read(cfg, detail_uri)
    if st_d == "transport_error":
        return _session_files.LoadedDocuments()
    if st_d == "ok" and raw_d is not None:
        parsed_facts = _session_files.parse_session_detail_doc(raw_d, doc_scope)
        if parsed_facts:
            summary_d = load_verified_ov_summary(
                cfg,
                doc_scope,
                detail_uri,
                kind="overview",
                live_doc_text=raw_d,
            )
            session_facts = _merge_verified_summary_lines(
                parsed_facts,
                summary_d,
                limit=_session_files._MAX_WORK_FACTS,
            )

    if doc_scope.task is not None and doc_scope.task_state_rel_path is not None:
        task_uri = ov_document_uri(cfg, doc_scope, doc_scope.task_state_rel_path)
        st_t, raw_t = _ov_read(cfg, task_uri)
        if st_t == "ok" and raw_t is not None:
            parsed_task = _session_files.parse_task_state_doc(raw_t, doc_scope)
            if parsed_task is not None and parsed_task.decisions:
                summary_t = load_verified_ov_summary(
                    cfg,
                    doc_scope,
                    task_uri,
                    kind="overview",
                    live_doc_text=raw_t,
                )
                task_decisions = _merge_verified_summary_lines(
                    parsed_task.decisions,
                    summary_t,
                    limit=_session_files._MAX_TASK_DECISIONS,
                )

    return _session_files.LoadedDocuments(
        session_facts=session_facts,
        task_decisions=task_decisions,
    )


def save_ov_documents(
    cfg: OVDocumentConfig,
    doc_scope: _session_files.DocumentScope,
    update: _session_files.WorkStateUpdate,
) -> None:
    """Persist scoped work-state documents to OV using CAS replace/create; never writes locally."""
    if not update.has_content:
        return

    wrote_detail = False
    if update.work_facts:
        detail_uri = ov_document_uri(cfg, doc_scope, doc_scope.session_rel_path)

        def _build_detail(existing: str | None) -> str | None:
            if existing is not None and _session_files.parse_session_detail_doc(existing, doc_scope) is None:
                return None
            return _session_files.render_session_detail_doc(doc_scope, update.work_facts)

        res = _ov_save_one(cfg, doc_scope, detail_uri, _build_detail)
        if res == "error":
            return
        wrote_detail = res == "ok"
        if wrote_detail:
            agent_uri = ov_document_uri(cfg, doc_scope, doc_scope.agent_state_rel_path)
            session_ref = doc_scope.session_rel_path

            def _build_agent_state(existing: str | None) -> str | None:
                prev_refs: tuple[str, ...] = ()
                if existing is not None:
                    parsed = _session_files.parse_agent_state_doc(existing, doc_scope)
                    if parsed is None:
                        return None
                    prev_refs = parsed
                merged = _session_files.merge_agent_refs(prev_refs, session_ref)
                return _session_files.render_agent_state_doc(doc_scope, merged)

            if _ov_save_one(cfg, doc_scope, agent_uri, _build_agent_state) == "error":
                return

    if doc_scope.task is not None and doc_scope.task_state_rel_path is not None:
        if update.decisions or update.work_facts:
            task_uri = ov_document_uri(cfg, doc_scope, doc_scope.task_state_rel_path)
            session_ref_opt = doc_scope.session_rel_path if wrote_detail else None

            def _build_task_state(existing: str | None) -> str | None:
                prev_state: _session_files.ParsedTaskState | None = None
                if existing is not None:
                    prev_state = _session_files.parse_task_state_doc(existing, doc_scope)
                    if prev_state is None:
                        return None
                merged = _session_files.merge_task_state(prev_state, update, session_ref=session_ref_opt)
                return _session_files.render_task_state_doc(doc_scope, merged)

            _ov_save_one(cfg, doc_scope, task_uri, _build_task_state)
