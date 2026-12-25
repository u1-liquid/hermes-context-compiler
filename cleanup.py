"""Safe retention and single-target cleanup for scoped compiler work-state documents.

Supports both local disabled-OV storage and direct compiler-owned OpenViking (OV)
document storage without cross-backend fallback:
- Local backend is used ONLY when ``openviking.inspect_ov_config(config)`` returns
  ``("disabled", None)``.
- OV backend is used when ``("enabled", OVDocumentConfig)`` is returned, and NEVER
  reads, writes, stats, lists, or creates any local ``context-compiler/`` path.
- Ambiguous or unsupported OV configurations fail closed with zero deletions and
  zero local I/O.
- Periodic scheduling is opt-in and disabled by default (``DEFAULT_SCHEDULE_ENABLED = False``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Sequence

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

if __package__:
    from . import openviking as _openviking
    from . import session_files as _session_files

    try:
        from . import state_paths as _state_paths
    except ImportError:
        import state_paths as _state_paths  # type: ignore[no-redef]
else:
    import openviking as _openviking
    import session_files as _session_files
    import state_paths as _state_paths

logger = logging.getLogger("hermes_context_compiler.cleanup")

DEFAULT_LIMITS: Mapping[str, int] = MappingProxyType(
    {
        "ordinary_session": 30,
        "task_session_detail": 14,
        "task_state": 90,
    }
)
DEFAULT_SCHEDULE_ENABLED: bool = False

_VALID_KINDS = frozenset(DEFAULT_LIMITS.keys())
_DAY_SECONDS = 86_400.0
_PLACEHOLDER_AGENT_ID = "cleanup"
_PLACEHOLDER_SESSION_ID = "cleanup"


@dataclass(frozen=True)
class CleanupConfig:
    """Resolved retention limits and opt-in periodic schedule setting."""

    limits: Mapping[str, int] = DEFAULT_LIMITS
    schedule_enabled: bool = DEFAULT_SCHEDULE_ENABLED


@dataclass(frozen=True)
class ScopeFilter:
    """Trusted host scope identifying a single owner/profile/access isolation root."""

    home: str
    principal: str
    access_scope: str


@dataclass(frozen=True)
class RecordMetadata:
    """Authoritative retention metadata for one candidate compiler document."""

    kind: str
    rel_path: str
    last_used_at: float | None = None
    task_status: str | None = None
    task_completed_at: float | None = None
    pinned: bool = False


@dataclass(frozen=True)
class CleanupCandidate:
    """Verified eligible deletion target captured during preview."""

    kind: str
    rel_path: str
    elapsed_days: float
    backend: str
    fingerprint: str
    target_uri: str | None = None


@dataclass(frozen=True)
class CleanupDecision:
    """Non-deletion outcome (skip or error) recorded during preview or apply."""

    kind: str
    rel_path: str
    action: str
    reason: str


@dataclass(frozen=True)
class CleanupPlan:
    """Immutable dry-run cleanup plan produced by preview()."""

    scope: ScopeFilter
    backend: str
    limits: Mapping[str, int]
    now: float
    candidates: tuple[CleanupCandidate, ...] = ()
    skipped: tuple[CleanupDecision, ...] = ()
    errors: tuple[CleanupDecision, ...] = ()
    dry_run: bool = True


@dataclass(frozen=True)
class CleanupReport:
    """Execution summary produced by apply()."""

    dry_run: bool
    backend: str = "none"
    deleted: tuple[str, ...] = ()
    skipped: tuple[CleanupDecision, ...] = ()
    errors: tuple[CleanupDecision, ...] = ()


def _is_valid_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def _is_valid_timestamp(value: Any) -> bool:
    return _is_valid_number(value) and float(value) > 0.0


def _is_valid_limit(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value > 0


def eligible(kind: str, elapsed_days: float, limits: Mapping[str, int]) -> bool:
    """Return True iff kind, elapsed_days, and limits[kind] are valid and elapsed_days >= limits[kind]."""
    if not isinstance(kind, str) or kind not in _VALID_KINDS:
        return False
    if not _is_valid_number(elapsed_days) or float(elapsed_days) < 0.0:
        return False
    if not isinstance(limits, Mapping) or kind not in limits:
        return False
    limit = limits[kind]
    if not _is_valid_limit(limit):
        return False
    return float(elapsed_days) >= float(limit)


def _validate_limits_mapping(raw_limits: Any, *, allow_partial: bool) -> Mapping[str, int]:
    if not isinstance(raw_limits, Mapping):
        raise ValueError("cleanup limits must be a mapping")
    merged: dict[str, int] = dict(DEFAULT_LIMITS) if allow_partial else {}
    for key, val in raw_limits.items():
        if not isinstance(key, str) or key not in _VALID_KINDS:
            raise ValueError(f"unknown cleanup limit kind: {key!r}")
        if not _is_valid_limit(val):
            raise ValueError(f"cleanup limit for {key!r} must be a positive int")
        merged[key] = val
    if not allow_partial and set(merged.keys()) != _VALID_KINDS:
        raise ValueError("cleanup limits must specify all valid kinds")
    return MappingProxyType(merged)


def resolve_cleanup_config(
    config: Mapping[str, Any] | None = None,
) -> CleanupConfig:
    """Resolve retention limits and opt-in scheduling from config (disabled by default)."""
    cfg: Any = config
    if cfg is None:
        try:
            from hermes_cli import config as hcfg  # type: ignore[import-not-found]

            cfg = hcfg.load_config_readonly()
        except Exception:
            return CleanupConfig(limits=DEFAULT_LIMITS, schedule_enabled=DEFAULT_SCHEDULE_ENABLED)

    if not isinstance(cfg, Mapping):
        return CleanupConfig(limits=DEFAULT_LIMITS, schedule_enabled=DEFAULT_SCHEDULE_ENABLED)
    if isinstance(getattr(cfg, "read_error", None), BaseException):
        return CleanupConfig(limits=DEFAULT_LIMITS, schedule_enabled=DEFAULT_SCHEDULE_ENABLED)

    cc_cfg = cfg.get("context_compiler")
    if cc_cfg is None:
        return CleanupConfig(limits=DEFAULT_LIMITS, schedule_enabled=DEFAULT_SCHEDULE_ENABLED)
    if not isinstance(cc_cfg, Mapping):
        raise ValueError("context_compiler config section must be a mapping")

    cleanup_cfg = cc_cfg.get("cleanup")
    if cleanup_cfg is None:
        return CleanupConfig(limits=DEFAULT_LIMITS, schedule_enabled=DEFAULT_SCHEDULE_ENABLED)
    if not isinstance(cleanup_cfg, Mapping):
        raise ValueError("context_compiler.cleanup config section must be a mapping")

    schedule_enabled = DEFAULT_SCHEDULE_ENABLED
    if "schedule_enabled" in cleanup_cfg:
        raw_sched = cleanup_cfg.get("schedule_enabled")
        if not isinstance(raw_sched, bool):
            raise ValueError("context_compiler.cleanup.schedule_enabled must be a bool")
        schedule_enabled = raw_sched

    limits: Mapping[str, int] = DEFAULT_LIMITS
    if "limits" in cleanup_cfg and cleanup_cfg.get("limits") is not None:
        limits = _validate_limits_mapping(cleanup_cfg.get("limits"), allow_partial=True)

    return CleanupConfig(limits=limits, schedule_enabled=schedule_enabled)


def _evaluate_record(
    record: Any,
    *,
    now: float,
    limits: Mapping[str, int],
) -> tuple[float | None, str | None]:
    """Evaluate metadata eligibility strictly against authoritative timestamps and protections."""
    if not isinstance(record, RecordMetadata):
        return None, "invalid_record"
    if not _is_valid_timestamp(now):
        return None, "invalid_now"
    if not isinstance(record.kind, str) or record.kind not in _VALID_KINDS:
        return None, "invalid_kind"
    if not isinstance(record.pinned, bool):
        return None, "invalid_pinned"
    if record.pinned:
        return None, "pinned"

    if record.kind == "ordinary_session":
        if not _is_valid_timestamp(record.last_used_at):
            return None, "missing_timestamp"
        elapsed_days = (float(now) - float(record.last_used_at)) / _DAY_SECONDS
    else:
        if not isinstance(record.task_status, str) or record.task_status.strip().lower() != "completed":
            return None, "task_not_completed"
        if not _is_valid_timestamp(record.task_completed_at):
            return None, "missing_timestamp"
        elapsed_days = (float(now) - float(record.task_completed_at)) / _DAY_SECONDS

    if not eligible(record.kind, elapsed_days, limits):
        return None, "not_eligible"
    return elapsed_days, None


def _parse_and_bind_doc_scope(
    scope: ScopeFilter,
    kind: str,
    rel_path: str,
) -> tuple[_session_files.DocumentScope, str] | None:
    """Validate strict expirable path layout and bind it to a trusted DocumentScope."""
    if not isinstance(scope, ScopeFilter):
        return None
    if not isinstance(scope.home, str) or not scope.home or "\x00" in scope.home:
        return None
    if not isinstance(scope.principal, str) or not scope.principal or "\x00" in scope.principal:
        return None
    if not isinstance(rel_path, str) or not rel_path:
        return None
    if (
        "\x00" in rel_path
        or "\\" in rel_path
        or rel_path.startswith("/")
        or rel_path.endswith("/")
        or "//" in rel_path
        or ".." in rel_path
    ):
        return None

    try:
        safe_access = _state_paths.validate_access_scope(scope.access_scope)
    except (ValueError, TypeError):
        return None

    canon_home = os.path.realpath(scope.home)
    if not canon_home:
        return None

    parts = rel_path.split("/")
    try:
        if kind == "ordinary_session":
            if len(parts) != 4 or parts[0] != "agents" or parts[2] != "sessions" or not parts[3].endswith(".md"):
                return None
            agent = _state_paths.validate_component(parts[1], "agent")
            session = _state_paths.validate_component(parts[3][:-3], "session")
            if _state_paths.session_path(agent, session, None) != rel_path:
                return None
            return (
                _session_files.DocumentScope(
                    home=canon_home,
                    principal=scope.principal,
                    access_scope=safe_access,
                    agent_id=agent,
                    session_id=session,
                    task=None,
                ),
                "session_detail",
            )

        if kind == "task_session_detail":
            if len(parts) != 5 or parts[0] != "tasks" or not parts[4].endswith(".md"):
                return None
            board = _state_paths.validate_component(parts[1], "board")
            task_id = _state_paths.validate_component(parts[2], "task_id")
            agent = _state_paths.validate_component(parts[3], "agent")
            session = _state_paths.validate_component(parts[4][:-3], "session")
            if _state_paths.session_path(agent, session, (board, task_id)) != rel_path:
                return None
            return (
                _session_files.DocumentScope(
                    home=canon_home,
                    principal=scope.principal,
                    access_scope=safe_access,
                    agent_id=agent,
                    session_id=session,
                    task=(board, task_id),
                ),
                "session_detail",
            )

        if kind == "task_state":
            if len(parts) != 4 or parts[0] != "tasks" or parts[3] != "state.md":
                return None
            board = _state_paths.validate_component(parts[1], "board")
            task_id = _state_paths.validate_component(parts[2], "task_id")
            if _state_paths.task_state_path((board, task_id)) != rel_path:
                return None
            return (
                _session_files.DocumentScope(
                    home=canon_home,
                    principal=scope.principal,
                    access_scope=safe_access,
                    agent_id=_PLACEHOLDER_AGENT_ID,
                    session_id=_PLACEHOLDER_SESSION_ID,
                    task=(board, task_id),
                ),
                "task_state",
            )
    except (ValueError, TypeError):
        return None

    return None


def _verify_doc_integrity(
    raw_text: str,
    doc_scope: _session_files.DocumentScope,
    expected_doc_kind: str,
) -> bool:
    if expected_doc_kind == "session_detail":
        return _session_files.parse_session_detail_doc(raw_text, doc_scope) is not None
    if expected_doc_kind == "task_state":
        return _session_files.parse_task_state_doc(raw_text, doc_scope) is not None
    return False


def _read_local_doc_with_fingerprint(
    parent_fd: int,
    filename: str,
) -> tuple[str, str | None, str | None]:
    """Read an owned 0600 regular non-symlink local doc without modifying mtime."""
    flags = (
        os.O_RDONLY
        | os.O_NOFOLLOW
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(filename, flags, dir_fd=parent_fd)
    except FileNotFoundError:
        return "missing", None, None
    except OSError:
        return "unsafe", None, None

    try:
        st = os.fstat(fd)
        max_bytes = _session_files._MAX_DOC_BYTES
        if (
            not _session_files._check_owned_mode(st, is_dir=False)
            or st.st_size <= 0
            or st.st_size > max_bytes
        ):
            return "unsafe", None, None

        chunks: list[bytes] = []
        remaining = max_bytes + 1
        while remaining > 0:
            chunk = os.read(fd, min(8192, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        if len(raw) > max_bytes or len(raw) != st.st_size:
            return "unsafe", None, None
        text = raw.decode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        fingerprint = f"{st.st_mtime_ns}:{st.st_size}:{digest}"
        return "ok", text, fingerprint
    except (OSError, UnicodeDecodeError):
        return "unsafe", None, None
    finally:
        os.close(fd)


def _resolve_backend(
    config: Mapping[str, Any] | None,
) -> tuple[str, _openviking.OVDocumentConfig | None]:
    """Return ('local', None) | ('openviking', OVDocumentConfig) | ('none', None)."""
    mode, ov_cfg = _openviking.inspect_ov_config(config)
    if mode == "disabled" and ov_cfg is None:
        return "local", None
    if mode == "enabled" and ov_cfg is not None:
        return "openviking", ov_cfg
    return "none", None


def preview(
    scope: ScopeFilter,
    *,
    config: Mapping[str, Any] | None = None,
    records: Iterable[RecordMetadata] = (),
    now: float | None = None,
    limits: Mapping[str, int] | None = None,
) -> CleanupPlan:
    """Build a non-mutating dry-run cleanup plan for verified same-scope targets."""
    effective_now = time.time() if now is None else now
    if not _is_valid_timestamp(effective_now):
        return CleanupPlan(
            scope=scope,
            backend="none",
            limits=DEFAULT_LIMITS,
            now=0.0,
            errors=(CleanupDecision(kind="", rel_path="", action="error", reason="invalid_now"),),
            dry_run=True,
        )

    backend, ov_cfg = _resolve_backend(config)
    if backend == "none":
        return CleanupPlan(
            scope=scope,
            backend="none",
            limits=DEFAULT_LIMITS,
            now=float(effective_now),
            errors=(
                CleanupDecision(
                    kind="",
                    rel_path="",
                    action="error",
                    reason="ambiguous_or_unsupported_ov_config",
                ),
            ),
            dry_run=True,
        )

    try:
        if limits is not None:
            effective_limits = _validate_limits_mapping(limits, allow_partial=False)
        else:
            effective_limits = resolve_cleanup_config(config).limits
    except (ValueError, TypeError):
        return CleanupPlan(
            scope=scope,
            backend="none",
            limits=DEFAULT_LIMITS,
            now=float(effective_now),
            errors=(CleanupDecision(kind="", rel_path="", action="error", reason="invalid_cleanup_config"),),
            dry_run=True,
        )

    record_list = list(records)
    path_counts: dict[str, int] = {}
    for rec in record_list:
        if isinstance(rec, RecordMetadata) and isinstance(rec.rel_path, str):
            path_counts[rec.rel_path] = path_counts.get(rec.rel_path, 0) + 1

    candidates: list[CleanupCandidate] = []
    skipped: list[CleanupDecision] = []
    errors: list[CleanupDecision] = []

    for rec in record_list:
        rec_kind = rec.kind if isinstance(rec, RecordMetadata) and isinstance(rec.kind, str) else ""
        rec_path = rec.rel_path if isinstance(rec, RecordMetadata) and isinstance(rec.rel_path, str) else ""

        if rec_path and path_counts.get(rec_path, 0) > 1:
            skipped.append(
                CleanupDecision(kind=rec_kind, rel_path=rec_path, action="skip", reason="duplicate_record")
            )
            continue

        elapsed_days, skip_reason = _evaluate_record(
            rec,
            now=float(effective_now),
            limits=effective_limits,
        )
        if skip_reason is not None or elapsed_days is None:
            skipped.append(
                CleanupDecision(
                    kind=rec_kind,
                    rel_path=rec_path,
                    action="skip",
                    reason=skip_reason or "not_eligible",
                )
            )
            continue

        bound = _parse_and_bind_doc_scope(scope, rec.kind, rec.rel_path)
        if bound is None:
            skipped.append(
                CleanupDecision(kind=rec.kind, rel_path=rec.rel_path, action="skip", reason="invalid_path")
            )
            continue
        doc_scope, expected_doc_kind = bound

        if backend == "local":
            opened = _session_files._open_scoped_parent_dir(doc_scope, rec.rel_path, create=False)
            if opened is None:
                skipped.append(
                    CleanupDecision(
                        kind=rec.kind,
                        rel_path=rec.rel_path,
                        action="skip",
                        reason="missing_or_unsafe_parent",
                    )
                )
                continue
            parent_fd, filename = opened
            try:
                st_code, raw_text, fingerprint = _read_local_doc_with_fingerprint(parent_fd, filename)
            finally:
                os.close(parent_fd)

            if st_code == "missing":
                skipped.append(
                    CleanupDecision(
                        kind=rec.kind,
                        rel_path=rec.rel_path,
                        action="skip",
                        reason="missing_target",
                    )
                )
                continue
            if st_code != "ok" or raw_text is None or fingerprint is None:
                skipped.append(
                    CleanupDecision(
                        kind=rec.kind,
                        rel_path=rec.rel_path,
                        action="skip",
                        reason="unsafe_target",
                    )
                )
                continue
            if not _verify_doc_integrity(raw_text, doc_scope, expected_doc_kind):
                skipped.append(
                    CleanupDecision(
                        kind=rec.kind,
                        rel_path=rec.rel_path,
                        action="skip",
                        reason="integrity_mismatch",
                    )
                )
                continue

            candidates.append(
                CleanupCandidate(
                    kind=rec.kind,
                    rel_path=rec.rel_path,
                    elapsed_days=elapsed_days,
                    backend="local",
                    fingerprint=fingerprint,
                    target_uri=None,
                )
            )
        else:
            assert ov_cfg is not None
            uri = _openviking.ov_document_uri(ov_cfg, doc_scope, rec.rel_path)
            st_code, ts_version = _openviking._ov_stat(ov_cfg, uri)
            if st_code == "missing":
                skipped.append(
                    CleanupDecision(
                        kind=rec.kind,
                        rel_path=rec.rel_path,
                        action="skip",
                        reason="missing_target",
                    )
                )
                continue
            if st_code != "ok" or ts_version is None:
                errors.append(
                    CleanupDecision(
                        kind=rec.kind,
                        rel_path=rec.rel_path,
                        action="error",
                        reason="ov_stat_error",
                    )
                )
                continue

            rd_code, raw_text = _openviking._ov_read(ov_cfg, uri)
            if rd_code == "missing":
                skipped.append(
                    CleanupDecision(
                        kind=rec.kind,
                        rel_path=rec.rel_path,
                        action="skip",
                        reason="missing_target",
                    )
                )
                continue
            if rd_code != "ok" or raw_text is None:
                errors.append(
                    CleanupDecision(
                        kind=rec.kind,
                        rel_path=rec.rel_path,
                        action="error",
                        reason="ov_read_error",
                    )
                )
                continue

            if not _verify_doc_integrity(raw_text, doc_scope, expected_doc_kind):
                skipped.append(
                    CleanupDecision(
                        kind=rec.kind,
                        rel_path=rec.rel_path,
                        action="skip",
                        reason="integrity_mismatch",
                    )
                )
                continue

            content_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
            fingerprint = f"{ts_version}:{content_sha}"
            candidates.append(
                CleanupCandidate(
                    kind=rec.kind,
                    rel_path=rec.rel_path,
                    elapsed_days=elapsed_days,
                    backend="openviking",
                    fingerprint=fingerprint,
                    target_uri=uri,
                )
            )

    return CleanupPlan(
        scope=scope,
        backend=backend,
        limits=effective_limits,
        now=float(effective_now),
        candidates=tuple(candidates),
        skipped=tuple(skipped),
        errors=tuple(errors),
        dry_run=True,
    )


def _check_live_metadata(
    cand: CleanupCandidate,
    metadata_provider: Callable[[str], RecordMetadata | None],
    *,
    now: float,
    limits: Mapping[str, int],
) -> str | None:
    """Re-query live metadata for cand; return skip reason or None if still eligible."""
    live_rec = metadata_provider(cand.rel_path)
    if live_rec is None:
        return "missing_metadata"
    if not isinstance(live_rec, RecordMetadata):
        return "invalid_record"
    if live_rec.kind != cand.kind or live_rec.rel_path != cand.rel_path:
        return "metadata_mismatch"
    _elapsed, skip_reason = _evaluate_record(live_rec, now=now, limits=limits)
    return skip_reason


def apply(
    plan: CleanupPlan,
    *,
    config: Mapping[str, Any] | None = None,
    metadata_provider: Callable[[str], RecordMetadata | None] | None = None,
    now: float | None = None,
    dry_run: bool = False,
    before_delete: Callable[[CleanupCandidate], None] | None = None,
) -> CleanupReport:
    """Re-verify live metadata and target fingerprints, then delete single verified targets."""
    if not isinstance(plan, CleanupPlan):
        return CleanupReport(
            dry_run=bool(dry_run),
            backend="none",
            errors=(CleanupDecision(kind="", rel_path="", action="error", reason="invalid_plan"),),
        )

    effective_now = plan.now if now is None else now
    if not _is_valid_timestamp(effective_now):
        return CleanupReport(
            dry_run=bool(dry_run),
            backend="none",
            errors=(CleanupDecision(kind="", rel_path="", action="error", reason="invalid_now"),),
        )

    backend, ov_cfg = _resolve_backend(config)
    if backend == "none":
        return CleanupReport(
            dry_run=bool(dry_run),
            backend="none",
            errors=(
                CleanupDecision(
                    kind="",
                    rel_path="",
                    action="error",
                    reason="ambiguous_or_unsupported_ov_config",
                ),
            ),
        )

    if plan.backend != backend:
        return CleanupReport(
            dry_run=bool(dry_run),
            backend=backend,
            errors=(CleanupDecision(kind="", rel_path="", action="error", reason="backend_mismatch"),),
        )

    try:
        effective_limits = _validate_limits_mapping(plan.limits, allow_partial=False)
    except (ValueError, TypeError):
        return CleanupReport(
            dry_run=bool(dry_run),
            backend=backend,
            errors=(CleanupDecision(kind="", rel_path="", action="error", reason="invalid_plan_limits"),),
        )

    if dry_run:
        return CleanupReport(
            dry_run=True,
            backend=backend,
            deleted=(),
            skipped=tuple(
                CleanupDecision(
                    kind=c.kind if isinstance(c, CleanupCandidate) else "",
                    rel_path=c.rel_path if isinstance(c, CleanupCandidate) else "",
                    action="skip",
                    reason="dry_run",
                )
                for c in plan.candidates
            ),
            errors=(),
        )

    if metadata_provider is None:
        return CleanupReport(
            dry_run=False,
            backend=backend,
            deleted=(),
            skipped=tuple(
                CleanupDecision(
                    kind=c.kind if isinstance(c, CleanupCandidate) else "",
                    rel_path=c.rel_path if isinstance(c, CleanupCandidate) else "",
                    action="skip",
                    reason="missing_metadata_provider",
                )
                for c in plan.candidates
            ),
            errors=(),
        )

    if backend == "local" and (
        fcntl is None or not all(hasattr(fcntl, attr) for attr in ("flock", "LOCK_EX", "LOCK_UN"))
    ):
        return CleanupReport(
            dry_run=False,
            backend=backend,
            errors=(CleanupDecision(kind="", rel_path="", action="error", reason="flock_unsupported"),),
        )

    deleted: list[str] = []
    skipped: list[CleanupDecision] = []
    errors: list[CleanupDecision] = []

    for cand in plan.candidates:
        if not isinstance(cand, CleanupCandidate):
            skipped.append(
                CleanupDecision(kind="", rel_path="", action="skip", reason="invalid_candidate")
            )
            continue
        if cand.backend != backend:
            skipped.append(
                CleanupDecision(
                    kind=cand.kind,
                    rel_path=cand.rel_path,
                    action="skip",
                    reason="backend_mismatch",
                )
            )
            continue

        bound = _parse_and_bind_doc_scope(plan.scope, cand.kind, cand.rel_path)
        if bound is None:
            skipped.append(
                CleanupDecision(kind=cand.kind, rel_path=cand.rel_path, action="skip", reason="invalid_path")
            )
            continue
        doc_scope, expected_doc_kind = bound

        pre_skip = _check_live_metadata(
            cand,
            metadata_provider,
            now=float(effective_now),
            limits=effective_limits,
        )
        if pre_skip is not None:
            skipped.append(
                CleanupDecision(kind=cand.kind, rel_path=cand.rel_path, action="skip", reason=pre_skip)
            )
            continue

        if before_delete is not None:
            before_delete(cand)

        post_skip = _check_live_metadata(
            cand,
            metadata_provider,
            now=float(effective_now),
            limits=effective_limits,
        )
        if post_skip is not None:
            skipped.append(
                CleanupDecision(kind=cand.kind, rel_path=cand.rel_path, action="skip", reason=post_skip)
            )
            continue

        if backend == "local":
            opened = _session_files._open_scoped_parent_dir(doc_scope, cand.rel_path, create=False)
            if opened is None:
                skipped.append(
                    CleanupDecision(
                        kind=cand.kind,
                        rel_path=cand.rel_path,
                        action="skip",
                        reason="already_missing_or_unsafe_parent",
                    )
                )
                continue
            parent_fd, filename = opened
            locked = False
            try:
                assert fcntl is not None
                fcntl.flock(parent_fd, fcntl.LOCK_EX)
                locked = True

                st_code, raw_text, live_fp = _read_local_doc_with_fingerprint(parent_fd, filename)
                if st_code == "missing":
                    skipped.append(
                        CleanupDecision(
                            kind=cand.kind,
                            rel_path=cand.rel_path,
                            action="skip",
                            reason="already_missing",
                        )
                    )
                    continue
                if st_code != "ok" or raw_text is None or live_fp is None:
                    skipped.append(
                        CleanupDecision(
                            kind=cand.kind,
                            rel_path=cand.rel_path,
                            action="skip",
                            reason="unsafe_target",
                        )
                    )
                    continue
                if live_fp != cand.fingerprint:
                    skipped.append(
                        CleanupDecision(
                            kind=cand.kind,
                            rel_path=cand.rel_path,
                            action="skip",
                            reason="concurrent_modification",
                        )
                    )
                    continue
                if not _verify_doc_integrity(raw_text, doc_scope, expected_doc_kind):
                    skipped.append(
                        CleanupDecision(
                            kind=cand.kind,
                            rel_path=cand.rel_path,
                            action="skip",
                            reason="integrity_mismatch",
                        )
                    )
                    continue

                final_skip = _check_live_metadata(
                    cand,
                    metadata_provider,
                    now=float(effective_now),
                    limits=effective_limits,
                )
                if final_skip is not None:
                    skipped.append(
                        CleanupDecision(
                            kind=cand.kind,
                            rel_path=cand.rel_path,
                            action="skip",
                            reason=final_skip,
                        )
                    )
                    continue

                try:
                    os.unlink(filename, dir_fd=parent_fd)
                except FileNotFoundError:
                    skipped.append(
                        CleanupDecision(
                            kind=cand.kind,
                            rel_path=cand.rel_path,
                            action="skip",
                            reason="already_missing",
                        )
                    )
                    continue
                except OSError:
                    errors.append(
                        CleanupDecision(
                            kind=cand.kind,
                            rel_path=cand.rel_path,
                            action="error",
                            reason="unlink_failed",
                        )
                    )
                    continue

                try:
                    os.fsync(parent_fd)
                except OSError:
                    pass
                deleted.append(cand.rel_path)
            except OSError:
                errors.append(
                    CleanupDecision(
                        kind=cand.kind,
                        rel_path=cand.rel_path,
                        action="error",
                        reason="lock_or_io_failed",
                    )
                )
            finally:
                if locked and fcntl is not None:
                    try:
                        fcntl.flock(parent_fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
                os.close(parent_fd)
        else:
            assert ov_cfg is not None
            uri = _openviking.ov_document_uri(ov_cfg, doc_scope, cand.rel_path)
            if cand.target_uri is not None and cand.target_uri != uri:
                skipped.append(
                    CleanupDecision(
                        kind=cand.kind,
                        rel_path=cand.rel_path,
                        action="skip",
                        reason="uri_mismatch",
                    )
                )
                continue

            st_code, ts_version = _openviking._ov_stat(ov_cfg, uri)
            if st_code == "missing":
                skipped.append(
                    CleanupDecision(
                        kind=cand.kind,
                        rel_path=cand.rel_path,
                        action="skip",
                        reason="already_missing",
                    )
                )
                continue
            if st_code != "ok" or ts_version is None:
                errors.append(
                    CleanupDecision(
                        kind=cand.kind,
                        rel_path=cand.rel_path,
                        action="error",
                        reason="ov_stat_error",
                    )
                )
                continue

            rd_code, raw_text = _openviking._ov_read(ov_cfg, uri)
            if rd_code == "missing":
                skipped.append(
                    CleanupDecision(
                        kind=cand.kind,
                        rel_path=cand.rel_path,
                        action="skip",
                        reason="already_missing",
                    )
                )
                continue
            if rd_code != "ok" or raw_text is None:
                errors.append(
                    CleanupDecision(
                        kind=cand.kind,
                        rel_path=cand.rel_path,
                        action="error",
                        reason="ov_read_error",
                    )
                )
                continue

            live_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
            live_fp = f"{ts_version}:{live_sha}"
            if live_fp != cand.fingerprint:
                skipped.append(
                    CleanupDecision(
                        kind=cand.kind,
                        rel_path=cand.rel_path,
                        action="skip",
                        reason="concurrent_modification",
                    )
                )
                continue

            if not _verify_doc_integrity(raw_text, doc_scope, expected_doc_kind):
                skipped.append(
                    CleanupDecision(
                        kind=cand.kind,
                        rel_path=cand.rel_path,
                        action="skip",
                        reason="integrity_mismatch",
                    )
                )
                continue

            final_skip = _check_live_metadata(
                cand,
                metadata_provider,
                now=float(effective_now),
                limits=effective_limits,
            )
            if final_skip is not None:
                skipped.append(
                    CleanupDecision(
                        kind=cand.kind,
                        rel_path=cand.rel_path,
                        action="skip",
                        reason=final_skip,
                    )
                )
                continue

            del_res = _openviking.delete_ov_document(ov_cfg, uri)
            if del_res == "ok":
                deleted.append(cand.rel_path)
            elif del_res == "missing":
                skipped.append(
                    CleanupDecision(
                        kind=cand.kind,
                        rel_path=cand.rel_path,
                        action="skip",
                        reason="already_missing",
                    )
                )
            else:
                errors.append(
                    CleanupDecision(
                        kind=cand.kind,
                        rel_path=cand.rel_path,
                        action="error",
                        reason="ov_delete_error",
                    )
                )

    return CleanupReport(
        dry_run=False,
        backend=backend,
        deleted=tuple(deleted),
        skipped=tuple(skipped),
        errors=tuple(errors),
    )


def _load_records_json(path: str) -> list[RecordMetadata]:
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, list):
        raise ValueError("records JSON must be a list of objects")
    out: list[RecordMetadata] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise ValueError("each record entry must be an object")
        out.append(
            RecordMetadata(
                kind=item.get("kind", ""),
                rel_path=item.get("rel_path", ""),
                last_used_at=item.get("last_used_at"),
                task_status=item.get("task_status"),
                task_completed_at=item.get("task_completed_at"),
                pinned=item.get("pinned", False),
            )
        )
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Manual CLI entry point supporting --dry-run (default) and --apply."""
    parser = argparse.ArgumentParser(
        description="Manual retention cleanup for Hermes Context Compiler work-state documents."
    )
    parser.add_argument("--home", required=True, help="Hermes profile home directory ($HERMES_HOME)")
    parser.add_argument("--principal", required=True, help="Verified principal identifier")
    parser.add_argument("--access-scope", required=True, help="Access scope identifier")
    parser.add_argument("--records-json", required=True, help="Path to JSON array of RecordMetadata objects")
    parser.add_argument("--config-json", default=None, help="Optional path to JSON config object")
    parser.add_argument("--now", type=float, default=None, help="Optional Unix timestamp override")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--dry-run", action="store_true", default=True, help="Preview only (default)")
    mode_group.add_argument("--apply", action="store_true", default=False, help="Delete verified eligible targets")
    args = parser.parse_args(list(argv) if argv is not None else None)

    config: Mapping[str, Any] | None = None
    if args.config_json is not None:
        with open(args.config_json, "r", encoding="utf-8") as fh:
            loaded_cfg = json.load(fh)
        if not isinstance(loaded_cfg, Mapping):
            raise ValueError("config JSON must be an object")
        config = loaded_cfg

    records = _load_records_json(args.records_json)
    scope = ScopeFilter(home=args.home, principal=args.principal, access_scope=args.access_scope)
    plan = preview(scope, config=config, records=records, now=args.now)

    if not args.apply:
        payload = {
            "dry_run": True,
            "backend": plan.backend,
            "candidates": [c.rel_path for c in plan.candidates],
            "skipped": [{"rel_path": d.rel_path, "reason": d.reason} for d in plan.skipped],
            "errors": [{"rel_path": d.rel_path, "reason": d.reason} for d in plan.errors],
        }
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        return 0 if not plan.errors else 1

    live_map = {r.rel_path: r for r in _load_records_json(args.records_json)}
    report = apply(
        plan,
        config=config,
        metadata_provider=lambda rel: live_map.get(rel),
        now=args.now,
        dry_run=False,
    )
    payload = {
        "dry_run": False,
        "backend": report.backend,
        "deleted": list(report.deleted),
        "skipped": [{"rel_path": d.rel_path, "reason": d.reason} for d in report.skipped],
        "errors": [{"rel_path": d.rel_path, "reason": d.reason} for d in report.errors],
    }
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0 if not report.errors else 1


if __name__ == "__main__":
    sys.exit(main())
