"""Owner-isolated local work-state persistence used ONLY when OpenViking is disabled.

Active engine layout (requires host-supplied trusted ``agent_id`` and ``access_scope``):
``$HERMES_HOME/context-compiler/u_<hash>/p_<hash>/a_<hash>/...`` storing single-detail
session Markdown documents, agent reference indexes, and independent task state summaries
(owner-only 0700 dirs / 0600 UTF-8 files with ``hcc-doc`` scope and SHA-256 headers,
updated atomically via read-merge-replace under parent directory ``flock``).

Legacy level-file helpers (``$HERMES_HOME/context-compiler/sessions/<session_id>/{l0,l1,l2}``)
remain in this module for compatibility but are no longer called by the engine; no raw
transcript, raw tool output, or persisted permission grant is written.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import secrets
import stat
from dataclasses import dataclass
from typing import Any, Callable

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

if __package__:
    from . import selection as _selection
    from .selection import ContextHint

    try:
        from . import state_paths as _state_paths
    except ImportError:
        import state_paths as _state_paths  # type: ignore[no-redef]
else:
    import selection as _selection
    from selection import ContextHint
    import state_paths as _state_paths

logger = logging.getLogger("hermes_context_compiler.session_files")

Scope = tuple[str, str, str]  # (canonical_hermes_home, verified_principal, session_id)

VALID_LEVELS: tuple[str, ...] = ("l0", "l1", "l2")
_VALID_LEVEL_SET = frozenset(VALID_LEVELS)
_SAFE_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_LOCAL_SINGLE_USER_PLATFORMS = frozenset({"cli", "tui", "local"})
_MAX_LEVEL_BYTES = 65_536
_FORMAT_HEADER = "hcc-state v=1"
_EXPECTED_META_KEYS = frozenset({"gen", "scope", "members", "level", "sha256"})


def _is_safe_session_id(session_id: str) -> bool:
    if not isinstance(session_id, str) or not session_id:
        return False
    if "\x00" in session_id or "/" in session_id or "\\" in session_id:
        return False
    if session_id in (".", "..") or ".." in session_id:
        return False
    return bool(_SAFE_SESSION_ID_RE.match(session_id))


def _canonical_scope(scope: Scope) -> tuple[str, str, str, str] | None:
    if not isinstance(scope, tuple) or len(scope) != 3:
        return None
    raw_home, principal, session_id = scope
    if not isinstance(raw_home, str) or not raw_home or "\x00" in raw_home:
        return None
    if not isinstance(principal, str) or not principal or "\x00" in principal:
        return None
    if not _is_safe_session_id(session_id):
        return None
    home = os.path.realpath(raw_home)
    if not home or not os.path.isdir(home):
        return None
    digest = hashlib.sha256(f"v1\0{home}\0{principal}\0{session_id}".encode("utf-8")).hexdigest()
    return home, principal, session_id, digest


def resolve_scope(
    *,
    hermes_home: str,
    session_id: str,
    platform: str = "",
    had_bound_user: bool = False,
) -> tuple[Scope | None, bool]:
    """Resolve (Scope, observed_bound_user) per operation without ambient fallbacks.

    Consults Hermes's ``gateway.session_context.bound_session_env`` when available so
    ambient ``os.environ`` values are never trusted as session ownership. On messaging
    surfaces or after a previously bound user disappears, returns ``(None, had_bound_user)``
    so callers fall back to current request rows only.
    """
    if not hermes_home or "\x00" in hermes_home or not _is_safe_session_id(session_id):
        return None, had_bound_user
    canonical_home = os.path.realpath(hermes_home)
    if not canonical_home or not os.path.isdir(canonical_home):
        return None, had_bound_user

    bound_user = ""
    bound_actor = ""
    bound_platform = ""
    is_messaging = False

    try:
        from gateway import session_context as _sc  # type: ignore[import-not-found]

        bound_user = str(_sc.bound_session_env("HERMES_SESSION_USER_ID") or "").strip()
        bound_actor = str(_sc.bound_session_env("HERMES_SESSION_ACTOR_ID") or "").strip()
        bound_platform = str(_sc.bound_session_env("HERMES_SESSION_PLATFORM") or "").strip().lower()
        is_messaging = bool(_sc.session_is_messaging_surface())
    except Exception:
        # Hermes gateway context module unavailable in standalone unit tests.
        pass

    norm_platform = (platform or "").strip().lower()
    if norm_platform and norm_platform not in _LOCAL_SINGLE_USER_PLATFORMS:
        is_messaging = True
    if bound_platform and bound_platform not in _LOCAL_SINGLE_USER_PLATFORMS:
        is_messaging = True

    if bound_user or bound_actor:
        if bound_user and bound_actor and bound_user != bound_actor:
            principal = f"user:{bound_user}:actor:{bound_actor}"
        elif bound_user:
            principal = f"user:{bound_user}"
        else:
            principal = f"actor:{bound_actor}"
        return (canonical_home, principal, session_id), True

    # Never fall back to local owner after a bound user was observed, or on messaging/unknown surfaces.
    if had_bound_user or is_messaging:
        return None, had_bound_user

    if norm_platform in _LOCAL_SINGLE_USER_PLATFORMS:
        return (canonical_home, f"local:{os.geteuid()}:{canonical_home}", session_id), False

    return None, had_bound_user


def _check_owned_mode(st: os.stat_result, *, is_dir: bool) -> bool:
    if is_dir:
        if not stat.S_ISDIR(st.st_mode):
            return False
    else:
        if not stat.S_ISREG(st.st_mode):
            return False
    if st.st_uid != os.geteuid():
        return False
    # Reject any group/other permission bits (require owner-only 0700 / 0600 or stricter).
    if (st.st_mode & 0o077) != 0:
        return False
    return True


def _open_checked_subdir(parent_fd: int, name: str, *, create: bool) -> int | None:
    flags = (
        os.O_RDONLY
        | os.O_DIRECTORY
        | os.O_NOFOLLOW
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(name, flags, dir_fd=parent_fd)
    except FileNotFoundError:
        if not create:
            return None
        try:
            os.mkdir(name, 0o700, dir_fd=parent_fd)
        except FileExistsError:
            pass
        except OSError:
            return None
        try:
            fd = os.open(name, flags, dir_fd=parent_fd)
        except OSError:
            return None
    except OSError:
        return None

    try:
        st = os.fstat(fd)
        if not _check_owned_mode(st, is_dir=True):
            os.close(fd)
            return None
        return fd
    except OSError:
        os.close(fd)
        return None


def _open_session_dir(home: str, session_id: str, *, create: bool) -> int | None:
    flags = (
        os.O_RDONLY
        | os.O_DIRECTORY
        | os.O_NOFOLLOW
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        home_fd = os.open(home, flags)
    except OSError:
        return None

    cur_fd = home_fd
    try:
        st_home = os.fstat(cur_fd)
        if not stat.S_ISDIR(st_home.st_mode) or st_home.st_uid != os.geteuid():
            os.close(cur_fd)
            return None
        for part in ("context-compiler", "sessions", session_id):
            nxt = _open_checked_subdir(cur_fd, part, create=create)
            os.close(cur_fd)
            if nxt is None:
                return None
            cur_fd = nxt
        return cur_fd
    except OSError:
        try:
            os.close(cur_fd)
        except OSError:
            pass
        return None


def _compute_record_sha256(
    *, gen: str, scope_digest: str, members_csv: str, level: str, body: str
) -> str:
    h = hashlib.sha256()
    h.update(f"v=1\ngen={gen}\nscope={scope_digest}\nmembers={members_csv}\nlevel={level}\n\n".encode("utf-8"))
    h.update(body.encode("utf-8"))
    return h.hexdigest()


def _serialize_level(
    *, gen: str, scope_digest: str, members: tuple[str, ...], level: str, body: str
) -> bytes:
    members_csv = ",".join(members)
    digest = _compute_record_sha256(
        gen=gen, scope_digest=scope_digest, members_csv=members_csv, level=level, body=body
    )
    text = (
        f"{_FORMAT_HEADER}\n"
        f"gen={gen}\n"
        f"scope={scope_digest}\n"
        f"members={members_csv}\n"
        f"level={level}\n"
        f"sha256={digest}\n"
        f"\n"
        f"{body}"
    )
    return text.encode("utf-8")


def _parse_level(
    raw_bytes: bytes, *, expected_level: str, expected_scope_digest: str
) -> tuple[str, tuple[str, ...], str] | None:
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None
    sep = text.find("\n\n")
    if sep < 0:
        return None
    header_block = text[:sep]
    body = text[sep + 2 :]
    if not body:
        return None
    lines = header_block.split("\n")
    if not lines or lines[0] != _FORMAT_HEADER:
        return None
    meta: dict[str, str] = {}
    for line in lines[1:]:
        if "=" not in line:
            return None
        k, v = line.split("=", 1)
        if k not in _EXPECTED_META_KEYS or k in meta:
            return None
        meta[k] = v
    if len(meta) != len(_EXPECTED_META_KEYS):
        return None

    gen = meta["gen"]
    scope_digest = meta["scope"]
    members_csv = meta["members"]
    level = meta["level"]
    recorded_sha = meta["sha256"]

    if not gen or len(gen) < 16:
        return None
    if scope_digest != expected_scope_digest:
        return None
    if level != expected_level or level not in _VALID_LEVEL_SET:
        return None
    raw_members = members_csv.split(",")
    if not raw_members or any(m not in _VALID_LEVEL_SET for m in raw_members):
        return None
    members = tuple(raw_members)
    if tuple(sorted(set(members))) != members:
        return None
    if level not in members:
        return None

    expected_sha = _compute_record_sha256(
        gen=gen, scope_digest=scope_digest, members_csv=members_csv, level=level, body=body
    )
    if recorded_sha != expected_sha:
        return None
    return gen, members, body


def _read_verified_levels(
    sdir_fd: int, scope_digest: str
) -> dict[str, tuple[str, tuple[str, ...], str]] | None:
    """Verify every present level file once; return None on any unsafe, malformed, or foreign entry."""
    parsed: dict[str, tuple[str, tuple[str, ...], str]] = {}
    flags = (
        os.O_RDONLY
        | os.O_NOFOLLOW
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )

    for lvl in VALID_LEVELS:
        try:
            fd = os.open(lvl, flags, dir_fd=sdir_fd)
        except FileNotFoundError:
            continue
        except OSError:
            return None
        try:
            st = os.fstat(fd)
            if not _check_owned_mode(st, is_dir=False) or st.st_size <= 0 or st.st_size > _MAX_LEVEL_BYTES:
                return None
            chunks: list[bytes] = []
            remaining = _MAX_LEVEL_BYTES + 1
            while remaining > 0:
                chunk = os.read(fd, min(8192, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            raw = b"".join(chunks)
            if len(raw) > _MAX_LEVEL_BYTES:
                return None
        except OSError:
            return None
        finally:
            os.close(fd)

        rec = _parse_level(raw, expected_level=lvl, expected_scope_digest=scope_digest)
        if rec is None:
            return None
        parsed[lvl] = rec

    return parsed


def _coherent_levels(parsed: dict[str, tuple[str, tuple[str, ...], str]]) -> dict[str, str]:
    if not parsed:
        return {}
    # Require every present level file to belong to one single generation and match its
    # exact declared member set so torn or mixed generations are never misread.
    gens = {rec[0] for rec in parsed.values()}
    member_sets = {rec[1] for rec in parsed.values()}
    if len(gens) != 1 or len(member_sets) != 1:
        return {}
    declared = next(iter(member_sets))
    if set(parsed.keys()) != set(declared):
        return {}
    return {lvl: rec[2] for lvl, rec in parsed.items()}


class _ScopedLevels(dict):
    """Dict of verified session-file levels carrying validated full-scope provenance."""

    def __init__(
        self,
        levels: dict[str, str],
        *,
        scope_key: str,
        session_id: str,
    ) -> None:
        super().__init__(levels)
        self._hcc_scope_key = scope_key
        self._hcc_session_id = session_id
        self._hcc_snapshot = {
            lvl: val.strip()
            for lvl, val in levels.items()
            if isinstance(lvl, str) and isinstance(val, str) and val.strip()
        }


def load(scope: Scope) -> dict[str, str]:
    """Load a verified coherent generation of lazy level files, or {} on any doubt."""
    canon = _canonical_scope(scope)
    if canon is None:
        return {}
    home, principal, session_id, scope_digest = canon
    sdir_fd = _open_session_dir(home, session_id, create=False)
    if sdir_fd is None:
        return {}
    try:
        parsed = _read_verified_levels(sdir_fd, scope_digest)
        if not parsed:
            return {}
        coherent = _coherent_levels(parsed)
        if not coherent:
            return {}
        return _ScopedLevels(
            coherent,
            scope_key=f"{home}|{principal}|{session_id}",
            session_id=session_id,
        )
    except OSError:
        logger.debug("session_files load failed with I/O error")
        return {}
    finally:
        os.close(sdir_fd)


def _normalize_levels(levels: dict[str, str]) -> dict[str, str]:
    if not isinstance(levels, dict):
        return {}
    out: dict[str, str] = {}
    for lvl in VALID_LEVELS:
        val = levels.get(lvl)
        if isinstance(val, str):
            cleaned = val.strip()
            if cleaned:
                out[lvl] = cleaned
    return out


def save(scope: Scope, levels: dict[str, str]) -> None:
    """Persist compact needed work-state levels (l0/l1/l2) atomically."""
    canon = _canonical_scope(scope)
    if canon is None:
        logger.debug("session_files save skipped: invalid scope")
        return
    normalized = _normalize_levels(levels)
    if not normalized:
        return
    if fcntl is None or not all(hasattr(fcntl, attr) for attr in ("flock", "LOCK_EX", "LOCK_UN")):
        logger.debug("session_files save skipped: directory flock unsupported")
        return

    home, _principal, session_id, scope_digest = canon
    sdir_fd = _open_session_dir(home, session_id, create=True)
    if sdir_fd is None:
        logger.debug("session_files save skipped: unsafe or inaccessible session dir")
        return
    staged: dict[str, str] = {}
    locked = False
    try:
        fcntl.flock(sdir_fd, fcntl.LOCK_EX)
        locked = True

        # Reject any unsafe, malformed, or foreign level before staging, replacing, or unlinking.
        # Genuine absence (parsed == {}) or verified same-owner records (including torn sets where
        # every present individual record verifies for this exact owner) may proceed.
        parsed = _read_verified_levels(sdir_fd, scope_digest)
        if parsed is None:
            logger.debug("session_files save aborted: unsafe, malformed, or foreign existing level")
            return
        if _coherent_levels(parsed) == normalized:
            return

        gen = secrets.token_hex(16)
        members = tuple(sorted(normalized.keys()))
        tmp_flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | os.O_NOFOLLOW
            | getattr(os, "O_CLOEXEC", 0)
        )
        for lvl in members:
            payload = _serialize_level(
                gen=gen,
                scope_digest=scope_digest,
                members=members,
                level=lvl,
                body=normalized[lvl],
            )
            if len(payload) > _MAX_LEVEL_BYTES:
                return
            tmp_name = f".tmp.{os.getpid()}.{secrets.token_hex(8)}"
            fd = os.open(tmp_name, tmp_flags, 0o600, dir_fd=sdir_fd)
            staged[lvl] = tmp_name
            try:
                os.fchmod(fd, 0o600)
                view = memoryview(payload)
                written = 0
                while written < len(payload):
                    written += os.write(fd, view[written:])
                os.fsync(fd)
            finally:
                os.close(fd)

        for lvl in members:
            tmp_name = staged[lvl]
            os.replace(tmp_name, lvl, src_dir_fd=sdir_fd, dst_dir_fd=sdir_fd)
            staged.pop(lvl, None)

        for old_lvl in VALID_LEVELS:
            if old_lvl not in normalized:
                try:
                    os.unlink(old_lvl, dir_fd=sdir_fd)
                except FileNotFoundError:
                    pass

        try:
            os.fsync(sdir_fd)
        except OSError:
            pass
    except (OSError, NotImplementedError):
        logger.debug("session_files save failed cleanly; continuing without persisted files")
    finally:
        for leftover in list(staged.values()):
            try:
                os.unlink(leftover, dir_fd=sdir_fd)
            except OSError:
                pass
        if locked:
            try:
                fcntl.flock(sdir_fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(sdir_fd)


def levels_to_hints(levels: dict[str, str], *, scope_id: str = "") -> tuple[ContextHint, ...]:
    """Convert loaded level texts into non-authoritative unbound ContextHints."""
    if not isinstance(levels, dict):
        return ()
    validated_scope_key = ""
    snapshot: dict[str, str] | None = None
    if isinstance(levels, _ScopedLevels):
        if not scope_id or scope_id == levels._hcc_session_id:
            validated_scope_key = levels._hcc_scope_key
            snapshot = levels._hcc_snapshot
    out: list[ContextHint] = []
    for lvl in VALID_LEVELS:
        val = levels.get(lvl)
        if isinstance(val, str) and val.strip():
            cleaned = val.strip()
            if (
                validated_scope_key
                and snapshot is not None
                and snapshot.get(lvl) == cleaned
            ):
                out.append(
                    _selection._make_scoped_session_hint(
                        text=cleaned,
                        level=lvl,
                        scope_id=scope_id,
                        validated_scope_key=validated_scope_key,
                    )
                )
            else:
                out.append(
                    ContextHint(
                        text=cleaned,
                        level=lvl,
                        source_span=None,
                        verified=False,
                        scope_id=scope_id,
                    )
                )
    return tuple(out)


# ---------------------------------------------------------------------------
# Scoped Markdown work-state documents
# ---------------------------------------------------------------------------

_DOC_HEADER_PREFIX = "<!-- hcc-doc v=1 "
_DOC_HEADER_SUFFIX = " -->"
_DOC_HEADER_RE = re.compile(
    r"^<!-- hcc-doc v=1 kind=(?P<kind>[a-z_]+) scope=(?P<scope>[0-9a-f]{64}) sha256=(?P<sha>[0-9a-f]{64}) -->$"
)
_VALID_DOC_KINDS = frozenset({"session_detail", "agent_state", "task_state"})
_MAX_DOC_BYTES = 65_536
_MAX_WORK_FACTS = 32
_MAX_WORK_FACT_CHARS = 512
_MAX_AGENT_REFS = 64
_MAX_TASK_DECISIONS = 16
_MAX_TASK_TARGETS = 32

_DECISION_LINE_RE = re.compile(r"^(?:決定|Decision)\s*[:：]\s*(.+)$", re.IGNORECASE)
_SAFE_DECISION_ID_RE = _selection._SAFE_DECISION_ID_RE
_FORBIDDEN_DECISION_RE = _selection._FORBIDDEN_DECISION_RE
_WORK_FACT_TARGET_RE = re.compile(r"^(?P<target>\S+)\s+/\s+(?P<rest>.+)$")
_WORK_FACT_CASES_RE = re.compile(r"(?:^|\s/\s)未再検証:(?P<cases>\S+)")
_SAFE_REL_REF_RE = re.compile(r"^(?:agents|tasks)(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,127})+\.md$")


@dataclass(frozen=True)
class DocumentScope:
    """Strictly validated trusted host scope for compiler-owned work-state documents."""

    home: str
    principal: str
    access_scope: str
    agent_id: str
    session_id: str
    task: tuple[str, str] | None = None

    @property
    def scope_key(self) -> str:
        if self.task is None:
            task_tag = "ordinary"
        else:
            task_tag = f"task:{self.task[0]}:{self.task[1]}"
        return (
            f"{self.home}|{self.principal}|{self.access_scope}|"
            f"{self.agent_id}|{task_tag}|{self.session_id}"
        )

    @property
    def root_segments(self) -> tuple[str, str, str]:
        return _state_paths.scope_root_segments(self.home, self.principal, self.access_scope)

    @property
    def session_rel_path(self) -> str:
        return _state_paths.session_path(self.agent_id, self.session_id, self.task)

    @property
    def agent_state_rel_path(self) -> str:
        return _state_paths.agent_state_path(self.agent_id)

    @property
    def task_state_rel_path(self) -> str | None:
        if self.task is None:
            return None
        return _state_paths.task_state_path(self.task)


@dataclass(frozen=True)
class WorkStateUpdate:
    """Bounded mechanical work-state delta staged for persistence at snapshot/end."""

    work_facts: tuple[str, ...] = ()
    decisions: tuple[str, ...] = ()
    targets: tuple[str, ...] = ()
    progress: tuple[tuple[str, str], ...] = ()
    open_cases: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def has_content(self) -> bool:
        return bool(self.work_facts or self.decisions)


@dataclass(frozen=True)
class ParsedTaskState:
    """Verified structured contents of tasks/<board>/<task>/state.md."""

    targets: tuple[str, ...] = ()
    decisions: tuple[str, ...] = ()
    progress: tuple[tuple[str, str], ...] = ()
    open_cases: tuple[tuple[str, tuple[str, ...]], ...] = ()
    refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class LoadedDocuments:
    """Verified same-scope persisted facts and task decisions loaded for a session."""

    session_facts: tuple[str, ...] = ()
    task_decisions: tuple[str, ...] = ()

    @property
    def has_content(self) -> bool:
        return bool(self.session_facts or self.task_decisions)


def resolve_document_scope(
    *,
    hermes_home: str,
    session_id: Any,
    agent_id: Any,
    access_scope: Any,
    task: Any = None,
    platform: str = "",
    had_bound_user: bool = False,
) -> tuple[DocumentScope | None, bool]:
    """Resolve and strictly validate a DocumentScope from trusted host identity only."""
    try:
        safe_session = _state_paths.validate_component(session_id, "session")
        safe_agent = _state_paths.validate_component(agent_id, "agent")
        safe_access = _state_paths.validate_access_scope(access_scope)
        safe_task = _state_paths.validate_task(task)
    except (ValueError, TypeError):
        return None, had_bound_user

    base_scope, observed_bound = resolve_scope(
        hermes_home=hermes_home,
        session_id=safe_session,
        platform=platform,
        had_bound_user=had_bound_user,
    )
    if base_scope is None:
        return None, observed_bound

    canon_home, principal, canon_session = base_scope
    return (
        DocumentScope(
            home=canon_home,
            principal=principal,
            access_scope=safe_access,
            agent_id=safe_agent,
            session_id=canon_session,
            task=safe_task,
        ),
        observed_bound,
    )


def _validate_decision_value(raw: Any) -> str | None:
    """Reuse canonical structured decision identifier validation from selection.py without import cycles."""
    return _selection._validate_decision_value(raw)


def _is_valid_rel_ref(ref: Any) -> bool:
    if not isinstance(ref, str) or ".." in ref or "\x00" in ref:
        return False
    return bool(_SAFE_REL_REF_RE.fullmatch(ref))


def _bound_work_fact_line(line: str) -> str:
    """Bound a work-fact line to _MAX_WORK_FACT_CHARS while preserving target and scope/id tokens."""
    if len(line) <= _MAX_WORK_FACT_CHARS:
        return line
    parts = [p.strip() for p in line.split(" / ") if p.strip()]
    if len(parts) < 2:
        return line[:_MAX_WORK_FACT_CHARS].rstrip()

    target = parts[0]
    runs_idx: int | None = None
    for idx in range(1, len(parts)):
        if parts[idx].startswith("runs="):
            runs_idx = idx
            break
    core_parts = parts[1:runs_idx] if runs_idx is not None else parts[1:]
    runs_part = parts[runs_idx] if runs_idx is not None else ""

    core_line = " / ".join([target, *core_parts])
    if len(core_line) <= _MAX_WORK_FACT_CHARS:
        if runs_part:
            full_trial = f"{core_line} / {runs_part}"
            if len(full_trial) <= _MAX_WORK_FACT_CHARS:
                return full_trial
            runs_head = runs_part.split(" [", 1)[0].strip()
            if runs_head and len(core_line) + len(" / ") + len(runs_head) <= _MAX_WORK_FACT_CHARS:
                return f"{core_line} / {runs_head}"
        return core_line

    exit_indices = [i for i, p in enumerate(core_parts) if p.startswith("exit=")]
    if exit_indices:
        exit_idx = exit_indices[0]
        other_parts = [p for i, p in enumerate(core_parts) if i != exit_idx]
        other_len = len(" / ".join([target, *other_parts]))
        avail_exit = _MAX_WORK_FACT_CHARS - other_len - len(" / exit=")
        raw_codes = [c.strip() for c in core_parts[exit_idx][len("exit=") :].split(",") if c.strip()]
        bounded_codes = _selection._format_bounded_exit_codes(raw_codes, avail_exit)
        rebuilt_core = list(core_parts)
        if bounded_codes:
            rebuilt_core[exit_idx] = f"exit={bounded_codes}"
        else:
            rebuilt_core.pop(exit_idx)
        rebuilt = " / ".join([target, *rebuilt_core])
        if len(rebuilt) <= _MAX_WORK_FACT_CHARS:
            return rebuilt
        return rebuilt[:_MAX_WORK_FACT_CHARS].rstrip()

    return core_line[:_MAX_WORK_FACT_CHARS].rstrip()


def _insert_work_fact_id(line: str, ord_idx: int) -> str:
    """Attach a local id=<ord> token before runs=... while respecting _MAX_WORK_FACT_CHARS."""
    parts = [p.strip() for p in line.split(" / ") if p.strip()]
    insert_at = len(parts)
    for idx in range(1, len(parts)):
        if parts[idx].startswith("runs="):
            insert_at = idx
            break
    parts.insert(insert_at, f"id={ord_idx}")
    return _bound_work_fact_line(" / ".join(parts))


def _sanitize_work_fact_line(line: str, *, truncate: bool = False) -> str | None:
    if not isinstance(line, str):
        return None
    cleaned = line.strip()
    if not cleaned:
        return None
    if "\x00" in cleaned or "\r" in cleaned or "\n" in cleaned:
        return None
    if "<!-- hcc-doc" in cleaned or "is not ready]" in cleaned:
        return None
    if truncate and len(cleaned) > _MAX_WORK_FACT_CHARS:
        cleaned = _bound_work_fact_line(cleaned)
    if len(cleaned) > _MAX_WORK_FACT_CHARS:
        return None
    m = _WORK_FACT_TARGET_RE.match(cleaned)
    if not m or not _selection._is_valid_scope_target(m.group("target")):
        return None
    return cleaned


def _extract_task_decisions(rows: list[dict[str, Any]]) -> tuple[str, ...]:
    """Never promote assistant prose lines into persisted task decisions."""
    del rows
    return ()


def _work_fact_scope_key(line: str) -> tuple[str, tuple[str, ...]]:
    """Return (target, structured_scope_tokens) so distinct raw revisions/scopes/req_cases on the same target are retained."""
    parts = [p.strip() for p in line.split(" / ")]
    target = parts[0]
    scope_tokens: list[str] = []
    for part in parts[1:]:
        if part.startswith("runs="):
            break
        if part.startswith(("scope=", "rev=", "cond=", "req_cases=", "id=")):
            scope_tokens.append(part)
    return target, tuple(scope_tokens)


def _work_fact_priority(line: str) -> int:
    """Order explicit unresolved failures (0) and unknown outcomes (1) ahead of other facts (2)."""
    if _WORK_FACT_CASES_RE.search(line) or " / 未解決" in line:
        return 0
    if " / 結果未確認" in line:
        return 1
    return 2


def extract_work_state_update(
    rows: list[dict[str, Any]],
    levels: dict[str, str],
    *,
    is_task: bool,
) -> WorkStateUpdate:
    """Build a bounded, sanitized mechanical work-state update preserving distinct scopes and prioritizing unresolved evidence."""
    # Deduplicate by raw (target, structured_scope_tokens) across detail levels (l2 > l1 > l0)
    # before bounding, then assign local ordinals whenever distinct raw scopes collide.
    facts_by_raw_scope: dict[
        tuple[str, tuple[str, ...]],
        tuple[int, int, str, tuple[str, tuple[str, ...]]],
    ] = {}
    scope_level_rank: dict[tuple[str, tuple[str, ...]], int] = {}
    targets_with_higher_detail: set[str] = set()
    order_idx = 0
    if isinstance(levels, dict):
        for lvl_rank, lvl in enumerate(("l2", "l1", "l0")):
            raw = levels.get(lvl)
            if not isinstance(raw, str) or not raw.strip():
                continue
            for raw_line in raw.splitlines():
                cleaned = _sanitize_work_fact_line(raw_line, truncate=True)
                if cleaned is None:
                    continue
                raw_scope_key = _work_fact_scope_key(raw_line.strip())
                if lvl == "l0" and not raw_scope_key[1] and raw_scope_key[0] in targets_with_higher_detail:
                    continue
                disp_scope_key = _work_fact_scope_key(cleaned)
                prio = _work_fact_priority(cleaned)
                if raw_scope_key not in facts_by_raw_scope:
                    facts_by_raw_scope[raw_scope_key] = (prio, order_idx, cleaned, disp_scope_key)
                    scope_level_rank[raw_scope_key] = lvl_rank
                    if lvl in ("l2", "l1"):
                        targets_with_higher_detail.add(raw_scope_key[0])
                    order_idx += 1
                elif (
                    scope_level_rank[raw_scope_key] == lvl_rank
                    and prio < facts_by_raw_scope[raw_scope_key][0]
                ):
                    # Within the same detail level, prefer higher-priority unresolved evidence.
                    facts_by_raw_scope[raw_scope_key] = (
                        prio,
                        facts_by_raw_scope[raw_scope_key][1],
                        cleaned,
                        disp_scope_key,
                    )

    disp_counts: dict[tuple[str, tuple[str, ...]], int] = {}
    used_ids_by_base: dict[tuple[str, tuple[str, ...]], set[int]] = {}
    for _prio, _ord, _cleaned, disp_key in facts_by_raw_scope.values():
        disp_counts[disp_key] = disp_counts.get(disp_key, 0) + 1
        target_k, tokens_k = disp_key
        base_tokens = tuple(t for t in tokens_k if not t.startswith("id="))
        id_bucket = used_ids_by_base.setdefault((target_k, base_tokens), set())
        for tok in tokens_k:
            if tok.startswith("id=") and tok[3:].isdigit():
                id_bucket.add(int(tok[3:]))

    next_ord_by_disp: dict[tuple[str, tuple[str, ...]], int] = {}
    resolved_entries: list[tuple[int, int, str]] = []
    for prio, ord_idx, cleaned, disp_key in facts_by_raw_scope.values():
        final_line = cleaned
        if disp_counts[disp_key] > 1:
            target_k, tokens_k = disp_key
            base_tokens = tuple(t for t in tokens_k if not t.startswith("id="))
            used_ids = used_ids_by_base.setdefault((target_k, base_tokens), set())
            cand_ord = next_ord_by_disp.get(disp_key, 0) + 1
            while cand_ord in used_ids:
                cand_ord += 1
            used_ids.add(cand_ord)
            next_ord_by_disp[disp_key] = cand_ord
            if any(t.startswith("id=") for t in tokens_k):
                parts = [p.strip() for p in cleaned.split(" / ") if p.strip()]
                replaced = False
                for i in range(1, len(parts)):
                    if parts[i].startswith("runs="):
                        break
                    if parts[i].startswith("id="):
                        parts[i] = f"id={cand_ord}"
                        replaced = True
                        break
                final_line = (
                    _bound_work_fact_line(" / ".join(parts))
                    if replaced
                    else _insert_work_fact_id(cleaned, cand_ord)
                )
            else:
                final_line = _insert_work_fact_id(cleaned, cand_ord)
        resolved_entries.append((prio, ord_idx, final_line))

    prioritized_entries = sorted(resolved_entries, key=lambda item: (item[0], item[1]))
    bounded_entries = prioritized_entries[:_MAX_WORK_FACTS]
    work_facts = tuple(entry[2] for entry in bounded_entries)

    ordered_targets: list[str] = []
    status_by_target: dict[str, str] = {}
    open_cases_by_target: dict[str, list[str]] = {}
    status_rank = {"unresolved": 0, "unverified": 1, "complete": 2}

    for line in work_facts:
        target = line.split(" / ", 1)[0].strip()
        if target not in status_by_target:
            ordered_targets.append(target)
        cm = _WORK_FACT_CASES_RE.search(line)
        if cm:
            cids = [
                c.strip()
                for c in cm.group("cases").split(",")
                if _selection._is_valid_case_id(c.strip())
            ]
            line_status = "unresolved"
            if cids:
                bucket = open_cases_by_target.setdefault(target, [])
                for cid in cids:
                    if cid not in bucket:
                        bucket.append(cid)
        elif " / 未解決" in line or " / 結果未確認" in line:
            line_status = "unresolved"
        elif line.endswith(" / 完了"):
            line_status = "complete"
        else:
            line_status = "unverified"

        prev_status = status_by_target.get(target)
        if prev_status is None or status_rank[line_status] < status_rank[prev_status]:
            status_by_target[target] = line_status

    bounded_targets = tuple(ordered_targets[:_MAX_TASK_TARGETS])
    progress = tuple((t, status_by_target[t]) for t in bounded_targets)
    open_cases = tuple(
        (t, tuple(open_cases_by_target[t]))
        for t in bounded_targets
        if t in open_cases_by_target
    )

    del rows, is_task
    return WorkStateUpdate(
        work_facts=work_facts,
        decisions=(),
        targets=bounded_targets,
        progress=progress,
        open_cases=open_cases,
    )


def _doc_scope_digest(doc_scope: DocumentScope, doc_kind: str, rel_path: str) -> str:
    payload = (
        f"hcc-doc-v1\0{doc_scope.home}\0{doc_scope.principal}\0"
        f"{doc_scope.access_scope}\0{doc_kind}\0{rel_path}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _doc_body_sha256(doc_kind: str, scope_digest: str, body: str) -> str:
    payload = f"hcc-doc-v1\nkind={doc_kind}\nscope={scope_digest}\n\n{body}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _wrap_doc(doc_scope: DocumentScope, doc_kind: str, rel_path: str, body: str) -> str:
    scope_digest = _doc_scope_digest(doc_scope, doc_kind, rel_path)
    body_sha = _doc_body_sha256(doc_kind, scope_digest, body)
    header = f"<!-- hcc-doc v=1 kind={doc_kind} scope={scope_digest} sha256={body_sha} -->"
    return f"{header}\n{body}"


def _unwrap_doc(
    raw_text: str,
    doc_scope: DocumentScope,
    *,
    expected_kind: str,
    expected_rel_path: str,
) -> str | None:
    """Verify scope binding, integrity digest, and reject placeholders or blended docs."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None
    if len(raw_text.encode("utf-8", "replace")) > _MAX_DOC_BYTES:
        return None
    if raw_text.lstrip().startswith("[Directory") or "is not ready]" in raw_text:
        return None
    nl = raw_text.find("\n")
    if nl <= 0:
        return None
    header_line = raw_text[:nl]
    body = raw_text[nl + 1 :]
    if not body.strip():
        return None
    if "<!-- hcc-doc" in body:
        return None
    m = _DOC_HEADER_RE.fullmatch(header_line)
    if not m:
        return None
    kind = m.group("kind")
    scope_digest = m.group("scope")
    recorded_sha = m.group("sha")
    if kind != expected_kind or kind not in _VALID_DOC_KINDS:
        return None
    expected_scope = _doc_scope_digest(doc_scope, expected_kind, expected_rel_path)
    if scope_digest != expected_scope:
        return None
    expected_sha = _doc_body_sha256(kind, scope_digest, body)
    if recorded_sha != expected_sha:
        return None
    return body


def render_session_detail_doc(doc_scope: DocumentScope, work_facts: tuple[str, ...]) -> str:
    lines = ["# Session Work State", "", "## Work Facts"]
    for fact in work_facts[:_MAX_WORK_FACTS]:
        lines.append(f"- {fact}")
    body = "\n".join(lines) + "\n"
    return _wrap_doc(doc_scope, "session_detail", doc_scope.session_rel_path, body)


def parse_session_detail_doc(raw_text: str, doc_scope: DocumentScope) -> tuple[str, ...] | None:
    body = _unwrap_doc(
        raw_text,
        doc_scope,
        expected_kind="session_detail",
        expected_rel_path=doc_scope.session_rel_path,
    )
    if body is None:
        return None
    facts: list[str] = []
    in_section = False
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if line == "## Work Facts":
            in_section = True
            continue
        if line.startswith("## "):
            in_section = False
            continue
        if in_section and line.startswith("- "):
            cleaned = _sanitize_work_fact_line(line[2:])
            if cleaned is None:
                return None
            facts.append(cleaned)
    return tuple(facts[:_MAX_WORK_FACTS])


def render_agent_state_doc(doc_scope: DocumentScope, refs: tuple[str, ...]) -> str:
    lines = ["# Agent State", "", "## References"]
    for ref in refs[:_MAX_AGENT_REFS]:
        lines.append(f"- {ref}")
    body = "\n".join(lines) + "\n"
    return _wrap_doc(doc_scope, "agent_state", doc_scope.agent_state_rel_path, body)


def parse_agent_state_doc(raw_text: str, doc_scope: DocumentScope) -> tuple[str, ...] | None:
    body = _unwrap_doc(
        raw_text,
        doc_scope,
        expected_kind="agent_state",
        expected_rel_path=doc_scope.agent_state_rel_path,
    )
    if body is None:
        return None
    refs: list[str] = []
    in_section = False
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if line == "## References":
            in_section = True
            continue
        if line.startswith("## "):
            in_section = False
            continue
        if in_section and line.startswith("- "):
            ref = line[2:].strip()
            if not _is_valid_rel_ref(ref):
                return None
            refs.append(ref)
    return tuple(refs[:_MAX_AGENT_REFS])


def merge_agent_refs(existing_refs: tuple[str, ...], new_ref: str) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for ref in existing_refs:
        if _is_valid_rel_ref(ref) and ref not in seen:
            seen.add(ref)
            out.append(ref)
    if _is_valid_rel_ref(new_ref) and new_ref not in seen:
        out.append(new_ref)
    if len(out) > _MAX_AGENT_REFS:
        out = out[-_MAX_AGENT_REFS:]
    return tuple(out)


def render_task_state_doc(doc_scope: DocumentScope, state: ParsedTaskState) -> str:
    if doc_scope.task is None or doc_scope.task_state_rel_path is None:
        raise ValueError("task_state requires a task scope")
    board, task_id = doc_scope.task
    lines = ["# Task State", "", "## Purpose", f"- task: {board}/{task_id}"]
    for target in state.targets[:_MAX_TASK_TARGETS]:
        lines.append(f"- target: {target}")
    lines.extend(["", "## Decisions"])
    for dec in state.decisions[:_MAX_TASK_DECISIONS]:
        lines.append(f"- {dec}")
    lines.extend(["", "## Progress"])
    for target, status in state.progress[:_MAX_TASK_TARGETS]:
        lines.append(f"- {target}: {status}")
    lines.extend(["", "## Open Issues"])
    for target, cids in state.open_cases[:_MAX_TASK_TARGETS]:
        lines.append(f"- {target}: {','.join(cids)}")
    lines.extend(["", "## References"])
    for ref in state.refs[:_MAX_AGENT_REFS]:
        lines.append(f"- {ref}")
    body = "\n".join(lines) + "\n"
    return _wrap_doc(doc_scope, "task_state", doc_scope.task_state_rel_path, body)


def parse_task_state_doc(raw_text: str, doc_scope: DocumentScope) -> ParsedTaskState | None:
    if doc_scope.task is None or doc_scope.task_state_rel_path is None:
        return None
    body = _unwrap_doc(
        raw_text,
        doc_scope,
        expected_kind="task_state",
        expected_rel_path=doc_scope.task_state_rel_path,
    )
    if body is None:
        return None

    targets: list[str] = []
    decisions: list[str] = []
    progress: list[tuple[str, str]] = []
    open_cases: list[tuple[str, tuple[str, ...]]] = []
    refs: list[str] = []
    section = ""
    expected_task_line = f"task: {doc_scope.task[0]}/{doc_scope.task[1]}"

    for raw_line in body.splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        if not line.startswith("- "):
            continue
        val = line[2:].strip()
        if section == "Purpose":
            if val == expected_task_line:
                continue
            if val.startswith("target: "):
                t = val[len("target: ") :].strip()
                if not _selection._is_valid_scope_target(t):
                    return None
                targets.append(t)
        elif section == "Decisions":
            dec = _validate_decision_value(val)
            if dec is None:
                return None
            decisions.append(dec)
        elif section == "Progress":
            if ": " not in val:
                return None
            t, st = val.split(": ", 1)
            t = t.strip()
            st = st.strip()
            if not _selection._is_valid_scope_target(t) or st not in ("unresolved", "complete", "unverified"):
                return None
            progress.append((t, st))
        elif section == "Open Issues":
            if ": " not in val:
                return None
            t, raw_cids = val.split(": ", 1)
            t = t.strip()
            cids = tuple(c.strip() for c in raw_cids.split(",") if c.strip())
            if (
                not _selection._is_valid_scope_target(t)
                or not cids
                or any(not _selection._is_valid_case_id(c) for c in cids)
            ):
                return None
            open_cases.append((t, cids))
        elif section == "References":
            if not _is_valid_rel_ref(val):
                return None
            refs.append(val)

    return ParsedTaskState(
        targets=tuple(targets[:_MAX_TASK_TARGETS]),
        decisions=tuple(decisions[:_MAX_TASK_DECISIONS]),
        progress=tuple(progress[:_MAX_TASK_TARGETS]),
        open_cases=tuple(open_cases[:_MAX_TASK_TARGETS]),
        refs=tuple(refs[:_MAX_AGENT_REFS]),
    )


def merge_task_state(
    existing: ParsedTaskState | None,
    update: WorkStateUpdate,
    *,
    session_ref: str | None,
) -> ParsedTaskState:
    prev = existing or ParsedTaskState()

    targets_list: list[str] = list(prev.targets)
    for t in update.targets:
        if _selection._is_valid_scope_target(t) and t not in targets_list:
            targets_list.append(t)

    decisions_list: list[str] = list(prev.decisions)
    for d in update.decisions:
        valid_d = _validate_decision_value(d)
        if valid_d is not None and valid_d not in decisions_list:
            decisions_list.append(valid_d)

    progress_map: dict[str, str] = dict(prev.progress)
    for t, st in update.progress:
        progress_map[t] = st

    open_map: dict[str, tuple[str, ...]] = dict(prev.open_cases)
    update_open = dict(update.open_cases)
    for t, st in update.progress:
        if t in update_open:
            open_map[t] = update_open[t]
        elif st == "complete":
            open_map.pop(t, None)

    refs = merge_agent_refs(prev.refs, session_ref) if session_ref else prev.refs

    return ParsedTaskState(
        targets=tuple(targets_list[:_MAX_TASK_TARGETS]),
        decisions=tuple(decisions_list[-_MAX_TASK_DECISIONS:]),
        progress=tuple(list(progress_map.items())[:_MAX_TASK_TARGETS]),
        open_cases=tuple(list(open_map.items())[:_MAX_TASK_TARGETS]),
        refs=refs,
    )


def _open_scoped_parent_dir(
    doc_scope: DocumentScope,
    rel_path: str,
    *,
    create: bool,
) -> tuple[int, str] | None:
    """Open the owner-isolated parent directory for rel_path without enumerating directories."""
    parts = [p for p in rel_path.split("/") if p]
    if len(parts) < 2:
        return None
    parent_parts = parts[:-1]
    filename = parts[-1]
    if not filename or filename in (".", "..") or "/" in filename or "\\" in filename:
        return None

    u_seg, p_seg, a_seg = doc_scope.root_segments
    all_dirs = ("context-compiler", u_seg, p_seg, a_seg, *parent_parts)

    flags = (
        os.O_RDONLY
        | os.O_DIRECTORY
        | os.O_NOFOLLOW
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        cur_fd = os.open(doc_scope.home, flags)
    except OSError:
        return None

    try:
        st_home = os.fstat(cur_fd)
        if not stat.S_ISDIR(st_home.st_mode) or st_home.st_uid != os.geteuid():
            os.close(cur_fd)
            return None
        for part in all_dirs:
            nxt = _open_checked_subdir(cur_fd, part, create=create)
            os.close(cur_fd)
            if nxt is None:
                return None
            cur_fd = nxt
        return cur_fd, filename
    except OSError:
        try:
            os.close(cur_fd)
        except OSError:
            pass
        return None


def _read_local_doc_file(parent_fd: int, filename: str) -> tuple[str, str | None]:
    """Read a regular owner-only (0600) non-symlink UTF-8 document under parent_fd."""
    flags = (
        os.O_RDONLY
        | os.O_NOFOLLOW
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(filename, flags, dir_fd=parent_fd)
    except FileNotFoundError:
        return "missing", None
    except OSError:
        return "unsafe", None
    try:
        st = os.fstat(fd)
        if not _check_owned_mode(st, is_dir=False) or st.st_size <= 0 or st.st_size > _MAX_DOC_BYTES:
            return "unsafe", None
        chunks: list[bytes] = []
        remaining = _MAX_DOC_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(8192, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        if len(raw) > _MAX_DOC_BYTES:
            return "unsafe", None
        return "ok", raw.decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return "unsafe", None
    finally:
        os.close(fd)


def _write_local_doc_atomic(
    doc_scope: DocumentScope,
    rel_path: str,
    build_content: Callable[[str | None], str | None],
) -> bool:
    """Atomically create or merge-replace one scoped document under directory flock."""
    if fcntl is None or not all(hasattr(fcntl, attr) for attr in ("flock", "LOCK_EX", "LOCK_UN")):
        logger.debug("scoped document save skipped: directory flock unsupported")
        return False

    opened = _open_scoped_parent_dir(doc_scope, rel_path, create=True)
    if opened is None:
        logger.debug("scoped document save skipped: unsafe or inaccessible parent dir")
        return False
    parent_fd, filename = opened
    tmp_name: str | None = None
    locked = False
    try:
        fcntl.flock(parent_fd, fcntl.LOCK_EX)
        locked = True

        status, existing_text = _read_local_doc_file(parent_fd, filename)
        if status == "unsafe":
            logger.debug("scoped document save aborted: unsafe existing file")
            return False

        new_text = build_content(existing_text if status == "ok" else None)
        if new_text is None:
            return False
        if status == "ok" and existing_text == new_text:
            return True

        payload = new_text.encode("utf-8")
        if len(payload) > _MAX_DOC_BYTES:
            return False

        tmp_flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | os.O_NOFOLLOW
            | getattr(os, "O_CLOEXEC", 0)
        )
        candidate_tmp = f".tmp.{os.getpid()}.{secrets.token_hex(8)}"
        fd = os.open(candidate_tmp, tmp_flags, 0o600, dir_fd=parent_fd)
        tmp_name = candidate_tmp
        try:
            os.fchmod(fd, 0o600)
            view = memoryview(payload)
            written = 0
            while written < len(payload):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)

        os.replace(tmp_name, filename, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        tmp_name = None
        try:
            os.fsync(parent_fd)
        except OSError:
            pass
        return True
    except (OSError, NotImplementedError):
        logger.debug("scoped document save failed cleanly")
        return False
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name, dir_fd=parent_fd)
            except OSError:
                pass
        if locked:
            try:
                fcntl.flock(parent_fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(parent_fd)


def load_scoped_documents(doc_scope: DocumentScope) -> LoadedDocuments:
    """Load verified same-scope session detail and (if task) task state directly without directory listing."""
    session_facts: tuple[str, ...] = ()
    task_decisions: tuple[str, ...] = ()

    opened_detail = _open_scoped_parent_dir(doc_scope, doc_scope.session_rel_path, create=False)
    if opened_detail is not None:
        parent_fd, filename = opened_detail
        try:
            st, raw = _read_local_doc_file(parent_fd, filename)
            if st == "ok" and raw is not None:
                parsed_facts = parse_session_detail_doc(raw, doc_scope)
                if parsed_facts:
                    session_facts = parsed_facts
        finally:
            os.close(parent_fd)

    if doc_scope.task is not None and doc_scope.task_state_rel_path is not None:
        opened_task = _open_scoped_parent_dir(doc_scope, doc_scope.task_state_rel_path, create=False)
        if opened_task is not None:
            parent_fd, filename = opened_task
            try:
                st, raw = _read_local_doc_file(parent_fd, filename)
                if st == "ok" and raw is not None:
                    parsed_task = parse_task_state_doc(raw, doc_scope)
                    if parsed_task is not None and parsed_task.decisions:
                        task_decisions = parsed_task.decisions
            finally:
                os.close(parent_fd)

    return LoadedDocuments(session_facts=session_facts, task_decisions=task_decisions)


def save_scoped_documents(doc_scope: DocumentScope, update: WorkStateUpdate) -> None:
    """Persist scoped single-detail, agent reference index, and optional task state atomically."""
    if not update.has_content:
        return

    wrote_detail = False
    if update.work_facts:
        def _build_detail(existing: str | None) -> str | None:
            if existing is not None and parse_session_detail_doc(existing, doc_scope) is None:
                return None
            return render_session_detail_doc(doc_scope, update.work_facts)

        wrote_detail = _write_local_doc_atomic(doc_scope, doc_scope.session_rel_path, _build_detail)
        if wrote_detail:
            session_ref = doc_scope.session_rel_path

            def _build_agent_state(existing: str | None) -> str | None:
                prev_refs: tuple[str, ...] = ()
                if existing is not None:
                    parsed = parse_agent_state_doc(existing, doc_scope)
                    if parsed is None:
                        return None
                    prev_refs = parsed
                merged = merge_agent_refs(prev_refs, session_ref)
                return render_agent_state_doc(doc_scope, merged)

            _write_local_doc_atomic(doc_scope, doc_scope.agent_state_rel_path, _build_agent_state)

    if doc_scope.task is not None and doc_scope.task_state_rel_path is not None:
        valid_decisions = tuple(
            v for d in update.decisions if (v := _validate_decision_value(d)) is not None
        )
        if valid_decisions or update.work_facts:
            session_ref_opt = doc_scope.session_rel_path if wrote_detail else None

            def _build_task_state(existing: str | None) -> str | None:
                prev_state: ParsedTaskState | None = None
                if existing is not None:
                    prev_state = parse_task_state_doc(existing, doc_scope)
                    if prev_state is None:
                        return None
                merged = merge_task_state(prev_state, update, session_ref=session_ref_opt)
                return render_task_state_doc(doc_scope, merged)

            _write_local_doc_atomic(doc_scope, doc_scope.task_state_rel_path, _build_task_state)


def documents_to_hints(
    loaded: LoadedDocuments,
    doc_scope: DocumentScope,
) -> tuple[ContextHint, ...]:
    """Convert verified loaded scoped documents into non-authoritative full-scope hints."""
    if not isinstance(loaded, LoadedDocuments) or not loaded.has_content:
        return ()
    out: list[ContextHint] = []
    if loaded.session_facts:
        out.append(
            _selection._make_scoped_session_hint(
                text="\n".join(loaded.session_facts),
                level="l2",
                scope_id=doc_scope.session_id,
                validated_scope_key=doc_scope.scope_key,
            )
        )
    if loaded.task_decisions:
        out.append(
            _selection._make_scoped_session_hint(
                text="\n".join(loaded.task_decisions),
                level="task_state",
                scope_id=doc_scope.session_id,
                validated_scope_key=doc_scope.scope_key,
            )
        )
    return tuple(out)
