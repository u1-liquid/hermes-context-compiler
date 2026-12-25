"""Strict path and scope-root helpers for compiler-owned work-state documents."""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any

_SAFE_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_ACCESS_SCOPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_RESERVED_ID_COMPONENTS = frozenset({"state", "state.md"})
_RESERVED_ID_LABELS = frozenset({"agent", "agent_id", "session", "session_id", "component"})


def validate_component(value: Any, label: str = "component") -> str:
    """Validate a single strict path component (no traversal, separators, spaces, or leading dot)."""
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str")
    if (
        not value
        or "\x00" in value
        or "/" in value
        or "\\" in value
        or value in (".", "..")
        or ".." in value
        or not _SAFE_COMPONENT_RE.fullmatch(value)
    ):
        raise ValueError(f"invalid {label}")
    if label in _RESERVED_ID_LABELS and value.lower() in _RESERVED_ID_COMPONENTS:
        raise ValueError(f"reserved {label}")
    return value


def validate_task(task: Any) -> tuple[str, str] | None:
    """Validate an optional (board, task) 2-tuple."""
    if task is None:
        return None
    if not isinstance(task, tuple):
        raise TypeError("task must be a (board, task) tuple or None")
    if len(task) != 2:
        raise ValueError("task must be a 2-tuple of (board, task)")
    board = validate_component(task[0], "board")
    task_id = validate_component(task[1], "task_id")
    return (board, task_id)


def validate_access_scope(access_scope: Any) -> str:
    """Validate a single non-mixed access scope identifier."""
    if not isinstance(access_scope, str):
        raise TypeError("access_scope must be a str")
    if (
        not access_scope
        or "\x00" in access_scope
        or "/" in access_scope
        or "\\" in access_scope
        or ".." in access_scope
        or not _SAFE_ACCESS_SCOPE_RE.fullmatch(access_scope)
    ):
        raise ValueError("invalid access_scope")
    return access_scope


def validate_namespace(namespace: Any) -> str:
    """Validate an OpenViking resource namespace component."""
    return validate_component(namespace, "namespace")


def session_path(agent: str, session: str, task: tuple[str, str] | None = None) -> str:
    """Return the sole relative detail path for an ordinary or task session."""
    safe_agent = validate_component(agent, "agent")
    safe_session = validate_component(session, "session")
    safe_task = validate_task(task)
    if safe_task is None:
        return f"agents/{safe_agent}/sessions/{safe_session}.md"
    board, task_id = safe_task
    return f"tasks/{board}/{task_id}/{safe_agent}/{safe_session}.md"


def agent_state_path(agent: str) -> str:
    """Return the relative agent reference-index path."""
    safe_agent = validate_component(agent, "agent")
    return f"agents/{safe_agent}/state.md"


def task_state_path(task: tuple[str, str]) -> str:
    """Return the relative independent task state path."""
    safe_task = validate_task(task)
    if safe_task is None:
        raise ValueError("task must not be None")
    board, task_id = safe_task
    return f"tasks/{board}/{task_id}/state.md"


def scope_root_segments(home: str, principal: str, access_scope: str) -> tuple[str, str, str]:
    """Return deterministic hashed (u_*, p_*, a_*) isolation directory segments."""
    if not isinstance(home, str) or not home or "\x00" in home:
        raise ValueError("invalid home")
    if not isinstance(principal, str) or not principal or "\x00" in principal:
        raise ValueError("invalid principal")
    safe_access = validate_access_scope(access_scope)
    canonical_home = os.path.realpath(home)
    if not canonical_home:
        raise ValueError("invalid home")
    user_hash = hashlib.sha256(principal.encode("utf-8")).hexdigest()[:32]
    profile_hash = hashlib.sha256(canonical_home.encode("utf-8")).hexdigest()[:32]
    access_hash = hashlib.sha256(safe_access.encode("utf-8")).hexdigest()[:32]
    return (f"u_{user_hash}", f"p_{profile_hash}", f"a_{access_hash}")
