"""Auxiliary-model compaction summarizer seam for Hermes Context Compiler.

Uses Hermes's configured ``auxiliary.compression`` model via
``agent.auxiliary_client.call_llm`` and ``extract_content_or_reasoning``.
Never delegates to Hermes stock compaction and never manages provider credentials.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

SUMMARY_MARKER = "[HCC COMPACTED SUMMARY]"
DEFAULT_SUMMARY_MAX_TOKENS = 1024
VALID_SUMMARIZER_BACKENDS = frozenset({"aux", "jev"})

_PERSISTENCE_KEYS = frozenset({"message_uid", "_db_persisted", "_row_id"})

_SUMMARY_SYSTEM_PROMPT = (
    "You are compacting older non-protected conversation turns into concise working memory "
    "for the next reasoning model (not a human report). "
    "No headings, boilerplate, or prose filler are needed. "
    "Preserve active goals, decisions with reasons/conditions, exact file paths, identifiers "
    "(PRs, issues, SHAs, test names), negative findings, and unresolved items. "
    "Never revive revoked permissions, never convert partial test passes into full passes, "
    "and do not invent facts absent from the supplied turns."
)


class SummarizerError(RuntimeError):
    """Base error raised when compaction summarization cannot produce a summary."""


class SummarizerNotImplementedError(SummarizerError, NotImplementedError):
    """Raised when a configured summarizer backend is not implemented (e.g. ``jev``)."""


class SummarizerUnavailableError(SummarizerError):
    """Raised when the auxiliary summarizer fails, times out, or returns empty text."""


def resolve_summarizer_backend(
    config_override: Mapping[str, Any] | None = None,
) -> tuple[str, str | None]:
    """Resolve ``context_compiler.summarizer`` (``aux`` | ``jev``, default ``aux``).

    Returns ``(backend_name, error_message_or_None)``.
    """
    cfg: Any = config_override
    if cfg is None:
        try:
            from hermes_cli import config as hcfg  # type: ignore[import-not-found]

            cfg = hcfg.load_config_readonly()
        except Exception:
            return ("aux", None)

    if not isinstance(cfg, Mapping):
        return ("aux", None)

    cc_cfg = cfg.get("context_compiler")
    if not isinstance(cc_cfg, Mapping):
        return ("aux", None)

    raw_backend = cc_cfg.get("summarizer")
    if raw_backend is None:
        return ("aux", None)
    if not isinstance(raw_backend, str):
        return (
            "invalid",
            f"invalid context_compiler.summarizer value ({type(raw_backend).__name__}); "
            "expected 'aux' or 'jev'",
        )

    backend = raw_backend.strip().lower()
    if not backend or backend == "aux":
        return ("aux", None)
    if backend == "jev":
        return (
            "jev",
            "context_compiler.summarizer='jev' is not implemented in this version; "
            "configure 'aux' or omit context_compiler.summarizer",
        )
    return (
        "invalid",
        f"unsupported context_compiler.summarizer={raw_backend!r}; expected 'aux' or 'jev'",
    )


def _format_row_for_summary(row: Mapping[str, Any]) -> str:
    role = str(row.get("role", "unknown"))
    name = row.get("name")
    header = f"[{role}:{name}]" if isinstance(name, str) and name else f"[{role}]"

    parts: list[str] = []
    content = row.get("content")
    if isinstance(content, str) and content.strip():
        parts.append(content.strip())
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
                elif item.get("type"):
                    parts.append(f"[{item.get('type')}]")
            elif item is not None:
                parts.append(str(item))
    elif content is not None:
        parts.append(str(content))

    tool_calls = row.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        call_desc: list[str] = []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            fname = str(fn.get("name", ""))
            fargs = str(fn.get("arguments", ""))
            call_desc.append(f"{fname}({fargs})" if fargs else fname)
        if call_desc:
            parts.append("tool_calls=" + ", ".join(call_desc))

    if not parts:
        cleaned = {k: v for k, v in row.items() if k not in _PERSISTENCE_KEYS}
        parts.append(json.dumps(cleaned, ensure_ascii=False, sort_keys=True, default=str))

    return f"{header}\n" + "\n".join(parts)


def build_summary_messages(
    rows: list[dict[str, Any]],
    *,
    focus_topic: str | None = None,
) -> list[dict[str, Any]]:
    """Build prompt messages strictly from compiled non-protected rows."""
    sys_prompt = _SUMMARY_SYSTEM_PROMPT
    clean_focus = focus_topic.strip() if isinstance(focus_topic, str) else ""
    if clean_focus:
        sys_prompt += (
            f"\nPrioritize preserving facts, decisions, constraints, and open questions "
            f"relevant to this focus topic: {clean_focus}"
        )

    formatted_turns = "\n\n".join(_format_row_for_summary(r) for r in rows)
    user_prompt = (
        "Compact the following older non-protected turns into concise working memory:\n\n"
        f"{formatted_turns}"
    )
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]


def call_auxiliary_summarizer(
    rows: list[dict[str, Any]],
    *,
    focus_topic: str | None = None,
    max_tokens: int = DEFAULT_SUMMARY_MAX_TOKENS,
    timeout: float | None = None,
) -> str:
    """Summarize compiled non-protected rows via Hermes's ``auxiliary.compression`` client."""
    if not rows:
        raise SummarizerUnavailableError("no non-protected rows supplied to summarizer")

    try:
        from agent import auxiliary_client  # type: ignore[import-not-found]
    except Exception as exc:
        raise SummarizerUnavailableError(f"auxiliary_client import failed: {exc}") from exc

    prompt_messages = build_summary_messages(rows, focus_topic=focus_topic)

    try:
        response = auxiliary_client.call_llm(
            task="compression",
            messages=prompt_messages,
            max_tokens=max_tokens,
            timeout=timeout,
        )
    except Exception as exc:
        raise SummarizerUnavailableError(f"auxiliary compression call failed: {exc}") from exc

    try:
        text = auxiliary_client.extract_content_or_reasoning(response)
    except Exception as exc:
        raise SummarizerUnavailableError(
            f"auxiliary compression response extraction failed: {exc}"
        ) from exc

    if not isinstance(text, str) or not text.strip():
        raise SummarizerUnavailableError("auxiliary compression returned empty summary text")

    return text.strip()


def summarize_rows(
    rows: list[dict[str, Any]],
    *,
    backend: str = "aux",
    focus_topic: str | None = None,
    max_tokens: int = DEFAULT_SUMMARY_MAX_TOKENS,
    timeout: float | None = None,
) -> str:
    """Dispatch summarization to the configured backend (``aux`` or not-implemented ``jev``)."""
    norm = (backend or "aux").strip().lower()
    if norm == "jev":
        raise SummarizerNotImplementedError(
            "context_compiler.summarizer='jev' is not implemented in this version; "
            "configure 'aux' or omit context_compiler.summarizer"
        )
    if norm != "aux":
        raise SummarizerError(
            f"unsupported context_compiler.summarizer={backend!r}; expected 'aux' or 'jev'"
        )
    return call_auxiliary_summarizer(
        rows,
        focus_topic=focus_topic,
        max_tokens=max_tokens,
        timeout=timeout,
    )


def make_summary_row(summary_text: str) -> dict[str, Any]:
    """Wrap summary text into a clearly marked new assistant row without persistence identity."""
    body = summary_text.strip()
    if body.startswith(SUMMARY_MARKER):
        content = body
    else:
        content = f"{SUMMARY_MARKER}\n{body}"
    return {"role": "assistant", "content": content}
