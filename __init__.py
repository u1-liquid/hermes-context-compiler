"""Hermes Context Compiler plugin entrypoint.

Discovered by Hermes v1.0.8 under ``$HERMES_HOME/plugins/hermes-context-compiler/``
when ``context.engine: hermes-context-compiler`` is configured.
"""

from __future__ import annotations

from typing import Any

from agent.context_engine import ContextEngine

if __package__:
    from .engine import Compiler
else:
    from engine import Compiler

__all__ = ["Compiler", "ContextEngine", "register"]


def register(ctx: Any) -> None:
    """Register the Hermes Context Compiler engine with Hermes."""
    ctx.register_context_engine(Compiler())
