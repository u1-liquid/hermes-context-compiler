"""Tests for rule-based tool-exchange reduction and prose-only auxiliary summarization.

Exercises summarizer prompt construction and real Compiler.compress paths across
automatic over-window, provider-overflow recovery, manual /compress, and in-flight
tier-2 narrowing using offline synthetic fixtures and stubbed auxiliary calls.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import pathlib
import tempfile
import time
import types
import unittest
from typing import Any
from unittest import mock

# Import helper functions only (never unittest.TestCase subclasses).
from tests.test_automatic_turn_start import (
    _flatten_rows,
    _make_aux_llm_stub,
    _make_failing_aux_llm_stub,
)
from tests.test_host import (
    OfflineNetworkGuard,
    _admit_agent_turn,
    _assert_hermes_module_identity,
    _build_isolated_agent,
    _install_candidate_plugin,
    _isolated_roots_env,
    _require_isolated_offline_host_env,
    _write_config,
)

_HERMES_SRC = _require_isolated_offline_host_env()


class TestToolExchangeReduction(unittest.TestCase):
    """Detectors for prose-only auxiliary summarization and rule-based tool reduction."""

    def setUp(self) -> None:
        self._net_guard = OfflineNetworkGuard(allow_loopback=False)
        self._net_guard.start()
        self.addCleanup(self._net_guard.stop)

        self._orig_cwd = os.getcwd()
        self.addCleanup(os.chdir, self._orig_cwd)

        self._orig_tempdir = tempfile.tempdir
        _require_isolated_offline_host_env()
        isolated_tmpdir = os.path.realpath(os.environ["TMPDIR"])
        self._tmp = tempfile.TemporaryDirectory(
            prefix="hcc_tool_red_",
            dir=isolated_tmpdir,
        )
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(setattr, tempfile, "tempdir", self._orig_tempdir)
        tempfile.tempdir = None

        self.root = pathlib.Path(os.path.realpath(self._tmp.name))
        self.work_cwd = self.root / "fixture_cwd"
        self.work_cwd.mkdir(mode=0o700, exist_ok=True)
        os.chdir(str(self.work_cwd))

    def _isolated_env(self, home_dir: pathlib.Path) -> dict[str, str]:
        return _isolated_roots_env(self.root, home_dir)

    def _build_engine(
        self,
        label: str,
        *,
        context_length: int = 64000,
        compression_enabled: bool = True,
    ) -> tuple[pathlib.Path, Any, Any, int]:
        home_dir = self.root / f"hermes_home_{label}"
        home_dir.mkdir(mode=0o700, exist_ok=True)
        _install_candidate_plugin(home_dir)
        _write_config(
            home_dir,
            (
                "context:\n"
                "  engine: hermes-context-compiler\n"
                "memory:\n"
                "  provider: ''\n"
                "compression:\n"
                f"  enabled: {'true' if compression_enabled else 'false'}\n"
            ),
            context_length=context_length,
        )
        agent = _build_isolated_agent(home_dir, self.work_cwd)
        eng = agent.context_compressor
        if eng.context_length != context_length:
            eng.update_model(
                "gpt-4.1",
                context_length,
                base_url="http://127.0.0.1:1/v1",
                provider="openai",
                api_mode="chat_completions",
            )
        self.assertEqual(eng.name, "hermes-context-compiler")
        self.assertIsNotNone(eng._stock)
        eng.protect_first_n = 3
        eng.protect_last_n = 6
        if eng._stock is not None:
            eng._stock.protect_first_n = 3
            eng._stock.protect_last_n = 6
        effective_budget = min(eng.threshold_tokens, eng.context_length)
        return home_dir, agent, eng, effective_budget

    @staticmethod
    def _sized_text_for_token_goal(
        prefix: str,
        token_goal: int,
        fixed_rows: list[dict[str, Any]],
        key_row: dict[str, Any],
    ) -> str:
        """Return text so count_messages_tokens(fixed_rows + [key_row(content=text)]) is near token_goal."""
        import selection

        lo, hi = 1, 200000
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

    @staticmethod
    def _repeat_count_for_token_goal(
        build_fn: Any,
        token_goal: int,
        *,
        lo: int = 1,
        hi: int = 20000,
    ) -> int:
        """Return the smallest repeat count in [lo, hi] whose built rows reach >= token_goal tokens."""
        import selection

        best = hi
        while lo <= hi:
            mid = (lo + hi) // 2
            rows = build_fn(mid)
            tok = selection.count_messages_tokens(rows)[0]
            if tok >= token_goal:
                best = mid
                hi = mid - 1
            else:
                lo = mid + 1
        return best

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

    def _assert_no_tool_material_in_aux(
        self,
        aux_calls: list[dict[str, Any]],
        *,
        forbidden_sentinels: list[str],
        gate_prefix: str,
    ) -> None:
        for call_idx, call in enumerate(aux_calls):
            aux_flat = _flatten_rows(call["messages"])
            self.assertNotIn(
                "[tool",
                aux_flat,
                f"gate:{gate_prefix}_call_{call_idx}_no_tool_role_header",
            )
            self.assertNotIn(
                "tool_calls=",
                aux_flat,
                f"gate:{gate_prefix}_call_{call_idx}_no_tool_calls_rendering",
            )
            for sentinel in forbidden_sentinels:
                self.assertNotIn(
                    sentinel,
                    aux_flat,
                    f"gate:{gate_prefix}_call_{call_idx}_no_sentinel_{sentinel}",
                )

    @staticmethod
    def _build_mixed_session(
        *,
        prose_repeats: int,
        tool_output_lines: int,
        trimmable_tool_lines: int | None = None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Build a realistic mixed session with prose, prior summary, and varied tool exchanges."""
        import summarizer

        sentinels: list[str] = []
        rows: list[dict[str, Any]] = [
            {"role": "system", "content": "You are a code auditing assistant."},
            {
                "role": "user",
                "content": (
                    "Audit src/auth/tokens.py, src/auth/store.py, and src/auth/config.py "
                    "and summarize the open findings."
                ),
            },
            {"role": "assistant", "content": "Starting the audit of the auth modules."},
            {
                "role": "user",
                "content": "Focus on token expiry handling and session lookup paths.",
            },
            {
                "role": "assistant",
                "content": (
                    f"{summarizer.SUMMARY_MARKER}\n"
                    "PRIOR_SUMMARY_PROSE_MARKER: Initial check confirmed token issuer config."
                ),
            },
        ]

        tool_specs = [
            (
                "read_file",
                {"path": "src/auth/tokens.py", "sentinel_arg": "ARG_SENTINEL_READ_TOKENS"},
                "ARG_SENTINEL_READ_TOKENS",
                "OUT_SENTINEL_READ_TOKENS",
                lambda lines, tag: (
                    "FILE src/auth/tokens.py exit=0\n"
                    + "".join(f"def token_line_{k}(): return '{tag}_{k}'\n" for k in range(lines))
                ),
            ),
            (
                "terminal",
                {"command": "echo check_tokens_ARG_SENTINEL_CMD"},
                "ARG_SENTINEL_CMD",
                "OUT_SENTINEL_TERM_OK",
                lambda lines, tag: json.dumps(
                    {
                        "output": "".join(f"ok step {k}: {tag}_line_{k}\n" for k in range(lines)),
                        "exit_code": 0,
                        "error": None,
                    }
                ),
            ),
            (
                "search_files",
                {"query": "ARG_SENTINEL_SEARCH_QUERY", "path": "src/auth"},
                "ARG_SENTINEL_SEARCH_QUERY",
                "OUT_SENTINEL_SEARCH",
                lambda lines, tag: (
                    "SEARCH_RESULT query=ARG_SENTINEL_SEARCH_QUERY\n"
                    + "".join(f"src/auth/mod_{k}.py:{k}: {tag}_match_{k}\n" for k in range(lines))
                ),
            ),
            (
                "patch",
                {
                    "path": "src/auth/notes_ARG_SENTINEL_WRITE.txt",
                    "content": "ARG_SENTINEL_WRITE_BODY\n" * 6,
                },
                "ARG_SENTINEL_WRITE",
                "OUT_SENTINEL_WRITE",
                lambda lines, tag: json.dumps(
                    {
                        "success": True,
                        "error": None,
                        "diff": (
                            f"wrote src/auth/notes_ARG_SENTINEL_WRITE.txt ({tag})\n"
                            + "".join(f"write_log_{k}: {tag}\n" for k in range(max(4, lines // 2)))
                        ),
                    }
                ),
            ),
            (
                "read_file",
                {"path": "src/auth/store.py", "sentinel_arg": "ARG_SENTINEL_READ_STORE"},
                "ARG_SENTINEL_READ_STORE",
                "OUT_SENTINEL_READ_STORE",
                lambda lines, tag: (
                    "FILE src/auth/store.py exit=0\n"
                    + "".join(f"STORE_ROW_{k} = '{tag}_{k}'\n" for k in range(lines))
                ),
            ),
            (
                "read_file",
                {"path": "src/auth/config.py", "sentinel_arg": "ARG_SENTINEL_READ_CONFIG"},
                "ARG_SENTINEL_READ_CONFIG",
                "OUT_SENTINEL_READ_CONFIG",
                lambda lines, tag: (
                    "FILE src/auth/config.py exit=0\n"
                    + "".join(f"CONFIG_KEY_{k} = '{tag}_{k}'\n" for k in range(lines))
                ),
            ),
        ]

        for idx, (tname, targs, arg_s, out_s, body_fn) in enumerate(tool_specs):
            sentinels.extend([arg_s, out_s])
            if tname in ("write_file", "patch"):
                sentinels.append("ARG_SENTINEL_WRITE_BODY")
            rows.append(
                {
                    "role": "user",
                    "content": (
                        f"MIXED_USER_PROSE_{idx:02d}: review finding {idx:02d} "
                        + (f"user_audit_detail_{idx:02d} " * prose_repeats)
                    ),
                }
            )
            cid = f"call_mixed_{idx:02d}"
            rows.append(
                {
                    "role": "assistant",
                    "content": (
                        f"MIXED_ASST_BESIDE_TOOL_{idx:02d}: running {tname} step {idx:02d} "
                        + (f"asst_step_prose_{idx:02d} " * max(2, prose_repeats // 2))
                    ),
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": tname,
                                "arguments": json.dumps(targs),
                            },
                        }
                    ],
                }
            )
            eff_lines = (
                trimmable_tool_lines
                if trimmable_tool_lines is not None
                and tname in ("terminal", "search_files", "write_file", "patch")
                else tool_output_lines
            )
            rows.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": tname,
                    "content": body_fn(eff_lines, out_s),
                }
            )
            rows.append(
                {
                    "role": "assistant",
                    "content": (
                        f"MIXED_ASST_PROSE_{idx:02d}: recorded observation {idx:02d} "
                        + (f"asst_prose_detail_{idx:02d} " * prose_repeats)
                    ),
                }
            )

        # Protected tail / current turn.
        rows.extend(
            [
                {
                    "role": "user",
                    "content": "CURRENT_TURN_USER_MIXED: summarize remaining risks.",
                },
                {
                    "role": "assistant",
                    "content": "CURRENT_TURN_ASST_MIXED: preparing final risk summary.",
                },
            ]
        )
        return rows, sentinels

    @staticmethod
    def _build_mixed_over_window_session(
        *,
        prose_repeats: int,
        tool_output_lines: int,
        user_prose_repeats: int | None = None,
        asst0_prose_repeats: int | None = None,
    ) -> tuple[list[dict[str, Any]], list[str], list[str]]:
        """Build an over-window mixed session with a passing test_run unit that survives compilation."""
        import summarizer

        u_rep = prose_repeats if user_prose_repeats is None else user_prose_repeats
        a0_rep = prose_repeats if asst0_prose_repeats is None else asst0_prose_repeats

        surviving_sentinels = [
            "ARG_SENTINEL_TESTRUN",
            "OUT_SENTINEL_TESTRUN",
        ]
        sentinels: list[str] = list(surviving_sentinels)
        # Keep three short head user rows before the prior summary so protect_first_n=3
        # covers only the short head even after Stage 4 drops priority-2 assistant prose.
        rows: list[dict[str, Any]] = [
            {"role": "system", "content": "You are a code auditing assistant."},
            {
                "role": "user",
                "content": (
                    "Audit src/auth/tokens.py, src/auth/store.py, and src/auth/config.py "
                    "and summarize the open findings."
                ),
            },
            {"role": "assistant", "content": "Starting the audit of the auth modules."},
            {
                "role": "user",
                "content": "Focus on token expiry handling and session lookup paths.",
            },
            {"role": "assistant", "content": "Will review token expiry and session lookup."},
            {
                "role": "user",
                "content": "Confirm the passing token test run and inspect the remaining files.",
            },
            {
                "role": "assistant",
                "content": (
                    f"{summarizer.SUMMARY_MARKER}\n"
                    "PRIOR_SUMMARY_PROSE_MARKER: Initial check confirmed token issuer config."
                ),
            },
        ]

        # Older, non-superseded passing test_run unit: priority 1 (survives Stage 4
        # compilation) and not hard-protected because its topic cluster has_unresolved=False.
        pass_lines = max(4, min(tool_output_lines, 6))
        rows.extend(
            [
                {
                    "role": "user",
                    "content": (
                        "MIXED_USER_PROSE_00: review finding 00 "
                        + ("user_audit_detail_00 " * u_rep)
                    ),
                },
                {
                    "role": "assistant",
                    "content": "MIXED_ASST_BESIDE_TOOL_00: running auth token test suite.",
                    "tool_calls": [
                        {
                            "id": "call_mixed_testrun_00",
                            "type": "function",
                            "function": {
                                "name": "terminal",
                                "arguments": json.dumps(
                                    {
                                        "command": (
                                            "pytest -q tests/test_auth_tokens.py "
                                            "-k ARG_SENTINEL_TESTRUN"
                                        ),
                                    }
                                ),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_mixed_testrun_00",
                    "name": "terminal",
                    "content": (
                        "RUN_RESULT scope=full target=tests/test_auth_tokens.py "
                        "revision=abcdef1 condition=os=linux exit=0\n"
                        + "".join(
                            f"PASS test_token_expiry_{k:02d}_OUT_SENTINEL_TESTRUN: ok\n"
                            for k in range(pass_lines)
                        )
                        + f"SUMMARY passed={pass_lines} failed=0\n"
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "MIXED_ASST_PROSE_00: recorded test run observation 00 "
                        + ("asst_prose_detail_00 " * a0_rep)
                    ),
                },
            ]
        )

        # Follow-up mixed turns keep call_mixed_testrun_00 outside protect_last_n=6.
        tool_specs = [
            (
                "read_file",
                {"path": "src/auth/tokens.py", "sentinel_arg": "ARG_SENTINEL_READ_TOKENS"},
                "ARG_SENTINEL_READ_TOKENS",
                "OUT_SENTINEL_READ_TOKENS",
                lambda lines, tag: (
                    "FILE src/auth/tokens.py exit=0\n"
                    + "".join(f"def token_line_{k}(): return '{tag}_{k}'\n" for k in range(lines))
                ),
            ),
            (
                "terminal",
                {"command": "echo audit_check_ARG_SENTINEL_CMD"},
                "ARG_SENTINEL_CMD",
                "OUT_SENTINEL_TERM_OK",
                lambda lines, tag: (
                    "exit_code=0\n"
                    + "".join(f"ok step {k}: {tag}_line_{k}\n" for k in range(lines))
                ),
            ),
            (
                "search_files",
                {"query": "ARG_SENTINEL_SEARCH_QUERY", "path": "src/auth"},
                "ARG_SENTINEL_SEARCH_QUERY",
                "OUT_SENTINEL_SEARCH",
                lambda lines, tag: (
                    "SEARCH_RESULT query=ARG_SENTINEL_SEARCH_QUERY\n"
                    + "".join(f"src/auth/mod_{k}.py:{k}: {tag}_match_{k}\n" for k in range(lines))
                ),
            ),
            (
                "write_file",
                {
                    "path": "src/auth/notes_ARG_SENTINEL_WRITE.txt",
                    "content": "ARG_SENTINEL_WRITE_BODY\n" * 6,
                },
                "ARG_SENTINEL_WRITE",
                "OUT_SENTINEL_WRITE",
                lambda lines, tag: (
                    "exit_code=0\n"
                    f"wrote src/auth/notes_ARG_SENTINEL_WRITE.txt ({tag})\n"
                    + "".join(f"write_log_{k}: {tag}\n" for k in range(max(4, lines // 2)))
                ),
            ),
            (
                "read_file",
                {"path": "src/auth/store.py", "sentinel_arg": "ARG_SENTINEL_READ_STORE"},
                "ARG_SENTINEL_READ_STORE",
                "OUT_SENTINEL_READ_STORE",
                lambda lines, tag: (
                    "FILE src/auth/store.py exit=0\n"
                    + "".join(f"STORE_ROW_{k} = '{tag}_{k}'\n" for k in range(lines))
                ),
            ),
        ]

        for offset, (tname, targs, arg_s, out_s, body_fn) in enumerate(tool_specs, start=1):
            sentinels.extend([arg_s, out_s])
            if tname in ("write_file", "patch"):
                sentinels.append("ARG_SENTINEL_WRITE_BODY")
            rows.append(
                {
                    "role": "user",
                    "content": (
                        f"MIXED_USER_PROSE_{offset:02d}: review finding {offset:02d} "
                        + (f"user_audit_detail_{offset:02d} " * u_rep)
                    ),
                }
            )
            cid = f"call_mixed_{offset:02d}"
            rows.append(
                {
                    "role": "assistant",
                    "content": (
                        f"MIXED_ASST_BESIDE_TOOL_{offset:02d}: running {tname} step {offset:02d} "
                        + (f"asst_step_prose_{offset:02d} " * max(2, prose_repeats // 2))
                    ),
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": tname,
                                "arguments": json.dumps(targs),
                            },
                        }
                    ],
                }
            )
            rows.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": tname,
                    "content": body_fn(tool_output_lines, out_s),
                }
            )
            rows.append(
                {
                    "role": "assistant",
                    "content": (
                        f"MIXED_ASST_PROSE_{offset:02d}: recorded observation {offset:02d} "
                        + (f"asst_prose_detail_{offset:02d} " * prose_repeats)
                    ),
                }
            )

        # Protected tail / current turn.
        rows.extend(
            [
                {
                    "role": "user",
                    "content": "CURRENT_TURN_USER_MIXED: summarize remaining risks.",
                },
                {
                    "role": "assistant",
                    "content": "CURRENT_TURN_ASST_MIXED: preparing final risk summary.",
                },
            ]
        )
        return rows, sentinels, surviving_sentinels

    @staticmethod
    def _build_inflight_mixed_tier2_session(
        *,
        steps: int,
        tool_words: int,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Build a single in-flight turn with Anthropic-signed reasoning, prose beside tool calls, and varied tool outputs including error traceback and diff."""
        sentinels: list[str] = []
        rows: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": "INFLIGHT_T2_USER: audit every auth file and report failures.",
            }
        ]
        for i in range(steps):
            cid = f"toolu_t2_step_{i:02d}"
            arg_s = f"T2_ARG_SENTINEL_{i:02d}"
            out_s = f"T2_OUT_SENTINEL_{i:02d}"
            sentinels.extend([arg_s, out_s])
            if i == 1:
                tname = "terminal"
                targs = {"command": f"pytest tests/test_expiry_{arg_s}.py"}
                tcontent = (
                    f"exit_code=1\n"
                    f"Traceback (most recent call last):\n"
                    f'  File "src/auth/expiry.py", line 42, in check_expiry\n'
                    f"    raise ValueError('expired token rejected')\n"
                    f"ValueError: expired token rejected ({out_s})\n"
                    + (f"trace_pad_{out_s} " * tool_words)
                )
            elif i == 2:
                tname = "terminal"
                targs = {"command": f"git diff -- src/auth/{arg_s}.py"}
                tcontent = (
                    f"exit_code=0\n"
                    f"diff --git a/src/auth/{arg_s}.py b/src/auth/{arg_s}.py\n"
                    f"--- a/src/auth/{arg_s}.py\n"
                    f"+++ b/src/auth/{arg_s}.py\n"
                    f"@@ -10,2 +10,2 @@\n"
                    f"-old_val = 1\n"
                    f"+new_val = 2\n"
                    + (f"diff_context_{out_s} " * tool_words)
                )
            elif i % 3 == 0:
                tname = "search_files"
                targs = {"query": f"verify_{arg_s}"}
                tcontent = (
                    f"SEARCH_RESULT query=verify_{arg_s}\n"
                    + (f"match_{out_s} " * tool_words)
                )
            else:
                tname = "read_file"
                targs = {"path": f"src/audit/{arg_s}.py"}
                tcontent = (
                    f"FILE src/audit/{arg_s}.py exit=0\n"
                    + (f"code_{out_s} " * tool_words)
                )

            step_text = f"INFLIGHT_T2_PROSE_{i:02d}: inspecting step {i:02d}."
            rows.append(
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": f"T2_THINKING_{i:02d} private deliberation.",
                            "signature": f"sig_t2_step_{i:02d}",
                        },
                        {"type": "text", "text": step_text},
                    ],
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": tname,
                                "arguments": json.dumps(targs),
                            },
                        }
                    ],
                }
            )
            rows.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": tname,
                    "content": tcontent,
                }
            )
        return rows, sentinels

    def test_t5_summarizer_guard_excludes_tool_rows_and_call_args(self) -> None:
        """Verify summarizer.build_summary_messages never emits role=tool content or tool_calls name/arguments while retaining assistant prose, and tool-only input makes zero call_llm calls."""
        import summarizer

        home_dir = self.root / "hermes_home_t5"
        home_dir.mkdir(mode=0o700, exist_ok=True)
        with mock.patch.dict(os.environ, self._isolated_env(home_dir)):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)

            rows = [
                {"role": "user", "content": "USER_PROSE_GUARD_SENTINEL: check auth."},
                {
                    "role": "assistant",
                    "content": "ASSISTANT_BESIDE_TOOL_SENTINEL: reading auth module.",
                    "tool_calls": [
                        {
                            "id": "call_guard_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "src/guard_arg_sentinel.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_guard_1",
                    "name": "read_file",
                    "content": "TOOL_OUTPUT_GUARD_SENTINEL\nsecret_line = 42",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_guard_2",
                            "type": "function",
                            "function": {
                                "name": "terminal",
                                "arguments": '{"command": "pytest GUARD_CMD_SENTINEL"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_guard_2",
                    "name": "terminal",
                    "content": "TOOL_TERMINAL_GUARD_SENTINEL",
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "ASSISTANT_BLOCK_PROSE_SENTINEL"},
                        {
                            "type": "tool_use",
                            "id": "call_guard_3",
                            "name": "search_files",
                            "input": {"query": "TOOL_USE_INPUT_SENTINEL"},
                        },
                    ],
                },
            ]

            prompt_msgs = summarizer.build_summary_messages(rows)
            flat = _flatten_rows(prompt_msgs)

            self.assertIn("USER_PROSE_GUARD_SENTINEL", flat, "gate:t5_keeps_user_prose")
            self.assertIn(
                "ASSISTANT_BESIDE_TOOL_SENTINEL",
                flat,
                "gate:t5_keeps_assistant_text_beside_tool_calls",
            )
            self.assertIn(
                "ASSISTANT_BLOCK_PROSE_SENTINEL",
                flat,
                "gate:t5_keeps_assistant_text_block",
            )

            for forbidden in (
                "TOOL_OUTPUT_GUARD_SENTINEL",
                "TOOL_TERMINAL_GUARD_SENTINEL",
                "guard_arg_sentinel",
                "GUARD_CMD_SENTINEL",
                "TOOL_USE_INPUT_SENTINEL",
                "tool_calls=",
                "[tool",
                "read_file",
                "terminal",
                "search_files",
            ):
                self.assertNotIn(
                    forbidden,
                    flat,
                    f"gate:t5_excludes_{forbidden}",
                )

            # Defence in depth: calling summarize_rows with tool-only rows never calls call_llm.
            tool_only = [rows[2], rows[3], rows[4]]
            aux_calls, stub_aux = _make_aux_llm_stub("Should never be called.")
            with mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux):
                with self.assertRaises(summarizer.SummarizerUnavailableError):
                    summarizer.summarize_rows(tool_only)
            self.assertEqual(len(aux_calls), 0, "gate:t5_tool_only_zero_aux_calls")

    def test_t1_no_tool_content_or_args_sent_to_aux_on_all_legs(self) -> None:
        """Verify spy on call_llm confirms zero tool outputs and zero tool_calls arguments reach auxiliary.compression on automatic over-window, overflow recovery, manual /compress, and tier-2 in-flight legs."""
        import selection

        legs = (
            ("automatic_over_window", "mixed", False, False, 0, 40),
            ("overflow_recovery", "mixed", False, True, 0, 40),
            ("manual_compress", "mixed", True, False, 0, 25),
            ("inflight_tier2_auto", "tier2", False, False, 24, 520),
            ("inflight_tier2_manual", "tier2", True, False, 10, 140),
        )
        for label, shape, force_flag, bypass_flag, p1, p2 in legs:
            home_dir = self.root / f"hermes_home_t1_{label}"
            with (
                self.subTest(leg=label),
                mock.patch.dict(os.environ, self._isolated_env(home_dir)),
            ):
                hermes_src = _require_isolated_offline_host_env()
                from agent import auxiliary_client as agent_auxiliary_client

                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)

                _, _agent, eng, eff_budget = self._build_engine(
                    f"t1_{label}",
                    context_length=64000,
                    compression_enabled=not force_flag,
                )
                surviving_tool_sentinels: list[str] = []
                if shape == "mixed":
                    if not force_flag:
                        prose_rep = self._repeat_count_for_token_goal(
                            lambda rep: self._build_mixed_over_window_session(
                                prose_repeats=rep,
                                tool_output_lines=p2,
                                user_prose_repeats=10,
                                asst0_prose_repeats=10,
                            )[0],
                            max(eng.context_length, eff_budget) + 4000,
                            lo=100,
                            hi=20000,
                        )
                        rows, sentinels, surviving_tool_sentinels = (
                            self._build_mixed_over_window_session(
                                prose_repeats=prose_rep,
                                tool_output_lines=p2,
                                user_prose_repeats=10,
                                asst0_prose_repeats=10,
                            )
                        )
                    else:
                        manual_goal = max(2500, min(6000, eff_budget // 6))
                        prose_rep = self._repeat_count_for_token_goal(
                            lambda rep: self._build_mixed_session(
                                prose_repeats=rep,
                                tool_output_lines=p2,
                            )[0],
                            manual_goal,
                            lo=10,
                            hi=2000,
                        )
                        rows, sentinels = self._build_mixed_session(
                            prose_repeats=prose_rep,
                            tool_output_lines=p2,
                        )
                else:
                    rows, sentinels = self._build_inflight_mixed_tier2_session(
                        steps=p1,
                        tool_words=p2,
                    )

                inp = copy.deepcopy(rows)
                frozen = copy.deepcopy(rows)
                raw_tok = selection.count_messages_tokens(inp)[0]
                if not force_flag:
                    self.assertGreater(
                        raw_tok,
                        eng.context_length,
                        f"gate:t1_{label}_precondition_over_window",
                    )
                else:
                    self.assertLess(
                        raw_tok,
                        eff_budget,
                        f"gate:t1_{label}_precondition_in_window",
                    )

                if surviving_tool_sentinels:
                    compiled_pre = selection.compile_for_budget(inp, window=eff_budget)
                    compiled_rows = (
                        compiled_pre.rows
                        if compiled_pre.rows is not None
                        else (compiled_pre.candidate or [])
                    )
                    compiled_flat = _flatten_rows(compiled_rows)
                    self.assertTrue(
                        all(s in compiled_flat for s in surviving_tool_sentinels),
                        f"gate:t1_{label}_precondition_tool_unit_survives_compile",
                    )

                aux_calls, stub_aux = _make_aux_llm_stub(
                    f"Compact prose summary for {label}."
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
                    out = eng.compress(
                        inp,
                        current_tokens=raw_tok + (200 if not force_flag else 0),
                        force=force_flag,
                        bypass_cooldown=bypass_flag,
                    )
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, f"gate:t1_{label}_stock_zero")
                self.assertEqual(inp, frozen, f"gate:t1_{label}_input_unmutated")
                self.assertGreaterEqual(
                    len(aux_calls),
                    1,
                    f"gate:t1_{label}_aux_called_nonvacuous",
                )
                self.assertIsNot(out, inp, f"gate:t1_{label}_committed")
                out_tok = selection.count_messages_tokens(out)[0]
                self.assertLess(out_tok, raw_tok, f"gate:t1_{label}_fewer_tokens")
                self.assertLessEqual(out_tok, eff_budget, f"gate:t1_{label}_fits_budget")

                self._assert_no_tool_material_in_aux(
                    aux_calls,
                    forbidden_sentinels=sentinels,
                    gate_prefix=f"t1_{label}",
                )
                self._assert_pairs_intact(out, gate_prefix=f"t1_{label}")

        # Explicit D1 safe-stop control: when protected user rows alone exceed context_length,
        # compaction fails closed without dropping protected user rows or leaking tool data to aux.
        home_floor = self.root / "hermes_home_t1_user_floor"
        with (
            self.subTest(leg="automatic_over_window_protected_user_floor_safe_stop"),
            mock.patch.dict(os.environ, self._isolated_env(home_floor)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "t1_user_floor",
                context_length=64000,
                compression_enabled=True,
            )
            user_goal = max(eng.context_length, eff_budget) + 4000
            prose_rep = self._repeat_count_for_token_goal(
                lambda rep: [
                    r
                    for r in self._build_mixed_over_window_session(
                        prose_repeats=rep,
                        tool_output_lines=40,
                    )[0]
                    if r.get("role") == "user"
                ],
                user_goal,
                lo=100,
                hi=20000,
            )
            rows, sentinels, _ = self._build_mixed_over_window_session(
                prose_repeats=prose_rep,
                tool_output_lines=40,
            )
            inp = copy.deepcopy(rows)
            frozen = copy.deepcopy(rows)
            user_only_tok = selection.count_messages_tokens(
                [r for r in inp if r.get("role") == "user"]
            )[0]
            self.assertGreater(
                user_only_tok,
                eng.context_length,
                "gate:t1_user_floor_exceeds_window",
            )
            raw_tok = selection.count_messages_tokens(inp)[0]
            aux_calls, stub_aux = _make_aux_llm_stub("Compact prose summary for user floor.")
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok + 200, force=False)
                stock_calls = stock_spy.call_count
            self.assertEqual(stock_calls, 0, "gate:t1_user_floor_stock_zero")
            self.assertIs(out, inp, "gate:t1_user_floor_safe_stop")
            self.assertEqual(out, frozen, "gate:t1_user_floor_unchanged")
            self._assert_no_tool_material_in_aux(
                aux_calls,
                forbidden_sentinels=sentinels,
                gate_prefix="t1_user_floor",
            )

    def test_t2_prose_free_tool_heavy_session_reduces_rule_based_with_zero_aux(self) -> None:
        """Verify prose-free tool-heavy sessions compact with zero aux calls across automatic over-window and manual legs, escalating strictly trim -> deterministic stub -> oldest-first whole-pair drop."""
        import selection

        # Sub-case 1: existing Stage 1/2 mechanical trimming alone suffices (zero stubs, zero drops, zero aux).
        for leg_label, force_flag in (
            ("trim_only_manual", True),
            ("trim_only_auto_over_window", False),
        ):
            home_dir = self.root / f"hermes_home_t2_{leg_label}"
            with (
                self.subTest(case=leg_label),
                mock.patch.dict(os.environ, self._isolated_env(home_dir)),
            ):
                hermes_src = _require_isolated_offline_host_env()
                from agent import auxiliary_client as agent_auxiliary_client

                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _, _agent, eng, eff_budget = self._build_engine(
                    f"t2_{leg_label}",
                    context_length=64000,
                    compression_enabled=not force_flag,
                )
                eng.protect_first_n = 1
                eng.protect_last_n = 2
                if eng._stock is not None:
                    eng._stock.protect_first_n = 1
                    eng._stock.protect_last_n = 2

                def _build_trim_rows(n_lines: int) -> list[dict[str, Any]]:
                    dup_body = "FILE src/auth/dup.py exit=0\n" + "".join(
                        f"DUP_LINE_{k} = {k}\n" for k in range(n_lines)
                    )
                    return [
                        {"role": "user", "content": "Inspect the auth workspace and run checks."},
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_trim_dup_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path": "src/auth/dup.py"}',
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_trim_dup_1",
                            "name": "read_file",
                            "content": dup_body,
                        },
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_trim_cmd",
                                    "type": "function",
                                    "function": {
                                        "name": "terminal",
                                        "arguments": '{"command": "echo build_ok"}',
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_trim_cmd",
                            "name": "terminal",
                            "content": json.dumps(
                                {
                                    "output": "".join(
                                        f"build ok verbose line {k}\n" for k in range(n_lines)
                                    ),
                                    "exit_code": 0,
                                    "error": None,
                                }
                            ),
                        },
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_trim_search",
                                    "type": "function",
                                    "function": {
                                        "name": "search_files",
                                        "arguments": '{"query": "session_lookup"}',
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_trim_search",
                            "name": "search_files",
                            "content": "SEARCH_RESULT query=session_lookup\n"
                            + "".join(
                                f"src/auth/f_{k}.py:{k}: session_lookup\n" for k in range(n_lines)
                            ),
                        },
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_trim_write",
                                    "type": "function",
                                    "function": {
                                        "name": "patch",
                                        "arguments": '{"path": "src/auth/out.txt"}',
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_trim_write",
                            "name": "patch",
                            "content": json.dumps(
                                {
                                    "success": True,
                                    "error": None,
                                    "diff": "".join(
                                        f"wrote byte block {k}\n" for k in range(n_lines)
                                    ),
                                }
                            ),
                        },
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_trim_img",
                                    "type": "function",
                                    "function": {
                                        "name": "capture_screen",
                                        "arguments": '{"target": "login"}',
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_trim_img",
                            "name": "capture_screen",
                            "content": [
                                {"type": "text", "text": "captured login page"},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": "data:image/png;base64," + ("QUJD" * 40),
                                    },
                                },
                            ],
                        },
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_trim_dup_2",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path": "src/auth/dup.py"}',
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_trim_dup_2",
                            "name": "read_file",
                            "content": dup_body,
                        },
                        {"role": "user", "content": "Proceed to the next check."},
                        {"role": "assistant", "content": "Ready for the next check."},
                    ]

                rep_lines = (
                    18
                    if force_flag
                    else self._repeat_count_for_token_goal(
                        _build_trim_rows,
                        eng.context_length + 4000,
                        lo=100,
                        hi=10000,
                    )
                )
                rows = _build_trim_rows(rep_lines)

                inp = copy.deepcopy(rows)
                raw_tok = selection.count_messages_tokens(inp)[0]
                if not force_flag:
                    self.assertGreater(
                        raw_tok,
                        eng.context_length,
                        f"gate:t2_{leg_label}_precondition_over_window",
                    )
                else:
                    self.assertLess(
                        raw_tok,
                        eff_budget,
                        f"gate:t2_{leg_label}_precondition_in_window",
                    )

                aux_calls, stub_aux = _make_aux_llm_stub("Should never be called.")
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
                    out = eng.compress(
                        inp,
                        current_tokens=raw_tok + (200 if not force_flag else 0),
                        force=force_flag,
                    )
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, f"gate:t2_{leg_label}_stock_zero")
                self.assertEqual(len(aux_calls), 0, f"gate:t2_{leg_label}_aux_zero")
                self.assertIsNot(out, inp, f"gate:t2_{leg_label}_committed")
                out_tok = selection.count_messages_tokens(out)[0]
                self.assertLess(out_tok, raw_tok, f"gate:t2_{leg_label}_fewer_tokens")
                self.assertLessEqual(out_tok, eff_budget, f"gate:t2_{leg_label}_fits_budget")
                self._assert_pairs_intact(out, gate_prefix=f"t2_{leg_label}")

                out_call_ids = [
                    tc["id"]
                    for r in out
                    if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                    for tc in r["tool_calls"]
                ]
                self.assertEqual(
                    out_call_ids,
                    [
                        "call_trim_dup_1",
                        "call_trim_cmd",
                        "call_trim_search",
                        "call_trim_write",
                        "call_trim_img",
                        "call_trim_dup_2",
                    ],
                    f"gate:t2_{leg_label}_zero_pairs_dropped",
                )
                out_flat = _flatten_rows(out)
                tool_by_id_trim = {
                    r["tool_call_id"]: r.get("content")
                    for r in out
                    if r.get("role") == "tool"
                }
                if not force_flag:
                    self.assertIn(
                        "DUP_LINE_0",
                        str(tool_by_id_trim["call_trim_dup_2"]),
                        f"gate:t2_{leg_label}_no_deterministic_stubs_when_trim_suffices",
                    )
                self.assertIn("duplicate read omitted", out_flat, f"gate:t2_{leg_label}_dup_trimmed")
                self.assertIn("verbose output omitted", out_flat, f"gate:t2_{leg_label}_cmd_trimmed")
                self.assertIn("old search omitted", out_flat, f"gate:t2_{leg_label}_search_trimmed")
                self.assertIn("patch output omitted", out_flat, f"gate:t2_{leg_label}_write_trimmed")
                self.assertIn("[spent image omitted]", out_flat, f"gate:t2_{leg_label}_img_trimmed")

        # Sub-case 2: deterministic stubs alone suffice (zero drops, zero aux, carries tool name/args/status/exit/error line).
        for leg_label, force_flag in (
            ("stubs_only_manual", True),
            ("stubs_only_auto_over_window", False),
        ):
            home_dir = self.root / f"hermes_home_t2_{leg_label}"
            with (
                self.subTest(case=leg_label),
                mock.patch.dict(os.environ, self._isolated_env(home_dir)),
            ):
                hermes_src = _require_isolated_offline_host_env()
                from agent import auxiliary_client as agent_auxiliary_client

                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _, _agent, eng, eff_budget = self._build_engine(
                    f"t2_{leg_label}",
                    context_length=64000,
                    compression_enabled=not force_flag,
                )

                expected_ids = [f"call_stub_{i:02d}" for i in range(8)]

                def _build_stub_rows(n_words: int) -> list[dict[str, Any]]:
                    built: list[dict[str, Any]] = [
                        {
                            "role": "user",
                            "content": (
                                "Audit src/core/mod_0.py, src/core/mod_2.py, src/core/mod_3.py, "
                                "and the failing expiry check."
                            ),
                        }
                    ]
                    for i in range(8):
                        cid = f"call_stub_{i:02d}"
                        if i == 1:
                            tname = "terminal"
                            targs = {"command": "pytest tests/test_core_expiry.py"}
                            tcontent = json.dumps(
                                {
                                    "output": (
                                        "Traceback (most recent call last):\n"
                                        '  File "src/core/expiry.py", line 88, in verify_clock\n'
                                        "    raise RuntimeError('token_clock_skew_detected')\n"
                                        "RuntimeError: token_clock_skew_detected\n"
                                        + ("detail_context_line " * n_words)
                                    ),
                                    "exit_code": 1,
                                    "error": None,
                                }
                            )
                        elif i == 7:
                            tname = "read_file"
                            targs = {"path": "src/core/latest.py"}
                            tcontent = "FILE src/core/latest.py exit=0\nLATEST_PROTECTED_BODY\n"
                        else:
                            tname = "read_file"
                            targs = {"path": f"src/core/mod_{i}.py"}
                            tcontent = (
                                f"FILE src/core/mod_{i}.py exit=0\n"
                                + (f"mod_{i}_source_token " * n_words)
                            )
                        built.append(
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": cid,
                                        "type": "function",
                                        "function": {
                                            "name": tname,
                                            "arguments": json.dumps(targs),
                                        },
                                    }
                                ],
                            }
                        )
                        built.append(
                            {
                                "role": "tool",
                                "tool_call_id": cid,
                                "name": tname,
                                "content": tcontent,
                            }
                        )
                    return built

                words_per_step = (
                    120
                    if force_flag
                    else self._repeat_count_for_token_goal(
                        _build_stub_rows,
                        eng.context_length + 4000,
                        lo=120,
                        hi=10000,
                    )
                )
                rows = _build_stub_rows(words_per_step)

                inp = copy.deepcopy(rows)
                frozen = copy.deepcopy(rows)
                raw_tok = selection.count_messages_tokens(inp)[0]
                if not force_flag:
                    self.assertGreater(
                        raw_tok,
                        eng.context_length,
                        f"gate:t2_{leg_label}_precondition_over_window",
                    )
                else:
                    self.assertLess(
                        raw_tok,
                        eff_budget,
                        f"gate:t2_{leg_label}_precondition_in_window",
                    )

                aux_calls, stub_aux = _make_aux_llm_stub("Should never be called.")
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
                    out = eng.compress(
                        inp,
                        current_tokens=raw_tok + (200 if not force_flag else 0),
                        force=force_flag,
                    )
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, f"gate:t2_{leg_label}_stock_zero")
                self.assertEqual(len(aux_calls), 0, f"gate:t2_{leg_label}_aux_zero")
                self.assertIsNot(out, inp, f"gate:t2_{leg_label}_committed")
                out_tok = selection.count_messages_tokens(out)[0]
                self.assertLess(out_tok, raw_tok, f"gate:t2_{leg_label}_fewer_tokens")
                self.assertLessEqual(out_tok, eff_budget, f"gate:t2_{leg_label}_fits_budget")
                self._assert_pairs_intact(out, gate_prefix=f"t2_{leg_label}")

                out_call_ids = [
                    tc["id"]
                    for r in out
                    if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                    for tc in r["tool_calls"]
                ]
                self.assertEqual(
                    out_call_ids,
                    expected_ids,
                    f"gate:t2_{leg_label}_zero_pairs_dropped",
                )

                tool_by_id = {
                    r["tool_call_id"]: str(r.get("content", ""))
                    for r in out
                    if r.get("role") == "tool"
                }
                read_stub = tool_by_id["call_stub_00"]
                self.assertNotIn("\n", read_stub, f"gate:t2_{leg_label}_read_stub_one_line")
                self.assertIn("read_file", read_stub, f"gate:t2_{leg_label}_read_stub_tool_name")
                self.assertIn("src/core/mod_0.py", read_stub, f"gate:t2_{leg_label}_read_stub_path")
                self.assertIn("status=unknown", read_stub, f"gate:t2_{leg_label}_read_stub_status")
                self.assertNotIn("exit=0", read_stub, f"gate:t2_{leg_label}_read_stub_no_inferred_exit")
                self.assertNotIn("status=ok", read_stub, f"gate:t2_{leg_label}_read_stub_no_inferred_ok")

                # Unresolved failing test_run is hard-protected before tier-2 narrowing (R2-P).
                err_out = tool_by_id["call_stub_01"]
                self.assertEqual(
                    err_out,
                    frozen[4]["content"],
                    f"gate:t2_{leg_label}_unresolved_test_run_protected_intact",
                )
                self.assertIn(
                    "RuntimeError: token_clock_skew_detected",
                    err_out,
                    f"gate:t2_{leg_label}_err_protected_error_line",
                )

                self.assertEqual(
                    tool_by_id["call_stub_07"],
                    frozen[-1]["content"],
                    f"gate:t2_{leg_label}_latest_step_preserved",
                )

        # Sub-case 3: stubs still exceed budget -> whole-pair drop strictly oldest-first, zero aux.
        for leg_label, force_flag in (
            ("drop_oldest_auto_over_window", False),
            ("drop_oldest_manual", True),
        ):
            home_dir = self.root / f"hermes_home_t2_{leg_label}"
            with (
                self.subTest(case=leg_label),
                mock.patch.dict(os.environ, self._isolated_env(home_dir)),
            ):
                hermes_src = _require_isolated_offline_host_env()
                from agent import auxiliary_client as agent_auxiliary_client

                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _, _agent, eng, eff_budget = self._build_engine(
                    f"t2_{leg_label}",
                    context_length=64000,
                    compression_enabled=not force_flag,
                )
                user_row = {"role": "user", "content": "Inspect all 30 modules and report."}
                latest_asst = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_drop_latest",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "src/drop/latest.py"}',
                            },
                        }
                    ],
                }
                latest_tool_tpl = {
                    "role": "tool",
                    "tool_call_id": "call_drop_latest",
                    "name": "read_file",
                    "content": "",
                }
                latest_goal = min(eff_budget, eng.context_length - 200) - 450
                latest_body = self._sized_text_for_token_goal(
                    "FILE src/drop/latest.py exit=0\nLATEST_DROP_MARKER\n",
                    latest_goal,
                    [user_row, latest_asst],
                    latest_tool_tpl,
                )
                latest_tool = dict(latest_tool_tpl)
                latest_tool["content"] = latest_body

                older_ids = [f"call_drop_{i:02d}" for i in range(30)]

                def _build_drop_rows(n_words: int) -> list[dict[str, Any]]:
                    built = [copy.deepcopy(user_row)]
                    for i, cid in enumerate(older_ids):
                        built.append(
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": cid,
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": json.dumps({"path": f"src/drop/file_{i:02d}.py"}),
                                        },
                                    }
                                ],
                            }
                        )
                        built.append(
                            {
                                "role": "tool",
                                "tool_call_id": cid,
                                "name": "read_file",
                                "content": (
                                    f"FILE src/drop/file_{i:02d}.py exit=0\n"
                                    + (f"drop_file_{i:02d}_tok " * n_words)
                                ),
                            }
                        )
                    built.extend([copy.deepcopy(latest_asst), copy.deepcopy(latest_tool)])
                    return built

                words_per_older = self._repeat_count_for_token_goal(
                    _build_drop_rows,
                    eng.context_length + 4000,
                    lo=90,
                    hi=5000,
                )
                rows = _build_drop_rows(words_per_older)

                inp = copy.deepcopy(rows)
                raw_tok = selection.count_messages_tokens(inp)[0]
                self.assertGreater(
                    raw_tok,
                    eng.context_length,
                    f"gate:t2_{leg_label}_precondition_over_window",
                )

                aux_calls, stub_aux = _make_aux_llm_stub("Should never be called.")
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
                    out = eng.compress(
                        inp,
                        current_tokens=raw_tok + 200,
                        force=force_flag,
                    )
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, f"gate:t2_{leg_label}_stock_zero")
                self.assertEqual(len(aux_calls), 0, f"gate:t2_{leg_label}_aux_zero")
                self.assertIsNot(out, inp, f"gate:t2_{leg_label}_committed")
                out_tok = selection.count_messages_tokens(out)[0]
                self.assertLess(out_tok, raw_tok, f"gate:t2_{leg_label}_fewer_tokens")
                self.assertLessEqual(out_tok, eff_budget, f"gate:t2_{leg_label}_fits_budget")
                self._assert_pairs_intact(out, gate_prefix=f"t2_{leg_label}")

                surviving_ids = [
                    tc["id"]
                    for r in out
                    if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                    for tc in r["tool_calls"]
                ]
                self.assertIn("call_drop_latest", surviving_ids, f"gate:t2_{leg_label}_latest_survives")
                surviving_older = [cid for cid in surviving_ids if cid in older_ids]
                self.assertLess(
                    len(surviving_older),
                    len(older_ids),
                    f"gate:t2_{leg_label}_some_older_pairs_dropped",
                )
                self.assertGreaterEqual(
                    len(surviving_older),
                    1,
                    f"gate:t2_{leg_label}_some_older_pairs_survive",
                )
                # Dropped pairs must be strictly the oldest prefix of older_ids.
                self.assertEqual(
                    surviving_older,
                    older_ids[-len(surviving_older) :],
                    f"gate:t2_{leg_label}_dropped_pairs_are_oldest_first",
                )
                tool_by_id = {
                    r["tool_call_id"]: str(r.get("content", ""))
                    for r in out
                    if r.get("role") == "tool"
                }
                for cid in surviving_older:
                    stub_text = tool_by_id[cid]
                    self.assertNotIn("\n", stub_text, f"gate:t2_{leg_label}_{cid}_one_line_stub")
                    self.assertIn("read_file", stub_text, f"gate:t2_{leg_label}_{cid}_tool_name")
                    self.assertIn("status=unknown", stub_text, f"gate:t2_{leg_label}_{cid}_status")
                    self.assertNotIn("exit=0", stub_text, f"gate:t2_{leg_label}_{cid}_no_inferred_exit")

    def test_t3_manual_fitting_single_turn_session_shrinks_and_strips_reasoning(self) -> None:
        """T3: manual /compress on a fitting single-turn tool loop shrinks strictly, keeps user request byte-identical and latest step intact, preserves pairs, and strips reasoning across Anthropic-signed and Codex-encrypted shapes."""
        import selection

        # 1. Anthropic-signed prose-free single-turn fitting loop (rule-based compaction with zero aux calls).
        home_anth = self.root / "hermes_home_t3_anth"
        with (
            self.subTest(shape="anthropic_signed"),
            mock.patch.dict(os.environ, self._isolated_env(home_anth)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import anthropic_message_convert as agent_anth_conv
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_anth_conv, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "t3_anth",
                context_length=64000,
                compression_enabled=False,
            )

            rows: list[dict[str, Any]] = [
                {
                    "role": "user",
                    "content": "T3_ANTH_USER: inspect the auth modules and check invariants.",
                    "message_uid": "uid_t3_anth_user",
                    "_db_persisted": True,
                    "_row_id": 1,
                }
            ]
            for i in range(6):
                cid = f"toolu_t3_anth_{i:02d}"
                rows.append(
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": f"T3_ANTH_THINK_{i:02d} inspecting module {i:02d}.",
                                "signature": f"sig_t3_anth_{i:02d}",
                            },
                            {
                                "type": "redacted_thinking",
                                "data": f"redacted_t3_anth_{i:02d}",
                            },
                        ],
                        "reasoning_details": [
                            {
                                "type": "thinking",
                                "thinking": f"T3_ANTH_THINK_{i:02d} inspecting module {i:02d}.",
                                "signature": f"sig_t3_anth_{i:02d}",
                            }
                        ],
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": f"src/t3/anth_{i:02d}.py"}),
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
                            f"FILE src/t3/anth_{i:02d}.py exit=0\n"
                            + (f"t3_anth_body_{i:02d} " * 140)
                        ),
                    }
                )

            inp = copy.deepcopy(rows)
            frozen = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:t3_anth_precondition_in_window")

            aux_calls, stub_aux = _make_aux_llm_stub("Should not be called for prose-free turn.")
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, force=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:t3_anth_stock_zero")
            self.assertEqual(len(aux_calls), 0, "gate:t3_anth_prose_free_aux_zero")
            self.assertIsNot(out, inp, "gate:t3_anth_committed")
            out_tok = selection.count_messages_tokens(out)[0]
            self.assertLess(out_tok, raw_tok, "gate:t3_anth_strictly_fewer_tokens")
            self.assertEqual(out[0], frozen[0], "gate:t3_anth_user_byte_identical")
            self.assertEqual(
                out[-2].get("tool_calls"),
                frozen[-2]["tool_calls"],
                "gate:t3_anth_latest_call_intact",
            )
            self.assertEqual(
                out[-1].get("content"),
                frozen[-1]["content"],
                "gate:t3_anth_latest_result_intact",
            )
            self._assert_pairs_intact(out, gate_prefix="t3_anth")
            self._assert_turn_rows_have_no_reasoning(out, gate_prefix="t3_anth")

            _sys, wire_msgs = agent_anth_conv.convert_messages_to_anthropic(
                copy.deepcopy(out),
                base_url="https://api.anthropic.com",
                model="claude-sonnet-4-5",
            )
            wire_flat = _flatten_rows(wire_msgs)
            self.assertNotIn("sig_t3_anth_", wire_flat, "gate:t3_anth_wire_no_sig")
            self.assertNotIn("(tool call removed)", wire_flat, "gate:t3_anth_wire_no_repair")
            self.assertNotIn("(tool result removed)", wire_flat, "gate:t3_anth_wire_no_res_repair")

        # 2. Codex-encrypted single-turn fitting loop with assistant prose (and oversized-summary fallback).
        for sub_label, summary_text in (
            ("codex_encrypted_ok", "Compact summary of Codex step notes."),
            ("codex_encrypted_oversized_summary", "oversized summary padding " * 1200),
        ):
            home_codex = self.root / f"hermes_home_t3_{sub_label}"
            with (
                self.subTest(shape=sub_label),
                mock.patch.dict(os.environ, self._isolated_env(home_codex)),
            ):
                hermes_src = _require_isolated_offline_host_env()
                from agent import auxiliary_client as agent_auxiliary_client
                from agent import codex_responses_adapter as agent_codex_adapter

                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _assert_hermes_module_identity(agent_codex_adapter, hermes_src)
                _, _agent, eng, eff_budget = self._build_engine(
                    f"t3_{sub_label}",
                    context_length=64000,
                    compression_enabled=False,
                )

                rows = [
                    {
                        "role": "user",
                        "content": "T3_CODEX_USER: inspect the codex modules and report.",
                        "message_uid": "uid_t3_codex_user",
                        "_db_persisted": True,
                        "_row_id": 1,
                    }
                ]
                tool_sentinels: list[str] = []
                for i in range(6):
                    cid = f"call_t3_codex_{i:02d}"
                    arg_s = f"t3_codex_arg_{i:02d}"
                    out_s = f"t3_codex_out_{i:02d}"
                    tool_sentinels.extend([arg_s, out_s])
                    step_text = f"T3_CODEX_PROSE_{i:02d}: reading module {i:02d}."
                    rows.append(
                        {
                            "role": "assistant",
                            "content": step_text,
                            "codex_reasoning_items": [
                                {
                                    "type": "reasoning",
                                    "id": f"rs_t3_codex_{i:02d}",
                                    "encrypted_content": f"enc_t3_codex_{i:02d}_cipher",
                                    "summary": [{"type": "summary_text", "text": f"step {i:02d}"}],
                                    "_issuer_kind": "codex_backend",
                                    "_issuer_model": "gpt-5.4",
                                    "_codex_output_index": 0,
                                }
                            ],
                            "codex_message_items": (
                                [
                                    {
                                        "type": "message",
                                        "role": "assistant",
                                        "id": f"msg_t3_codex_{i:02d}",
                                        "status": "completed",
                                        "content": [{"type": "output_text", "text": step_text}],
                                    },
                                    {
                                        "type": "custom_meta",
                                        "id": f"meta_t3_codex_{i:02d}",
                                        "tag": "retain_non_message_item",
                                    },
                                ]
                                if i == 0
                                else [
                                    {
                                        "type": "message",
                                        "role": "assistant",
                                        "id": f"msg_t3_codex_{i:02d}",
                                        "status": "completed",
                                        "content": [{"type": "output_text", "text": step_text}],
                                    }
                                ]
                            ),
                            "tool_calls": [
                                {
                                    "id": cid,
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": json.dumps({"path": f"src/t3/{arg_s}.py"}),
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
                                f"FILE src/t3/{arg_s}.py exit=0\n"
                                + (f"{out_s}_line " * 140)
                            ),
                        }
                    )

                inp = copy.deepcopy(rows)
                frozen = copy.deepcopy(rows)
                raw_tok = selection.count_messages_tokens(inp)[0]
                self.assertLess(raw_tok, eff_budget, f"gate:t3_{sub_label}_in_window")

                aux_calls, stub_aux = _make_aux_llm_stub(summary_text)
                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    out = eng.compress(inp, current_tokens=raw_tok, force=True)
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, f"gate:t3_{sub_label}_stock_zero")
                self.assertEqual(len(aux_calls), 1, f"gate:t3_{sub_label}_aux_once")
                self._assert_no_tool_material_in_aux(
                    aux_calls,
                    forbidden_sentinels=tool_sentinels + ["enc_t3_codex_"],
                    gate_prefix=f"t3_{sub_label}",
                )
                self.assertIsNot(out, inp, f"gate:t3_{sub_label}_committed")
                out_tok = selection.count_messages_tokens(out)[0]
                self.assertLess(out_tok, raw_tok, f"gate:t3_{sub_label}_strictly_fewer_tokens")
                self.assertEqual(out[0], frozen[0], f"gate:t3_{sub_label}_user_byte_identical")
                self.assertEqual(
                    out[-2].get("tool_calls"),
                    frozen[-2]["tool_calls"],
                    f"gate:t3_{sub_label}_latest_call_intact",
                )
                self.assertEqual(
                    out[-1].get("content"),
                    frozen[-1]["content"],
                    f"gate:t3_{sub_label}_latest_result_intact",
                )
                self._assert_pairs_intact(out, gate_prefix=f"t3_{sub_label}")
                self._assert_turn_rows_have_no_reasoning(out, gate_prefix=f"t3_{sub_label}")

                # Emptied assistant message items must be removed rather than rewritten to blank output_text,
                # while non-message items and tool_calls ids/names stay intact.
                for r_idx, row in enumerate(out):
                    for item in row.get("codex_message_items") or []:
                        if (
                            isinstance(item, dict)
                            and item.get("type") == "message"
                            and item.get("role") == "assistant"
                        ):
                            text_parts = [
                                str(part.get("text", ""))
                                for part in (item.get("content") or [])
                                if isinstance(part, dict)
                            ]
                            self.assertTrue(
                                any(tp.strip() for tp in text_parts),
                                f"gate:t3_{sub_label}_no_blank_codex_asst_message_item_row_{r_idx}",
                            )
                step0_asst = next(
                    (
                        r
                        for r in out
                        if r.get("role") == "assistant"
                        and any(
                            isinstance(tc, dict) and tc.get("id") == "call_t3_codex_00"
                            for tc in (r.get("tool_calls") or [])
                        )
                    ),
                    None,
                )
                self.assertIsNotNone(step0_asst, f"gate:t3_{sub_label}_step0_survives")
                assert step0_asst is not None
                step0_meta_items = [
                    it
                    for it in (step0_asst.get("codex_message_items") or [])
                    if isinstance(it, dict) and it.get("type") == "custom_meta"
                ]
                self.assertEqual(
                    len(step0_meta_items),
                    1,
                    f"gate:t3_{sub_label}_retains_non_message_codex_item",
                )
                self.assertEqual(
                    step0_meta_items[0].get("tag"),
                    "retain_non_message_item",
                    f"gate:t3_{sub_label}_non_message_item_value_preserved",
                )
                orig_call_sig = [
                    (tc["id"], tc["function"]["name"])
                    for r in frozen
                    if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                    for tc in r["tool_calls"]
                ]
                out_call_sig = [
                    (tc["id"], tc["function"]["name"])
                    for r in out
                    if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                    for tc in r["tool_calls"]
                ]
                self.assertEqual(
                    out_call_sig,
                    orig_call_sig,
                    f"gate:t3_{sub_label}_tool_call_ids_and_names_unchanged",
                )

                wire_items = agent_codex_adapter._chat_messages_to_responses_input(
                    copy.deepcopy(out),
                    current_issuer_kind="codex_backend",
                    current_issuer_model="gpt-5.4",
                    replay_encrypted_reasoning=True,
                )
                blank_output_texts = [
                    part
                    for it in wire_items
                    if isinstance(it, dict) and it.get("type") == "message"
                    for part in (it.get("content") or [])
                    if isinstance(part, dict)
                    and part.get("type") == "output_text"
                    and not str(part.get("text", "")).strip()
                ]
                self.assertEqual(
                    blank_output_texts,
                    [],
                    f"gate:t3_{sub_label}_codex_wire_no_blank_output_text",
                )
                fn_calls = [
                    it.get("call_id")
                    for it in wire_items
                    if isinstance(it, dict) and it.get("type") == "function_call"
                ]
                fn_outputs = [
                    it.get("call_id")
                    for it in wire_items
                    if isinstance(it, dict) and it.get("type") == "function_call_output"
                ]
                self.assertEqual(sorted(fn_calls), sorted(fn_outputs), f"gate:t3_{sub_label}_codex_wire_paired")
                self.assertNotIn("enc_t3_codex_", _flatten_rows(wire_items), f"gate:t3_{sub_label}_codex_wire_no_enc")

    def test_t4_mixed_session_sends_only_prose_and_preserves_tool_order(self) -> None:
        """Verify mixed sessions send user prose, assistant prose (including text beside tool calls), and prior summary text to aux while excluding all tool content/args; output has one new summary row and trimmed/stubbed tool units in original relative order."""
        import selection
        import summarizer

        for leg_label, force_flag in (
            ("manual_mixed", True),
            ("auto_over_window_mixed", False),
        ):
            home_dir = self.root / f"hermes_home_t4_{leg_label}"
            with (
                self.subTest(leg=leg_label),
                mock.patch.dict(os.environ, self._isolated_env(home_dir)),
            ):
                hermes_src = _require_isolated_offline_host_env()
                from agent import auxiliary_client as agent_auxiliary_client

                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _, _agent, eng, eff_budget = self._build_engine(
                    f"t4_{leg_label}",
                    context_length=64000,
                    compression_enabled=not force_flag,
                )
                eng.protect_first_n = 2
                eng.protect_last_n = 2
                if eng._stock is not None:
                    eng._stock.protect_first_n = 2
                    eng._stock.protect_last_n = 2

                if force_flag:
                    rows, sentinels = self._build_mixed_session(
                        prose_repeats=30,
                        tool_output_lines=30,
                    )
                else:
                    prose_rep = self._repeat_count_for_token_goal(
                        lambda rep: self._build_mixed_session(
                            prose_repeats=rep,
                            tool_output_lines=40,
                            trimmable_tool_lines=2,
                        )[0],
                        eff_budget - 90,
                        lo=20,
                        hi=10000,
                    )
                    trim_lines = self._repeat_count_for_token_goal(
                        lambda lines: self._build_mixed_session(
                            prose_repeats=prose_rep,
                            tool_output_lines=40,
                            trimmable_tool_lines=lines,
                        )[0],
                        eng.context_length + 4000,
                        lo=100,
                        hi=20000,
                    )
                    x1_budget = eff_budget - 201
                    rows, sentinels = self._build_mixed_session(
                        prose_repeats=prose_rep,
                        tool_output_lines=40,
                        trimmable_tool_lines=trim_lines,
                    )
                    for _ in range(8):
                        compiled_check = selection.compile_for_budget(rows, window=eff_budget)
                        compiled_tool_ids = [
                            tc["id"]
                            for r in (compiled_check.rows or [])
                            if r.get("role") == "assistant"
                            and isinstance(r.get("tool_calls"), list)
                            for tc in r["tool_calls"]
                        ]
                        if (
                            compiled_check.status == "fit_changed"
                            and len(compiled_tool_ids) == 6
                            and x1_budget < compiled_check.tokens <= eff_budget
                        ):
                            break
                        if (
                            compiled_check.status != "fit_changed"
                            or len(compiled_tool_ids) < 6
                            or compiled_check.tokens > eff_budget
                        ):
                            prose_rep = max(1, prose_rep - 1)
                        else:
                            prose_rep += 1
                        rows, sentinels = self._build_mixed_session(
                            prose_repeats=prose_rep,
                            tool_output_lines=40,
                            trimmable_tool_lines=trim_lines,
                        )
                inp = copy.deepcopy(rows)
                raw_tok = selection.count_messages_tokens(inp)[0]

                new_summary_marker = f"NEW_MIXED_SUMMARY_{leg_label}"
                aux_calls, stub_aux = _make_aux_llm_stub(
                    f"{new_summary_marker}: compacted prose notes."
                )
                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    out = eng.compress(
                        inp,
                        current_tokens=raw_tok + (200 if not force_flag else 0),
                        force=force_flag,
                    )
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, f"gate:t4_{leg_label}_stock_zero")
                self.assertEqual(len(aux_calls), 1, f"gate:t4_{leg_label}_aux_once")
                aux_flat = _flatten_rows(aux_calls[0]["messages"])

                # Aux receives eligible assistant prose (including text beside tool calls and
                # out-of-head prior summary) while D1 keeps user rows verbatim outside aux.
                self.assertIn("PRIOR_SUMMARY_PROSE_MARKER", aux_flat, f"gate:t4_{leg_label}_aux_has_prior_summary")
                self.assertNotIn("MIXED_USER_PROSE_00", aux_flat, f"gate:t4_{leg_label}_user_verbatim_not_in_aux")
                self.assertIn("MIXED_USER_PROSE_00", _flatten_rows(out), f"gate:t4_{leg_label}_user_preserved_verbatim")
                self.assertIn("MIXED_ASST_BESIDE_TOOL_00", aux_flat, f"gate:t4_{leg_label}_aux_has_asst_beside_tool")
                self.assertIn("MIXED_ASST_BESIDE_TOOL_04", aux_flat, f"gate:t4_{leg_label}_aux_has_asst_beside_tool_04")
                self.assertIn("MIXED_ASST_PROSE_00", aux_flat, f"gate:t4_{leg_label}_aux_has_asst_prose")

                # Aux MUST NOT receive any tool output or tool_calls argument sentinel.
                self._assert_no_tool_material_in_aux(
                    aux_calls,
                    forbidden_sentinels=sentinels,
                    gate_prefix=f"t4_{leg_label}",
                )

                # Output has exactly one new summary row and surviving tool units in original relative order.
                self.assertIsNot(out, inp, f"gate:t4_{leg_label}_committed")
                out_tok = selection.count_messages_tokens(out)[0]
                self.assertLess(out_tok, raw_tok, f"gate:t4_{leg_label}_fewer_tokens")
                self.assertLessEqual(out_tok, eff_budget, f"gate:t4_{leg_label}_fits_budget")
                summary_rows = [
                    r
                    for r in out
                    if selection._extract_plain_text(r).lstrip().startswith(summarizer.SUMMARY_MARKER)
                ]
                self.assertEqual(len(summary_rows), 1, f"gate:t4_{leg_label}_single_summary_row")
                self.assertIn(
                    new_summary_marker,
                    str(summary_rows[0].get("content", "")),
                    f"gate:t4_{leg_label}_new_summary_present",
                )
                self.assertNotIn(
                    "PRIOR_SUMMARY_PROSE_MARKER",
                    _flatten_rows(out),
                    f"gate:t4_{leg_label}_prior_summary_replaced",
                )

                orig_tool_order = [
                    "call_mixed_00",
                    "call_mixed_01",
                    "call_mixed_02",
                    "call_mixed_03",
                    "call_mixed_04",
                    "call_mixed_05",
                ]
                out_tool_order = [
                    tc["id"]
                    for r in out
                    if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                    for tc in r["tool_calls"]
                ]
                self.assertEqual(
                    out_tool_order,
                    orig_tool_order,
                    f"gate:t4_{leg_label}_tool_units_preserved_in_order",
                )
                # Confirm at least the verbose terminal/search/write outputs were trimmed or stubbed.
                tool_by_id = {
                    r["tool_call_id"]: str(r.get("content", ""))
                    for r in out
                    if r.get("role") == "tool"
                }
                self.assertNotIn(
                    "OUT_SENTINEL_TERM_OK",
                    tool_by_id["call_mixed_01"],
                    f"gate:t4_{leg_label}_term_trimmed_or_stubbed",
                )
                self.assertNotIn(
                    "OUT_SENTINEL_SEARCH",
                    tool_by_id["call_mixed_02"],
                    f"gate:t4_{leg_label}_search_trimmed_or_stubbed",
                )
                self.assertNotIn(
                    "OUT_SENTINEL_WRITE",
                    tool_by_id["call_mixed_03"],
                    f"gate:t4_{leg_label}_write_trimmed_or_stubbed",
                )
                self._assert_pairs_intact(out, gate_prefix=f"t4_{leg_label}")

        # Explicit D1 head-protection control: with protect_first_n=3, ambiguous standalone
        # assistant rows inside the head do not displace following originals and stay protected.
        home_d1_head = self.root / "hermes_home_t4_d1_head"
        with (
            self.subTest(leg="manual_mixed_d1_head_control"),
            mock.patch.dict(os.environ, self._isolated_env(home_d1_head)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "t4_d1_head",
                context_length=64000,
                compression_enabled=False,
            )
            eng.protect_first_n = 3
            eng.protect_last_n = 2
            if eng._stock is not None:
                eng._stock.protect_first_n = 3
                eng._stock.protect_last_n = 2
            rows, sentinels = self._build_mixed_session(
                prose_repeats=30,
                tool_output_lines=30,
            )
            inp = copy.deepcopy(rows)
            frozen = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            aux_calls, stub_aux = _make_aux_llm_stub("NEW_MIXED_SUMMARY_d1_head: compacted prose notes.")
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, force=True)
                stock_calls = stock_spy.call_count
            self.assertEqual(stock_calls, 0, "gate:t4_d1_head_stock_zero")
            self.assertEqual(len(aux_calls), 1, "gate:t4_d1_head_aux_once")
            aux_d1_flat = _flatten_rows(aux_calls[0]["messages"])
            self.assertNotIn(
                "PRIOR_SUMMARY_PROSE_MARKER",
                aux_d1_flat,
                "gate:t4_d1_head_protected_prior_not_in_aux",
            )
            self.assertNotIn(
                "Starting the audit of the auth modules.",
                aux_d1_flat,
                "gate:t4_d1_head_first_ambiguous_asst_not_in_aux",
            )
            self.assertNotIn(
                "Focus on token expiry handling and session lookup paths.",
                aux_d1_flat,
                "gate:t4_d1_head_following_user1_not_in_aux",
            )
            self.assertNotIn(
                "MIXED_USER_PROSE_00",
                aux_d1_flat,
                "gate:t4_d1_head_following_user2_not_in_aux",
            )
            self.assertIn(
                "PRIOR_SUMMARY_PROSE_MARKER",
                _flatten_rows(out),
                "gate:t4_d1_head_protected_prior_retained",
            )
            self.assertEqual(
                out[:6],
                frozen[:6],
                "gate:t4_d1_head_preserves_ambiguous_and_following_originals_verbatim",
            )
            self.assertIn(
                "MIXED_ASST_BESIDE_TOOL_00",
                aux_d1_flat,
                "gate:t4_d1_head_post_head_prose_still_summarized",
            )
            self.assertLess(selection.count_messages_tokens(out)[0], raw_tok, "gate:t4_d1_head_fewer_tokens")
            self._assert_no_tool_material_in_aux(
                aux_calls,
                forbidden_sentinels=sentinels,
                gate_prefix="t4_d1_head",
            )
            self._assert_pairs_intact(out, gate_prefix="t4_d1_head")

        # Verify ambiguous standalone rows inside the head never displace a following
        # non-user original (protect_first_n=4 protects call_mixed_00 at rows 6..7).
        home_d1_follow = self.root / "hermes_home_t4_d1_head_follow"
        with (
            self.subTest(leg="manual_mixed_d1_head_non_user_following_original"),
            mock.patch.dict(os.environ, self._isolated_env(home_d1_follow)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "t4_d1_head_follow",
                context_length=64000,
                compression_enabled=False,
            )
            eng.protect_first_n = 4
            eng.protect_last_n = 2
            if eng._stock is not None:
                eng._stock.protect_first_n = 4
                eng._stock.protect_last_n = 2
            rows, sentinels = self._build_mixed_session(
                prose_repeats=30,
                tool_output_lines=30,
            )
            inp = copy.deepcopy(rows)
            frozen = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            aux_calls, stub_aux = _make_aux_llm_stub("NEW_MIXED_SUMMARY_d1_follow: compacted prose notes.")
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, force=True)
                stock_calls = stock_spy.call_count
            self.assertEqual(stock_calls, 0, "gate:t4_d1_follow_stock_zero")
            self.assertEqual(len(aux_calls), 1, "gate:t4_d1_follow_aux_once")
            aux_follow_flat = _flatten_rows(aux_calls[0]["messages"])
            self.assertNotIn(
                "PRIOR_SUMMARY_PROSE_MARKER",
                aux_follow_flat,
                "gate:t4_d1_follow_prior_not_in_aux",
            )
            self.assertNotIn(
                "MIXED_ASST_BESIDE_TOOL_00",
                aux_follow_flat,
                "gate:t4_d1_follow_following_non_user_not_displaced",
            )
            self.assertIn(
                "MIXED_ASST_PROSE_00",
                aux_follow_flat,
                "gate:t4_d1_follow_later_prose_still_summarized",
            )
            self.assertEqual(
                out[:8],
                frozen[:8],
                "gate:t4_d1_follow_preserves_head_and_following_tool_original_verbatim",
            )
            self.assertLess(selection.count_messages_tokens(out)[0], raw_tok, "gate:t4_d1_follow_fewer_tokens")
            self._assert_no_tool_material_in_aux(
                aux_calls,
                forbidden_sentinels=sentinels,
                gate_prefix="t4_d1_follow",
            )
            self._assert_pairs_intact(out, gate_prefix="t4_d1_follow")

    def test_t6_negative_controls_preserve_deferral_direct_commit_and_protected_evidence(self) -> None:
        """Verify negative controls: in-window automatic defers unchanged, direct compiled commit runs with zero aux, and protected error/diff tool units and the latest in-turn step stay byte-identical."""
        import selection
        import summarizer

        # 1. In-window automatic call defers unchanged.
        home_defer = self.root / "hermes_home_t6_defer"
        with (
            self.subTest(control="in_window_automatic_defers"),
            mock.patch.dict(os.environ, self._isolated_env(home_defer)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine("t6_defer", context_length=64000)
            rows, _ = self._build_mixed_session(prose_repeats=10, tool_output_lines=10)
            inp = copy.deepcopy(rows)
            frozen = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:t6_defer_in_window")

            aux_calls, stub_aux = _make_aux_llm_stub("Should not be called.")
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, force=False, bypass_cooldown=False)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:t6_defer_stock_zero")
            self.assertEqual(len(aux_calls), 0, "gate:t6_defer_aux_zero")
            self.assertIs(out, inp, "gate:t6_defer_same_list")
            self.assertEqual(out, frozen, "gate:t6_defer_byte_identical")

        # 2. Direct compiled commit on over-window removable verbose output (zero aux, no summary).
        home_direct = self.root / "hermes_home_t6_direct"
        with (
            self.subTest(control="direct_compiled_commit_no_aux"),
            mock.patch.dict(os.environ, self._isolated_env(home_direct)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine("t6_direct", context_length=64000)

            def _build_direct_rows(n_lines: int) -> list[dict[str, Any]]:
                return [
                    {"role": "system", "content": "You are an audit assistant."},
                    {"role": "user", "content": "Run the build check."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_direct_ok",
                                "type": "function",
                                "function": {
                                    "name": "terminal",
                                    "arguments": '{"command": "echo build_ok"}',
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_direct_ok",
                        "name": "terminal",
                        "content": "exit_code=0\n"
                        + ("T6_REMOVABLE_VERBOSE_LINE ok build step\n" * n_lines),
                    },
                    {"role": "user", "content": "What is next?"},
                ]

            direct_lines = self._repeat_count_for_token_goal(
                _build_direct_rows,
                eng.context_length + 4000,
                lo=800,
                hi=20000,
            )
            rows = _build_direct_rows(direct_lines)
            inp = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertGreater(raw_tok, eng.context_length, "gate:t6_direct_over_window")

            aux_calls, stub_aux = _make_aux_llm_stub("Should not be called.")
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok + 100, force=False)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:t6_direct_stock_zero")
            self.assertEqual(len(aux_calls), 0, "gate:t6_direct_aux_zero")
            self.assertIsNot(out, inp, "gate:t6_direct_committed")
            out_tok = selection.count_messages_tokens(out)[0]
            self.assertLessEqual(out_tok, eff_budget, "gate:t6_direct_fits_budget")
            out_flat = _flatten_rows(out)
            self.assertNotIn("T6_REMOVABLE_VERBOSE_LINE", out_flat, "gate:t6_direct_trimmed")
            self.assertNotIn(summarizer.SUMMARY_MARKER, out_flat, "gate:t6_direct_no_summary")
            self._assert_pairs_intact(out, gate_prefix="t6_direct")

        # 3. Protected error/diff tool unit and latest in-turn step remain byte-identical.
        home_prot = self.root / "hermes_home_t6_protected"
        with (
            self.subTest(control="protected_error_diff_and_latest_step_byte_identical"),
            mock.patch.dict(os.environ, self._isolated_env(home_prot)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine("t6_protected", context_length=64000)

            protected_err_asst = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_prot_err_diff",
                        "type": "function",
                        "function": {
                            "name": "terminal",
                            "arguments": '{"command": "pytest tests/test_session.py"}',
                        },
                    }
                ],
            }
            protected_err_tool = {
                "role": "tool",
                "tool_call_id": "call_prot_err_diff",
                "name": "terminal",
                "content": (
                    "exit_code=1\n"
                    "diff --git a/src/auth/session.py b/src/auth/session.py\n"
                    "--- a/src/auth/session.py\n"
                    "+++ b/src/auth/session.py\n"
                    "@@ -10,2 +10,2 @@\n"
                    "-return 200\n"
                    "+return 401\n"
                    "FAILED tests/test_session.py::test_expired - AssertionError: expected 401\n"
                ),
            }
            latest_asst = {
                "role": "assistant",
                "content": "Checking final status.",
                "tool_calls": [
                    {
                        "id": "call_prot_latest",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path": "src/auth/session.py"}',
                        },
                    }
                ],
            }
            latest_tool = {
                "role": "tool",
                "tool_call_id": "call_prot_latest",
                "name": "read_file",
                "content": "FILE src/auth/session.py exit=0\nPROTECTED_LATEST_STEP_BODY\n",
            }

            def _build_prot_rows(
                bulk_repeats: int,
                *,
                bulk_on_user: bool = False,
            ) -> list[dict[str, Any]]:
                built = [
                    {"role": "system", "content": "You are an audit assistant."},
                    {"role": "user", "content": "Fix src/auth/session.py test failure."},
                    {"role": "assistant", "content": "Investigating now."},
                    copy.deepcopy(protected_err_asst),
                    copy.deepcopy(protected_err_tool),
                ]
                for i in range(12):
                    if bulk_on_user:
                        built.append(
                            {
                                "role": "user",
                                "content": f"T6_BULK_USER_{i:02d}: "
                                + (f"bulk_note_{i:02d} " * bulk_repeats),
                            }
                        )
                        built.append(
                            {
                                "role": "assistant",
                                "content": f"T6_BULK_ASST_{i:02d}: acknowledged.",
                            }
                        )
                    else:
                        built.append(
                            {
                                "role": "user",
                                "content": f"T6_BULK_USER_{i:02d}: review note {i:02d}.",
                            }
                        )
                        built.append(
                            {
                                "role": "assistant",
                                "content": f"T6_BULK_ASST_{i:02d}: "
                                + (f"bulk_note_{i:02d} " * bulk_repeats),
                            }
                        )
                built.extend(
                    [
                        {"role": "user", "content": "T6_CURRENT_USER: verify the latest read."},
                        copy.deepcopy(latest_asst),
                        copy.deepcopy(latest_tool),
                    ]
                )
                return built

            # Explicit D1 safe-stop control when protected user rows alone exceed context_length.
            user_bulk_repeats = self._repeat_count_for_token_goal(
                lambda r: [
                    row
                    for row in _build_prot_rows(r, bulk_on_user=True)
                    if row.get("role") == "user"
                ],
                eng.context_length + 4000,
                lo=350,
                hi=20000,
            )
            user_floor_rows = _build_prot_rows(user_bulk_repeats, bulk_on_user=True)
            uf_inp = copy.deepcopy(user_floor_rows)
            uf_frozen = copy.deepcopy(user_floor_rows)
            uf_user_tok = selection.count_messages_tokens(
                [r for r in uf_inp if r.get("role") == "user"]
            )[0]
            self.assertGreater(uf_user_tok, eng.context_length, "gate:t6_user_floor_exceeds_window")
            uf_raw_tok = selection.count_messages_tokens(uf_inp)[0]
            uf_aux_calls, uf_stub_aux = _make_aux_llm_stub("Compact summary of bulk notes.")
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as uf_stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=uf_stub_aux),
            ):
                uf_out = eng.compress(uf_inp, current_tokens=uf_raw_tok + 100, force=False)
                uf_stock_calls = uf_stock_spy.call_count
            self.assertEqual(uf_stock_calls, 0, "gate:t6_user_floor_stock_zero")
            self.assertIs(uf_out, uf_inp, "gate:t6_user_floor_safe_stop")
            self.assertEqual(uf_out, uf_frozen, "gate:t6_user_floor_unchanged")

            bulk_repeats = self._repeat_count_for_token_goal(
                _build_prot_rows,
                eng.context_length + 4000,
                lo=350,
                hi=20000,
            )
            rows = _build_prot_rows(bulk_repeats)

            inp = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertGreater(raw_tok, eng.context_length, "gate:t6_prot_over_window")

            aux_calls, stub_aux = _make_aux_llm_stub("Compact summary of bulk notes.")
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok + 100, force=False)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:t6_prot_stock_zero")
            self.assertEqual(len(aux_calls), 1, "gate:t6_prot_aux_once")
            self.assertIsNot(out, inp, "gate:t6_prot_committed")
            out_tok = selection.count_messages_tokens(out)[0]
            self.assertLessEqual(out_tok, eff_budget, "gate:t6_prot_fits_budget")
            self._assert_pairs_intact(out, gate_prefix="t6_prot")

            err_asst_matches = [r for r in out if r == protected_err_asst]
            self.assertEqual(len(err_asst_matches), 1, "gate:t6_prot_err_asst_byte_identical")
            compiled_pre = selection.compile_for_budget(inp, window=eff_budget)
            compiled_rows = (
                compiled_pre.rows
                if compiled_pre.rows is not None
                else (compiled_pre.candidate or [])
            )
            compiled_err_tools = [
                r
                for r in compiled_rows
                if r.get("role") == "tool" and r.get("tool_call_id") == "call_prot_err_diff"
            ]
            self.assertEqual(
                len(compiled_err_tools),
                1,
                "gate:t6_prot_err_tool_unchanged_by_compaction_pass",
            )
            err_tool_matches = [r for r in out if r == compiled_err_tools[0]]
            self.assertEqual(
                len(err_tool_matches),
                1,
                "gate:t6_prot_err_tool_unchanged_by_compaction_pass",
            )
            err_tool_content = str(err_tool_matches[0].get("content", ""))
            for expected_line in (
                "diff --git a/src/auth/session.py b/src/auth/session.py",
                "@@ -10,2 +10,2 @@",
                "FAILED tests/test_session.py::test_expired",
            ):
                self.assertIn(
                    expected_line,
                    err_tool_content,
                    "gate:t6_prot_err_tool_error_lines_kept",
                )
            self.assertEqual(out[-2], latest_asst, "gate:t6_prot_latest_asst_byte_identical")
            self.assertEqual(out[-1], latest_tool, "gate:t6_prot_latest_tool_byte_identical")

    def test_provider_overflow_recovery_requires_host_visible_progress(self) -> None:
        """Verify provider-overflow recovery escalates past an insufficient trim to achieve host-visible progress (fewer rows or >=10% host-rough cut), passes real host overflow recovery without compression_exhausted, and fails closed when all units are protected."""
        import engine
        import selection

        # 1. fit_unchanged session with one small trimmable log (<5% cut) and 8 large non-trimmable reads (>=10% stubbable).
        home_stub = self.root / "hermes_home_recovery_host_progress_stub"
        with (
            self.subTest(case="fit_unchanged_escalates_past_minor_trim_to_stub"),
            mock.patch.dict(os.environ, self._isolated_env(home_stub)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import error_classifier as agent_error_classifier
            from agent import model_metadata as agent_model_metadata
            from agent import turn_overflow as agent_turn_overflow
            from agent import turn_retry_state as agent_turn_retry_state

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_error_classifier, hermes_src)
            _assert_hermes_module_identity(agent_model_metadata, hermes_src)
            _assert_hermes_module_identity(agent_turn_overflow, hermes_src)
            _assert_hermes_module_identity(agent_turn_retry_state, hermes_src)

            home_stub.mkdir(mode=0o700, exist_ok=True)
            _install_candidate_plugin(home_stub)
            _write_config(
                home_stub,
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

            sys_prompt = "You are a code auditing assistant."
            read_paths = [f"src/recovery/mod_{i}.py" for i in range(8)]
            rows: list[dict[str, Any]] = [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": "Audit " + ", ".join(read_paths) + " and verify invariants.",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_rec_minor_trim",
                            "type": "function",
                            "function": {
                                "name": "terminal",
                                "arguments": '{"command": "echo minor_check_ok"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_rec_minor_trim",
                    "name": "terminal",
                    "content": "exit_code=0\n" + ("ok minor log line\n" * 24),
                },
            ]
            for i, rpath in enumerate(read_paths):
                cid = f"call_rec_read_{i:02d}"
                rows.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": rpath}),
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
                            f"FILE {rpath} exit=0\n"
                            + (f"recovery_module_{i:02d}_token " * 600)
                        ),
                    }
                )
            rows.extend(
                [
                    {"role": "user", "content": "Continue auditing the remaining items."},
                    {"role": "assistant", "content": "Checking the next module now."},
                ]
            )

            db_path = home_stub / "state.db"
            session_id = "recovery_host_progress_stub_sess"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    home_stub,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                eng.protect_first_n = 1
                eng.protect_last_n = 2
                if eng._stock is not None:
                    eng._stock.protect_first_n = 1
                    eng._stock.protect_last_n = 2
                eff_budget = min(eng.threshold_tokens, eng.context_length)

                inp = copy.deepcopy(rows)
                frozen = copy.deepcopy(rows)
                raw_tok = selection.count_messages_tokens(inp)[0]
                host_in = agent_model_metadata.estimate_messages_tokens_rough(inp)
                compiled_pre = selection.compile_for_budget(inp, window=eff_budget)
                self.assertEqual(
                    compiled_pre.status,
                    "fit_unchanged",
                    "gate:rec_prog_precondition_fit_unchanged",
                )
                self.assertLess(raw_tok, eff_budget, "gate:rec_prog_precondition_in_budget")

                # Validity gate: rung-1 trim alone cuts <5% host-rough at same row count,
                # while rung-2 stub cuts >=10% host-rough.
                part = eng._partition_compaction_units(
                    inp,
                    target_budget=eff_budget,
                    require_strict_reduction_below=raw_tok,
                    cand_tokens=raw_tok,
                )
                self.assertIsNotNone(part, "gate:rec_prog_precondition_partition")
                assert part is not None
                p_units, p_prot, p_nonprot = part
                trim_only_rows: list[dict[str, Any]] = []
                stub_only_rows: list[dict[str, Any]] = []
                for u in p_units:
                    if u.unit_idx in p_prot or u.kind != "tool_group":
                        for idx in u.indices:
                            trim_only_rows.append(copy.deepcopy(inp[idx]))
                            stub_only_rows.append(copy.deepcopy(inp[idx]))
                    else:
                        t_rows, s1_flags = engine._apply_rule_trim_to_tool_unit(
                            u,
                            inp,
                            empty_assistant_prose=False,
                        )
                        s_rows = engine._apply_deterministic_stub_to_tool_unit(
                            u,
                            t_rows,
                            single_line_trimmed=s1_flags,
                        )
                        trim_only_rows.extend(t_rows)
                        stub_only_rows.extend(s_rows)
                host_trim = agent_model_metadata.estimate_messages_tokens_rough(trim_only_rows)
                host_stub = agent_model_metadata.estimate_messages_tokens_rough(stub_only_rows)
                self.assertEqual(
                    len(trim_only_rows),
                    len(inp),
                    "gate:rec_prog_precondition_trim_same_rows",
                )
                self.assertGreaterEqual(
                    host_trim,
                    host_in * 0.95,
                    "gate:rec_prog_precondition_trim_under_5pct_cut",
                )
                self.assertLessEqual(
                    host_stub * 100,
                    host_in * 90,
                    "gate:rec_prog_precondition_stub_clears_10pct_cut",
                )

                # Direct engine.compress(bypass_cooldown=True) check.
                aux_calls, stub_aux = _make_aux_llm_stub("Should never be called.")
                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    out = eng.compress(inp, current_tokens=raw_tok, bypass_cooldown=True)
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, "gate:rec_prog_direct_stock_zero")
                self.assertEqual(len(aux_calls), 0, "gate:rec_prog_direct_aux_zero")
                self.assertEqual(inp, frozen, "gate:rec_prog_direct_input_unmutated")
                self.assertIsNot(out, inp, "gate:rec_prog_direct_committed")
                host_out = agent_model_metadata.estimate_messages_tokens_rough(out)
                self.assertTrue(
                    len(out) < len(inp) or host_out * 100 <= host_in * 90,
                    "gate:rec_prog_direct_clears_host_10pct_or_fewer_rows",
                )
                self.assertTrue(
                    len(out) < len(inp) or host_out < host_in * 0.95,
                    "gate:rec_prog_direct_clears_host_5pct_gate",
                )
                self._assert_pairs_intact(out, gate_prefix="rec_prog_direct")
                self.assertEqual(out[1], frozen[1], "gate:rec_prog_direct_head_user_intact")
                self.assertEqual(out[-2:], frozen[-2:], "gate:rec_prog_direct_tail_intact")

                # Real pinned host overflow recovery path (must not return compression_exhausted).
                agent.base_url = "https://api.openai.com/v1"
                _admit_agent_turn(agent, admission_ts=time.time())
                host_aux_calls, host_stub_aux = _make_aux_llm_stub("Should never be called.")
                retry_state = agent_turn_retry_state.TurnRetryState()
                classified = types.SimpleNamespace(
                    reason=agent_error_classifier.FailoverReason.context_overflow
                )
                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as host_stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=host_stub_aux),
                ):
                    verdict = agent_turn_overflow.recover_from_overflow(
                        agent,
                        RuntimeError("context_length_exceeded"),
                        classified,
                        retry_state,
                        status_code=400,
                        error_msg="This model's maximum context length was exceeded.",
                        wrapped_output_cap_budget=None,
                        messages=copy.deepcopy(frozen),
                        api_messages=copy.deepcopy(frozen),
                        system_message=sys_prompt,
                        active_system_prompt=sys_prompt,
                        conversation_history=copy.deepcopy(frozen[1:]),
                        approx_tokens=host_in,
                        compression_attempts=0,
                        max_compression_attempts=2,
                        api_call_count=1,
                        effective_task_id=session_id,
                    )
                    host_stock_calls = host_stock_spy.call_count

                self.assertEqual(host_stock_calls, 0, "gate:rec_prog_host_stock_zero")
                self.assertEqual(len(host_aux_calls), 0, "gate:rec_prog_host_aux_zero")
                self.assertEqual(verdict.action, "break", "gate:rec_prog_host_restarts_turn")
                self.assertTrue(
                    verdict.provider_overflow_recovery_pending,
                    "gate:rec_prog_host_recovery_pending",
                )
                self.assertIsNone(verdict.result, "gate:rec_prog_host_not_compression_exhausted")
                host_verdict_out = agent_model_metadata.estimate_messages_tokens_rough(
                    verdict.messages
                )
                self.assertTrue(
                    len(verdict.messages) < len(frozen) or host_verdict_out * 100 <= host_in * 90,
                    "gate:rec_prog_host_clears_margin",
                )
                self._assert_pairs_intact(verdict.messages, gate_prefix="rec_prog_host")

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

        # 2. When trim and stub together still cut <10% host-rough, recovery escalates to oldest-first whole-pair drop.
        home_drop = self.root / "hermes_home_rec_prog_drop"
        with (
            self.subTest(case="escalates_to_oldest_pair_drop_when_stub_margin_insufficient"),
            mock.patch.dict(os.environ, self._isolated_env(home_drop)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import model_metadata as agent_model_metadata

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_model_metadata, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "rec_prog_drop",
                context_length=64000,
                compression_enabled=True,
            )
            eng.protect_first_n = 1
            eng.protect_last_n = 2
            if eng._stock is not None:
                eng._stock.protect_first_n = 1
                eng._stock.protect_last_n = 2

            drop_paths = [f"src/recdrop/mod_{i}.py" for i in range(4)]
            rows = [
                {"role": "system", "content": "You are a code auditing assistant."},
                {
                    "role": "user",
                    "content": "Inspect " + ", ".join(drop_paths) + " and src/recdrop/latest.py.",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_recdrop_cmd",
                            "type": "function",
                            "function": {
                                "name": "terminal",
                                "arguments": '{"command": "echo quick_ok"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_recdrop_cmd",
                    "name": "terminal",
                    "content": "exit_code=0\n" + ("quick ok\n" * 6),
                },
            ]
            for i, rpath in enumerate(drop_paths):
                cid = f"call_recdrop_read_{i:02d}"
                rows.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": rpath}),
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
                        "content": f"FILE {rpath} exit=0\nVAL_{i} = {i}\n",
                    }
                )
            rows.extend(
                [
                    {"role": "user", "content": "Inspect the latest large file."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_recdrop_latest",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "src/recdrop/latest.py"}',
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_recdrop_latest",
                        "name": "read_file",
                        "content": (
                            "FILE src/recdrop/latest.py exit=0\n"
                            + ("latest_protected_payload_word " * 3200)
                        ),
                    },
                ]
            )

            inp = copy.deepcopy(rows)
            frozen = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:rec_prog_drop_in_budget")

            aux_calls, stub_aux = _make_aux_llm_stub("Should never be called.")
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, bypass_cooldown=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:rec_prog_drop_stock_zero")
            self.assertEqual(len(aux_calls), 0, "gate:rec_prog_drop_aux_zero")
            self.assertIsNot(out, inp, "gate:rec_prog_drop_committed")
            self.assertLess(len(out), len(inp), "gate:rec_prog_drop_fewer_rows_for_host_progress")
            self._assert_pairs_intact(out, gate_prefix="rec_prog_drop")
            out_ids = [
                tc["id"]
                for r in out
                if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                for tc in r["tool_calls"]
            ]
            self.assertNotIn("call_recdrop_cmd", out_ids, "gate:rec_prog_drop_oldest_pair_dropped")
            self.assertIn("call_recdrop_latest", out_ids, "gate:rec_prog_drop_latest_protected")
            self.assertEqual(out[-3:], frozen[-3:], "gate:rec_prog_drop_current_turn_intact")

        # 3. Positive control: when all units are protected, recovery fails closed without weakening protections.
        home_ctrl = self.root / "hermes_home_rec_prog_ctrl"
        with (
            self.subTest(case="all_protected_recovery_returns_unchanged_control"),
            mock.patch.dict(os.environ, self._isolated_env(home_ctrl)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "rec_prog_ctrl",
                context_length=64000,
                compression_enabled=True,
            )
            rows = [
                {"role": "system", "content": "You are a code auditing assistant."},
                {"role": "user", "content": "Read src/only/protected.py."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_only_prot",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "src/only/protected.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_only_prot",
                    "name": "read_file",
                    "content": "FILE src/only/protected.py exit=0\n" + ("prot_word " * 200),
                },
            ]
            inp = copy.deepcopy(rows)
            frozen = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:rec_prog_ctrl_in_budget")

            aux_calls, stub_aux = _make_aux_llm_stub("Should never be called.")
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, bypass_cooldown=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:rec_prog_ctrl_stock_zero")
            self.assertEqual(len(aux_calls), 0, "gate:rec_prog_ctrl_aux_zero")
            self.assertIs(out, inp, "gate:rec_prog_ctrl_unchanged_same_list")
            self.assertEqual(out, frozen, "gate:rec_prog_ctrl_unchanged_equal")

    def test_manual_finishes_deterministic_stubbing_despite_incidental_trim(self) -> None:
        """Verify manual /compress finishes deterministic stubbing of all eligible non-protected tool outputs even when an incidental trim already shrank the session, retaining shorter trimmed/original forms, error context, and protected units, and dropping pairs only when needed to fit or shrink."""
        import selection

        # 1. Mixed in-window session with one trimmable log, three large active file reads, and one protected error/diff unit.
        home_mixed = self.root / "hermes_home_manual_stub_mixed"
        with (
            self.subTest(case="mixed_incidental_trim_still_stubs_eligible_reads"),
            mock.patch.dict(os.environ, self._isolated_env(home_mixed)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "manual_stub_mixed",
                context_length=64000,
                compression_enabled=False,
            )
            eng.protect_first_n = 1
            eng.protect_last_n = 2
            if eng._stock is not None:
                eng._stock.protect_first_n = 1
                eng._stock.protect_last_n = 2

            read_paths = [
                "src/manual/alpha.py",
                "src/manual/beta.py",
                "src/manual/gamma.py",
            ]
            protected_err_asst = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_man_prot_err",
                        "type": "function",
                        "function": {
                            "name": "terminal",
                            "arguments": '{"command": "pytest tests/test_manual_err.py"}',
                        },
                    }
                ],
            }
            protected_err_tool = {
                "role": "tool",
                "tool_call_id": "call_man_prot_err",
                "name": "terminal",
                "content": (
                    "exit_code=1\n"
                    "FAILED tests/test_manual_err.py::test_guard - AssertionError: expected 401\n"
                ),
            }
            rows: list[dict[str, Any]] = [
                {"role": "system", "content": "You are a code auditing assistant."},
                {
                    "role": "user",
                    "content": "Review " + ", ".join(read_paths) + " and keep the test failure.",
                },
                {"role": "user", "content": "MANUAL_PROSE_USER_00: check build and modules."},
                {
                    "role": "assistant",
                    "content": "MANUAL_PROSE_ASST_00: running quick build check.",
                    "tool_calls": [
                        {
                            "id": "call_man_trim_log",
                            "type": "function",
                            "function": {
                                "name": "terminal",
                                "arguments": '{"command": "echo quick_build_ok"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_man_trim_log",
                    "name": "terminal",
                    "content": json.dumps(
                        {
                            "output": "".join(
                                f"ok build step {k}: MAN_TRIM_SENTINEL_{k}\n" for k in range(30)
                            ),
                            "exit_code": 0,
                            "error": None,
                        }
                    ),
                },
            ]
            tool_sentinels = ["MAN_TRIM_SENTINEL_0"]
            for i, rpath in enumerate(read_paths):
                cid = f"call_man_read_{i:02d}"
                sentinel = f"MAN_READ_BODY_SENTINEL_{i:02d}"
                tool_sentinels.append(sentinel)
                rows.append(
                    {
                        "role": "assistant",
                        "content": f"MANUAL_PROSE_BESIDE_READ_{i:02d}: inspecting module {i:02d} for audit.",
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": rpath}),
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
                        "content": f"FILE {rpath} exit=0\n"
                        + "".join(f"def fn_{i}_{k}(): return '{sentinel}_{k}'\n" for k in range(400)),
                    }
                )
            rows.extend(
                [
                    copy.deepcopy(protected_err_asst),
                    copy.deepcopy(protected_err_tool),
                    {"role": "user", "content": "MANUAL_CURRENT_USER: summarize open work."},
                    {"role": "assistant", "content": "MANUAL_CURRENT_ASST: summarizing now."},
                ]
            )

            inp = copy.deepcopy(rows)
            frozen = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:man_stub_mixed_in_window")

            aux_calls, stub_aux = _make_aux_llm_stub("Compact summary of manual audit notes.")
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, force=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:man_stub_mixed_stock_zero")
            self.assertEqual(len(aux_calls), 1, "gate:man_stub_mixed_aux_once")
            self._assert_no_tool_material_in_aux(
                aux_calls,
                forbidden_sentinels=tool_sentinels + read_paths,
                gate_prefix="man_stub_mixed",
            )
            self.assertIsNot(out, inp, "gate:man_stub_mixed_committed")
            out_tok = selection.count_messages_tokens(out)[0]
            self.assertLess(out_tok, raw_tok, "gate:man_stub_mixed_fewer_tokens")
            self._assert_pairs_intact(out, gate_prefix="man_stub_mixed")

            out_ids = [
                tc["id"]
                for r in out
                if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                for tc in r["tool_calls"]
            ]
            self.assertEqual(
                out_ids,
                [
                    "call_man_trim_log",
                    "call_man_read_00",
                    "call_man_read_01",
                    "call_man_read_02",
                    "call_man_prot_err",
                ],
                "gate:man_stub_mixed_zero_pairs_dropped",
            )
            tool_by_id = {
                r["tool_call_id"]: str(r.get("content", ""))
                for r in out
                if r.get("role") == "tool"
            }
            self.assertIn(
                "verbose output omitted",
                tool_by_id["call_man_trim_log"],
                "gate:man_stub_mixed_retains_stage1_trim",
            )
            for i, rpath in enumerate(read_paths):
                cid = f"call_man_read_{i:02d}"
                stub_val = tool_by_id[cid]
                self.assertNotIn("\n", stub_val, f"gate:man_stub_mixed_{cid}_one_line")
                self.assertIn("[tool:read_file]", stub_val, f"gate:man_stub_mixed_{cid}_stubbed")
                self.assertIn(rpath, stub_val, f"gate:man_stub_mixed_{cid}_keeps_path")
                self.assertNotIn(
                    f"MAN_READ_BODY_SENTINEL_{i:02d}",
                    stub_val,
                    f"gate:man_stub_mixed_{cid}_body_removed",
                )
            self.assertEqual(
                tool_by_id["call_man_prot_err"],
                protected_err_tool["content"],
                "gate:man_stub_mixed_protected_error_intact",
            )
            self.assertEqual(out[-2:], frozen[-2:], "gate:man_stub_mixed_current_turn_intact")

        # 2. Prose-free manual session with an early-huge trimmable command (compile returns fit_changed)
        # still finishes deterministic stubbing on remaining eligible non-protected reads with zero aux calls.
        home_pf = self.root / "hermes_home_manual_stub_pf"
        with (
            self.subTest(case="prose_free_early_huge_trim_still_stubs_eligible_reads"),
            mock.patch.dict(os.environ, self._isolated_env(home_pf)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "manual_stub_pf",
                context_length=64000,
                compression_enabled=False,
            )
            eng.protect_first_n = 1
            eng.protect_last_n = 2
            if eng._stock is not None:
                eng._stock.protect_first_n = 1
                eng._stock.protect_last_n = 2

            pf_paths = ["src/pf/one.py", "src/pf/two.py"]
            rows = [
                {"role": "system", "content": "You are a code auditing assistant."},
                {"role": "user", "content": "Inspect " + " and ".join(pf_paths) + "."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_pf_huge_cmd",
                            "type": "function",
                            "function": {
                                "name": "terminal",
                                "arguments": '{"command": "echo huge_build_ok"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_pf_huge_cmd",
                    "name": "terminal",
                    "content": "exit_code=0\n"
                    + ("huge verbose build success output line\n" * 450),
                },
            ]
            for i, rpath in enumerate(pf_paths):
                cid = f"call_pf_read_{i:02d}"
                rows.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": rpath}),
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
                        "content": f"FILE {rpath} exit=0\n"
                        + "".join(f"PF_BODY_{i}_{k} = {k}\n" for k in range(300)),
                    }
                )
            rows.extend(
                [
                    {"role": "user", "content": "Continue with the next check."},
                    {"role": "assistant", "content": "Proceeding."},
                ]
            )

            inp = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:man_stub_pf_in_window")
            pre = selection.compile_for_budget(inp, window=eff_budget)
            self.assertEqual(pre.status, "fit_changed", "gate:man_stub_pf_precondition_early_trim")

            aux_calls, stub_aux = _make_aux_llm_stub("Should never be called.")
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, force=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:man_stub_pf_stock_zero")
            self.assertEqual(len(aux_calls), 0, "gate:man_stub_pf_aux_zero")
            self.assertIsNot(out, inp, "gate:man_stub_pf_committed")
            self._assert_pairs_intact(out, gate_prefix="man_stub_pf")
            tool_by_id = {
                r["tool_call_id"]: str(r.get("content", ""))
                for r in out
                if r.get("role") == "tool"
            }
            for i, rpath in enumerate(pf_paths):
                cid = f"call_pf_read_{i:02d}"
                self.assertIn("[tool:read_file]", tool_by_id[cid], f"gate:man_stub_pf_{cid}_stubbed")
                self.assertNotIn(f"PF_BODY_{i}_0", tool_by_id[cid], f"gate:man_stub_pf_{cid}_trimmed")

        # 3. Positive control (no growth): already-shorter string and non-image list outputs are retained verbatim.
        home_ng = self.root / "hermes_home_manual_no_growth"
        with (
            self.subTest(case="manual_no_growth_control_retains_shorter_outputs"),
            mock.patch.dict(os.environ, self._isolated_env(home_ng)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "manual_no_growth",
                context_length=64000,
                compression_enabled=False,
            )
            eng.protect_first_n = 1
            eng.protect_last_n = 2
            if eng._stock is not None:
                eng._stock.protect_first_n = 1
                eng._stock.protect_last_n = 2

            short_str_body = "ok"
            short_list_body = [{"type": "text", "text": "ok"}]
            rows = [
                {"role": "system", "content": "You are a code auditing assistant."},
                {
                    "role": "user",
                    "content": "Check src/ng/short_str.py, src/ng/short_list.py, and src/ng/large.py.",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_ng_short_str",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "src/ng/short_str.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_ng_short_str",
                    "name": "read_file",
                    "content": short_str_body,
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_ng_short_list",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "src/ng/short_list.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_ng_short_list",
                    "name": "read_file",
                    "content": copy.deepcopy(short_list_body),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_ng_large",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "src/ng/large.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_ng_large",
                    "name": "read_file",
                    "content": "FILE src/ng/large.py exit=0\n" + ("large_payload_word " * 300),
                },
                {"role": "user", "content": "Proceed."},
                {"role": "assistant", "content": "Ready."},
            ]
            inp = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:man_ng_in_window")

            aux_calls, stub_aux = _make_aux_llm_stub("Should never be called.")
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, force=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:man_ng_stock_zero")
            self.assertEqual(len(aux_calls), 0, "gate:man_ng_aux_zero")
            self.assertIsNot(out, inp, "gate:man_ng_committed")
            self._assert_pairs_intact(out, gate_prefix="man_ng")
            raw_tool_by_id = {
                r["tool_call_id"]: r.get("content")
                for r in out
                if r.get("role") == "tool"
            }
            self.assertEqual(
                raw_tool_by_id["call_ng_short_str"],
                short_str_body,
                "gate:man_ng_shorter_str_retained_no_growth",
            )
            self.assertEqual(
                raw_tool_by_id["call_ng_short_list"],
                short_list_body,
                "gate:man_ng_shorter_list_retained_no_growth",
            )
            self.assertIn(
                "[tool:read_file]",
                str(raw_tool_by_id["call_ng_large"]),
                "gate:man_ng_large_read_stubbed",
            )

    def test_stub_compacts_multi_key_tool_call_arguments_for_both_wire_converters(self) -> None:
        """Verify stub-stage multi-key tool_calls argument compaction produces strictly shorter valid JSON holding only key arguments, preserves call ids/names and pairs, and converts cleanly for both Anthropic and Codex Responses."""
        import selection

        home_dir = self.root / "hermes_home_arg_compact"
        with mock.patch.dict(os.environ, self._isolated_env(home_dir)):
            hermes_src = _require_isolated_offline_host_env()
            from agent import anthropic_message_convert as agent_anth_conv
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import codex_responses_adapter as agent_codex_adapter

            _assert_hermes_module_identity(agent_anth_conv, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_codex_adapter, hermes_src)

            _, _agent, eng, eff_budget = self._build_engine(
                "arg_compact",
                context_length=64000,
                compression_enabled=False,
            )
            eng.protect_first_n = 1
            eng.protect_last_n = 2
            if eng._stock is not None:
                eng._stock.protect_first_n = 1
                eng._stock.protect_last_n = 2

            write_raw_args = json.dumps(
                {
                    "path": "src/app/generated_config.py",
                    "content": "LARGE_WRITE_ARG_SENTINEL = 'value'\n" * 180,
                    "mode": "overwrite",
                    "encoding": "utf-8",
                }
            )
            read_raw_args = json.dumps(
                {
                    "path": "src/app/service.py",
                    "extra_context": "EXTRA_READ_ARG_SENTINEL " * 120,
                    "include_lines": True,
                }
            )
            rows: list[dict[str, Any]] = [
                {"role": "system", "content": "You are a code auditing assistant."},
                {
                    "role": "user",
                    "content": "Check src/app/generated_config.py and src/app/service.py.",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "toolu_arg_write_01",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": write_raw_args,
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "toolu_arg_write_01",
                    "name": "write_file",
                    "content": "exit_code=0\nwrote src/app/generated_config.py\n",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "toolu_arg_read_02",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": read_raw_args,
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "toolu_arg_read_02",
                    "name": "read_file",
                    "content": "FILE src/app/service.py exit=0\n" + ("service_line = 1\n" * 240),
                },
                {"role": "user", "content": "Summarize the state."},
                {"role": "assistant", "content": "Ready to summarize."},
            ]

            inp = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:arg_compact_in_window")

            aux_calls, stub_aux = _make_aux_llm_stub("Should never be called.")
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, force=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:arg_compact_stock_zero")
            self.assertEqual(len(aux_calls), 0, "gate:arg_compact_aux_zero")
            self.assertIsNot(out, inp, "gate:arg_compact_committed")
            self._assert_pairs_intact(out, gate_prefix="arg_compact")

            tc_by_id = {
                tc["id"]: tc
                for r in out
                if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                for tc in r["tool_calls"]
            }
            self.assertEqual(
                set(tc_by_id.keys()),
                {"toolu_arg_write_01", "toolu_arg_read_02"},
                "gate:arg_compact_ids_unchanged",
            )
            self.assertEqual(
                tc_by_id["toolu_arg_write_01"]["function"]["name"],
                "write_file",
                "gate:arg_compact_write_name_unchanged",
            )
            self.assertEqual(
                tc_by_id["toolu_arg_read_02"]["function"]["name"],
                "read_file",
                "gate:arg_compact_read_name_unchanged",
            )

            write_args_out = tc_by_id["toolu_arg_write_01"]["function"]["arguments"]
            read_args_out = tc_by_id["toolu_arg_read_02"]["function"]["arguments"]
            self.assertIsInstance(write_args_out, str, "gate:arg_compact_write_args_str")
            self.assertIsInstance(read_args_out, str, "gate:arg_compact_read_args_str")
            self.assertLess(len(write_args_out), len(write_raw_args), "gate:arg_compact_write_shorter")
            self.assertLess(len(read_args_out), len(read_raw_args), "gate:arg_compact_read_shorter")
            self.assertEqual(
                json.loads(write_args_out),
                {"path": "src/app/generated_config.py"},
                "gate:arg_compact_write_valid_key_only_json",
            )
            self.assertEqual(
                json.loads(read_args_out),
                {"path": "src/app/service.py"},
                "gate:arg_compact_read_valid_key_only_json",
            )

            # Both pinned wire converters accept the compacted arguments cleanly.
            _sys, anth_wire = agent_anth_conv.convert_messages_to_anthropic(
                copy.deepcopy(out),
                base_url="https://api.anthropic.com",
                model="claude-sonnet-4-5",
            )
            anth_tool_uses = [
                blk
                for msg in anth_wire
                if isinstance(msg.get("content"), list)
                for blk in msg["content"]
                if isinstance(blk, dict) and blk.get("type") == "tool_use"
            ]
            self.assertEqual(
                {b["id"]: b["input"] for b in anth_tool_uses},
                {
                    "toolu_arg_write_01": {"path": "src/app/generated_config.py"},
                    "toolu_arg_read_02": {"path": "src/app/service.py"},
                },
                "gate:arg_compact_anthropic_wire_valid_inputs",
            )

            codex_wire = agent_codex_adapter._chat_messages_to_responses_input(
                copy.deepcopy(out),
                current_issuer_kind="codex_backend",
                current_issuer_model="gpt-5.4",
                replay_encrypted_reasoning=True,
            )
            codex_fn_calls = {
                it["call_id"]: json.loads(it["arguments"])
                for it in codex_wire
                if isinstance(it, dict) and it.get("type") == "function_call"
            }
            self.assertEqual(
                codex_fn_calls,
                {
                    "toolu_arg_write_01": {"path": "src/app/generated_config.py"},
                    "toolu_arg_read_02": {"path": "src/app/service.py"},
                },
                "gate:arg_compact_codex_wire_valid_arguments",
            )

    def test_manual_prior_summary_with_longer_summary_narrows_tier2_and_logs_actual_fallback(
        self,
    ) -> None:
        """Verify manual /compress on a session whose only non-protected history outside the in-flight turn is a prior summary row narrows to tier 2 when aux returns a longer summary, keeps the prior summary and latest step, strips reasoning, and logs the actual rule-based tool stubbing fallback."""
        import selection
        import summarizer

        home_dir = self.root / "hermes_home_prior_sum_longer_tier2"
        with mock.patch.dict(os.environ, self._isolated_env(home_dir)):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "prior_sum_longer_tier2",
                context_length=64000,
                compression_enabled=False,
            )
            eng.protect_first_n = 1
            eng.protect_last_n = 2
            if eng._stock is not None:
                eng._stock.protect_first_n = 1
                eng._stock.protect_last_n = 2

            prior_marker = "PRIOR_SUMMARY_KEEP_ON_TIER2_STUB"
            turn_user = {
                "role": "user",
                "content": "TIER2_PRIOR_SUM_USER: inspect the five auth files.",
                "message_uid": "uid_t2_ps_user",
                "_db_persisted": True,
                "_row_id": 10,
            }
            rows: list[dict[str, Any]] = [
                {"role": "user", "content": "Initial session goal."},
                {
                    "role": "assistant",
                    "content": f"{summarizer.SUMMARY_MARKER}\n{prior_marker}: earlier findings.",
                },
                copy.deepcopy(turn_user),
            ]
            for i in range(5):
                cid = f"toolu_ps_t2_{i:02d}"
                rows.append(
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": f"PS_T2_THINK_{i:02d} reasoning trace.",
                                "signature": f"sig_ps_t2_{i:02d}",
                            },
                            {"type": "text", "text": f"PS_T2_PROSE_{i:02d}: reading file {i:02d}."},
                        ],
                        "reasoning_details": [
                            {
                                "type": "thinking",
                                "thinking": f"PS_T2_THINK_{i:02d} reasoning trace.",
                                "signature": f"sig_ps_t2_{i:02d}",
                            }
                        ],
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": f"src/ps/mod_{i:02d}.py"}),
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
                            f"FILE src/ps/mod_{i:02d}.py exit=0\n"
                            + (f"ps_mod_{i:02d}_line " * 140)
                        ),
                    }
                )

            inp = copy.deepcopy(rows)
            frozen = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:ps_t2_in_window")

            longer_summary = "LONGER_REJECTED_SUMMARY_PAD " * (raw_tok // 2 + 400)
            aux_calls, stub_aux = _make_aux_llm_stub(longer_summary)
            with (
                self.assertLogs("hermes_context_compiler.engine", level="WARNING") as warn_logs,
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, force=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:ps_t2_stock_zero")
            self.assertGreaterEqual(len(aux_calls), 1, "gate:ps_t2_aux_called")
            self.assertIsNot(out, inp, "gate:ps_t2_committed")
            out_tok = selection.count_messages_tokens(out)[0]
            self.assertLess(out_tok, raw_tok, "gate:ps_t2_strictly_fewer_tokens")
            self.assertIn(prior_marker, _flatten_rows(out), "gate:ps_t2_prior_summary_kept")
            self._assert_pairs_intact(out, gate_prefix="ps_t2")

            out_turn_start = selection._current_turn_start_index(out)
            self.assertGreaterEqual(out_turn_start, 0, "gate:ps_t2_turn_start")
            self.assertEqual(out[out_turn_start], frozen[2], "gate:ps_t2_turn_user_identical")
            self.assertEqual(
                out[-2].get("tool_calls"),
                frozen[-2]["tool_calls"],
                "gate:ps_t2_latest_call_identical",
            )
            self.assertEqual(
                out[-1].get("content"),
                frozen[-1]["content"],
                "gate:ps_t2_latest_tool_identical",
            )
            self._assert_turn_rows_have_no_reasoning(out[out_turn_start:], gate_prefix="ps_t2")

            out_ids = [
                tc["id"]
                for r in out
                if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                for tc in r["tool_calls"]
            ]
            self.assertEqual(
                out_ids,
                [f"toolu_ps_t2_{i:02d}" for i in range(5)],
                "gate:ps_t2_stubbed_without_dropping_pairs",
            )
            joined_warn = "\n".join(warn_logs.output)
            self.assertIn(
                "falling back to rule-based tool stubbing",
                joined_warn,
                "gate:ps_t2_truthful_stubbing_fallback_label",
            )
            self.assertNotIn(
                "falling back to mechanical drop",
                joined_warn,
                "gate:ps_t2_not_misleading_mechanical_drop_label",
            )

    def test_window_fallback_commits_smallest_fitting_candidate_with_tool_units(self) -> None:
        """Verify automatic over-window fallback commits the smallest window-fitting rule-reduced candidate (dropping older pairs when smaller than stubs) for both prose-free (zero aux calls) and mixed (prose-only aux) sessions."""
        import selection
        import summarizer

        for mode in ("prose_free", "mixed"):
            home_dir = self.root / f"hermes_home_win_fb_{mode}"
            with (
                self.subTest(mode=mode),
                mock.patch.dict(os.environ, self._isolated_env(home_dir)),
            ):
                hermes_src = _require_isolated_offline_host_env()
                from agent import auxiliary_client as agent_auxiliary_client

                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _, _agent, eng, eff_budget = self._build_engine(
                    f"win_fb_{mode}",
                    context_length=64000,
                    compression_enabled=True,
                )
                overhead = 200
                window_budget = eng.context_length - overhead
                latest_goal = eff_budget + 3200
                self.assertLess(latest_goal + 1500, window_budget)

                user_row = {
                    "role": "user",
                    "content": f"WIN_FB_{mode.upper()}_USER: audit modules and inspect latest.",
                }
                older_ids = [f"toolu_winfb_{mode}_{i:02d}" for i in range(10)]
                older_rows: list[dict[str, Any]] = []
                tool_sentinels: list[str] = []
                for i, cid in enumerate(older_ids):
                    arg_s = f"winfb_arg_{mode}_{i:02d}"
                    out_s = f"winfb_out_{mode}_{i:02d}"
                    tool_sentinels.extend([arg_s, out_s])
                    asst_content: Any = (
                        [
                            {
                                "type": "thinking",
                                "thinking": f"winfb thinking {i:02d}",
                                "signature": f"sig_winfb_{i:02d}",
                            },
                            {"type": "text", "text": f"WINFB_PROSE_{i:02d}: checking file {i:02d}."},
                        ]
                        if mode == "mixed"
                        else [
                            {
                                "type": "thinking",
                                "thinking": f"winfb thinking {i:02d}",
                                "signature": f"sig_winfb_{i:02d}",
                            }
                        ]
                    )
                    older_rows.append(
                        {
                            "role": "assistant",
                            "content": asst_content,
                            "tool_calls": [
                                {
                                    "id": cid,
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": json.dumps({"path": f"src/winfb/{arg_s}.py"}),
                                    },
                                }
                            ],
                        }
                    )
                    older_rows.append(
                        {
                            "role": "tool",
                            "tool_call_id": cid,
                            "name": "read_file",
                            "content": (
                                f"FILE src/winfb/{arg_s}.py exit=0\n"
                                + (f"{out_s}_word " * 320)
                            ),
                        }
                    )

                latest_asst = {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "winfb latest thinking",
                            "signature": "sig_winfb_latest",
                        }
                    ],
                    "tool_calls": [
                        {
                            "id": f"toolu_winfb_{mode}_latest",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "src/winfb/latest_big.py"}',
                            },
                        }
                    ],
                }
                latest_tool_tpl = {
                    "role": "tool",
                    "tool_call_id": f"toolu_winfb_{mode}_latest",
                    "name": "read_file",
                    "content": "",
                }
                latest_body = self._sized_text_for_token_goal(
                    "FILE src/winfb/latest_big.py exit=0\nWINFB_LATEST_MARKER\n",
                    latest_goal,
                    [user_row, latest_asst],
                    latest_tool_tpl,
                )
                latest_tool = dict(latest_tool_tpl)
                latest_tool["content"] = latest_body

                rows = [copy.deepcopy(user_row)] + older_rows + [copy.deepcopy(latest_asst), latest_tool]
                inp = copy.deepcopy(rows)
                raw_tok = selection.count_messages_tokens(inp)[0]
                self.assertGreater(raw_tok, eng.context_length, f"gate:win_fb_{mode}_over_window")

                aux_calls, stub_aux = _make_aux_llm_stub("Compact summary of window-fallback prose.")
                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    out = eng.compress(
                        inp,
                        current_tokens=raw_tok + overhead,
                        force=False,
                        bypass_cooldown=False,
                    )
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, f"gate:win_fb_{mode}_stock_zero")
                if mode == "prose_free":
                    self.assertEqual(len(aux_calls), 0, "gate:win_fb_prose_free_aux_zero")
                else:
                    self.assertEqual(len(aux_calls), 1, "gate:win_fb_mixed_aux_once")
                    self._assert_no_tool_material_in_aux(
                        aux_calls,
                        forbidden_sentinels=tool_sentinels,
                        gate_prefix="win_fb_mixed",
                    )

                self.assertIsNot(out, inp, f"gate:win_fb_{mode}_committed")
                out_tok = selection.count_messages_tokens(out)[0]
                self.assertGreater(out_tok, eff_budget, f"gate:win_fb_{mode}_above_threshold_via_fallback")
                self.assertLessEqual(out_tok, window_budget, f"gate:win_fb_{mode}_fits_window")
                self.assertLess(out_tok, raw_tok, f"gate:win_fb_{mode}_strictly_smaller")
                self._assert_pairs_intact(out, gate_prefix=f"win_fb_{mode}")
                self._assert_turn_rows_have_no_reasoning(out, gate_prefix=f"win_fb_{mode}")

                # Smallest fitting candidate drops all 10 older pairs rather than stopping at stubbed pairs.
                out_call_ids = [
                    tc["id"]
                    for r in out
                    if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                    for tc in r["tool_calls"]
                ]
                self.assertEqual(
                    out_call_ids,
                    [f"toolu_winfb_{mode}_latest"],
                    f"gate:win_fb_{mode}_smallest_candidate_drops_all_older_pairs",
                )
                self.assertEqual(out[0], user_row, f"gate:win_fb_{mode}_user_preserved")
                self.assertEqual(
                    out[-1].get("content"),
                    latest_tool["content"],
                    f"gate:win_fb_{mode}_latest_tool_preserved",
                )
                summary_rows = [
                    r
                    for r in out
                    if selection._extract_plain_text(r).lstrip().startswith(summarizer.SUMMARY_MARKER)
                ]
                self.assertEqual(
                    len(summary_rows),
                    0 if mode == "prose_free" else 1,
                    f"gate:win_fb_{mode}_expected_summary_count",
                )

    def test_nonzero_exit_error_neighborhood_and_successful_diff_stub_status(self) -> None:
        """Verify structured nonzero exit tool outputs are protected verbatim without regex slicing (failing closed when alone over window) and that structured exit=0 diff outputs are not mislabeled as status=error or status=ok."""
        import selection

        # 1. Structured nonzero exit tool output is hard-protected verbatim when siblings shrink,
        # and fails closed safely when alone over window (no regex error-neighborhood slicing).
        home_err = self.root / "hermes_home_nonzero_neighborhood"
        with (
            self.subTest(case="nonzero_exit_trim_preserves_error_neighborhood"),
            mock.patch.dict(os.environ, self._isolated_env(home_err)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "nonzero_neighborhood",
                context_length=64000,
                compression_enabled=True,
            )

            err_body = json.dumps(
                {
                    "output": (
                        "CONTEXT_BEFORE_ERR_MINUS_1: preparing auth assertion\n"
                        "AssertionError: NONZERO_NEIGHBORHOOD_ERROR_SENTINEL expected 401 got 200\n"
                        "CONTEXT_AFTER_ERR_PLUS_1: teardown completed\n"
                    ),
                    "exit_code": 1,
                    "error": None,
                }
            )

            def _build_nonzero_rows(pad_lines: int) -> list[dict[str, Any]]:
                removable_body = json.dumps(
                    {
                        "output": "".join(
                            f"noise_before_line_{k:04d}: neutral padding words alpha beta gamma\n"
                            for k in range(pad_lines)
                        ),
                        "exit_code": 0,
                        "error": None,
                    }
                )
                return [
                    {"role": "user", "content": "Run the auth check and inspect the failure."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_nonzero_pad_00",
                                "type": "function",
                                "function": {
                                    "name": "terminal",
                                    "arguments": '{"command": "echo prep_log"}',
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_nonzero_pad_00",
                        "name": "terminal",
                        "content": removable_body,
                    },
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_nonzero_err_00",
                                "type": "function",
                                "function": {
                                    "name": "terminal",
                                    "arguments": '{"command": "python scripts/check_auth.py"}',
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_nonzero_err_00",
                        "name": "terminal",
                        "content": err_body,
                    },
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_nonzero_latest_01",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "src/auth/latest.py"}',
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_nonzero_latest_01",
                        "name": "read_file",
                        "content": "FILE src/auth/latest.py exit=0\nLATEST_OK = True\n",
                    },
                ]

            pad_lines = self._repeat_count_for_token_goal(
                _build_nonzero_rows,
                eng.context_length + 4000,
                lo=1000,
                hi=20000,
            )
            rows = _build_nonzero_rows(pad_lines)
            inp = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertGreater(raw_tok, eng.context_length, "gate:nonzero_nh_over_window")

            aux_calls, stub_aux = _make_aux_llm_stub("Should never be called.")
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok + 200, force=False)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:nonzero_nh_stock_zero")
            self.assertEqual(len(aux_calls), 0, "gate:nonzero_nh_aux_zero")
            self.assertIsNot(out, inp, "gate:nonzero_nh_committed")
            out_tok = selection.count_messages_tokens(out)[0]
            self.assertLessEqual(out_tok, eff_budget, "gate:nonzero_nh_fits_budget")
            self._assert_pairs_intact(out, gate_prefix="nonzero_nh")

            tool_by_id = {
                r["tool_call_id"]: str(r.get("content", ""))
                for r in out
                if r.get("role") == "tool"
            }
            kept_err = tool_by_id["call_nonzero_err_00"]
            self.assertEqual(kept_err, err_body, "gate:nonzero_nh_protected_verbatim")
            self.assertNotIn("[tool:", kept_err, "gate:nonzero_nh_trimmed_not_stubbed")
            self.assertIn(
                "NONZERO_NEIGHBORHOOD_ERROR_SENTINEL",
                kept_err,
                "gate:nonzero_nh_keeps_error_line",
            )
            self.assertIn(
                "CONTEXT_BEFORE_ERR_MINUS_1",
                kept_err,
                "gate:nonzero_nh_keeps_minus1_context",
            )
            self.assertIn(
                "CONTEXT_AFTER_ERR_PLUS_1",
                kept_err,
                "gate:nonzero_nh_keeps_plus1_context",
            )
            self.assertNotIn(
                "noise_before_line_0005",
                tool_by_id["call_nonzero_pad_00"],
                "gate:nonzero_nh_drops_distant_padding",
            )

            # Safe-stop control: single oversized structured nonzero-exit output exceeding window alone
            # returns unchanged without regex slicing or data loss.
            def _build_oversized_nonzero_rows(ov_pad_lines: int) -> list[dict[str, Any]]:
                oversized_err_body = json.dumps(
                    {
                        "output": (
                            ("oversized_err_pad_line alpha beta gamma\n" * ov_pad_lines)
                            + "AssertionError: NONZERO_NEIGHBORHOOD_ERROR_SENTINEL expected 401 got 200\n"
                        ),
                        "exit_code": 1,
                        "error": None,
                    }
                )
                return [
                    {"role": "user", "content": "Inspect the oversized failure."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_nonzero_oversized",
                                "type": "function",
                                "function": {
                                    "name": "terminal",
                                    "arguments": '{"command": "python scripts/check_auth.py"}',
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_nonzero_oversized",
                        "name": "terminal",
                        "content": oversized_err_body,
                    },
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_nonzero_latest_ctrl",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "src/auth/latest.py"}',
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_nonzero_latest_ctrl",
                        "name": "read_file",
                        "content": "LATEST_OK = True\n",
                    },
                ]

            ov_pad_lines = self._repeat_count_for_token_goal(
                _build_oversized_nonzero_rows,
                eng.context_length + 4000,
                lo=1000,
                hi=40000,
            )
            oversized_rows = _build_oversized_nonzero_rows(ov_pad_lines)
            ov_inp = copy.deepcopy(oversized_rows)
            ov_frozen = copy.deepcopy(oversized_rows)
            ov_tok = selection.count_messages_tokens(ov_inp)[0]
            self.assertGreater(ov_tok, eng.context_length, "gate:nonzero_oversized_over_window")
            with mock.patch.object(
                eng._stock, "compress", wraps=eng._stock.compress
            ) as ov_stock_spy:
                ov_out = eng.compress(ov_inp, current_tokens=ov_tok + 200, force=False)
                ov_stock_calls = ov_stock_spy.call_count
            self.assertEqual(ov_stock_calls, 0, "gate:nonzero_oversized_stock_zero")
            self.assertIs(ov_out, ov_inp, "gate:nonzero_oversized_safe_stop")
            self.assertEqual(ov_out, ov_frozen, "gate:nonzero_oversized_unchanged")

        # 2. Structured exit=0 git diff (diff markers only, no error) is stubbed with exit=0, not status=error or inferred status=ok.
        home_diff = self.root / "hermes_home_diff_stub_ok"
        with (
            self.subTest(case="successful_diff_stub_not_mislabeled_error"),
            mock.patch.dict(os.environ, self._isolated_env(home_diff)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "diff_stub_ok",
                context_length=64000,
                compression_enabled=False,
            )

            rows = [
                {"role": "user", "content": "Inspect the clean diff and latest file."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_clean_diff_00",
                            "type": "function",
                            "function": {
                                "name": "terminal",
                                "arguments": '{"command": "git diff -- src/clean.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_clean_diff_00",
                    "name": "terminal",
                    "content": json.dumps(
                        {
                            "output": (
                                "diff --git a/src/clean.py b/src/clean.py\n"
                                "--- a/src/clean.py\n"
                                "+++ b/src/clean.py\n"
                                "@@ -10,2 +10,2 @@\n"
                                "-old_value = 1\n"
                                "+new_value = 2\n"
                                + ("+added_context_line = True\n" * 40)
                            ),
                            "exit_code": 0,
                            "error": None,
                        }
                    ),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_clean_latest_01",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "src/clean.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_clean_latest_01",
                    "name": "read_file",
                    "content": "FILE src/clean.py exit=0\nnew_value = 2\n",
                },
            ]
            inp = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:diff_stub_ok_in_window")

            aux_calls, stub_aux = _make_aux_llm_stub("Should never be called.")
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, force=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:diff_stub_ok_stock_zero")
            self.assertEqual(len(aux_calls), 0, "gate:diff_stub_ok_aux_zero")
            self.assertIsNot(out, inp, "gate:diff_stub_ok_committed")
            self._assert_pairs_intact(out, gate_prefix="diff_stub_ok")
            diff_stub = next(
                str(r.get("content", ""))
                for r in out
                if r.get("role") == "tool" and r.get("tool_call_id") == "call_clean_diff_00"
            )
            self.assertIn("[tool:terminal]", diff_stub, "gate:diff_stub_ok_is_stub")
            self.assertIn("exit=0", diff_stub, "gate:diff_stub_ok_exit_0")
            self.assertNotIn("status=ok", diff_stub, "gate:diff_stub_ok_no_inferred_status_ok")
            self.assertNotIn("status=error", diff_stub, "gate:diff_stub_ok_not_mislabeled_error")

    def test_no_summary_fallback_drops_older_history_before_in_turn_steps(self) -> None:
        """Verify no-summary mechanical fallback restores priority order: older history (oldest eligible whole pairs first, then history prose) drops before older in-turn steps, while preserving prior summaries, current user, and latest step."""
        import engine
        import selection
        import summarizer

        # 1. Older history prose drops before older in-turn tool pairs when aux fails in tier 2.
        home_q13 = self.root / "hermes_home_fb_hist_before_turn"
        with (
            self.subTest(case="history_prose_dropped_before_older_in_turn_pairs"),
            mock.patch.dict(os.environ, self._isolated_env(home_q13)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "fb_hist_before_turn",
                context_length=64000,
                compression_enabled=True,
            )
            eng.protect_first_n = 3
            eng.protect_last_n = 20
            if eng._stock is not None:
                eng._stock.protect_first_n = 3
                eng._stock.protect_last_n = 20

            rows: list[dict[str, Any]] = []
            for i in range(20):
                rows.append(
                    {
                        "role": "user",
                        "content": f"FB_HIST_USER_{i:02d}: " + (f"hist_q_{i:02d} " * 300),
                    }
                )
                rows.append(
                    {
                        "role": "assistant",
                        "content": f"FB_HIST_ASST_{i:02d}: " + (f"hist_a_{i:02d} " * 300),
                    }
                )
            rows.append({"role": "user", "content": "FB_CUR_USER: inspect all 14 modules."})
            for i in range(14):
                cid = f"toolu_fb_turn_{i:02d}"
                rows.append(
                    {
                        "role": "assistant",
                        "content": f"FB_TURN_STEP_{i:02d}: reading module.",
                        "reasoning_details": [
                            {
                                "type": "thinking",
                                "thinking": f"fb turn thought {i:02d}",
                                "signature": f"sig_fb_turn_{i:02d}",
                            }
                        ],
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": f"src/fb/mod_{i:02d}.py"}),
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
                            f"FILE src/fb/mod_{i:02d}.py exit=0\n"
                            + (f"fb_step_{i:02d}_body " * 1100)
                        ),
                    }
                )

            inp = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertGreater(raw_tok, eng.context_length, "gate:fb_q13_over_window")

            aux_calls, fail_aux = _make_failing_aux_llm_stub(
                RuntimeError("synthetic aux unavailable")
            )
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=fail_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok + 200, force=False)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:fb_q13_stock_zero")
            self.assertGreaterEqual(len(aux_calls), 1, "gate:fb_q13_aux_attempted")
            self.assertIsNot(out, inp, "gate:fb_q13_committed")
            out_tok = selection.count_messages_tokens(out)[0]
            self.assertLessEqual(out_tok, eff_budget, "gate:fb_q13_fits_budget")
            self._assert_pairs_intact(out, gate_prefix="fb_q13")

            out_ids = [
                tc["id"]
                for r in out
                if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                for tc in r["tool_calls"]
            ]
            # Older in-turn pairs 00..03 survive (stubbed) because older history prose dropped first.
            for k in range(4):
                self.assertIn(
                    f"toolu_fb_turn_{k:02d}",
                    out_ids,
                    f"gate:fb_q13_in_turn_pair_{k:02d}_survives_over_older_history",
                )
            self.assertIn("toolu_fb_turn_13", out_ids, "gate:fb_q13_latest_step_survives")
            surviving_hist_prose = [
                r
                for r in out
                if isinstance(r.get("content"), str)
                and (
                    r["content"].startswith("FB_HIST_USER_")
                    or r["content"].startswith("FB_HIST_ASST_")
                )
            ]
            self.assertEqual(
                len(surviving_hist_prose),
                40,
                "gate:fb_q13_no_forbidden_prose_deletion_under_d1",
            )
            out_turn_start = selection._current_turn_start_index(out)
            self.assertGreaterEqual(out_turn_start, 0, "gate:fb_q13_turn_start")
            self.assertEqual(
                out[out_turn_start].get("content"),
                "FB_CUR_USER: inspect all 14 modules.",
                "gate:fb_q13_current_user_preserved",
            )
            self._assert_turn_rows_have_no_reasoning(out[out_turn_start:], gate_prefix="fb_q13")

        # 2 & 3. Mixed history (prior summary + 6 history tool pairs + history prose) + older in-turn pairs:
        # (a) drops oldest history tool pairs first before history prose and in-turn steps, with truthful label;
        # (b) drops older in-turn pairs oldest-first only after eligible history is exhausted, preserving prior summary.
        hist_paths = [f"src/fbmix/hist_{i:02d}.py" for i in range(6)]
        prior_marker = "FB_MIX_PRIOR_SUMMARY_NEVER_DROPPED"

        def _build_mixed_fallback_rows() -> list[dict[str, Any]]:
            built: list[dict[str, Any]] = [
                {
                    "role": "user",
                    "content": "Review " + ", ".join(hist_paths) + " and current turn modules.",
                },
                {
                    "role": "assistant",
                    "content": f"{summarizer.SUMMARY_MARKER}\n{prior_marker}: prior context.",
                },
            ]
            for i, hpath in enumerate(hist_paths):
                cid = f"toolu_fbmix_hist_{i:02d}"
                built.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": hpath}),
                                },
                            }
                        ],
                    }
                )
                built.append(
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "name": "read_file",
                        "content": f"FILE {hpath} exit=0\n" + (f"hist_{i:02d}_tok " * 180),
                    }
                )
            for j in range(2):
                built.append(
                    {
                        "role": "user",
                        "content": f"FBMIX_HIST_PROSE_USER_{j:02d}: " + ("history prose detail " * 35),
                    }
                )
                built.append(
                    {
                        "role": "assistant",
                        "content": f"FBMIX_HIST_PROSE_ASST_{j:02d}: " + ("history reply detail " * 35),
                    }
                )
            built.append({"role": "user", "content": "FBMIX_CUR_USER: inspect in-turn modules."})
            for k in range(3):
                cid = f"toolu_fbmix_turn_{k:02d}"
                built.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": f"src/fbmix/turn_{k:02d}.py"}),
                                },
                            }
                        ],
                    }
                )
                built.append(
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "name": "read_file",
                        "content": (
                            f"FILE src/fbmix/turn_{k:02d}.py exit=0\n"
                            + (f"turn_{k:02d}_tok " * (600 if k < 2 else 180))
                        ),
                    }
                )
            return built

        for sub_case in (
            "history_whole_pairs_dropped_oldest_first_before_history_prose_and_in_turn",
            "older_in_turn_pairs_dropped_only_after_history_exhausted",
        ):
            home_sub = self.root / f"hermes_home_fbmix_{sub_case[:12]}"
            with (
                self.subTest(case=sub_case),
                mock.patch.dict(os.environ, self._isolated_env(home_sub)),
            ):
                hermes_src = _require_isolated_offline_host_env()
                from agent import auxiliary_client as agent_auxiliary_client

                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _, _agent, eng, eff_budget = self._build_engine(
                    f"fbmix_{sub_case[:12]}",
                    context_length=64000,
                    compression_enabled=False,
                )
                eng.protect_first_n = 1
                eng.protect_last_n = 2
                if eng._stock is not None:
                    eng._stock.protect_first_n = 1
                    eng._stock.protect_last_n = 2

                rows = _build_mixed_fallback_rows()
                inp = copy.deepcopy(rows)
                raw_tok = selection.count_messages_tokens(inp)[0]
                self.assertLess(raw_tok, eff_budget, f"gate:{sub_case}_in_window")

                # Compute exact stubbed token counts for surgical manual_budget sizing.
                t2_part = eng._partition_compaction_units(
                    inp,
                    target_budget=eff_budget,
                    manual=True,
                    require_strict_reduction_below=raw_tok,
                    cand_tokens=raw_tok,
                    narrow_current_turn=True,
                )
                self.assertIsNotNone(t2_part, f"gate:{sub_case}_t2_partition")
                assert t2_part is not None
                t2_units, t2_prot, _t2_nonprot = t2_part
                stubbed_by_ui: dict[int, list[dict[str, Any]]] = {}
                for u in t2_units:
                    if u.unit_idx not in t2_prot and u.kind == "tool_group":
                        t_rows, s1_flags = engine._apply_rule_trim_to_tool_unit(
                            u,
                            inp,
                            empty_assistant_prose=False,
                        )
                        stubbed_by_ui[u.unit_idx] = engine._apply_deterministic_stub_to_tool_unit(
                            u,
                            t_rows,
                            single_line_trimmed=s1_flags,
                        )
                    else:
                        stubbed_by_ui[u.unit_idx] = [copy.deepcopy(inp[idx]) for idx in u.indices]

                def _tok_without(dropped_uis: set[int]) -> int:
                    rem = [
                        r
                        for u in t2_units
                        if u.unit_idx not in dropped_uis
                        for r in stubbed_by_ui[u.unit_idx]
                    ]
                    return selection.count_messages_tokens(rem)[0]

                hist_tool_uis = [
                    u.unit_idx
                    for u in t2_units
                    if u.unit_idx not in t2_prot and u.kind == "tool_group" and u.priority >= 0
                ]
                hist_prose_uis = [
                    u.unit_idx
                    for u in t2_units
                    if u.kind != "tool_group"
                    and u.priority >= 0
                    and "FBMIX_HIST_PROSE_" in selection._extract_plain_text(inp[u.indices[0]])
                ]
                turn_tool_uis = [
                    u.unit_idx
                    for u in t2_units
                    if u.unit_idx not in t2_prot and u.kind == "tool_group" and u.priority < 0
                ]
                self.assertEqual(len(hist_tool_uis), 6, f"gate:{sub_case}_six_hist_tool_units")
                self.assertEqual(len(hist_prose_uis), 4, f"gate:{sub_case}_four_hist_prose_units")
                self.assertEqual(len(turn_tool_uis), 2, f"gate:{sub_case}_two_turn_tool_units")

                if sub_case == "history_whole_pairs_dropped_oldest_first_before_history_prose_and_in_turn":
                    # Budget between dropping 2 and 3 oldest history pairs -> drops oldest 3 history pairs only.
                    tok_drop_2 = _tok_without(set(hist_tool_uis[:2]))
                    tok_drop_3 = _tok_without(set(hist_tool_uis[:3]))
                    self.assertLess(tok_drop_3, tok_drop_2, f"gate:{sub_case}_monotonic_hist_drop")
                    target_b = tok_drop_3
                    # Rejected oversized summary exercises truthful tool-pair-drop fallback label.
                    aux_calls, aux_fn = _make_aux_llm_stub("OVERSIZED_SUMMARY_PAD " * 4000)
                else:
                    # Explicit D1 safe-stop control: budget requiring mechanical deletion of history
                    # user/standalone-assistant prose lies below the D1 floor and fails closed.
                    all_hist = set(hist_tool_uis) | set(hist_prose_uis)
                    impossible_target_b = _tok_without(all_hist | {turn_tool_uis[0]})
                    d1_floor_tok = _tok_without(set(hist_tool_uis) | set(turn_tool_uis))
                    self.assertGreater(
                        d1_floor_tok,
                        impossible_target_b,
                        "gate:fbmix_d1_floor_exceeds_impossible_target",
                    )
                    imp_req_tokens = raw_tok + (eng.context_length - impossible_target_b)
                    imp_inp = copy.deepcopy(inp)
                    imp_frozen = copy.deepcopy(inp)
                    imp_aux_calls, imp_aux_fn = _make_failing_aux_llm_stub(
                        RuntimeError("synthetic aux failure")
                    )
                    with (
                        mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as imp_stock_spy,
                        mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=imp_aux_fn),
                    ):
                        imp_out = eng.compress(imp_inp, current_tokens=imp_req_tokens, force=True)
                        imp_stock_calls = imp_stock_spy.call_count
                    self.assertEqual(imp_stock_calls, 0, "gate:fbmix_impossible_stock_zero")
                    self.assertGreaterEqual(len(imp_aux_calls), 1, "gate:fbmix_impossible_aux_called")
                    self.assertIs(imp_out, imp_inp, "gate:fbmix_impossible_safe_stop")
                    self.assertEqual(imp_out, imp_frozen, "gate:fbmix_impossible_unchanged")

                    # Paired feasible success case: budget below dropping all eligible history tool pairs,
                    # equal to dropping all history tool pairs + oldest in-turn pair (retaining prose & prior summary).
                    tok_all_hist_tools = _tok_without(set(hist_tool_uis))
                    tok_plus_turn0 = _tok_without(set(hist_tool_uis) | {turn_tool_uis[0]})
                    self.assertLess(tok_plus_turn0, tok_all_hist_tools, f"gate:{sub_case}_monotonic_turn_drop")
                    target_b = tok_plus_turn0
                    aux_calls, aux_fn = _make_failing_aux_llm_stub(
                        RuntimeError("synthetic aux failure")
                    )

                req_tokens = raw_tok + (eng.context_length - target_b)
                with (
                    self.assertLogs("hermes_context_compiler.engine", level="WARNING") as warn_logs,
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=aux_fn),
                ):
                    out = eng.compress(inp, current_tokens=req_tokens, force=True)
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, f"gate:{sub_case}_stock_zero")
                self.assertGreaterEqual(len(aux_calls), 1, f"gate:{sub_case}_aux_called")
                self.assertIsNot(out, inp, f"gate:{sub_case}_committed")
                out_tok = selection.count_messages_tokens(out)[0]
                self.assertLessEqual(out_tok, target_b, f"gate:{sub_case}_fits_target")
                self._assert_pairs_intact(out, gate_prefix=sub_case)

                out_ids = [
                    tc["id"]
                    for r in out
                    if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                    for tc in r["tool_calls"]
                ]
                flat_out = _flatten_rows(out)
                self.assertIn(prior_marker, flat_out, f"gate:{sub_case}_prior_summary_preserved")
                self.assertIn("FBMIX_CUR_USER", flat_out, f"gate:{sub_case}_cur_user_preserved")
                self.assertIn("toolu_fbmix_turn_02", out_ids, f"gate:{sub_case}_latest_step_preserved")

                if sub_case == "history_whole_pairs_dropped_oldest_first_before_history_prose_and_in_turn":
                    self.assertEqual(
                        [cid for cid in out_ids if cid.startswith("toolu_fbmix_hist_")],
                        ["toolu_fbmix_hist_03", "toolu_fbmix_hist_04", "toolu_fbmix_hist_05"],
                        "gate:fbmix_oldest_history_pairs_dropped_first",
                    )
                    self.assertIn(
                        "FBMIX_HIST_PROSE_USER_00",
                        flat_out,
                        "gate:fbmix_history_prose_survives",
                    )
                    self.assertIn("toolu_fbmix_turn_00", out_ids, "gate:fbmix_turn0_survives")
                    self.assertIn("toolu_fbmix_turn_01", out_ids, "gate:fbmix_turn1_survives")
                    self.assertIn(
                        "falling back to rule-based tool pair drop",
                        "\n".join(warn_logs.output),
                        "gate:fbmix_truthful_tool_pair_drop_label",
                    )
                else:
                    self.assertEqual(
                        [cid for cid in out_ids if cid.startswith("toolu_fbmix_hist_")],
                        [],
                        "gate:fbmix_exhausted_all_hist_pairs_dropped",
                    )
                    self.assertIn(
                        "FBMIX_HIST_PROSE_USER_00",
                        flat_out,
                        "gate:fbmix_d1_retains_hist_user_prose",
                    )
                    self.assertIn(
                        "FBMIX_HIST_PROSE_ASST_00",
                        flat_out,
                        "gate:fbmix_d1_retains_hist_asst_prose",
                    )
                    self.assertNotIn(
                        "toolu_fbmix_turn_00",
                        out_ids,
                        "gate:fbmix_exhausted_oldest_turn_pair_dropped",
                    )
                    self.assertIn(
                        "toolu_fbmix_turn_01",
                        out_ids,
                        "gate:fbmix_exhausted_newer_turn_pair_survives",
                    )

    def test_manual_image_list_no_growth_and_residual_long_text_reduction(self) -> None:
        """Verify manual /compress never grows image-list tool outputs when a stub is more expensive (preserving error context) and reduces eligible long residual text after spent-image omission while preserving short string, short list, short image-trim, and error controls."""
        import selection
        import summarizer

        tiny_png_data_uri = (
            "data:image/png;base64,"
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        )

        # 1. Image + error text with a long multi-segment path must not grow when stubbing exceeds original cost.
        home_err_img = self.root / "hermes_home_manual_img_err_no_growth"
        with (
            self.subTest(case="image_error_list_no_growth_with_long_cjk_path"),
            mock.patch.dict(os.environ, self._isolated_env(home_err_img)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "manual_img_err_no_growth",
                context_length=64000,
                compression_enabled=False,
            )
            eng.protect_first_n = 1
            eng.protect_last_n = 2
            if eng._stock is not None:
                eng._stock.protect_first_n = 1
                eng._stock.protect_last_n = 2

            prior_marker = "PRIOR_SUMMARY_IMG_NO_GROWTH_KEEP"
            long_cjk_path = ("画像資料/" * 21) + "図.png"
            turn_user = {
                "role": "user",
                "content": "TIER2_IMG_NO_GROWTH_USER: inspect the five artifacts.",
                "message_uid": "uid_img_ng_user",
                "_db_persisted": True,
                "_row_id": 20,
            }
            rows: list[dict[str, Any]] = [
                {"role": "user", "content": "Initial session goal."},
                {
                    "role": "assistant",
                    "content": f"{summarizer.SUMMARY_MARKER}\n{prior_marker}: earlier findings.",
                },
                copy.deepcopy(turn_user),
            ]
            for i in range(5):
                cid = f"toolu_img_t2_{i:02d}"
                if i == 0:
                    tool_args = json.dumps({"path": long_cjk_path}, ensure_ascii=False)
                    tool_content: Any = [
                        {"type": "image_url", "image_url": {"url": tiny_png_data_uri}},
                        {"type": "text", "text": "ERROR: bad"},
                    ]
                else:
                    rpath = f"src/img_t2/mod_{i:02d}.py"
                    tool_args = json.dumps({"path": rpath})
                    tool_content = (
                        f"FILE {rpath} exit=0\n" + (f"img_t2_mod_{i:02d}_line " * 140)
                    )
                rows.append(
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": f"IMG_T2_THINK_{i:02d} reasoning trace.",
                                "signature": f"sig_img_t2_{i:02d}",
                            },
                            {"type": "text", "text": f"IMG_T2_PROSE_{i:02d}: reading item {i:02d}."},
                        ],
                        "reasoning_details": [
                            {
                                "type": "thinking",
                                "thinking": f"IMG_T2_THINK_{i:02d} reasoning trace.",
                                "signature": f"sig_img_t2_{i:02d}",
                            }
                        ],
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": tool_args,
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
                        "content": tool_content,
                    }
                )

            inp = copy.deepcopy(rows)
            frozen = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:img_ng_in_window")

            orig_row_00 = next(
                r for r in frozen if r.get("role") == "tool" and r.get("tool_call_id") == "toolu_img_t2_00"
            )
            orig_tok_00 = selection.count_messages_tokens([orig_row_00])[0]

            longer_summary = "LONGER_REJECTED_SUMMARY_PAD " * (raw_tok // 2 + 400)
            aux_calls, stub_aux = _make_aux_llm_stub(longer_summary)
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, force=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:img_ng_stock_zero")
            self.assertGreaterEqual(len(aux_calls), 1, "gate:img_ng_aux_called")
            self.assertIsNot(out, inp, "gate:img_ng_committed")
            out_tok = selection.count_messages_tokens(out)[0]
            self.assertLess(out_tok, raw_tok, "gate:img_ng_strictly_fewer_tokens")
            self.assertIn(prior_marker, _flatten_rows(out), "gate:img_ng_prior_summary_kept")
            self._assert_pairs_intact(out, gate_prefix="img_ng")

            out_turn_start = selection._current_turn_start_index(out)
            self.assertGreaterEqual(out_turn_start, 0, "gate:img_ng_turn_start")
            self._assert_turn_rows_have_no_reasoning(out[out_turn_start:], gate_prefix="img_ng")

            out_ids = [
                tc["id"]
                for r in out
                if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                for tc in r["tool_calls"]
            ]
            self.assertEqual(
                out_ids,
                [f"toolu_img_t2_{i:02d}" for i in range(5)],
                "gate:img_ng_all_pairs_retained",
            )
            tool_row_by_id = {
                r["tool_call_id"]: r for r in out if r.get("role") == "tool"
            }
            out_row_00 = tool_row_by_id["toolu_img_t2_00"]
            out_tok_00 = selection.count_messages_tokens([out_row_00])[0]
            self.assertLessEqual(
                out_tok_00,
                orig_tok_00,
                "gate:img_ng_error_image_row_does_not_grow",
            )
            self.assertIn(
                "ERROR: bad",
                selection._extract_plain_text(out_row_00),
                "gate:img_ng_error_context_preserved",
            )
            for i in (1, 2, 3):
                cid = f"toolu_img_t2_{i:02d}"
                stub_val = str(tool_row_by_id[cid].get("content", ""))
                self.assertIn("[tool:read_file]", stub_val, f"gate:img_ng_ctrl_{cid}_stubbed")
                self.assertNotIn(
                    f"img_t2_mod_{i:02d}_line",
                    stub_val,
                    f"gate:img_ng_ctrl_{cid}_body_removed",
                )
            self.assertEqual(
                tool_row_by_id["toolu_img_t2_04"].get("content"),
                frozen[-1]["content"],
                "gate:img_ng_latest_step_intact",
            )

        # 2. Spent image with long residual text is reduced beyond image omission while short and error controls stay intact.
        home_res_img = self.root / "hermes_home_manual_img_residual_text"
        with (
            self.subTest(case="spent_image_residual_long_text_reduced_with_short_controls"),
            mock.patch.dict(os.environ, self._isolated_env(home_res_img)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "manual_img_residual_text",
                context_length=64000,
                compression_enabled=False,
            )
            eng.protect_first_n = 1
            eng.protect_last_n = 2
            if eng._stock is not None:
                eng._stock.protect_first_n = 1
                eng._stock.protect_last_n = 2

            short_str_body = "ok"
            short_list_body = [{"type": "text", "text": "ok"}]
            protected_err_body = json.dumps(
                {
                    "output": "ERROR: keep this protected failure\n",
                    "exit_code": 1,
                    "error": None,
                }
            )
            rows = [
                {"role": "system", "content": "You are a code auditing assistant."},
                {
                    "role": "user",
                    "content": (
                        "Check src/img_ctrl/short_str.py, src/img_ctrl/short_list.py, "
                        "src/img_ctrl/img_long.py, and src/img_ctrl/large.py."
                    ),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_img_ctrl_short_str",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "src/img_ctrl/short_str.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_img_ctrl_short_str",
                    "name": "read_file",
                    "content": short_str_body,
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_img_ctrl_short_list",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "src/img_ctrl/short_list.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_img_ctrl_short_list",
                    "name": "read_file",
                    "content": copy.deepcopy(short_list_body),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_img_ctrl_short_media",
                            "type": "function",
                            "function": {
                                "name": "capture_screen",
                                "arguments": '{"target": "login"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_img_ctrl_short_media",
                    "name": "capture_screen",
                    "content": [
                        {"type": "text", "text": "captured login page"},
                        {"type": "image_url", "image_url": {"url": tiny_png_data_uri}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_img_long_text",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "src/img_ctrl/img_long.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_img_long_text",
                    "name": "read_file",
                    "content": [
                        {"type": "image_url", "image_url": {"url": tiny_png_data_uri}},
                        {"type": "text", "text": "image context " * 400},
                    ],
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_img_ctrl_large",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "src/img_ctrl/large.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_img_ctrl_large",
                    "name": "read_file",
                    "content": "FILE src/img_ctrl/large.py exit=0\n"
                    + ("large_payload_word " * 300),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_img_ctrl_err",
                            "type": "function",
                            "function": {
                                "name": "terminal",
                                "arguments": '{"command": "python scripts/check_err_note.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_img_ctrl_err",
                    "name": "terminal",
                    "content": protected_err_body,
                },
                {"role": "user", "content": "Proceed."},
                {"role": "assistant", "content": "Ready."},
            ]

            inp = copy.deepcopy(rows)
            frozen = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:img_res_in_window")

            orig_media_row = next(
                r for r in frozen if r.get("role") == "tool" and r.get("tool_call_id") == "call_img_ctrl_short_media"
            )
            orig_media_tok = selection.count_messages_tokens([orig_media_row])[0]

            aux_calls, stub_aux = _make_aux_llm_stub("Should never be called.")
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, force=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:img_res_stock_zero")
            self.assertEqual(len(aux_calls), 0, "gate:img_res_aux_zero")
            self.assertIsNot(out, inp, "gate:img_res_committed")
            self._assert_pairs_intact(out, gate_prefix="img_res")

            out_ids = [
                tc["id"]
                for r in out
                if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                for tc in r["tool_calls"]
            ]
            self.assertEqual(
                out_ids,
                [
                    "call_img_ctrl_short_str",
                    "call_img_ctrl_short_list",
                    "call_img_ctrl_short_media",
                    "call_img_long_text",
                    "call_img_ctrl_large",
                    "call_img_ctrl_err",
                ],
                "gate:img_res_zero_pairs_dropped",
            )
            row_by_id = {r["tool_call_id"]: r for r in out if r.get("role") == "tool"}

            self.assertEqual(
                row_by_id["call_img_ctrl_short_str"].get("content"),
                short_str_body,
                "gate:img_res_short_str_control_intact",
            )
            self.assertEqual(
                row_by_id["call_img_ctrl_short_list"].get("content"),
                short_list_body,
                "gate:img_res_short_list_control_intact",
            )
            short_media_row = row_by_id["call_img_ctrl_short_media"]
            self.assertIsInstance(
                short_media_row.get("content"),
                list,
                "gate:img_res_short_media_retains_shorter_trimmed_list",
            )
            short_media_text = selection._extract_plain_text(short_media_row)
            self.assertIn("[spent image omitted]", short_media_text, "gate:img_res_short_media_omitted")
            self.assertIn("captured login page", short_media_text, "gate:img_res_short_media_caption")
            self.assertLess(
                selection.count_messages_tokens([short_media_row])[0],
                orig_media_tok,
                "gate:img_res_short_media_shorter_than_original",
            )

            long_img_row = row_by_id["call_img_long_text"]
            long_img_content = long_img_row.get("content")
            self.assertIsInstance(
                long_img_content,
                str,
                "gate:img_res_long_text_reduced_to_stub_string",
            )
            self.assertIn("[tool:read_file]", str(long_img_content), "gate:img_res_long_text_stubbed")
            self.assertIn("src/img_ctrl/img_long.py", str(long_img_content), "gate:img_res_long_text_path")
            self.assertNotIn("image context", str(long_img_content), "gate:img_res_long_text_body_removed")
            self.assertLess(
                selection.count_messages_tokens([long_img_row])[0],
                100,
                "gate:img_res_long_text_compact_token_budget",
            )

            self.assertIn(
                "[tool:read_file]",
                str(row_by_id["call_img_ctrl_large"].get("content", "")),
                "gate:img_res_sibling_large_read_stubbed",
            )
            self.assertEqual(
                row_by_id["call_img_ctrl_err"].get("content"),
                protected_err_body,
                "gate:img_res_protected_error_control_intact",
            )

    def test_no_summary_fallback_drops_oldest_mixed_kind_history_pairs_and_preserves_non_tool_priority(
        self,
    ) -> None:
        """Verify eligible history tool pairs drop strictly oldest-first across mixed tool kinds before history prose and in-turn steps, while non-tool history units keep compiler priority and protected evidence stays intact."""
        import engine
        import selection
        import summarizer

        # 1. Mixed-kind history pairs (00..04 active reads + 05 search_files) drop 00..02 chronologically, not 05 first.
        home_mk = self.root / "hermes_home_fb_mixed_kind_order"
        with (
            self.subTest(case="mixed_kind_history_pairs_drop_oldest_first_across_types"),
            mock.patch.dict(os.environ, self._isolated_env(home_mk)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "fb_mixed_kind_order",
                context_length=64000,
                compression_enabled=False,
            )
            eng.protect_first_n = 1
            eng.protect_last_n = 2
            if eng._stock is not None:
                eng._stock.protect_first_n = 1
                eng._stock.protect_last_n = 2

            read_paths = [f"src/mkhist/module_{i:02d}.py" for i in range(5)]
            prior_marker = "MKHIST_PRIOR_SUMMARY_NEVER_DROPPED"
            rows: list[dict[str, Any]] = [
                {
                    "role": "user",
                    "content": "Review " + ", ".join(read_paths) + " and current turn modules.",
                },
                {
                    "role": "assistant",
                    "content": f"{summarizer.SUMMARY_MARKER}\n{prior_marker}: prior context.",
                },
            ]
            for i, hpath in enumerate(read_paths):
                cid = f"toolu_mk_hist_{i:02d}"
                rows.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": hpath}),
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
                        "content": f"FILE {hpath} exit=0\n" + (f"mkhist_{i:02d}_tok " * 180),
                    }
                )
            # History pair 05 is a genuine search_files + SEARCH_RESULT (priority=3, drop_tier=20).
            rows.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "toolu_mk_hist_05",
                            "type": "function",
                            "function": {
                                "name": "search_files",
                                "arguments": '{"query": "q"}',
                            },
                        }
                    ],
                }
            )
            rows.append(
                {
                    "role": "tool",
                    "tool_call_id": "toolu_mk_hist_05",
                    "name": "search_files",
                    "content": "SEARCH_RESULT query=q\n"
                    + "".join(f"src/mkhist/hit_{k}.py:{k}: q\n" for k in range(25)),
                }
            )
            for j in range(2):
                rows.append(
                    {
                        "role": "user",
                        "content": f"MKHIST_PROSE_USER_{j:02d}: " + ("history prose detail " * 35),
                    }
                )
                rows.append(
                    {
                        "role": "assistant",
                        "content": f"MKHIST_PROSE_ASST_{j:02d}: " + ("history reply detail " * 35),
                    }
                )
            rows.append({"role": "user", "content": "MKHIST_CUR_USER: inspect in-turn modules."})
            for k in range(3):
                cid = f"toolu_mk_turn_{k:02d}"
                rows.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": f"src/mkhist/turn_{k:02d}.py"}),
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
                            f"FILE src/mkhist/turn_{k:02d}.py exit=0\n"
                            + (f"mk_turn_{k:02d}_tok " * (600 if k < 2 else 180))
                        ),
                    }
                )

            inp = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:mk_in_window")
            pre = selection.compile_for_budget(inp, window=eff_budget)
            self.assertEqual(pre.status, "fit_unchanged", "gate:mk_precondition_no_early_trim")

            t2_part = eng._partition_compaction_units(
                inp,
                target_budget=eff_budget,
                manual=True,
                require_strict_reduction_below=raw_tok,
                cand_tokens=raw_tok,
                narrow_current_turn=True,
            )
            self.assertIsNotNone(t2_part, "gate:mk_t2_partition")
            assert t2_part is not None
            t2_units, t2_prot, _t2_nonprot = t2_part
            stubbed_by_ui: dict[int, list[dict[str, Any]]] = {}
            for u in t2_units:
                if u.unit_idx not in t2_prot and u.kind == "tool_group":
                    t_rows, s1_flags = engine._apply_rule_trim_to_tool_unit(
                        u,
                        inp,
                        empty_assistant_prose=False,
                    )
                    stubbed_by_ui[u.unit_idx] = engine._apply_deterministic_stub_to_tool_unit(
                        u,
                        t_rows,
                        single_line_trimmed=s1_flags,
                    )
                else:
                    stubbed_by_ui[u.unit_idx] = [copy.deepcopy(inp[idx]) for idx in u.indices]

            def _tok_without_mk(dropped_uis: set[int]) -> int:
                rem = [
                    r
                    for u in t2_units
                    if u.unit_idx not in dropped_uis
                    for r in stubbed_by_ui[u.unit_idx]
                ]
                return selection.count_messages_tokens(rem)[0]

            hist_tool_uis = [
                u.unit_idx
                for u in t2_units
                if u.unit_idx not in t2_prot and u.kind == "tool_group" and u.priority >= 0
            ]
            self.assertEqual(len(hist_tool_uis), 6, "gate:mk_six_hist_tool_units")
            for ui in hist_tool_uis[:5]:
                self.assertEqual(t2_units[ui].tools[0].kind, "read", f"gate:mk_u{ui}_kind_read")
                self.assertEqual(t2_units[ui].priority, 2, f"gate:mk_u{ui}_prio_2")
                self.assertEqual(t2_units[ui].drop_tier, 40, f"gate:mk_u{ui}_tier_40")
            search_ui = hist_tool_uis[5]
            self.assertEqual(t2_units[search_ui].tools[0].kind, "search", "gate:mk_05_kind_search")
            self.assertEqual(t2_units[search_ui].priority, 3, "gate:mk_05_prio_3")
            self.assertEqual(t2_units[search_ui].drop_tier, 20, "gate:mk_05_tier_20")

            tok_drop_2 = _tok_without_mk(set(hist_tool_uis[:2]))
            tok_drop_3 = _tok_without_mk(set(hist_tool_uis[:3]))
            tok_drop_search_plus_2 = _tok_without_mk(
                {search_ui, hist_tool_uis[0], hist_tool_uis[1]}
            )
            self.assertLess(tok_drop_3, tok_drop_2, "gate:mk_monotonic_drop")
            self.assertLess(
                tok_drop_3,
                tok_drop_search_plus_2,
                "gate:mk_search_first_costs_extra_pair_precondition",
            )
            target_b = tok_drop_3
            req_tokens = raw_tok + (eng.context_length - target_b)

            aux_calls, aux_fn = _make_aux_llm_stub("OVERSIZED_SUMMARY_PAD " * 4000)
            with (
                self.assertLogs("hermes_context_compiler.engine", level="WARNING") as warn_logs,
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=aux_fn),
            ):
                out = eng.compress(inp, current_tokens=req_tokens, force=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:mk_stock_zero")
            self.assertGreaterEqual(len(aux_calls), 1, "gate:mk_aux_called")
            self.assertIsNot(out, inp, "gate:mk_committed")
            out_tok = selection.count_messages_tokens(out)[0]
            self.assertLessEqual(out_tok, target_b, "gate:mk_fits_target")
            self._assert_pairs_intact(out, gate_prefix="mk")

            out_ids = [
                tc["id"]
                for r in out
                if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                for tc in r["tool_calls"]
            ]
            self.assertEqual(
                [cid for cid in out_ids if cid.startswith("toolu_mk_hist_")],
                ["toolu_mk_hist_03", "toolu_mk_hist_04", "toolu_mk_hist_05"],
                "gate:mk_oldest_three_history_pairs_dropped_exact_survivors",
            )
            flat_out = _flatten_rows(out)
            self.assertIn(prior_marker, flat_out, "gate:mk_prior_summary_preserved")
            self.assertIn("MKHIST_PROSE_USER_00", flat_out, "gate:mk_history_prose_preserved")
            self.assertIn("MKHIST_CUR_USER", flat_out, "gate:mk_cur_user_preserved")
            self.assertEqual(
                [cid for cid in out_ids if cid.startswith("toolu_mk_turn_")],
                ["toolu_mk_turn_00", "toolu_mk_turn_01", "toolu_mk_turn_02"],
                "gate:mk_in_turn_pairs_preserved",
            )
            self.assertIn(
                "falling back to rule-based tool pair drop",
                "\n".join(warn_logs.output),
                "gate:mk_truthful_tool_pair_drop_label",
            )

        # 2. Control: non-tool history units preserve compiler priority (newer lower-priority assistant drops before older user) and protected error evidence stays intact.
        home_prio = self.root / "hermes_home_fb_non_tool_priority_ctrl"
        with (
            self.subTest(case="non_tool_priority_and_protected_evidence_preserved_during_drop"),
            mock.patch.dict(os.environ, self._isolated_env(home_prio)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "fb_non_tool_priority_ctrl",
                context_length=64000,
                compression_enabled=False,
            )
            eng.protect_first_n = 1
            eng.protect_last_n = 2
            if eng._stock is not None:
                eng._stock.protect_first_n = 1
                eng._stock.protect_last_n = 2

            prior_marker = "PRIO_CTRL_PRIOR_SUMMARY_KEEP"
            err_body = (
                "exit_code=1\n"
                "FAILED tests/test_prio_ctrl.py::test_guard - AssertionError: keep error\n"
            )
            rows = [
                {"role": "user", "content": "Initial goal referencing src/prio/hist_00.py."},
                {
                    "role": "assistant",
                    "content": f"{summarizer.SUMMARY_MARKER}\n{prior_marker}: prior context.",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "toolu_prio_hist_00",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "src/prio/hist_00.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "toolu_prio_hist_00",
                    "name": "read_file",
                    "content": "FILE src/prio/hist_00.py exit=0\n" + ("prio_hist_00 " * 180),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "toolu_prio_err",
                            "type": "function",
                            "function": {
                                "name": "terminal",
                                "arguments": '{"command": "pytest tests/test_prio_ctrl.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "toolu_prio_err",
                    "name": "terminal",
                    "content": err_body,
                },
                {
                    "role": "user",
                    "content": "PRIO_HIST_USER_OLDER: " + ("older user context " * 90),
                },
                {
                    "role": "assistant",
                    "content": "PRIO_HIST_ASST_NEWER: " + ("newer assistant note " * 90),
                },
                {"role": "user", "content": "PRIO_CUR_USER: continue check."},
                {"role": "assistant", "content": "PRIO_CUR_ASST: checking."},
            ]

            inp = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:prio_ctrl_in_window")

            part = eng._partition_compaction_units(
                inp,
                target_budget=eff_budget,
                manual=True,
                require_strict_reduction_below=raw_tok,
                cand_tokens=raw_tok,
                narrow_current_turn=False,
            )
            self.assertIsNotNone(part, "gate:prio_ctrl_partition")
            assert part is not None
            p_units, p_prot, _p_nonprot = part

            hist_tool_ui = next(
                u.unit_idx for u in p_units if u.unit_idx not in p_prot and u.kind == "tool_group"
            )
            older_user_ui = next(
                u.unit_idx
                for u in p_units
                if u.kind == "user"
                and "PRIO_HIST_USER_OLDER" in selection._extract_plain_text(inp[u.indices[0]])
            )
            newer_asst_ui = next(
                u.unit_idx
                for u in p_units
                if u.unit_idx not in p_prot
                and u.kind == "assistant"
                and "PRIO_HIST_ASST_NEWER" in selection._extract_plain_text(inp[u.indices[0]])
            )
            self.assertIn(older_user_ui, p_prot, "gate:prio_ctrl_user_d1_hard_protected")
            self.assertLess(older_user_ui, newer_asst_ui, "gate:prio_ctrl_user_older_than_asst")
            self.assertEqual(p_units[older_user_ui].priority, 0, "gate:prio_ctrl_user_prio_0")
            self.assertEqual(p_units[newer_asst_ui].priority, 2, "gate:prio_ctrl_asst_prio_2")

            def _tok_without_prio(dropped_uis: set[int]) -> int:
                rem = [
                    copy.deepcopy(inp[idx])
                    for u in p_units
                    if u.unit_idx not in dropped_uis
                    for idx in u.indices
                ]
                return selection.count_messages_tokens(rem)[0]

            tok_drop_tool = _tok_without_prio({hist_tool_ui})
            tok_drop_tool_and_asst = _tok_without_prio({hist_tool_ui, newer_asst_ui})
            self.assertLess(tok_drop_tool_and_asst, tok_drop_tool, "gate:prio_ctrl_monotonic")

            # Explicit D1 safe-stop control: budget requiring mechanical deletion of standalone
            # assistant row PRIO_HIST_ASST_NEWER lies below the D1 floor and fails closed.
            imp_req_tokens = raw_tok + (eng.context_length - tok_drop_tool_and_asst)
            imp_inp = copy.deepcopy(inp)
            imp_frozen = copy.deepcopy(inp)
            imp_aux_calls, imp_fail_aux = _make_failing_aux_llm_stub(RuntimeError("offline"))
            with (
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as imp_stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=imp_fail_aux),
            ):
                imp_out = eng.compress(imp_inp, current_tokens=imp_req_tokens, force=True)
                imp_stock_calls = imp_stock_spy.call_count
            self.assertEqual(imp_stock_calls, 0, "gate:prio_ctrl_impossible_stock_zero")
            self.assertGreaterEqual(len(imp_aux_calls), 1, "gate:prio_ctrl_impossible_aux_called")
            self.assertIs(imp_out, imp_inp, "gate:prio_ctrl_impossible_safe_stop")
            self.assertEqual(imp_out, imp_frozen, "gate:prio_ctrl_impossible_unchanged")

            # Paired feasible success control: drops eligible tool pair while preserving
            # protected error evidence, prior summary, user row, and standalone assistant row.
            target_b = tok_drop_tool
            req_tokens = raw_tok + (eng.context_length - target_b)

            aux_calls, fail_aux = _make_failing_aux_llm_stub(RuntimeError("offline"))
            with (
                self.assertLogs("hermes_context_compiler.engine", level="WARNING") as warn_logs,
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=fail_aux),
            ):
                out = eng.compress(inp, current_tokens=req_tokens, force=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:prio_ctrl_stock_zero")
            self.assertGreaterEqual(len(aux_calls), 1, "gate:prio_ctrl_aux_called")
            self.assertIsNot(out, inp, "gate:prio_ctrl_committed")
            self.assertLessEqual(
                selection.count_messages_tokens(out)[0],
                target_b,
                "gate:prio_ctrl_fits_target",
            )
            self._assert_pairs_intact(out, gate_prefix="prio_ctrl")

            out_ids = [
                tc["id"]
                for r in out
                if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                for tc in r["tool_calls"]
            ]
            self.assertEqual(out_ids, ["toolu_prio_err"], "gate:prio_ctrl_protected_error_survives")
            flat_out = _flatten_rows(out)
            self.assertIn(prior_marker, flat_out, "gate:prio_ctrl_prior_summary_kept")
            self.assertIn("PRIO_HIST_USER_OLDER", flat_out, "gate:prio_ctrl_older_user_kept")
            self.assertIn("PRIO_HIST_ASST_NEWER", flat_out, "gate:prio_ctrl_d1_standalone_asst_kept")
            joined_warn = "\n".join(warn_logs.output)
            self.assertIn(
                "Compaction summarizer unavailable (SummarizerUnavailableError)",
                joined_warn,
                "gate:prio_ctrl_logs_exception_cause",
            )
            self.assertIn(
                "falling back to rule-based tool pair drop",
                joined_warn,
                "gate:prio_ctrl_truthful_tool_pair_drop_label",
            )

    def test_summarizer_failure_warnings_report_actual_selected_action(self) -> None:
        """Verify summarizer exception, configuration, and not-implemented paths log the failure cause without predicting a drop and report only the actual selected outcome (including nonterminal narrowing, tool stubbing, tool-pair drop, and no-op)."""
        import engine
        import logging
        import selection
        import summarizer

        # 1. RuntimeError exception on the prior-summary tier-2 fixture: all 5 pairs survive (00..03 stubbed),
        #    tier-1 narrowing logs at INFO, and tier-2 emits one truthful WARNING for rule-based tool stubbing.
        home_exc = self.root / "hermes_home_warn_exc_tier2_stub"
        with (
            self.subTest(case="exception_tier2_stubbing_warns_actual_stubbing_not_drop"),
            mock.patch.dict(os.environ, self._isolated_env(home_exc)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "warn_exc_tier2_stub",
                context_length=64000,
                compression_enabled=False,
            )
            eng.protect_first_n = 1
            eng.protect_last_n = 2
            if eng._stock is not None:
                eng._stock.protect_first_n = 1
                eng._stock.protect_last_n = 2

            prior_marker = "PRIOR_SUMMARY_EXC_TIER2_KEEP"
            turn_user = {
                "role": "user",
                "content": "TIER2_EXC_USER: inspect the five auth files.",
                "message_uid": "uid_t2_exc_user",
                "_db_persisted": True,
                "_row_id": 30,
            }
            rows: list[dict[str, Any]] = [
                {"role": "user", "content": "Initial session goal."},
                {
                    "role": "assistant",
                    "content": f"{summarizer.SUMMARY_MARKER}\n{prior_marker}: earlier findings.",
                },
                copy.deepcopy(turn_user),
            ]
            for i in range(5):
                cid = f"toolu_exc_t2_{i:02d}"
                rows.append(
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": f"EXC_T2_THINK_{i:02d} reasoning trace.",
                                "signature": f"sig_exc_t2_{i:02d}",
                            },
                            {"type": "text", "text": f"EXC_T2_PROSE_{i:02d}: reading file {i:02d}."},
                        ],
                        "reasoning_details": [
                            {
                                "type": "thinking",
                                "thinking": f"EXC_T2_THINK_{i:02d} reasoning trace.",
                                "signature": f"sig_exc_t2_{i:02d}",
                            }
                        ],
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": f"src/exc_t2/mod_{i:02d}.py"}),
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
                            f"FILE src/exc_t2/mod_{i:02d}.py exit=0\n"
                            + (f"exc_mod_{i:02d}_line " * 140)
                        ),
                    }
                )

            inp = copy.deepcopy(rows)
            frozen = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:warn_exc_in_window")

            aux_calls, fail_aux = _make_failing_aux_llm_stub(RuntimeError("offline"))
            with (
                self.assertLogs("hermes_context_compiler.engine", level="INFO") as all_logs,
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=fail_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, force=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:warn_exc_stock_zero")
            self.assertGreaterEqual(len(aux_calls), 1, "gate:warn_exc_aux_attempted")
            self.assertIsNot(out, inp, "gate:warn_exc_committed")
            self.assertLess(selection.count_messages_tokens(out)[0], raw_tok, "gate:warn_exc_shorter")
            self.assertIn(prior_marker, _flatten_rows(out), "gate:warn_exc_prior_summary_kept")
            self._assert_pairs_intact(out, gate_prefix="warn_exc")

            out_ids = [
                tc["id"]
                for r in out
                if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                for tc in r["tool_calls"]
            ]
            self.assertEqual(
                out_ids,
                [f"toolu_exc_t2_{i:02d}" for i in range(5)],
                "gate:warn_exc_all_five_pairs_survive",
            )
            tool_by_id = {
                r["tool_call_id"]: str(r.get("content", ""))
                for r in out
                if r.get("role") == "tool"
            }
            for i in range(4):
                self.assertIn(
                    "[tool:read_file]",
                    tool_by_id[f"toolu_exc_t2_{i:02d}"],
                    f"gate:warn_exc_0{i}_stubbed",
                )
            self.assertEqual(
                tool_by_id["toolu_exc_t2_04"],
                frozen[-1]["content"],
                "gate:warn_exc_latest_intact",
            )

            warn_messages = [
                rec.getMessage() for rec in all_logs.records if rec.levelno >= logging.WARNING
            ]
            info_messages = [
                rec.getMessage() for rec in all_logs.records if rec.levelno == logging.INFO
            ]
            self.assertEqual(len(warn_messages), 1, "gate:warn_exc_single_terminal_warning")
            self.assertIn(
                "Compaction summarizer unavailable (SummarizerUnavailableError)",
                warn_messages[0],
                "gate:warn_exc_warning_has_cause",
            )
            self.assertIn(
                "falling back to rule-based tool stubbing",
                warn_messages[0],
                "gate:warn_exc_warning_has_actual_stubbing_action",
            )
            self.assertNotIn(
                "falling back to mechanical drop",
                "\n".join(warn_messages),
                "gate:warn_exc_no_false_mechanical_drop_warning",
            )
            tier1_info = [
                msg for msg in info_messages if "Compaction summarizer unavailable" in msg
            ]
            self.assertEqual(len(tier1_info), 1, "gate:warn_exc_nonterminal_tier1_logged_info")
            self.assertIn(
                "narrowing in-turn protection",
                tier1_info[0],
                "gate:warn_exc_nonterminal_tier1_outcome",
            )
            self.assertNotIn(
                "falling back to mechanical drop",
                tier1_info[0],
                "gate:warn_exc_nonterminal_no_predicted_drop",
            )

        # 2. Configuration error (jev) on stubbing commit and on terminal no-op reports actual outcome.
        home_jev_stub = self.root / "hermes_home_warn_jev_stub"
        with (
            self.subTest(case="config_jev_stubbing_warns_actual_stubbing_not_drop"),
            mock.patch.dict(os.environ, self._isolated_env(home_jev_stub)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "warn_jev_stub",
                context_length=64000,
                compression_enabled=False,
            )
            eng.protect_first_n = 1
            eng.protect_last_n = 2
            if eng._stock is not None:
                eng._stock.protect_first_n = 1
                eng._stock.protect_last_n = 2
            eng._config_override = {"context_compiler": {"summarizer": "jev"}}

            rows = [
                {"role": "user", "content": "Inspect src/jev_stub/service.py."},
                {"role": "assistant", "content": "JEV_STUB_PROSE: earlier audit note."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_jev_stub_read",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "src/jev_stub/service.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_jev_stub_read",
                    "name": "read_file",
                    "content": "FILE src/jev_stub/service.py exit=0\n"
                    + ("jev_service_line " * 220),
                },
                {"role": "user", "content": "Proceed."},
                {"role": "assistant", "content": "Ready."},
            ]
            inp = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:jev_stub_in_window")

            aux_calls, stub_aux = _make_aux_llm_stub("Should never be called.")
            with (
                self.assertLogs("hermes_context_compiler.engine", level="WARNING") as warn_logs,
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, force=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:jev_stub_stock_zero")
            self.assertEqual(len(aux_calls), 0, "gate:jev_stub_aux_zero")
            self.assertIsNot(out, inp, "gate:jev_stub_committed")
            self._assert_pairs_intact(out, gate_prefix="jev_stub")
            self.assertIn("JEV_STUB_PROSE", _flatten_rows(out), "gate:jev_stub_prose_retained")
            tool_row = next(r for r in out if r.get("role") == "tool")
            self.assertIn("[tool:read_file]", str(tool_row.get("content", "")), "gate:jev_stub_read_stubbed")
            self.assertIn("jev", str(eng.last_compaction_error or ""), "gate:jev_stub_last_error")

            warn_messages = [
                rec.getMessage() for rec in warn_logs.records if rec.levelno >= logging.WARNING
            ]
            self.assertEqual(len(warn_messages), 1, "gate:jev_stub_single_warning")
            self.assertIn("Compaction summarizer configuration error", warn_messages[0], "gate:jev_stub_cause")
            self.assertIn("falling back to rule-based tool stubbing", warn_messages[0], "gate:jev_stub_actual_action")
            self.assertNotIn("falling back to mechanical drop", warn_messages[0], "gate:jev_stub_no_false_drop")

        home_jev_noop = self.root / "hermes_home_warn_jev_noop"
        with (
            self.subTest(case="config_jev_noop_warns_unchanged_not_drop"),
            mock.patch.dict(os.environ, self._isolated_env(home_jev_noop)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "warn_jev_noop",
                context_length=64000,
                compression_enabled=False,
            )
            eng.protect_first_n = 1
            eng.protect_last_n = 2
            if eng._stock is not None:
                eng._stock.protect_first_n = 1
                eng._stock.protect_last_n = 2
            eng._config_override = {"context_compiler": {"summarizer": "jev"}}

            rows = [
                {"role": "user", "content": "Initial session goal."},
                {
                    "role": "assistant",
                    "content": f"{summarizer.SUMMARY_MARKER}\nJEV_NOOP_PRIOR_SUMMARY: keep intact.",
                },
                {"role": "user", "content": "Current turn request."},
                {"role": "assistant", "content": "Current turn reply."},
            ]
            inp = copy.deepcopy(rows)
            frozen = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:jev_noop_in_window")

            aux_calls, stub_aux = _make_aux_llm_stub("Should never be called.")
            with (
                self.assertLogs("hermes_context_compiler.engine", level="WARNING") as warn_logs,
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, force=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:jev_noop_stock_zero")
            self.assertEqual(len(aux_calls), 0, "gate:jev_noop_aux_zero")
            self.assertEqual(out, frozen, "gate:jev_noop_returns_unchanged")
            self.assertIn("jev", str(eng.last_compaction_error or ""), "gate:jev_noop_last_error")

            warn_messages = [
                rec.getMessage() for rec in warn_logs.records if rec.levelno >= logging.WARNING
            ]
            self.assertEqual(len(warn_messages), 1, "gate:jev_noop_single_warning")
            self.assertIn("Compaction summarizer configuration error", warn_messages[0], "gate:jev_noop_cause")
            self.assertIn("returning input unchanged", warn_messages[0], "gate:jev_noop_actual_action")
            self.assertNotIn("falling back to mechanical drop", warn_messages[0], "gate:jev_noop_no_false_drop")

        # 3. SummarizerNotImplementedError and tool-pair-only drop under RuntimeError report exact selected actions.
        home_ni = self.root / "hermes_home_warn_not_impl_stub"
        with (
            self.subTest(case="not_implemented_exception_stubbing_warns_actual_stubbing_not_drop"),
            mock.patch.dict(os.environ, self._isolated_env(home_ni)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "warn_not_impl_stub",
                context_length=64000,
                compression_enabled=False,
            )
            eng.protect_first_n = 1
            eng.protect_last_n = 2
            if eng._stock is not None:
                eng._stock.protect_first_n = 1
                eng._stock.protect_last_n = 2

            rows = [
                {"role": "user", "content": "Inspect src/ni_stub/service.py."},
                {"role": "assistant", "content": "NI_STUB_PROSE: earlier audit note."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_ni_stub_read",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "src/ni_stub/service.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_ni_stub_read",
                    "name": "read_file",
                    "content": "FILE src/ni_stub/service.py exit=0\n"
                    + ("ni_service_line " * 220),
                },
                {"role": "user", "content": "Proceed."},
                {"role": "assistant", "content": "Ready."},
            ]
            inp = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:ni_stub_in_window")

            runtime_summarizer = eng.compress.__globals__["summarizer"]
            aux_calls, stub_aux = _make_aux_llm_stub("Should never be called.")
            with (
                self.assertLogs("hermes_context_compiler.engine", level="WARNING") as warn_logs,
                mock.patch.object(
                    runtime_summarizer,
                    "resolve_summarizer_backend",
                    return_value=("jev", None),
                ) as resolve_mock,
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                out = eng.compress(inp, current_tokens=raw_tok, force=True)
                resolve_calls = resolve_mock.call_count
                stock_calls = stock_spy.call_count

            self.assertEqual(resolve_calls, 1, "gate:ni_stub_resolver_invoked")
            self.assertEqual(stock_calls, 0, "gate:ni_stub_stock_zero")
            self.assertEqual(len(aux_calls), 0, "gate:ni_stub_aux_zero")
            self.assertIsNot(out, inp, "gate:ni_stub_committed")
            self._assert_pairs_intact(out, gate_prefix="ni_stub")
            self.assertIn("NI_STUB_PROSE", _flatten_rows(out), "gate:ni_stub_prose_retained")
            warn_messages = [
                rec.getMessage() for rec in warn_logs.records if rec.levelno >= logging.WARNING
            ]
            self.assertEqual(len(warn_messages), 1, "gate:ni_stub_single_warning")
            self.assertIn("Compaction summarizer not implemented", warn_messages[0], "gate:ni_stub_cause")
            self.assertIn("falling back to rule-based tool stubbing", warn_messages[0], "gate:ni_stub_actual_action")
            self.assertNotIn("falling back to mechanical drop", warn_messages[0], "gate:ni_stub_no_false_drop")

        home_tp = self.root / "hermes_home_warn_exc_tool_pair_drop"
        with (
            self.subTest(case="exception_tool_pair_only_drop_warns_tool_pair_drop_not_mechanical_drop"),
            mock.patch.dict(os.environ, self._isolated_env(home_tp)),
        ):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _, _agent, eng, eff_budget = self._build_engine(
                "warn_exc_tool_pair_drop",
                context_length=64000,
                compression_enabled=False,
            )
            eng.protect_first_n = 1
            eng.protect_last_n = 2
            if eng._stock is not None:
                eng._stock.protect_first_n = 1
                eng._stock.protect_last_n = 2

            hist_paths = [f"src/tpwarn/hist_{i:02d}.py" for i in range(6)]
            prior_marker = "TPWARN_PRIOR_SUMMARY_KEEP"
            rows = [
                {
                    "role": "user",
                    "content": "Review " + ", ".join(hist_paths) + " and current turn modules.",
                },
                {
                    "role": "assistant",
                    "content": f"{summarizer.SUMMARY_MARKER}\n{prior_marker}: prior context.",
                },
            ]
            for i, hpath in enumerate(hist_paths):
                cid = f"toolu_tpw_hist_{i:02d}"
                rows.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": hpath}),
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
                        "content": f"FILE {hpath} exit=0\n" + (f"tpw_hist_{i:02d}_tok " * 180),
                    }
                )
            rows.append(
                {
                    "role": "user",
                    "content": "TPWARN_HIST_PROSE_USER: " + ("history prose detail " * 35),
                }
            )
            rows.append(
                {
                    "role": "assistant",
                    "content": "TPWARN_HIST_PROSE_ASST: " + ("history reply detail " * 35),
                }
            )
            rows.append({"role": "user", "content": "TPWARN_CUR_USER: inspect in-turn modules."})
            for k in range(3):
                cid = f"toolu_tpw_turn_{k:02d}"
                rows.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": f"src/tpwarn/turn_{k:02d}.py"}),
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
                            f"FILE src/tpwarn/turn_{k:02d}.py exit=0\n"
                            + (f"tpw_turn_{k:02d}_tok " * (600 if k < 2 else 180))
                        ),
                    }
                )

            inp = copy.deepcopy(rows)
            raw_tok = selection.count_messages_tokens(inp)[0]
            self.assertLess(raw_tok, eff_budget, "gate:tpw_in_window")

            t2_part = eng._partition_compaction_units(
                inp,
                target_budget=eff_budget,
                manual=True,
                require_strict_reduction_below=raw_tok,
                cand_tokens=raw_tok,
                narrow_current_turn=True,
            )
            self.assertIsNotNone(t2_part, "gate:tpw_t2_partition")
            assert t2_part is not None
            t2_units, t2_prot, _t2_nonprot = t2_part
            stubbed_by_ui = {}
            for u in t2_units:
                if u.unit_idx not in t2_prot and u.kind == "tool_group":
                    t_rows, s1_flags = engine._apply_rule_trim_to_tool_unit(
                        u,
                        inp,
                        empty_assistant_prose=False,
                    )
                    stubbed_by_ui[u.unit_idx] = engine._apply_deterministic_stub_to_tool_unit(
                        u,
                        t_rows,
                        single_line_trimmed=s1_flags,
                    )
                else:
                    stubbed_by_ui[u.unit_idx] = [copy.deepcopy(inp[idx]) for idx in u.indices]

            hist_tool_uis = [
                u.unit_idx
                for u in t2_units
                if u.unit_idx not in t2_prot and u.kind == "tool_group" and u.priority >= 0
            ]
            target_b = selection.count_messages_tokens(
                [
                    r
                    for u in t2_units
                    if u.unit_idx not in set(hist_tool_uis[:3])
                    for r in stubbed_by_ui[u.unit_idx]
                ]
            )[0]
            req_tokens = raw_tok + (eng.context_length - target_b)

            aux_calls, fail_aux = _make_failing_aux_llm_stub(RuntimeError("offline"))
            with (
                self.assertLogs("hermes_context_compiler.engine", level="WARNING") as warn_logs,
                mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=fail_aux),
            ):
                out = eng.compress(inp, current_tokens=req_tokens, force=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:tpw_stock_zero")
            self.assertGreaterEqual(len(aux_calls), 1, "gate:tpw_aux_attempted")
            self.assertIsNot(out, inp, "gate:tpw_committed")
            self._assert_pairs_intact(out, gate_prefix="tpw")
            out_ids = [
                tc["id"]
                for r in out
                if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                for tc in r["tool_calls"]
            ]
            self.assertEqual(
                [cid for cid in out_ids if cid.startswith("toolu_tpw_hist_")],
                ["toolu_tpw_hist_03", "toolu_tpw_hist_04", "toolu_tpw_hist_05"],
                "gate:tpw_only_oldest_three_history_pairs_dropped",
            )
            flat_out = _flatten_rows(out)
            self.assertIn(prior_marker, flat_out, "gate:tpw_prior_summary_kept")
            self.assertIn("TPWARN_HIST_PROSE_USER", flat_out, "gate:tpw_prose_kept")
            warn_messages = [
                rec.getMessage() for rec in warn_logs.records if rec.levelno >= logging.WARNING
            ]
            self.assertEqual(len(warn_messages), 1, "gate:tpw_single_warning")
            self.assertIn(
                "Compaction summarizer unavailable (SummarizerUnavailableError)",
                warn_messages[0],
                "gate:tpw_cause",
            )
            self.assertIn(
                "falling back to rule-based tool pair drop",
                warn_messages[0],
                "gate:tpw_actual_tool_pair_drop_action",
            )
            self.assertNotIn(
                "falling back to mechanical drop",
                warn_messages[0],
                "gate:tpw_no_false_mechanical_drop",
            )

    def test_manual_structural_outcome_and_wording_invariance(self) -> None:
        import selection
        pad = "neutral padding token " * 90
        cases = (
            ("opaque_x", json.dumps({"output": f"XXXXX DECEPTIVE_OPAQUE_LINE\n{pad}"}), "unknown", ("status=ok", "status=error", "exit=0", "exit=7", "DECEPTIVE_OPAQUE_LINE"), False),
            ("opaque_err", json.dumps({"output": f"ERROR DECEPTIVE_OPAQUE_LINE\n{pad}"}), "unknown", ("status=ok", "status=error", "exit=0", "exit=7", "DECEPTIVE_OPAQUE_LINE"), False),
            ("exit_0_deceptive", json.dumps({"output": f"ERROR AssertionError: DECEPTIVE_ERR_LINE\n{pad}", "exit_code": 0, "error": None}), "exit=0", ("status=error", "exit=7", "DECEPTIVE_ERR_LINE"), False),
            ("exit_7_deceptive", json.dumps({"output": f"{pad}\nALL TESTS PASSED OK DECEPTIVE_OK_LINE", "exit_code": 7, "error": None}), "exit=7", ("status=ok", "exit=0", "DECEPTIVE_OK_LINE"), True),
        )
        raw_tokens: dict[str, int] = {}
        reduced: dict[str, str] = {}
        for name, content, want, forbid, expect_protected in cases:
            home_dir = self.root / f"hermes_home_struct_{name}"
            with self.subTest(case=name), mock.patch.dict(os.environ, self._isolated_env(home_dir)):
                hermes_src = _require_isolated_offline_host_env()
                from agent import auxiliary_client as agent_auxiliary_client
                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _, _agent, eng, eff_budget = self._build_engine(f"struct_{name}", context_length=64000, compression_enabled=False)
                inp = [
                    {"role": "user", "content": "Inspect the command output and latest file."},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c_old", "type": "function", "function": {"name": "terminal", "arguments": '{"command": "printf sample"}'}}]},
                    {"role": "tool", "tool_call_id": "c_old", "name": "terminal", "tool_name": "terminal", "content": content},
                ]
                if expect_protected:
                    inp.extend([
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "c_sib", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "src/sibling.py"}'}}]},
                        {"role": "tool", "tool_call_id": "c_sib", "name": "read_file", "tool_name": "read_file", "content": "sibling_line = 1\n" * 120},
                    ])
                inp.extend([
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c_cur", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "src/latest.py"}'}}]},
                    {"role": "tool", "tool_call_id": "c_cur", "name": "read_file", "tool_name": "read_file", "content": "latest = True\n"},
                ])
                raw_tokens[name] = raw_tok = selection.count_messages_tokens(inp)[0]
                self.assertLess(raw_tok, eff_budget)
                aux_calls, stub_aux = _make_aux_llm_stub("unused")
                with mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy, mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux):
                    out = eng.compress(inp, current_tokens=raw_tok, force=True)
                self.assertEqual(stock_spy.call_count, 0)
                self.assertEqual(len(aux_calls), 0)
                self.assertIsNot(out, inp)
                self.assertLess(selection.count_messages_tokens(out)[0], raw_tok)
                self.assertEqual(out[-1]["content"], "latest = True\n")
                self._assert_pairs_intact(out, gate_prefix=f"struct_{name}")
                out_c_old = next(str(r.get("content", "")) for r in out if r.get("role") == "tool" and r.get("tool_call_id") == "c_old")
                if expect_protected:
                    # Nonzero structured exit=7 is hard-protected before tier-2 narrowing (R2-P)
                    # despite deceptive "ALL TESTS PASSED OK" text; bounded stub also preserves exit=7.
                    self.assertEqual(out_c_old, content)
                    units, ok = selection._group_turns(inp)
                    self.assertTrue(ok)
                    c_old_item = next(it for u in units for it in u.tools if it.tool_call_id == "c_old")
                    stub = selection._deterministic_tool_stub(c_old_item)
                else:
                    stub = out_c_old
                reduced[name] = stub
                self.assertIn(want, stub)
                for bad in forbid:
                    self.assertNotIn(bad, stub)
        self.assertEqual(raw_tokens["opaque_x"], raw_tokens["opaque_err"])
        self.assertEqual(reduced["opaque_x"], reduced["opaque_err"])

    @staticmethod
    def _make_scoped_test_run_pair(
        call_id: str,
        *,
        target: str,
        content: str,
        scope: str | None = None,
        revision: str | None = None,
        condition: str | None = None,
        command: str | None = None,
        extra_args: dict[str, Any] | None = None,
        call_name: str = "terminal",
        tool_name: str = "terminal",
    ) -> list[dict[str, Any]]:
        """Build a paired tool call/result for foreground terminal test runs or explicit negative controls."""
        args: dict[str, Any] = {}
        if call_name == "terminal":
            args["command"] = command if command is not None else f"pytest {target}"
        if scope is not None:
            args["scope"] = scope
        if target:
            args["target"] = target
        if revision is not None:
            args["revision"] = revision
        if condition is not None:
            args["condition"] = condition
        if extra_args:
            args.update(extra_args)
        return [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": call_name,
                            "arguments": json.dumps(args),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": tool_name,
                "tool_name": tool_name,
                "content": content,
            },
        ]

    def test_scoped_test_run_levels_and_work_state_bind_revisions_and_prioritize_unresolved(
        self,
    ) -> None:
        """Bind matched foreground terminal test-run exits to their own structured scopes, keep unknown/unsupported/background/mismatched provenance unknown or ignored, and prioritize unresolved evidence under 32-entry and L2 run budgets."""
        import selection
        import session_files

        mixed_rows: list[dict[str, Any]] = [
            {"role": "user", "content": "Run auth tests across revisions."},
            *self._make_scoped_test_run_pair(
                "call_rev1_fail",
                target="tests/test_auth.py",
                scope="full",
                revision="rev1",
                condition="os=linux",
                content=json.dumps({"output": "failed check", "exit_code": 1, "error": None}),
            ),
            *self._make_scoped_test_run_pair(
                "call_unk_exit",
                target="tests/test_auth.py",
                content=json.dumps({"output": "opaque output without exit_code"}),
            ),
            *self._make_scoped_test_run_pair(
                "call_unsupported_run_tests",
                target="tests/test_auth.py",
                scope="full",
                revision="rev_unsupported",
                condition="os=linux",
                content=json.dumps({"output": "unsupported tool zero", "exit_code": 0, "error": None}),
                call_name="run_tests",
                tool_name="run_tests",
            ),
            *self._make_scoped_test_run_pair(
                "call_bg_terminal",
                target="tests/test_auth.py",
                scope="full",
                revision="rev_bg",
                condition="os=linux",
                extra_args={"background": True},
                content=json.dumps({"output": "background zero", "exit_code": 0, "error": None}),
            ),
            *self._make_scoped_test_run_pair(
                "call_name_mismatch",
                target="tests/test_auth.py",
                scope="full",
                revision="rev_mismatch",
                condition="os=linux",
                content=json.dumps({"output": "mismatched tool name", "exit_code": 0, "error": None}),
                call_name="terminal",
                tool_name="other_tool",
            ),
            *self._make_scoped_test_run_pair(
                "call_rev2_zero",
                target="tests/test_auth.py",
                scope="full",
                revision="rev2",
                condition="os=linux",
                content=json.dumps({"output": "foreground zero", "exit_code": 0, "error": None}),
            ),
            {"role": "user", "content": "Report status."},
        ]
        mixed_res = selection.compile_for_budget(mixed_rows, window=64000)

        # 1a. Levels check for mixed revisions + unknown/unsupported/background/mismatch negatives.
        with self.subTest(case="levels_mixed_revisions_unknown_and_mismatch_same_target"):
            self.assertIn(mixed_res.status, ("fit_unchanged", "fit_changed"), "gate:scoped_mixed_compiled")
            levels = mixed_res.levels
            for lvl in ("l0", "l1", "l2"):
                self.assertTrue(levels.get(lvl), f"gate:scoped_mixed_{lvl}_nonempty")
                lvl_lines = levels[lvl].splitlines()
                for line in lvl_lines:
                    if "rev=rev2" in line:
                        self.assertNotIn("exit=1", line, f"gate:scoped_mixed_{lvl}_rev2_no_rev1_exit")
                        self.assertNotIn("未解決", line, f"gate:scoped_mixed_{lvl}_rev2_no_unresolved")
                        self.assertNotIn("結果未確認", line, f"gate:scoped_mixed_{lvl}_rev2_not_unknown")
                        self.assertNotIn("完了", line, f"gate:scoped_mixed_{lvl}_rev2_no_inferred_complete")
                        self.assertIn("exit=0", line, f"gate:scoped_mixed_{lvl}_rev2_own_exit0")
                    if "rev=rev_unsupported" in line:
                        self.assertIn("exit=unknown", line, f"gate:scoped_mixed_{lvl}_unsupported_stays_unknown")
                        self.assertIn("結果未確認", line, f"gate:scoped_mixed_{lvl}_unsupported_unverified")
                        self.assertNotIn("exit=0", line, f"gate:scoped_mixed_{lvl}_unsupported_not_exit0")
                    if "rev=rev_bg" in line:
                        self.assertIn("exit=unknown", line, f"gate:scoped_mixed_{lvl}_bg_stays_unknown")
                        self.assertIn("結果未確認", line, f"gate:scoped_mixed_{lvl}_bg_unverified")
                        self.assertNotIn("exit=0", line, f"gate:scoped_mixed_{lvl}_bg_not_exit0")
                    self.assertNotIn(
                        "rev=rev_mismatch",
                        line,
                        f"gate:scoped_mixed_{lvl}_mismatch_ignored",
                    )
                self.assertTrue(
                    any("rev=rev1" in ln and "未解決" in ln and "exit=1" in ln for ln in lvl_lines),
                    f"gate:scoped_mixed_{lvl}_rev1_bound_to_exit1",
                )
                self.assertTrue(
                    any(
                        "exit=unknown" in ln
                        and "結果未確認" in ln
                        and "scope=unknown" in ln
                        and "rev=rev1" not in ln
                        and "rev=rev2" not in ln
                        for ln in lvl_lines
                    ),
                    f"gate:scoped_mixed_{lvl}_unknown_bound_without_rev_attribution",
                )
                self.assertTrue(
                    any("rev=rev_unsupported" in ln and "exit=unknown" in ln for ln in lvl_lines),
                    f"gate:scoped_mixed_{lvl}_unsupported_retained_as_unknown",
                )
                self.assertTrue(
                    any("rev=rev_bg" in ln and "exit=unknown" in ln for ln in lvl_lines),
                    f"gate:scoped_mixed_{lvl}_bg_retained_as_unknown",
                )
                self.assertTrue(
                    any("rev=rev2" in ln and "exit=0" in ln for ln in lvl_lines),
                    f"gate:scoped_mixed_{lvl}_rev2_retained",
                )

        # 1b. Independent work-state extraction check (unmasked from levels assertions).
        with self.subTest(case="work_state_mixed_revisions_unknown_and_mismatch_same_target"):
            update = session_files.extract_work_state_update(mixed_rows, mixed_res.levels, is_task=True)
            self.assertTrue(
                any("rev=rev1" in f and "未解決" in f and "exit=1" in f for f in update.work_facts),
                "gate:scoped_mixed_ws_keeps_rev1_unresolved",
            )
            self.assertTrue(
                any(
                    "rev=rev2" in f and "exit=0" in f and "exit=1" not in f and "未解決" not in f
                    for f in update.work_facts
                ),
                "gate:scoped_mixed_ws_keeps_rev2_distinct",
            )
            self.assertTrue(
                any("exit=unknown" in f and "結果未確認" in f for f in update.work_facts),
                "gate:scoped_mixed_ws_keeps_unknown",
            )
            self.assertTrue(
                any("rev=rev_unsupported" in f and "exit=unknown" in f for f in update.work_facts),
                "gate:scoped_mixed_ws_keeps_unsupported_unknown",
            )
            self.assertTrue(
                any("rev=rev_bg" in f and "exit=unknown" in f for f in update.work_facts),
                "gate:scoped_mixed_ws_keeps_bg_unknown",
            )
            self.assertFalse(
                any("rev=rev_mismatch" in f for f in update.work_facts),
                "gate:scoped_mixed_ws_excludes_mismatch",
            )
            self.assertEqual(update.targets, ("tests/test_auth.py",), "gate:scoped_mixed_ws_dedup_targets")
            self.assertEqual(
                dict(update.progress).get("tests/test_auth.py"),
                "unresolved",
                "gate:scoped_mixed_ws_progress_stays_unresolved",
            )

        # 2. Budget > 32 targets: unresolved failure and unknown exit prioritized over earlier exit=0 runs.
        rows_many: list[dict[str, Any]] = [
            {"role": "user", "content": "Run 36 target checks."},
        ]
        for idx in range(34):
            rows_many.extend(
                self._make_scoped_test_run_pair(
                    f"call_ok_{idx:02d}",
                    target=f"tests/test_ok_{idx:02d}.py",
                    scope="full",
                    revision="rev_ok",
                    condition="os=linux",
                    content=json.dumps({"output": f"ok {idx}", "exit_code": 0, "error": None}),
                )
            )
        rows_many.extend(
            self._make_scoped_test_run_pair(
                "call_late_fail",
                target="tests/test_fail_34.py",
                scope="full",
                revision="rev_fail",
                condition="os=linux",
                content=json.dumps({"output": "failed late", "exit_code": 2, "error": None}),
            )
        )
        rows_many.extend(
            self._make_scoped_test_run_pair(
                "call_late_unk",
                target="tests/test_unk_35.py",
                scope="full",
                revision="rev_unk",
                condition="os=linux",
                content=json.dumps({"output": "no exit field"}),
            )
        )
        rows_many.append({"role": "user", "content": "Summarize."})
        res_many = selection.compile_for_budget(rows_many, window=64000)

        # 2a. Levels budget check.
        with self.subTest(case="levels_budget_32_prioritizes_unresolved_evidence"):
            for lvl in ("l0", "l1", "l2"):
                lvl_lines = res_many.levels.get(lvl, "").splitlines()
                self.assertEqual(len(lvl_lines), 32, f"gate:scoped_budget_{lvl}_exact_32")
                self.assertTrue(
                    any("tests/test_fail_34.py" in ln and "未解決" in ln and "exit=2" in ln for ln in lvl_lines),
                    f"gate:scoped_budget_{lvl}_keeps_late_failure",
                )
                self.assertTrue(
                    any(
                        "tests/test_unk_35.py" in ln and "結果未確認" in ln and "exit=unknown" in ln
                        for ln in lvl_lines
                    ),
                    f"gate:scoped_budget_{lvl}_keeps_late_unknown",
                )
                self.assertTrue(
                    any("tests/test_ok_00.py" in ln and "exit=0" in ln and "未解決" not in ln for ln in lvl_lines),
                    f"gate:scoped_budget_{lvl}_keeps_exit0_entries",
                )

        # 2b. Independent session_files prioritization check (unmasked from levels check).
        with self.subTest(case="work_state_budget_32_prioritizes_unresolved_evidence"):
            unsorted_l2_lines = [
                f"tests/test_ok_{i:02d}.py / exit=0 / scope=full / rev=rev_ok / cond=os=linux"
                for i in range(34)
            ] + [
                "tests/test_fail_34.py / 未解決 / exit=2 / scope=full / rev=rev_fail / cond=os=linux",
                "tests/test_unk_35.py / 結果未確認 / exit=unknown / scope=full / rev=rev_unk / cond=os=linux",
            ]
            ws_unsorted = session_files.extract_work_state_update(
                rows_many,
                {"l2": "\n".join(unsorted_l2_lines)},
                is_task=True,
            )
            self.assertEqual(len(ws_unsorted.work_facts), 32, "gate:scoped_budget_ws_bounded_32")
            self.assertTrue(
                any("tests/test_fail_34.py" in f and "未解決" in f for f in ws_unsorted.work_facts),
                "gate:scoped_budget_ws_prioritizes_failure",
            )
            self.assertTrue(
                any("tests/test_unk_35.py" in f and "結果未確認" in f for f in ws_unsorted.work_facts),
                "gate:scoped_budget_ws_prioritizes_unknown",
            )
            ws_prog = dict(ws_unsorted.progress)
            self.assertEqual(ws_prog.get("tests/test_fail_34.py"), "unresolved", "gate:scoped_budget_ws_prog_fail")
            self.assertEqual(ws_prog.get("tests/test_unk_35.py"), "unresolved", "gate:scoped_budget_ws_prog_unk")

        # 3. Same scope with >4 runs: earlier unresolved run stays in bounded 4-run L2 summary list.
        with self.subTest(case="same_scope_l2_run_budget_retains_unresolved"):
            rows_flaky: list[dict[str, Any]] = [
                {"role": "user", "content": "Re-run flaky test on rev_flaky."},
                *self._make_scoped_test_run_pair(
                    "call_flaky_fail",
                    target="tests/test_flaky.py",
                    scope="full",
                    revision="rev_flaky",
                    condition="os=linux",
                    content=json.dumps({"output": "failed once", "exit_code": 1, "error": None}),
                ),
            ]
            for idx in range(5):
                rows_flaky.extend(
                    self._make_scoped_test_run_pair(
                        f"call_flaky_zero_{idx}",
                        target="tests/test_flaky.py",
                        scope="full",
                        revision="rev_flaky",
                        condition="os=linux",
                        content=json.dumps({"output": f"zero {idx}", "exit_code": 0, "error": None}),
                    )
                )
            rows_flaky.append({"role": "user", "content": "Check runs."})
            res_flaky = selection.compile_for_budget(rows_flaky, window=64000)
            l2_flaky = res_flaky.levels.get("l2", "")
            self.assertIn("未解決", l2_flaky, "gate:scoped_flaky_l2_unresolved")
            self.assertIn("runs=6 [", l2_flaky, "gate:scoped_flaky_l2_reports_total_runs")
            runs_bracket = l2_flaky.split("[", 1)[1].rsplit("]", 1)[0]
            bracket_entries = [e.strip() for e in runs_bracket.split(";") if e.strip()]
            self.assertEqual(len(bracket_entries), 4, "gate:scoped_flaky_l2_bounded_4_runs")
            self.assertTrue(
                any("exit=1" in e for e in bracket_entries),
                "gate:scoped_flaky_l2_retains_exit1_in_bounded_runs",
            )
            self.assertEqual(
                sum(1 for e in bracket_entries if "exit=0" in e),
                3,
                "gate:scoped_flaky_l2_keeps_3_recent_exit0_alongside_exit1",
            )

    def test_scoped_test_run_raw_identity_distinguishes_slash_and_underscore_collisions(
        self,
    ) -> None:
        """Group and persist scoped test runs by raw identity before lossy display: a/b vs a_b (revision and condition) and prefix-colliding truncated revisions stay distinct across selection levels and session_files work state (expected RED against R3)."""
        import selection
        import session_files

        # 1. Revision collision: "a/b" (exit=1) vs "a_b" (exit=0) on the same target.
        with self.subTest(case="revision_slash_vs_underscore"):
            rows_rev = [
                {"role": "user", "content": "Compare revisions a/b and a_b."},
                *self._make_scoped_test_run_pair(
                    "call_rev_slash_fail",
                    target="tests/test_auth.py",
                    scope="full",
                    revision="a/b",
                    condition="os=linux",
                    content=json.dumps({"output": "branch a/b failed", "exit_code": 1, "error": None}),
                ),
                *self._make_scoped_test_run_pair(
                    "call_rev_under_zero",
                    target="tests/test_auth.py",
                    scope="full",
                    revision="a_b",
                    condition="os=linux",
                    content=json.dumps({"output": "branch a_b zero", "exit_code": 0, "error": None}),
                ),
                {"role": "user", "content": "Report both revisions separately."},
            ]
            res_rev = selection.compile_for_budget(rows_rev, window=64000)
            for lvl in ("l0", "l1", "l2"):
                lvl_lines = res_rev.levels.get(lvl, "").splitlines()
                self.assertEqual(len(lvl_lines), 2, f"gate:collision_rev_{lvl}_two_distinct_entries")
                slash_lines = [ln for ln in lvl_lines if "rev=a/b" in ln]
                under_lines = [ln for ln in lvl_lines if "rev=a_b" in ln]
                self.assertEqual(len(slash_lines), 1, f"gate:collision_rev_{lvl}_one_slash_entry")
                self.assertEqual(len(under_lines), 1, f"gate:collision_rev_{lvl}_one_underscore_entry")
                self.assertIn("未解決", slash_lines[0], f"gate:collision_rev_{lvl}_slash_unresolved")
                self.assertIn("exit=1", slash_lines[0], f"gate:collision_rev_{lvl}_slash_exit1")
                self.assertIn("exit=0", under_lines[0], f"gate:collision_rev_{lvl}_under_exit0")
                self.assertNotIn("未解決", under_lines[0], f"gate:collision_rev_{lvl}_under_not_unresolved")
                self.assertNotIn("exit=1", under_lines[0], f"gate:collision_rev_{lvl}_under_no_exit1")

            ws_rev = session_files.extract_work_state_update(rows_rev, res_rev.levels, is_task=True)
            self.assertEqual(len(ws_rev.work_facts), 2, "gate:collision_rev_ws_two_distinct_facts")
            self.assertTrue(
                any("rev=a/b" in f and "未解決" in f and "exit=1" in f for f in ws_rev.work_facts),
                "gate:collision_rev_ws_keeps_slash_unresolved",
            )
            self.assertTrue(
                any(
                    "rev=a_b" in f and "exit=0" in f and "未解決" not in f and "exit=1" not in f
                    for f in ws_rev.work_facts
                ),
                "gate:collision_rev_ws_keeps_underscore_distinct",
            )
            self.assertEqual(ws_rev.targets, ("tests/test_auth.py",), "gate:collision_rev_ws_single_target")
            self.assertEqual(
                dict(ws_rev.progress).get("tests/test_auth.py"),
                "unresolved",
                "gate:collision_rev_ws_target_unresolved",
            )
            doc_scope = session_files.DocumentScope(
                home=str(self.root),
                principal="local_user",
                access_scope="private",
                agent_id="agent_collision",
                session_id="sess_collision_rev",
            )
            rendered = session_files.render_session_detail_doc(doc_scope, ws_rev.work_facts)
            parsed_facts = session_files.parse_session_detail_doc(rendered, doc_scope)
            self.assertEqual(parsed_facts, ws_rev.work_facts, "gate:collision_rev_doc_roundtrip_exact")

        # 2. Condition collision: "env=a/b" (exit=1) vs "env=a_b" (exit=0).
        with self.subTest(case="condition_slash_vs_underscore"):
            rows_cond = [
                {"role": "user", "content": "Compare conditions env=a/b and env=a_b."},
                *self._make_scoped_test_run_pair(
                    "call_cond_slash_fail",
                    target="tests/test_auth.py",
                    scope="full",
                    revision="rev1",
                    condition="env=a/b",
                    content=json.dumps({"output": "env a/b failed", "exit_code": 1, "error": None}),
                ),
                *self._make_scoped_test_run_pair(
                    "call_cond_under_zero",
                    target="tests/test_auth.py",
                    scope="full",
                    revision="rev1",
                    condition="env=a_b",
                    content=json.dumps({"output": "env a_b zero", "exit_code": 0, "error": None}),
                ),
                {"role": "user", "content": "Report both conditions."},
            ]
            res_cond = selection.compile_for_budget(rows_cond, window=64000)
            for lvl in ("l0", "l1", "l2"):
                lvl_lines = res_cond.levels.get(lvl, "").splitlines()
                self.assertEqual(len(lvl_lines), 2, f"gate:collision_cond_{lvl}_two_distinct_entries")
                self.assertTrue(
                    any("cond=env=a/b" in ln and "未解決" in ln and "exit=1" in ln for ln in lvl_lines),
                    f"gate:collision_cond_{lvl}_slash_unresolved",
                )
                self.assertTrue(
                    any(
                        "cond=env=a_b" in ln and "exit=0" in ln and "未解決" not in ln and "exit=1" not in ln
                        for ln in lvl_lines
                    ),
                    f"gate:collision_cond_{lvl}_under_exit0",
                )
            ws_cond = session_files.extract_work_state_update(rows_cond, res_cond.levels, is_task=True)
            self.assertEqual(len(ws_cond.work_facts), 2, "gate:collision_cond_ws_two_distinct_facts")

        # 3. Long truncated revision collision (>40 chars sharing identical prefix).
        with self.subTest(case="long_revision_truncation_collision"):
            shared_prefix = "rev_" + ("x" * 38)
            rows_long = [
                {"role": "user", "content": "Compare two long revisions sharing a 40-char prefix."},
                *self._make_scoped_test_run_pair(
                    "call_long_fail",
                    target="tests/test_auth.py",
                    scope="full",
                    revision=f"{shared_prefix}_fail_1",
                    condition="os=linux",
                    content=json.dumps({"output": "long fail", "exit_code": 1, "error": None}),
                ),
                *self._make_scoped_test_run_pair(
                    "call_long_zero",
                    target="tests/test_auth.py",
                    scope="full",
                    revision=f"{shared_prefix}_zero_2",
                    condition="os=linux",
                    content=json.dumps({"output": "long zero", "exit_code": 0, "error": None}),
                ),
                {"role": "user", "content": "Report both long revisions."},
            ]
            res_long = selection.compile_for_budget(rows_long, window=64000)
            for lvl in ("l0", "l1", "l2"):
                lvl_lines = res_long.levels.get(lvl, "").splitlines()
                self.assertEqual(len(lvl_lines), 2, f"gate:collision_long_{lvl}_two_distinct_entries")
                self.assertTrue(
                    any("未解決" in ln and "exit=1" in ln for ln in lvl_lines),
                    f"gate:collision_long_{lvl}_keeps_fail",
                )
                self.assertTrue(
                    any("exit=0" in ln and "未解決" not in ln and "exit=1" not in ln for ln in lvl_lines),
                    f"gate:collision_long_{lvl}_keeps_zero",
                )
            ws_long = session_files.extract_work_state_update(rows_long, res_long.levels, is_task=True)
            self.assertEqual(len(ws_long.work_facts), 2, "gate:collision_long_ws_two_distinct_facts")
            self.assertTrue(
                any("未解決" in f and "exit=1" in f for f in ws_long.work_facts),
                "gate:collision_long_ws_keeps_fail",
            )
            self.assertTrue(
                any("exit=0" in f and "未解決" not in f and "exit=1" not in f for f in ws_long.work_facts),
                "gate:collision_long_ws_keeps_zero",
            )

    def test_scoped_test_run_long_exit_facts_preserve_scope_identity_and_avoid_merge(
        self,
    ) -> None:
        """Reserve scope/rev/cond identity before bounding long exit lists and preserve same-scope unresolved precedence across levels and persisted work facts."""
        import selection
        import session_files

        def _compile_and_extract(
            run_specs: list[tuple[str, str, str, str, int]],
        ) -> tuple[list[dict[str, Any]], Any, Any]:
            rows: list[dict[str, Any]] = [{"role": "user", "content": "Run scoped long-exit checks."}]
            for cid, target, rev, cond, exit_code in run_specs:
                rows.extend(
                    self._make_scoped_test_run_pair(
                        cid,
                        target=target,
                        scope="full",
                        revision=rev,
                        condition=cond,
                        content=json.dumps({"output": f"out {cid}", "exit_code": exit_code, "error": None}),
                    )
                )
            rows.append({"role": "user", "content": "Report scoped outcomes."})
            res = selection.compile_for_budget(rows, window=64000)
            ws = session_files.extract_work_state_update(rows, res.levels, is_task=True)
            return rows, res, ws

        def _assert_persisted_roundtrip(
            case_label: str,
            ws: Any,
            *,
            gate_prefix: str,
        ) -> None:
            doc_home = self.root / f"long_exits_doc_home_{case_label}"
            doc_home.mkdir(mode=0o700, exist_ok=True)
            doc_scope = session_files.DocumentScope(
                home=os.path.realpath(str(doc_home)),
                principal="local_user",
                access_scope="private",
                agent_id="agent_long_exits",
                session_id=f"sess_long_exits_{case_label}",
            )
            rendered = session_files.render_session_detail_doc(doc_scope, ws.work_facts)
            parsed = session_files.parse_session_detail_doc(rendered, doc_scope)
            self.assertEqual(parsed, ws.work_facts, f"{gate_prefix}_doc_roundtrip_exact")
            session_files.save_scoped_documents(doc_scope, ws)
            loaded = session_files.load_scoped_documents(doc_scope)
            self.assertEqual(loaded.session_facts, ws.work_facts, f"{gate_prefix}_persisted_doc_roundtrip_exact")

        def _assert_balanced_brackets(lines: list[str] | tuple[str, ...], gate_prefix: str) -> None:
            for idx, ln in enumerate(lines):
                depth = 0
                for ch in ln:
                    if ch == "[":
                        depth += 1
                    elif ch == "]":
                        depth -= 1
                        self.assertGreaterEqual(depth, 0, f"{gate_prefix}_line{idx}_no_unmatched_close_bracket")
                self.assertEqual(depth, 0, f"{gate_prefix}_line{idx}_balanced_structural_brackets")

        # 1. Many distinct exits (1..200 per revision on the same target) reserve scope/rev/cond identity before bounding exits so 512-char bounds never merge distinct keys.
        with self.subTest(case="many_distinct_exits_preserve_scope_identity_and_avoid_merge"):
            many_rev_specs: list[tuple[str, str, str, str, int]] = []
            for rev_name in ("rev_many_alpha", "rev_many_beta"):
                for code in range(1, 201):
                    many_rev_specs.append(
                        (f"call_{rev_name}_{code}", "tests/test_auth.py", rev_name, "os=linux", code)
                    )
            _, res_many_rev, ws_many_rev = _compile_and_extract(many_rev_specs)
            for lvl in ("l0", "l1", "l2"):
                lvl_lines = res_many_rev.levels.get(lvl, "").splitlines()
                self.assertEqual(len(lvl_lines), 2, f"gate:long_exits_many_rev_{lvl}_two_distinct_entries")
                self.assertTrue(
                    all(len(ln) <= 512 for ln in lvl_lines),
                    f"gate:long_exits_many_rev_{lvl}_bounded_512",
                )
                self.assertTrue(
                    any(
                        "未解決" in ln and "exit=1" in ln and "scope=full" in ln
                        and "rev=rev_many_alpha" in ln and "cond=os=linux" in ln
                        for ln in lvl_lines
                    ),
                    f"gate:long_exits_many_rev_{lvl}_preserves_alpha_identity",
                )
                self.assertTrue(
                    any(
                        "未解決" in ln and "exit=1" in ln and "scope=full" in ln
                        and "rev=rev_many_beta" in ln and "cond=os=linux" in ln
                        for ln in lvl_lines
                    ),
                    f"gate:long_exits_many_rev_{lvl}_preserves_beta_identity",
                )
                _assert_balanced_brackets(lvl_lines, f"gate:long_exits_many_rev_{lvl}")

            self.assertEqual(len(ws_many_rev.work_facts), 2, "gate:long_exits_many_rev_ws_no_key_merge")
            self.assertTrue(
                any("rev=rev_many_alpha" in f and "scope=full" in f and "cond=os=linux" in f for f in ws_many_rev.work_facts),
                "gate:long_exits_many_rev_ws_keeps_alpha",
            )
            self.assertTrue(
                any("rev=rev_many_beta" in f and "scope=full" in f and "cond=os=linux" in f for f in ws_many_rev.work_facts),
                "gate:long_exits_many_rev_ws_keeps_beta",
            )
            _assert_persisted_roundtrip("many_exits_rev", ws_many_rev, gate_prefix="gate:long_exits_many_rev")

        # 2. Direct work-fact lines group same-scope unresolved evidence and bound oversized exits without merging distinct revisions.
        with self.subTest(case="direct_work_fact_lines_group_same_scope_and_bound_oversized_exits"):
            ws_dir_same = session_files.extract_work_state_update(
                [],
                {
                    "l2": "\n".join(
                        [
                            "tests/test_auth.py / exit=0 / scope=full / rev=rev1 / cond=os=linux",
                            "tests/test_auth.py / 未解決 / exit=1 / scope=full / rev=rev1 / cond=os=linux",
                        ]
                    )
                },
                is_task=True,
            )
            self.assertEqual(len(ws_dir_same.work_facts), 1, "gate:long_exits_direct_same_raw_groups_safely")
            self.assertIn("未解決", ws_dir_same.work_facts[0], "gate:long_exits_direct_same_raw_prefers_unresolved")

            # Direct lines with oversized exit lists preserve scope/rev identity instead of truncating and merging.
            oversized_exits = ",".join(str(c) for c in range(1, 201))
            ws_dir_many = session_files.extract_work_state_update(
                [],
                {
                    "l2": "\n".join(
                        [
                            f"tests/test_auth.py / 未解決 / exit={oversized_exits} / scope=full / rev=rev_direct_a / cond=os=linux",
                            f"tests/test_auth.py / 未解決 / exit={oversized_exits} / scope=full / rev=rev_direct_b / cond=os=linux",
                        ]
                    )
                },
                is_task=True,
            )
            self.assertEqual(len(ws_dir_many.work_facts), 2, "gate:long_exits_direct_many_exits_no_merge")
            self.assertTrue(
                all(len(f) <= 512 for f in ws_dir_many.work_facts),
                "gate:long_exits_direct_many_exits_bounded_512",
            )
            self.assertTrue(
                any("rev=rev_direct_a" in f and "scope=full" in f for f in ws_dir_many.work_facts),
                "gate:long_exits_direct_many_exits_keeps_a",
            )
            self.assertTrue(
                any("rev=rev_direct_b" in f and "scope=full" in f for f in ws_dir_many.work_facts),
                "gate:long_exits_direct_many_exits_keeps_b",
            )

    def test_same_turn_ambiguous_prose_beyond_empty_tool_groups_and_separate_turn_positive(
        self,
    ) -> None:
        """Same-turn ambiguous prose (standalone assistant and prose-bearing tool_group) beyond truly neutral intervening empty tool_groups in BOTH backward and forward directions is protected from aux flattening and whole-pair drop for both error and comparison evidence, while separate-turn prose and named separate-turn tool pairs still reduce and drop cleanly."""
        import selection

        for ev_kind in ("error_exit", "comparison_read"):
            # Build evidence turn after a separate earlier turn and before separate later turns.
            # Intervening prose-free tool groups use matched foreground terminal exit=0 test runs
            # (priority 1 so compile_for_budget retains them into engine.py, and has_unresolved=False
            # so they are truly neutral rather than protected evidence sources themselves).
            def _build_evidence_and_separate_rows(
                *,
                for_drop_pressure: bool,
                sep_count: int,
                sep_words: int,
                user_pad_text: str = "",
            ) -> list[dict[str, Any]]:
                rows: list[dict[str, Any]] = [
                    {"role": "system", "content": "You are a code auditing assistant."},
                    {"role": "user", "content": "HEAD_USER_00: start audit." + user_pad_text},
                    {"role": "assistant", "content": "HEAD_ASST_00: ready."},
                    # Separate earlier turn (positive control: eligible for aux & drop).
                    {"role": "user", "content": "SEP_BEFORE_USER: inspect old helper."},
                    {
                        "role": "assistant",
                        "content": (
                            "SEP_BEFORE_TOOL_PROSE: reading old helper "
                            + ("before_note " * (12 if for_drop_pressure else 80))
                        ),
                        "tool_calls": [
                            {
                                "id": "call_sep_before",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "src/sep/before.py"}',
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_sep_before",
                        "name": "read_file",
                        "content": "FILE src/sep/before.py exit=0\n" + ("sep_before_body " * sep_words),
                    },
                    {
                        "role": "assistant",
                        "content": (
                            "SEP_BEFORE_STANDALONE_PROSE: old helper observation "
                            + ("before_obs " * (12 if for_drop_pressure else 120))
                        ),
                    },
                    # Protected-evidence turn with truly neutral intervening empty tool_groups in BOTH directions.
                    {"role": "user", "content": f"EVIDENCE_TURN_USER_{ev_kind}: check auth state."},
                    {
                        "role": "assistant",
                        "content": "SAME_TURN_BEFORE_STANDALONE_PROSE: hypothesis before empty step.",
                    },
                    {
                        "role": "assistant",
                        "content": "SAME_TURN_BEFORE_TOOL_PROSE: checking pre-evidence file.",
                        "tool_calls": [
                            {
                                "id": "call_before_prose",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "src/ev/before_prose.py"}',
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_before_prose",
                        "name": "read_file",
                        "content": "FILE src/ev/before_prose.py exit=0\n" + ("pre_prose_body " * 60),
                    },
                    *self._make_scoped_test_run_pair(
                        "call_before_empty",
                        target="tests/test_before_empty.py",
                        scope="full",
                        revision="rev_empty_ok",
                        condition="os=linux",
                        content=json.dumps(
                            {
                                "output": "before_empty_body " * sep_words,
                                "exit_code": 0,
                                "error": None,
                            }
                        ),
                    ),
                ]
                if ev_kind == "error_exit":
                    rows.extend(
                        [
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_protected_ev",
                                        "type": "function",
                                        "function": {
                                            "name": "terminal",
                                            "arguments": '{"command": "python scripts/check_ev.py"}',
                                        },
                                    }
                                ],
                            },
                            {
                                "role": "tool",
                                "tool_call_id": "call_protected_ev",
                                "name": "terminal",
                                "content": json.dumps(
                                    {
                                        "output": "PROTECTED_EV_ERROR_SENTINEL: auth failure\n",
                                        "exit_code": 1,
                                        "error": None,
                                    }
                                ),
                            },
                        ]
                    )
                else:
                    rows.extend(
                        [
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_protected_cmp_a",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": '{"path": "src/ev/compare.py"}',
                                        },
                                    }
                                ],
                            },
                            {
                                "role": "tool",
                                "tool_call_id": "call_protected_cmp_a",
                                "name": "read_file",
                                "content": "FILE src/ev/compare.py\nCOMPARE_VERSION_ALPHA = 1\n",
                            },
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_protected_cmp_b",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": '{"path": "src/ev/compare.py"}',
                                        },
                                    }
                                ],
                            },
                            {
                                "role": "tool",
                                "tool_call_id": "call_protected_cmp_b",
                                "name": "read_file",
                                "content": "FILE src/ev/compare.py\nCOMPARE_VERSION_BETA = 2\n",
                            },
                        ]
                    )
                rows.extend(
                    [
                        *self._make_scoped_test_run_pair(
                            "call_after_empty",
                            target="tests/test_after_empty.py",
                            scope="full",
                            revision="rev_empty_ok",
                            condition="os=linux",
                            content=json.dumps(
                                {
                                    "output": "after_empty_body " * sep_words,
                                    "exit_code": 0,
                                    "error": None,
                                }
                            ),
                        ),
                        {
                            "role": "assistant",
                            "content": "SAME_TURN_AFTER_TOOL_PROSE: interpreting result after empty step.",
                            "tool_calls": [
                                {
                                    "id": "call_after_prose",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path": "src/ev/after_prose.py"}',
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_after_prose",
                            "name": "read_file",
                            "content": "FILE src/ev/after_prose.py exit=0\n" + ("post_prose_body " * 60),
                        },
                        {
                            "role": "assistant",
                            "content": "SAME_TURN_AFTER_STANDALONE_PROSE: conclusion after empty step.",
                        },
                    ]
                )
                # Separate later turns (positive controls for eligible aux flattening AND whole-pair drop).
                for k in range(sep_count):
                    rows.extend(
                        [
                            {"role": "user", "content": f"SEP_AFTER_USER_{k:02d}: check unrelated {k:02d}."},
                            {
                                "role": "assistant",
                                "content": (
                                    f"SEP_AFTER_TOOL_PROSE_{k:02d}: reading unrelated {k:02d} "
                                    + (f"after_note_{k:02d} " * (12 if for_drop_pressure else 80))
                                ),
                                "tool_calls": [
                                    {
                                        "id": f"call_sep_after_{k:02d}",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": json.dumps({"path": f"src/sep/after_{k:02d}.py"}),
                                        },
                                    }
                                ],
                            },
                            {
                                "role": "tool",
                                "tool_call_id": f"call_sep_after_{k:02d}",
                                "name": "read_file",
                                "content": (
                                    f"FILE src/sep/after_{k:02d}.py exit=0\n"
                                    + (f"sep_after_body_{k:02d} " * sep_words)
                                ),
                            },
                            {
                                "role": "assistant",
                                "content": (
                                    f"SEP_AFTER_STANDALONE_PROSE_{k:02d}: unrelated note {k:02d} "
                                    + (f"after_obs_{k:02d} " * (12 if for_drop_pressure else 120))
                                ),
                            },
                        ]
                    )
                rows.extend(
                    [
                        {"role": "user", "content": "CURRENT_TURN_USER_EV: continue audit."},
                        {"role": "assistant", "content": "CURRENT_TURN_ASST_EV: ready."},
                    ]
                )
                return rows

            # (a) Aux-enabled manual pass: tests protection BEFORE flattening (aux extraction + rule trim).
            home_flat = self.root / f"hermes_home_assoc_flat_{ev_kind}"
            with (
                self.subTest(evidence=ev_kind, mode="before_flatten_aux"),
                mock.patch.dict(os.environ, self._isolated_env(home_flat)),
            ):
                hermes_src = _require_isolated_offline_host_env()
                from agent import auxiliary_client as agent_auxiliary_client

                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _, _agent, eng, eff_budget = self._build_engine(
                    f"assoc_flat_{ev_kind}",
                    context_length=64000,
                    compression_enabled=False,
                )
                eng.protect_first_n = 1
                eng.protect_last_n = 2
                if eng._stock is not None:
                    eng._stock.protect_first_n = 1
                    eng._stock.protect_last_n = 2
                rows = _build_evidence_and_separate_rows(
                    for_drop_pressure=False,
                    sep_count=2,
                    sep_words=120,
                )
                inp = copy.deepcopy(rows)
                raw_tok = selection.count_messages_tokens(inp)[0]
                self.assertLess(raw_tok, eff_budget, f"gate:assoc_flat_{ev_kind}_in_window")

                aux_calls, stub_aux = _make_aux_llm_stub("Compact summary of separate-turn prose.")
                with (
                    mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    out = eng.compress(inp, current_tokens=raw_tok, force=True)
                    stock_calls = stock_spy.call_count

                self.assertEqual(stock_calls, 0, f"gate:assoc_flat_{ev_kind}_stock_zero")
                self.assertEqual(len(aux_calls), 1, f"gate:assoc_flat_{ev_kind}_aux_once")
                self.assertIsNot(out, inp, f"gate:assoc_flat_{ev_kind}_committed")
                self.assertLess(selection.count_messages_tokens(out)[0], raw_tok, f"gate:assoc_flat_{ev_kind}_shrunk")
                self._assert_pairs_intact(out, gate_prefix=f"assoc_flat_{ev_kind}")

                aux_flat = _flatten_rows(aux_calls[0]["messages"])
                out_flat = _flatten_rows(out)
                # Confirm intervening empty tool groups were truly unprotected (their bodies were stubbed).
                self.assertNotIn(
                    "before_empty_body",
                    out_flat,
                    f"gate:assoc_flat_{ev_kind}_before_empty_is_neutral_stubbed",
                )
                self.assertNotIn(
                    "after_empty_body",
                    out_flat,
                    f"gate:assoc_flat_{ev_kind}_after_empty_is_neutral_stubbed",
                )
                # Same-turn ambiguous prose beyond intervening empty tool_groups stays out of aux and unflattened.
                for protected_prose in (
                    "SAME_TURN_BEFORE_STANDALONE_PROSE",
                    "SAME_TURN_BEFORE_TOOL_PROSE",
                    "SAME_TURN_AFTER_TOOL_PROSE",
                    "SAME_TURN_AFTER_STANDALONE_PROSE",
                ):
                    self.assertNotIn(
                        protected_prose,
                        aux_flat,
                        f"gate:assoc_flat_{ev_kind}_aux_excludes_{protected_prose}",
                    )
                    self.assertIn(
                        protected_prose,
                        out_flat,
                        f"gate:assoc_flat_{ev_kind}_out_keeps_{protected_prose}",
                    )
                if ev_kind == "error_exit":
                    self.assertIn("PROTECTED_EV_ERROR_SENTINEL", out_flat, "gate:assoc_flat_err_kept")
                else:
                    self.assertIn("COMPARE_VERSION_ALPHA", out_flat, "gate:assoc_flat_cmp_a_kept")
                    self.assertIn("COMPARE_VERSION_BETA", out_flat, "gate:assoc_flat_cmp_b_kept")
                # Separate-turn prose IS eligible and sent to aux + replaced by summary.
                for eligible_prose in (
                    "SEP_BEFORE_TOOL_PROSE",
                    "SEP_BEFORE_STANDALONE_PROSE",
                    "SEP_AFTER_TOOL_PROSE_00",
                    "SEP_AFTER_STANDALONE_PROSE_00",
                ):
                    self.assertIn(
                        eligible_prose,
                        aux_flat,
                        f"gate:assoc_flat_{ev_kind}_aux_includes_{eligible_prose}",
                    )
                    self.assertNotIn(
                        eligible_prose,
                        out_flat,
                        f"gate:assoc_flat_{ev_kind}_out_replaced_{eligible_prose}",
                    )
                out_cids = {
                    tc["id"]
                    for r in out
                    if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                    for tc in r["tool_calls"]
                }
                self.assertIn("call_before_prose", out_cids, f"gate:assoc_flat_{ev_kind}_keeps_before_prose_pair")
                self.assertIn("call_after_prose", out_cids, f"gate:assoc_flat_{ev_kind}_keeps_after_prose_pair")

            # (b) Whole-pair drop pressure (both aux-escalation and failing-aux mechanical fallback):
            # prove retained floor fits budget, all-stubs exceeds budget even after dropping the
            # first 3 droppable pairs, intervening neutral groups reach engine.py, call_before_prose
            # and call_after_prose NEVER drop, and named separate-turn pairs DO drop.
            for drop_mode in ("aux_escalation_drop", "failing_aux_mechanical_drop"):
                home_drop = self.root / f"hermes_home_assoc_drop_{ev_kind}_{drop_mode}"
                with (
                    self.subTest(evidence=ev_kind, mode=drop_mode),
                    mock.patch.dict(os.environ, self._isolated_env(home_drop)),
                ):
                    hermes_src = _require_isolated_offline_host_env()
                    from agent import auxiliary_client as agent_auxiliary_client

                    _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                    _, _agent, eng, eff_budget = self._build_engine(
                        f"assoc_drop_{ev_kind}_{drop_mode}",
                        context_length=64000,
                        compression_enabled=False,
                    )
                    eng.protect_first_n = 1
                    eng.protect_last_n = 2
                    if eng._stock is not None:
                        eng._stock.protect_first_n = 1
                        eng._stock.protect_last_n = 2

                    drop_sep_count = 36
                    drop_sep_words = 120
                    drop_stub_summary_text = "Compact summary of separate turns."
                    base_rows = _build_evidence_and_separate_rows(
                        for_drop_pressure=True,
                        sep_count=drop_sep_count,
                        sep_words=drop_sep_words,
                    )
                    keep_ids = (
                        {"call_before_prose", "call_after_prose", "call_protected_ev"}
                        if ev_kind == "error_exit"
                        else {"call_before_prose", "call_after_prose", "call_protected_cmp_a", "call_protected_cmp_b"}
                    )
                    stub_row_ids = {"call_before_prose", "call_after_prose"}
                    early_droppable_ids = {"call_sep_before", "call_before_empty", "call_after_empty"}

                    def _build_floor_and_stub_views(
                        candidate_rows: list[dict[str, Any]],
                        *,
                        omit_head_user: bool = False,
                    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
                        floor_rows: list[dict[str, Any]] = []
                        all_stubs_rows: list[dict[str, Any]] = []
                        after_early3_rows: list[dict[str, Any]] = []
                        summary_added = False
                        for r in candidate_rows:
                            if omit_head_user and r is candidate_rows[1]:
                                continue
                            role = r.get("role")
                            if role in ("system", "user"):
                                floor_rows.append(r)
                                all_stubs_rows.append(r)
                                after_early3_rows.append(r)
                            elif role == "assistant" and not r.get("tool_calls"):
                                is_fixed_asst = (
                                    drop_mode == "failing_aux_mechanical_drop"
                                    or "SAME_TURN_" in str(r.get("content", ""))
                                    or "HEAD_ASST_00" in str(r.get("content", ""))
                                    or "CURRENT_TURN_ASST_EV" in str(r.get("content", ""))
                                )
                                if is_fixed_asst:
                                    floor_rows.append(r)
                                    all_stubs_rows.append(r)
                                    after_early3_rows.append(r)
                                elif not summary_added:
                                    sum_row = {
                                        "role": "assistant",
                                        "content": f"[HCC COMPACTED SUMMARY]\n{drop_stub_summary_text}",
                                    }
                                    floor_rows.append(sum_row)
                                    all_stubs_rows.append(sum_row)
                                    after_early3_rows.append(sum_row)
                                    summary_added = True
                            elif role == "assistant" and r.get("tool_calls"):
                                tc_id = r["tool_calls"][0]["id"]
                                if tc_id in keep_ids:
                                    floor_rows.append(r)
                                    all_stubs_rows.append(r)
                                    after_early3_rows.append(r)
                                else:
                                    stub_asst = (
                                        {**r, "content": ""}
                                        if drop_mode == "aux_escalation_drop"
                                        else r
                                    )
                                    all_stubs_rows.append(stub_asst)
                                    if tc_id not in early_droppable_ids:
                                        after_early3_rows.append(stub_asst)
                            elif role == "tool":
                                tc_id = r.get("tool_call_id")
                                if tc_id in keep_ids:
                                    floor_rows.append(r)
                                    stub_t = {**r, "content": "[tool]"} if tc_id in stub_row_ids else r
                                    all_stubs_rows.append(stub_t)
                                    after_early3_rows.append(stub_t)
                                else:
                                    stub_t = {**r, "content": "[tool]"}
                                    all_stubs_rows.append(stub_t)
                                    if tc_id not in early_droppable_ids:
                                        after_early3_rows.append(stub_t)
                        return floor_rows, all_stubs_rows, after_early3_rows

                    non_pad_fixed, _, _ = _build_floor_and_stub_views(base_rows, omit_head_user=True)
                    pad_goal = eff_budget - 450
                    sized_head_user = self._sized_text_for_token_goal(
                        "HEAD_USER_00: start audit. ",
                        pad_goal,
                        non_pad_fixed,
                        {"role": "user", "content": ""},
                    )
                    pad_suffix = sized_head_user[len("HEAD_USER_00: start audit.") :]
                    rows_drop = _build_evidence_and_separate_rows(
                        for_drop_pressure=True,
                        sep_count=drop_sep_count,
                        sep_words=drop_sep_words,
                        user_pad_text=pad_suffix,
                    )
                    inp_drop = copy.deepcopy(rows_drop)
                    raw_tok = selection.count_messages_tokens(inp_drop)[0]
                    floor_rows, all_stubs_rows, after_early3_rows = _build_floor_and_stub_views(inp_drop)
                    retained_floor_tok = selection.count_messages_tokens(floor_rows)[0]
                    all_stubs_tok = selection.count_messages_tokens(all_stubs_rows)[0]
                    after_early3_tok = selection.count_messages_tokens(after_early3_rows)[0]

                    self.assertGreater(raw_tok, eff_budget, f"gate:assoc_drop_{ev_kind}_{drop_mode}_over_budget")
                    self.assertLessEqual(
                        retained_floor_tok,
                        eff_budget,
                        f"gate:assoc_drop_{ev_kind}_{drop_mode}_retained_floor_fits_budget",
                    )
                    self.assertGreater(
                        all_stubs_tok,
                        eff_budget,
                        f"gate:assoc_drop_{ev_kind}_{drop_mode}_all_stubs_over_budget",
                    )
                    self.assertGreater(
                        after_early3_tok,
                        eff_budget,
                        f"gate:assoc_drop_{ev_kind}_{drop_mode}_must_drop_later_separate_pair",
                    )

                    pre_compile = selection.compile_for_budget(inp_drop, window=eff_budget)
                    pre_cand = pre_compile.rows if pre_compile.rows is not None else pre_compile.candidate
                    self.assertIsNotNone(pre_cand, f"gate:assoc_drop_{ev_kind}_{drop_mode}_pre_candidate_present")
                    assert pre_cand is not None
                    pre_cids = {
                        tc["id"]
                        for r in pre_cand
                        if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                        for tc in r["tool_calls"]
                    }
                    self.assertIn(
                        "call_before_empty",
                        pre_cids,
                        f"gate:assoc_drop_{ev_kind}_{drop_mode}_before_empty_reaches_engine",
                    )
                    self.assertIn(
                        "call_after_empty",
                        pre_cids,
                        f"gate:assoc_drop_{ev_kind}_{drop_mode}_after_empty_reaches_engine",
                    )

                    if drop_mode == "aux_escalation_drop":
                        aux_calls, stub_aux = _make_aux_llm_stub(drop_stub_summary_text)
                    else:
                        aux_calls, stub_aux = _make_failing_aux_llm_stub(
                            RuntimeError("synthetic aux unavailable")
                        )

                    with (
                        mock.patch.object(eng._stock, "compress", wraps=eng._stock.compress) as stock_spy,
                        mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                    ):
                        out_drop = eng.compress(inp_drop, current_tokens=raw_tok, force=True)
                        stock_calls = stock_spy.call_count

                    self.assertEqual(stock_calls, 0, f"gate:assoc_drop_{ev_kind}_{drop_mode}_stock_zero")
                    self.assertEqual(len(aux_calls), 1, f"gate:assoc_drop_{ev_kind}_{drop_mode}_aux_once")
                    self.assertIsNot(out_drop, inp_drop, f"gate:assoc_drop_{ev_kind}_{drop_mode}_committed")
                    self.assertLess(
                        len(out_drop),
                        len(inp_drop),
                        f"gate:assoc_drop_{ev_kind}_{drop_mode}_actual_whole_pair_drop",
                    )
                    out_tok = selection.count_messages_tokens(out_drop)[0]
                    self.assertLessEqual(
                        out_tok,
                        eff_budget,
                        f"gate:assoc_drop_{ev_kind}_{drop_mode}_fits_budget",
                    )
                    self._assert_pairs_intact(out_drop, gate_prefix=f"assoc_drop_{ev_kind}_{drop_mode}")

                    out_cids = [
                        tc["id"]
                        for r in out_drop
                        if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                        for tc in r["tool_calls"]
                    ]
                    orig_cids = [
                        tc["id"]
                        for r in inp_drop
                        if r.get("role") == "assistant" and isinstance(r.get("tool_calls"), list)
                        for tc in r["tool_calls"]
                    ]
                    self.assertLess(
                        len(out_cids),
                        len(orig_cids),
                        f"gate:assoc_drop_{ev_kind}_{drop_mode}_dropped_eligible_pairs",
                    )
                    # Named separate-turn pairs BEFORE and AFTER the evidence turn MUST actually drop.
                    self.assertNotIn(
                        "call_sep_before",
                        out_cids,
                        f"gate:assoc_drop_{ev_kind}_{drop_mode}_drops_call_sep_before",
                    )
                    self.assertNotIn(
                        "call_sep_after_00",
                        out_cids,
                        f"gate:assoc_drop_{ev_kind}_{drop_mode}_drops_call_sep_after_00",
                    )
                    # Same-turn associated prose tool pairs MUST survive despite being older than separate-turn pairs.
                    self.assertIn(
                        "call_before_prose",
                        out_cids,
                        f"gate:assoc_drop_{ev_kind}_{drop_mode}_protects_before_prose_pair",
                    )
                    self.assertIn(
                        "call_after_prose",
                        out_cids,
                        f"gate:assoc_drop_{ev_kind}_{drop_mode}_protects_after_prose_pair",
                    )
                    out_drop_flat = _flatten_rows(out_drop)
                    for protected_prose in (
                        "SAME_TURN_BEFORE_STANDALONE_PROSE",
                        "SAME_TURN_BEFORE_TOOL_PROSE",
                        "SAME_TURN_AFTER_TOOL_PROSE",
                        "SAME_TURN_AFTER_STANDALONE_PROSE",
                    ):
                        self.assertIn(
                            protected_prose,
                            out_drop_flat,
                            f"gate:assoc_drop_{ev_kind}_{drop_mode}_keeps_{protected_prose}",
                        )
                    if ev_kind == "error_exit":
                        self.assertIn("PROTECTED_EV_ERROR_SENTINEL", out_drop_flat, "gate:assoc_drop_err_kept")
                    else:
                        self.assertIn("COMPARE_VERSION_ALPHA", out_drop_flat, "gate:assoc_drop_cmp_a_kept")
                        self.assertIn("COMPARE_VERSION_BETA", out_drop_flat, "gate:assoc_drop_cmp_b_kept")


if __name__ == "__main__":
    unittest.main()
