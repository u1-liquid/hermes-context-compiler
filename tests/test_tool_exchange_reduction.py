"""Tests for rule-based tool-exchange reduction and prose-only auxiliary summarization.

Exercises summarizer prompt construction and real Compiler.compress paths across
automatic over-window, provider-overflow recovery, manual /compress, and in-flight
tier-2 narrowing using offline synthetic fixtures and stubbed auxiliary calls.
"""

from __future__ import annotations

import copy
import json
import os
import pathlib
import tempfile
import unittest
from typing import Any
from unittest import mock

# Import helper functions only (never unittest.TestCase subclasses).
from tests.test_automatic_turn_start import (
    _flatten_rows,
    _make_aux_llm_stub,
)
from tests.test_host import (
    OfflineNetworkGuard,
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
                {"command": "pytest -q tests/test_tokens_ARG_SENTINEL_CMD.py"},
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
            if tname == "write_file":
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
                and tname in ("terminal", "search_files", "write_file")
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
    ) -> tuple[list[dict[str, Any]], list[str], list[str]]:
        """Build an over-window mixed session with a passing test_run unit that survives compilation."""
        import summarizer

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
                        + ("user_audit_detail_00 " * prose_repeats)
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
                        + ("asst_prose_detail_00 " * prose_repeats)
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
            if tname == "write_file":
                sentinels.append("ARG_SENTINEL_WRITE_BODY")
            rows.append(
                {
                    "role": "user",
                    "content": (
                        f"MIXED_USER_PROSE_{offset:02d}: review finding {offset:02d} "
                        + (f"user_audit_detail_{offset:02d} " * prose_repeats)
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
        """T5 (RED on base): summarizer.build_summary_messages never emits role=tool content or tool_calls name/arguments, while retaining assistant prose; tool-only input makes zero call_llm calls."""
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
        """T1 (RED on base): spy on call_llm confirms zero tool outputs and zero tool_calls arguments reach auxiliary.compression on automatic over-window, overflow recovery, manual /compress, and tier-2 in-flight legs."""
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
                        user_goal = max(eng.context_length, eff_budget) + 4000
                        prose_rep = self._repeat_count_for_token_goal(
                            lambda rep: [
                                r
                                for r in self._build_mixed_over_window_session(
                                    prose_repeats=rep,
                                    tool_output_lines=p2,
                                )[0]
                                if r.get("role") == "user"
                            ],
                            user_goal,
                            lo=100,
                            hi=20000,
                        )
                        rows, sentinels, surviving_tool_sentinels = (
                            self._build_mixed_over_window_session(
                                prose_repeats=prose_rep,
                                tool_output_lines=p2,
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

    def test_t2_prose_free_tool_heavy_session_reduces_rule_based_with_zero_aux(self) -> None:
        """T2 (RED on base): prose-free tool-heavy sessions compact with zero aux calls across automatic over-window and manual legs, escalating strictly trim -> deterministic stub -> oldest-first whole-pair drop."""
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
                            "content": "exit_code=0\n"
                            + "".join(f"build ok verbose line {k}\n" for k in range(n_lines)),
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
                                        "name": "write_file",
                                        "arguments": '{"path": "src/auth/out.txt"}',
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_trim_write",
                            "name": "write_file",
                            "content": "exit_code=0\n"
                            + "".join(f"wrote byte block {k}\n" for k in range(n_lines)),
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
                self.assertNotIn(
                    "[tool:",
                    out_flat,
                    f"gate:t2_{leg_label}_no_deterministic_stubs_when_trim_suffices",
                )
                self.assertIn("duplicate read omitted", out_flat, f"gate:t2_{leg_label}_dup_trimmed")
                self.assertIn("verbose success omitted", out_flat, f"gate:t2_{leg_label}_cmd_trimmed")
                self.assertIn("old search omitted", out_flat, f"gate:t2_{leg_label}_search_trimmed")
                self.assertIn("completed write omitted", out_flat, f"gate:t2_{leg_label}_write_trimmed")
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
                            # Keep <=10 lines so Stage-2 neighborhood extractor returns unchanged and Stage (b) stub runs.
                            tcontent = (
                                "exit_code=1\n"
                                "Traceback (most recent call last):\n"
                                '  File "src/core/expiry.py", line 88, in verify_clock\n'
                                "    raise RuntimeError('token_clock_skew_detected')\n"
                                "RuntimeError: token_clock_skew_detected\n"
                                + ("detail_context_line " * n_words)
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
                self.assertIn("exit=0", read_stub, f"gate:t2_{leg_label}_read_stub_exit")
                self.assertIn("status=ok", read_stub, f"gate:t2_{leg_label}_read_stub_status")

                err_stub = tool_by_id["call_stub_01"]
                self.assertNotIn("\n", err_stub, f"gate:t2_{leg_label}_err_stub_one_line")
                self.assertIn("terminal", err_stub, f"gate:t2_{leg_label}_err_stub_tool_name")
                self.assertIn(
                    "pytest tests/test_core_expiry.py",
                    err_stub,
                    f"gate:t2_{leg_label}_err_stub_cmd",
                )
                self.assertIn("exit=1", err_stub, f"gate:t2_{leg_label}_err_stub_exit")
                self.assertIn("status=error", err_stub, f"gate:t2_{leg_label}_err_stub_status")
                self.assertIn(
                    "RuntimeError: token_clock_skew_detected",
                    err_stub,
                    f"gate:t2_{leg_label}_err_stub_error_line",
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
                    self.assertIn("exit=0", stub_text, f"gate:t2_{leg_label}_{cid}_exit")

    def test_t3_manual_fitting_single_turn_session_shrinks_and_strips_reasoning(self) -> None:
        """T3: manual /compress on a fitting single-turn tool loop shrinks strictly, keeps user request byte-identical and latest step intact, preserves pairs, and strips reasoning across Anthropic-signed and Codex-encrypted shapes."""
        import selection

        # 1. Anthropic-signed prose-free single-turn fitting loop (RED on base: base sends tools to aux).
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
                            "codex_message_items": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "id": f"msg_t3_codex_{i:02d}",
                                    "status": "completed",
                                    "content": [{"type": "output_text", "text": step_text}],
                                }
                            ],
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

                wire_items = agent_codex_adapter._chat_messages_to_responses_input(
                    copy.deepcopy(out),
                    current_issuer_kind="codex_backend",
                    current_issuer_model="gpt-5.4",
                    replay_encrypted_reasoning=True,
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
        """T4 (RED on base): mixed session sends user prose, assistant prose (including text beside tool calls), and prior summary text to aux while excluding all tool content/args; output has one new summary row and trimmed/stubbed tool units in original relative order."""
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
                eng.protect_first_n = 3
                eng.protect_last_n = 2
                if eng._stock is not None:
                    eng._stock.protect_first_n = 3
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

                # Aux MUST receive user prose, assistant prose, assistant text beside tool calls, and prior summary.
                self.assertIn("PRIOR_SUMMARY_PROSE_MARKER", aux_flat, f"gate:t4_{leg_label}_aux_has_prior_summary")
                self.assertIn("MIXED_USER_PROSE_00", aux_flat, f"gate:t4_{leg_label}_aux_has_user_prose")
                self.assertIn("MIXED_ASST_BESIDE_TOOL_00", aux_flat, f"gate:t4_{leg_label}_aux_has_asst_beside_tool")
                self.assertIn("MIXED_ASST_BESIDE_TOOL_04", aux_flat, f"gate:t4_{leg_label}_aux_has_asst_beside_tool_04")
                if force_flag:
                    # On manual in-window, compile_for_budget does not drop assistant prose before partition.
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

    def test_t6_negative_controls_green_on_base(self) -> None:
        """T6 (GREEN on base): in-window automatic defers unchanged; direct compiled commit runs with zero aux; protected error/diff tool unit and latest in-turn step stay byte-identical."""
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

            def _build_prot_rows(bulk_repeats: int) -> list[dict[str, Any]]:
                built = [
                    {"role": "system", "content": "You are an audit assistant."},
                    {"role": "user", "content": "Fix src/auth/session.py test failure."},
                    {"role": "assistant", "content": "Investigating now."},
                    copy.deepcopy(protected_err_asst),
                    copy.deepcopy(protected_err_tool),
                ]
                for i in range(12):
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
                built.extend(
                    [
                        {"role": "user", "content": "T6_CURRENT_USER: verify the latest read."},
                        copy.deepcopy(latest_asst),
                        copy.deepcopy(latest_tool),
                    ]
                )
                return built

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


if __name__ == "__main__":
    unittest.main()
