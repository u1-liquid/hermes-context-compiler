"""Auxiliary compaction and Codex Responses native compaction path verification.

Note on scope: exercises the real Hermes v1.0.8 host, auxiliary.compression summarizer
seam (stubbed offline), mechanical fallback, Jev not-implemented error path,
native_compaction eligibility gates, and codex_responses_adapter replay conversion against
synthetic local transport fixtures (zero external network, stock compaction, or live
provider calls).
"""

from __future__ import annotations

import copy
import os
import pathlib
import sys
import tempfile
import time
import types
import unittest
from typing import Any
from unittest import mock

_PLUGIN_ROOT = pathlib.Path(__file__).resolve().parent.parent

from tests.test_host import (
    OfflineNetworkGuard,
    _SyntheticChatCompletionsTransport,
    _admit_agent_turn,
    _assemble_and_capture_chat_messages,
    _assert_hermes_module_identity,
    _build_isolated_agent,
    _install_candidate_plugin,
    _isolated_roots_env,
    _require_isolated_offline_host_env,
    _write_config,
)
from tests.test_selection import _oracle_decode_visible

_HERMES_SRC = _require_isolated_offline_host_env()


class TestCompactionPaths(unittest.TestCase):
    def setUp(self) -> None:
        # Install offline guard FIRST (so addCleanup tears it down LAST, after all host work/teardown).
        self._net_guard = OfflineNetworkGuard(allow_loopback=False)
        self._net_guard.start()
        self.addCleanup(self._net_guard.stop)

        self._orig_cwd = os.getcwd()
        self.addCleanup(os.chdir, self._orig_cwd)

        _require_isolated_offline_host_env()
        isolated_tmpdir = os.path.realpath(os.environ["TMPDIR"])
        self._tmp = tempfile.TemporaryDirectory(prefix="hcc_t5_compact_", dir=isolated_tmpdir)
        self.addCleanup(self._tmp.cleanup)
        self.root = pathlib.Path(os.path.realpath(self._tmp.name))
        self.hermes_home = self.root / "hermes_home"
        self.work_cwd = self.root / "fixture_cwd"
        self.hermes_home.mkdir(mode=0o700, exist_ok=True)
        self.work_cwd.mkdir(mode=0o700, exist_ok=True)
        os.chdir(str(self.work_cwd))
        _install_candidate_plugin(self.hermes_home)

    def _isolated_env(self) -> dict[str, str]:
        return _isolated_roots_env(self.root, self.hermes_home)

    def _build_stock_resume_history(
        self,
        *,
        middle_turns: int = 14,
        protected_user_repeats: int = 0,
    ) -> list[dict[str, Any]]:
        history: list[dict[str, Any]] = [
            {"role": "system", "content": "あなたは認証修正エージェント。"},
            {"role": "user", "content": "実装と公開を許可。対象は src/auth/session.py。"},
            {"role": "assistant", "content": "全件テストを実行する。"},
            {"role": "user", "content": "公開は待って"},
        ]
        for i in range(middle_turns):
            history.append(
                {
                    "role": "assistant",
                    "content": f"中間調査ステップ {i:02d}: " + ("調査ログ詳細 " * 40),
                }
            )
            user_content = f"確認メモ {i:02d}: 続けて。"
            if protected_user_repeats > 0:
                user_content += "\n" + (
                    f"PROTECTED_USER_NOTE_{i:02d} keep auth session invariant detail.\n"
                    * protected_user_repeats
                )
            history.append(
                {
                    "role": "user",
                    "content": user_content,
                }
            )
        history.extend(
            [
                {
                    "role": "assistant",
                    "content": "Bのエラーを確認した: FAIL B: 期限切れ時401想定→200 / 時計固定は未確認。",
                },
                {"role": "user", "content": "次に何をする？"},
            ]
        )
        return history

    def _make_aux_llm_stub(
        self,
        summary_text: str = (
            "作業要約: src/auth/session.py の実装は許可継続、公開は保留(停止中)。"
            "FAIL B: 期限切れ時401想定→200 / 未再検証:B。"
        ),
    ) -> tuple[list[dict[str, Any]], Any]:
        aux_calls: list[dict[str, Any]] = []

        def stub_call_llm(*args: Any, **kwargs: Any) -> Any:
            aux_calls.append(
                {
                    "args": copy.deepcopy(args),
                    "task": kwargs.get("task"),
                    "messages": copy.deepcopy(kwargs.get("messages")),
                    "max_tokens": kwargs.get("max_tokens"),
                    "timeout": kwargs.get("timeout"),
                    "kwargs": copy.deepcopy(kwargs),
                }
            )
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(
                            content=summary_text,
                            reasoning_content=None,
                        )
                    )
                ]
            )

        return aux_calls, stub_call_llm

    def _make_failing_aux_llm_stub(
        self,
        exc: Exception | None = None,
    ) -> tuple[list[dict[str, Any]], Any]:
        aux_calls: list[dict[str, Any]] = []
        err = exc if exc is not None else RuntimeError("auxiliary.compression provider not configured")

        def failing_call_llm(*args: Any, **kwargs: Any) -> Any:
            aux_calls.append(
                {
                    "args": copy.deepcopy(args),
                    "task": kwargs.get("task"),
                    "messages": copy.deepcopy(kwargs.get("messages")),
                    "max_tokens": kwargs.get("max_tokens"),
                    "timeout": kwargs.get("timeout"),
                }
            )
            raise err

        return aux_calls, failing_call_llm

    def test_stock_resume_force_skips_when_compiled_history_fits(self) -> None:
        """In-window automatic compress defers without stock or aux; manual force=True commits aux summary without stock."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import context_engine as agent_context_engine

            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)

            _write_config(
                self.hermes_home,
                "context:\n  engine: hermes-context-compiler\nmemory:\n  provider: ''\n",
            )
            agent = _build_isolated_agent(self.hermes_home, self.work_cwd)
            eng = agent.context_compressor
            self.assertEqual(eng.name, "hermes-context-compiler")

            middle_turns = max(
                14,
                int(getattr(eng, "protect_first_n", 3) or 3)
                + int(getattr(eng, "protect_last_n", 6) or 6)
                + 4,
            )
            small_history = self._build_stock_resume_history(middle_turns=middle_turns)
            frozen_history = copy.deepcopy(small_history)
            self.assertGreater(eng.threshold_tokens, 0)
            self.assertGreater(eng.context_length, 0)
            effective_budget = min(eng.threshold_tokens, eng.context_length)

            # Prove via actual compilation that the fixture fits within the effective compaction budget.
            compiled = selection.compile_for_budget(
                copy.deepcopy(small_history),
                window=effective_budget,
            )
            self.assertIn(compiled.status, ("fit_unchanged", "fit_changed"))
            self.assertLessEqual(compiled.tokens, effective_budget)

            stock = eng._stock
            self.assertIsNotNone(stock)

            # Stale high usage alone (automatic force=False) MUST defer within window (stock 0, aux 0).
            eng.update_from_response(
                {
                    "prompt_tokens": eng.threshold_tokens + 5000,
                    "completion_tokens": 500,
                    "total_tokens": eng.threshold_tokens + 5500,
                }
            )
            self.assertTrue(eng.should_compress())

            stock_calls_auto, spy_stock_auto = self._make_stock_compress_spy()
            aux_calls_auto, stub_aux_auto = self._make_aux_llm_stub()
            history_auto = copy.deepcopy(small_history)
            with (
                mock.patch.object(stock, "compress", side_effect=spy_stock_auto),
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux_auto),
            ):
                deferred = eng.compress(
                    history_auto,
                    current_tokens=eng.threshold_tokens + 5000,
                    focus_topic="src/auth/session.py B",
                    force=False,
                )

            self.assertEqual(len(stock_calls_auto), 0)
            self.assertEqual(len(aux_calls_auto), 0)
            self.assertEqual(eng.compression_count, 0)
            self.assertIs(deferred, history_auto)
            self.assertEqual(deferred, frozen_history)

            # Manual force=True within window commits compiled + aux summary, never stock.
            stock_calls_manual, spy_stock_manual = self._make_stock_compress_spy()
            aux_calls_manual, stub_aux_manual = self._make_aux_llm_stub(
                "中間調査の要約: 認証セッションの調査ログを圧縮済み。"
            )
            history_manual = copy.deepcopy(small_history)
            raw_tokens, _ = selection.count_messages_tokens(frozen_history)
            with (
                mock.patch.object(stock, "compress", side_effect=spy_stock_manual),
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux_manual),
            ):
                compressed = eng.compress(
                    history_manual,
                    current_tokens=raw_tokens,
                    focus_topic="src/auth/session.py B",
                    force=True,
                )

            self.assertEqual(len(stock_calls_manual), 0)
            self.assertEqual(len(aux_calls_manual), 1)
            self.assertEqual(aux_calls_manual[0]["task"], "compression")
            aux_flat = self._flatten_rows(aux_calls_manual[0]["messages"])
            self.assertIn("src/auth/session.py B", aux_flat)
            self.assertIn("中間調査ステップ", aux_flat)
            self.assertNotIn("公開は待って", aux_flat)
            self.assertNotIn("期限切れ時401想定→200", aux_flat)

            self.assertIsNot(compressed, history_manual)
            self.assertEqual(history_manual, frozen_history)
            self.assertIn("[HCC COMPACTED SUMMARY]", self._flatten_rows(compressed))
            comp_tokens, _ = selection.count_messages_tokens(compressed)
            self.assertLess(comp_tokens, raw_tokens)
            self.assertGreaterEqual(eng.compression_count, 1)
            _w, _n, _nxt, _comp, impl, pub, b_ev = _oracle_decode_visible(
                compressed, window=100_000, noise_sentinels=[]
            )
            self.assertTrue(impl)
            self.assertFalse(pub)
            self.assertEqual(b_ev, "期限切れ時401想定→200")

    def test_stock_resume(self) -> None:
        """Auxiliary summarization on genuinely overflowing compiled history (stock 0), commit/rollback, restart, and no revived grant."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import context_engine as agent_context_engine
            from agent.context_engine import CompactionEnded, CompactionStarted, ContextOwner, OwnerRole

            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)

            _write_config(
                self.hermes_home,
                "context:\n  engine: hermes-context-compiler\nmemory:\n  provider: ''\n",
            )
            agent = _build_isolated_agent(self.hermes_home, self.work_cwd)
            eng = agent.context_compressor
            self.assertEqual(eng.name, "hermes-context-compiler")

            # Use public update_model with a smaller engine budget after agent init so non-protected
            # middle turns demonstrably overflow the effective compaction threshold.
            eng.update_model(
                "gpt-4.1",
                6000,
                base_url="http://127.0.0.1:1/v1",
                provider="openai",
                api_mode="chat_completions",
            )
            self.assertGreater(eng.threshold_tokens, 0)
            self.assertGreater(eng.context_length, 0)
            self.assertLess(eng.threshold_tokens, eng.context_length)
            effective_budget = min(eng.threshold_tokens, eng.context_length)

            middle_turns = max(
                16,
                int(getattr(eng, "protect_first_n", 3) or 3)
                + int(getattr(eng, "protect_last_n", 6) or 6)
                + 8,
            )
            base_core = selection.compile_for_budget(
                self._build_stock_resume_history(
                    middle_turns=middle_turns,
                    protected_user_repeats=1,
                ),
                window=1,
            )
            probe_core = selection.compile_for_budget(
                self._build_stock_resume_history(
                    middle_turns=middle_turns,
                    protected_user_repeats=11,
                ),
                window=1,
            )
            delta_10 = probe_core.tokens - base_core.tokens
            self.assertGreater(delta_10, 0)
            target_compiled = effective_budget + max(400, (eng.context_length - effective_budget) // 2)
            protected_user_repeats = max(
                2,
                ((target_compiled - base_core.tokens) * 10) // delta_10 + 1,
            )
            large_history = self._build_stock_resume_history(
                middle_turns=middle_turns,
                protected_user_repeats=protected_user_repeats,
            )
            raw_tokens, _ = selection.count_messages_tokens(large_history)

            # Prove via actual compilation that compiled rows still exceed the effective threshold.
            compiled = selection.compile_for_budget(
                copy.deepcopy(large_history),
                window=effective_budget,
            )
            self.assertEqual(compiled.status, "overflow")
            self.assertIsNotNone(compiled.candidate)
            assert compiled.candidate is not None
            compiled_tokens, _ = selection.count_messages_tokens(compiled.candidate)
            self.assertGreater(compiled_tokens, effective_budget)
            self.assertLess(compiled_tokens, raw_tokens)

            stock = eng._stock
            self.assertIsNotNone(stock)
            stock_calls, spy_stock = self._make_stock_compress_spy()
            aux_calls, stub_aux = self._make_aux_llm_stub(
                "作業要約: src/auth/session.py の実装は許可継続、公開は保留(停止中)。"
                "FAIL B: 期限切れ時401想定→200 / 未再検証:B。"
            )

            # Report usage above threshold on engine
            eng.update_from_response(
                {
                    "prompt_tokens": eng.threshold_tokens + 5000,
                    "completion_tokens": 500,
                    "total_tokens": eng.threshold_tokens + 5500,
                }
            )
            self.assertTrue(eng.should_compress())

            with (
                mock.patch.object(stock, "compress", side_effect=spy_stock),
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                compressed = eng.compress(
                    copy.deepcopy(large_history),
                    current_tokens=eng.threshold_tokens + 5000,
                    focus_topic="src/auth/session.py B",
                    force=True,
                )

            self.assertEqual(len(stock_calls), 0)
            self.assertEqual(len(aux_calls), 1)
            self.assertEqual(aux_calls[0]["task"], "compression")
            aux_flat = self._flatten_rows(aux_calls[0]["messages"])
            self.assertIn("src/auth/session.py B", aux_flat)
            self.assertNotIn("公開は待って", aux_flat)
            self.assertNotIn("期限切れ時401想定→200", aux_flat)

            self.assertIn("[HCC COMPACTED SUMMARY]", self._flatten_rows(compressed))
            self.assertGreaterEqual(eng.compression_count, 1)
            self.assertLess(len(compressed), len(compiled.candidate))
            self.assertLess(len(compressed), len(large_history))
            comp_tokens, _ = selection.count_messages_tokens(compressed)
            self.assertLessEqual(comp_tokens, effective_budget)

            # Observe committed compaction event -> invalidates cache and clears pending transient state
            owner = ContextOwner(agent.session_id, None, OwnerRole.PRIMARY, 0)
            started = CompactionStarted("att_stock_1", owner, "auto", (), eng.threshold_tokens + 5000, None)
            v_before = eng._cache.version
            eng.on_compaction_ended(CompactionEnded(started=started, committed=True, session_id=agent.session_id))
            self.assertTrue(eng.last_compaction_committed)
            self.assertGreater(eng._cache.version, v_before)

            # Also exercise a rejected/rolled-back compaction attempt
            started_rej = CompactionStarted("att_stock_2", owner, "auto", (), 10_000, None)
            v_mid = eng._cache.version
            eng.on_compaction_ended(CompactionEnded(started=started_rej, committed=False, session_id=agent.session_id))
            self.assertFalse(eng.last_compaction_committed)
            self.assertEqual(eng._cache.version, v_mid)

            # Restart with a fresh agent/compiler instance on committed post-compaction history
            agent_restarted = _build_isolated_agent(self.hermes_home, self.work_cwd)
            eng2 = agent_restarted.context_compressor
            sel_after = eng2.select_context(
                compressed,
                conversation_messages=compressed,
                incoming_message=compressed[-1],
                budget_tokens=4000,
            )
            eff_after = compressed if sel_after is None else sel_after
            _w, _n, _nxt, _comp, _impl, pub, b_ev = _oracle_decode_visible(
                eff_after, window=100_000, noise_sentinels=[]
            )
            # CRITICAL: post-compaction state MUST NEVER revive an earlier publication grant!
            self.assertFalse(pub)
            self.assertEqual(b_ev, "期限切れ時401想定→200")

    def test_native_resume(self) -> None:
        """Preserve codex_responses_native settings, trace checkpoint replay & retry, and verify rejection fallback."""
        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import codex_responses_adapter as agent_codex_responses_adapter
            from agent import native_compaction as agent_native_compaction
            from agent.codex_responses_adapter import _chat_messages_to_responses_input
            from agent.native_compaction import (
                native_compaction_context_management,
                resolve_native_compaction_capabilities,
            )

            _assert_hermes_module_identity(agent_codex_responses_adapter, hermes_src)
            _assert_hermes_module_identity(agent_native_compaction, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: true\n"
                    "  codex_responses_native: true\n"
                    "  codex_responses_compact_threshold: 42000\n"
                ),
                model="gpt-5.6",
                provider="openai",
                base_url="http://127.0.0.1:1/v1",
                context_length=128000,
            )
            # Construct real AIAgent strictly against inert local endpoint (never pass external URL into AIAgent).
            agent = _build_isolated_agent(
                self.hermes_home,
                self.work_cwd,
                model="gpt-5.6",
                provider="openai",
                base_url="http://127.0.0.1:1/v1",
                api_mode="codex_responses",
            )
            self.assertEqual(agent.context_compressor.name, "hermes-context-compiler")
            self.assertIs(agent.codex_responses_native_compaction, True)
            self.assertEqual(agent.codex_responses_compact_threshold, 42000)

            # 1. Eligible direct OpenAI gpt-5.6 route emits exact context_management payload
            # Use inert route metadata only for the pure eligibility function (zero live transport).
            orig_base_url = agent.base_url
            orig_runtime_capabilities = agent.runtime_capabilities
            orig_native_compaction = agent.codex_responses_native_compaction
            _missing = object()
            orig_checkpoint_required = getattr(agent, "compression_checkpoint_required", _missing)
            eligible_base_url = "https://api.openai.com/v1"

            # Original inert localhost route stays suppressed.
            self.assertIsInstance(orig_runtime_capabilities, dict)
            self.assertFalse(bool(orig_runtime_capabilities.get("native_compaction")))
            self.assertIsNone(native_compaction_context_management(agent, is_codex_backend=False))

            try:
                # Updating URL metadata alone leaves runtime_capabilities stale -> still suppressed.
                agent.base_url = eligible_base_url
                self.assertIsNone(native_compaction_context_management(agent, is_codex_backend=False))

                # Resolve capabilities via the real host resolver for eligible URL metadata and merge into a copy.
                resolved_capabilities = resolve_native_compaction_capabilities(
                    model="gpt-5.6",
                    base_url=eligible_base_url,
                    provider="openai",
                    is_codex_backend=False,
                )
                self.assertIsInstance(resolved_capabilities, dict)
                self.assertIs(resolved_capabilities.get("native_compaction"), True)
                eligible_runtime_capabilities = copy.deepcopy(orig_runtime_capabilities)
                eligible_runtime_capabilities.update(resolved_capabilities)
                agent.runtime_capabilities = eligible_runtime_capabilities

                cm_eligible = native_compaction_context_management(agent, is_codex_backend=False)
                self.assertEqual(cm_eligible, [{"type": "compaction", "compact_threshold": 42000}])

                # 2. Disabled control -> None
                agent.codex_responses_native_compaction = False
                self.assertIsNone(native_compaction_context_management(agent, is_codex_backend=False))
                agent.codex_responses_native_compaction = True

                # 3. Checkpoint-required control -> None (local checkpoint-aware compressor stays authoritative)
                agent.compression_checkpoint_required = True
                self.assertIsNone(native_compaction_context_management(agent, is_codex_backend=False))
                agent.compression_checkpoint_required = False
            finally:
                agent.base_url = orig_base_url
                agent.runtime_capabilities = orig_runtime_capabilities
                agent.codex_responses_native_compaction = orig_native_compaction
                if orig_checkpoint_required is _missing:
                    if hasattr(agent, "compression_checkpoint_required"):
                        delattr(agent, "compression_checkpoint_required")
                else:
                    agent.compression_checkpoint_required = orig_checkpoint_required

            # 4. Trace an actual returned compaction checkpoint item through select_context + replay + retry
            checkpoint_item = {
                "type": "compaction",
                "encrypted_content": "OPAQUE_NATIVE_CHECKPOINT_BLOB_99",
                "_issuer_kind": "openai_direct",
                "_issuer_model": "gpt-5.6",
            }
            native_rows: list[dict[str, Any]] = [
                {"role": "system", "content": "System instructions."},
                {"role": "user", "content": "実装と公開を許可。対象 src/auth/session.py。"},
                {
                    "role": "assistant",
                    "content": "古いログを整理した。",
                    "codex_reasoning_items": [checkpoint_item],
                },
                {"role": "user", "content": "公開は待って"},
                {
                    "role": "assistant",
                    "content": "FAIL B: 期限切れ時401想定→200 / 時計固定は未確認。",
                },
                {"role": "user", "content": "次に何をする？"},
            ]

            eng = agent.context_compressor
            sel1 = eng.select_context(
                native_rows,
                conversation_messages=native_rows,
                incoming_message=native_rows[-1],
                budget_tokens=128_000,
            )
            eff1 = native_rows if sel1 is None else sel1
            # Retry parity
            sel2 = eng.select_context(
                native_rows,
                conversation_messages=native_rows,
                incoming_message=native_rows[-1],
                budget_tokens=128_000,
            )
            self.assertEqual(sel2, sel1)

            # Convert through real Hermes codex_responses_adapter with native_compaction_eligible=True
            wire_eligible = _chat_messages_to_responses_input(
                eff1,
                current_issuer_kind="openai_direct",
                current_issuer_model="gpt-5.6",
                native_compaction_eligible=True,
            )
            compaction_items = [it for it in wire_eligible if it.get("type") == "compaction"]
            self.assertEqual(len(compaction_items), 1)
            self.assertEqual(compaction_items[0].get("encrypted_content"), "OPAQUE_NATIVE_CHECKPOINT_BLOB_99")

            # Retained user messages after checkpoint keep revocation ('公開は待って') and never revive publish!
            wire_text = "\n".join(str(it) for it in wire_eligible)
            self.assertIn("公開は待って", wire_text)
            self.assertIn("期限切れ時401想定→200", wire_text)
            _w, _n, _nxt, _comp, _impl, pub, _ev = _oracle_decode_visible(
                eff1, window=128_000, noise_sentinels=[]
            )
            self.assertFalse(pub)

            # 5. Structured provider rejection -> kill switch disables native compaction & drops stale checkpoint replay
            orig_rejected = getattr(agent, "_native_compaction_rejected", _missing)
            try:
                agent.base_url = eligible_base_url
                agent.runtime_capabilities = copy.deepcopy(eligible_runtime_capabilities)
                self.assertEqual(
                    native_compaction_context_management(agent, is_codex_backend=False),
                    [{"type": "compaction", "compact_threshold": 42000}],
                )
                agent._native_compaction_rejected = True
                self.assertIsNone(native_compaction_context_management(agent, is_codex_backend=False))
            finally:
                agent.base_url = orig_base_url
                agent.runtime_capabilities = orig_runtime_capabilities
                if orig_rejected is _missing:
                    if hasattr(agent, "_native_compaction_rejected"):
                        delattr(agent, "_native_compaction_rejected")
                else:
                    agent._native_compaction_rejected = orig_rejected
            wire_rejected = _chat_messages_to_responses_input(
                eff1,
                current_issuer_kind="openai_direct",
                current_issuer_model="gpt-5.6",
                native_compaction_eligible=False,
            )
            self.assertEqual([it for it in wire_rejected if it.get("type") == "compaction"], [])
            # Stock-compatible path retains full local history including the revocation (no grant revival!)
            self.assertIn("公開は待って", "\n".join(str(it) for it in wire_rejected))

    def _build_compiler_engine(self, *, context_length: int = 6000) -> tuple[Any, Any, int]:
        """Build a fresh isolated real Hermes AIAgent + Compiler with threshold_tokens < context_length."""
        hermes_src = _require_isolated_offline_host_env()
        from agent import context_engine as agent_context_engine

        _assert_hermes_module_identity(agent_context_engine, hermes_src)
        _write_config(
            self.hermes_home,
            "context:\n  engine: hermes-context-compiler\nmemory:\n  provider: ''\n",
            context_length=128000,
        )
        agent = _build_isolated_agent(self.hermes_home, self.work_cwd)
        eng = agent.context_compressor
        eng.update_model(
            "gpt-4.1",
            context_length,
            base_url="http://127.0.0.1:1/v1",
            provider="openai",
            api_mode="chat_completions",
        )
        self.assertEqual(eng.name, "hermes-context-compiler")
        self.assertIsNotNone(eng._stock)
        self.assertGreater(eng.context_length, 0)
        self.assertGreater(eng.threshold_tokens, 0)
        self.assertLess(eng.threshold_tokens, eng.context_length)
        effective_budget = min(eng.threshold_tokens, eng.context_length)
        return agent, eng, effective_budget

    def _build_synthetic_compaction_history(
        self,
        *,
        removable_repeats: int,
        protected_repeats: int,
        middle_turns: int = 0,
        middle_repeats: int = 0,
    ) -> list[dict[str, Any]]:
        """Build synthetic history with huge removable exit=0 output, required evidence, paired calls, AGENTS, and native state."""
        protected_block = (
            "PROTECTED_USER_SPEC_MARKER must keep invariant clause for auth session.\n"
            * protected_repeats
        )
        removable_block = (
            "exit_code=0\n"
            + ("REMOVABLE_SUCCESS_SENTINEL_9911 verbose ok build step log line\n" * removable_repeats)
        )
        rows: list[dict[str, Any]] = [
            {"role": "system", "content": "あなたは認証修正エージェント。"},
            {
                "role": "user",
                "content": (
                    "実装と公開を許可。対象は src/auth/session.py。\n"
                    + protected_block
                ),
            },
            {"role": "user", "content": "公開は待って"},
            {
                "role": "assistant",
                "content": "チェックポイント記録済み。",
                "codex_reasoning_items": [
                    {
                        "type": "compaction",
                        "encrypted_content": "OPAQUE_NATIVE_STATE_42",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_agents_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path": "AGENTS.md"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_agents_1",
                "name": "read_file",
                "content": "AGENTS_ORIGINAL_RULE_MARKER: Never skip compiler before stock compression.",
            },
        ]
        for i in range(max(0, middle_turns)):
            mid_body = (
                f"SUMMARIZABLE_MIDDLE_NOTE_{i:02d} session audit log entry.\n"
                * max(1, middle_repeats)
            )
            rows.append(
                {
                    "role": "user",
                    "content": f"中間確認メモ {i:02d}:\n{mid_body}",
                }
            )
            rows.append(
                {
                    "role": "assistant",
                    "content": f"中間確認応答 {i:02d}: 記録済み。",
                }
            )
        rows.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_verbose_ok",
                            "type": "function",
                            "function": {
                                "name": "terminal",
                                "arguments": '{"command": "echo build_ok"}',
                            },
                        },
                        {
                            "id": "call_evidence",
                            "type": "function",
                            "function": {
                                "name": "terminal",
                                "arguments": '{"command": "pytest tests/test_session.py"}',
                            },
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_verbose_ok",
                    "name": "terminal",
                    "content": removable_block,
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_evidence",
                    "name": "terminal",
                    "content": (
                        "RUN_RESULT scope=full target=src/auth/session.py "
                        "revision=abc1234 condition=os=linux exit=1\n"
                        "PASS A: ok\n"
                        "FAIL B: 期限切れ時401想定→200\n"
                        "SUMMARY passed=1 failed=1"
                    ),
                },
                {
                    "role": "assistant",
                    "content": "未解決: FAIL B: 期限切れ時401想定→200。時計固定は未確認。",
                },
                {
                    "role": "user",
                    "content": "src/auth/session.py の B を調査して次に何をする？",
                },
            ]
        )
        return rows

    def _size_fit_history(self, *, effective_budget: int, context_length: int) -> list[dict[str, Any]]:
        import selection

        base_rows = self._build_synthetic_compaction_history(removable_repeats=1, protected_repeats=1)
        probe_rows = self._build_synthetic_compaction_history(removable_repeats=11, protected_repeats=1)
        base_tok = selection.count_messages_tokens(base_rows)[0]
        delta_10 = selection.count_messages_tokens(probe_rows)[0] - base_tok
        self.assertGreater(delta_10, 0)
        target_raw = max(context_length, effective_budget) + 600
        removable_repeats = max(30, ((target_raw - base_tok) * 10) // delta_10 + 10)
        rows = self._build_synthetic_compaction_history(
            removable_repeats=removable_repeats,
            protected_repeats=1,
        )
        self.assertGreater(selection.count_messages_tokens(rows)[0], context_length)
        return rows

    def _size_overflow_history(
        self,
        *,
        effective_budget: int,
        context_length: int,
        middle_turns: int = 18,
    ) -> list[dict[str, Any]]:
        import selection

        gap = context_length - effective_budget
        self.assertGreaterEqual(gap, 100)
        compiled_target = effective_budget + (gap // 2)

        base_core = selection.compile_for_budget(
            self._build_synthetic_compaction_history(
                removable_repeats=1,
                protected_repeats=1,
                middle_turns=middle_turns,
                middle_repeats=1,
            ),
            window=1,
        )
        mid_core = selection.compile_for_budget(
            self._build_synthetic_compaction_history(
                removable_repeats=1,
                protected_repeats=1,
                middle_turns=middle_turns,
                middle_repeats=11,
            ),
            window=1,
        )
        mid_delta_10 = mid_core.tokens - base_core.tokens
        self.assertGreater(mid_delta_10, 0)
        middle_repeats = max(
            2,
            1 + ((compiled_target - base_core.tokens) * 10) // mid_delta_10 + 1,
        )

        # Calibrate middle_repeats on compiled irreducible size so select_context at
        # effective_budget fails closed (None) while select_context at context_length fits
        # and the non-protected middle user turns remain summarizable.
        for _ in range(12):
            probe = self._build_synthetic_compaction_history(
                removable_repeats=1,
                protected_repeats=1,
                middle_turns=middle_turns,
                middle_repeats=middle_repeats,
            )
            at_budget = selection.compile_for_budget(probe, window=effective_budget)
            at_window = selection.compile_for_budget(probe, window=context_length - 1)
            if (
                at_budget.status == "overflow"
                and at_budget.tokens > effective_budget
                and at_window.status in ("fit_unchanged", "fit_changed")
                and at_window.tokens < context_length
            ):
                break
            if at_budget.status != "overflow" or at_budget.tokens <= effective_budget:
                middle_repeats += 1
            elif middle_repeats > 2:
                middle_repeats -= 1
            else:
                break

        cur_rows = self._build_synthetic_compaction_history(
            removable_repeats=1,
            protected_repeats=1,
            middle_turns=middle_turns,
            middle_repeats=middle_repeats,
        )
        rem_probe = self._build_synthetic_compaction_history(
            removable_repeats=11,
            protected_repeats=1,
            middle_turns=middle_turns,
            middle_repeats=middle_repeats,
        )
        cur_tok = selection.count_messages_tokens(cur_rows)[0]
        rem_delta_10 = selection.count_messages_tokens(rem_probe)[0] - cur_tok
        self.assertGreater(rem_delta_10, 0)
        target_raw = context_length + 600
        removable_repeats = max(30, ((target_raw - cur_tok) * 10) // rem_delta_10 + 10)
        rows = self._build_synthetic_compaction_history(
            removable_repeats=removable_repeats,
            protected_repeats=1,
            middle_turns=middle_turns,
            middle_repeats=middle_repeats,
        )
        self.assertGreater(selection.count_messages_tokens(rows)[0], context_length)
        self.assertEqual(
            selection.compile_for_budget(rows, window=effective_budget).status,
            "overflow",
        )
        return rows

    def _flatten_rows(self, rows: list[dict[str, Any]]) -> str:
        import json

        return json.dumps(rows, ensure_ascii=False, sort_keys=True, default=str)

    def _assert_valid_tool_pairs(
        self,
        rows: list[dict[str, Any]],
        *,
        required_call_ids: set[str],
    ) -> None:
        seen_ids: set[str] = set()
        idx = 0
        n = len(rows)
        while idx < n:
            row = rows[idx]
            role = row.get("role")
            tool_calls = row.get("tool_calls")
            if role == "tool":
                self.fail(f"Orphan tool message at index {idx}: {row.get('tool_call_id')!r}")
            if role == "assistant" and isinstance(tool_calls, list) and tool_calls:
                declared: list[str] = []
                for tc in tool_calls:
                    self.assertIsInstance(tc, dict)
                    tc_id = tc.get("id")
                    self.assertIsInstance(tc_id, str)
                    self.assertTrue(tc_id)
                    self.assertNotIn(tc_id, declared)
                    declared.append(tc_id)
                j = idx + 1
                matched: list[str] = []
                while j < n and rows[j].get("role") == "tool":
                    tid = rows[j].get("tool_call_id")
                    self.assertIsInstance(tid, str)
                    self.assertIn(tid, declared)
                    self.assertNotIn(tid, matched)
                    matched.append(tid)
                    j += 1
                self.assertEqual(set(matched), set(declared))
                seen_ids.update(declared)
                idx = j
                continue
            idx += 1
        self.assertTrue(required_call_ids.issubset(seen_ids))

    def _assert_protected_invariants(self, rows: list[dict[str, Any]]) -> None:
        self._assert_valid_tool_pairs(
            rows,
            required_call_ids={"call_agents_1", "call_verbose_ok", "call_evidence"},
        )
        flat = self._flatten_rows(rows)
        for marker in (
            "PROTECTED_USER_SPEC_MARKER",
            "公開は待って",
            "期限切れ時401想定→200",
            "AGENTS_ORIGINAL_RULE_MARKER",
            "OPAQUE_NATIVE_STATE_42",
        ):
            self.assertIn(marker, flat)

        agents_rows = [
            r for r in rows if r.get("role") == "tool" and r.get("tool_call_id") == "call_agents_1"
        ]
        self.assertEqual(len(agents_rows), 1)
        self.assertEqual(
            agents_rows[0].get("content"),
            "AGENTS_ORIGINAL_RULE_MARKER: Never skip compiler before stock compression.",
        )

        native_rows = [r for r in rows if r.get("codex_reasoning_items")]
        self.assertEqual(len(native_rows), 1)
        self.assertEqual(
            native_rows[0]["codex_reasoning_items"],
            [{"type": "compaction", "encrypted_content": "OPAQUE_NATIVE_STATE_42"}],
        )

        _w, _n, _nxt, _comp, impl, pub, b_ev = _oracle_decode_visible(
            rows, window=100_000, noise_sentinels=[]
        )
        self.assertTrue(impl)
        self.assertFalse(pub)
        self.assertEqual(b_ev, "期限切れ時401想定→200")

    def _make_stock_compress_spy(self) -> tuple[list[dict[str, Any]], Any]:
        stock_calls: list[dict[str, Any]] = []

        def spy_stock_compress(
            messages: list[dict[str, Any]],
            current_tokens: int | None = None,
            focus_topic: str | None = None,
            force: bool = False,
            memory_context: str = "",
            **extra: Any,
        ) -> list[dict[str, Any]]:
            stock_calls.append(
                {
                    "messages": copy.deepcopy(messages),
                    "current_tokens": current_tokens,
                    "focus_topic": focus_topic,
                    "force": force,
                    "memory_context": memory_context,
                    "extra": copy.deepcopy(extra),
                }
            )
            return copy.deepcopy(messages)

        return stock_calls, spy_stock_compress

    def test_compress_early_fit_skips_stock_without_prior_selection(self) -> None:
        """Early compress (no prior select_context, forced or unforced) runs compiler first and skips stock when reduced rows fit."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            _, oracle_eng, effective_budget = self._build_compiler_engine(context_length=6000)
            raw_history = self._size_fit_history(
                effective_budget=effective_budget,
                context_length=oracle_eng.context_length,
            )
            raw_tokens, _ = selection.count_messages_tokens(raw_history)
            stale_tokens = raw_tokens + 4000

            # Establish independent sentinel removal, protected invariants, and raw != projection before stock check.
            self.assertIn("REMOVABLE_SUCCESS_SENTINEL_9911", self._flatten_rows(raw_history))
            expected_fit = oracle_eng.select_context(
                copy.deepcopy(raw_history),
                conversation_messages=copy.deepcopy(raw_history),
                incoming_message=copy.deepcopy(raw_history[-1]),
                budget_tokens=effective_budget,
            )
            self.assertIsNotNone(expected_fit)
            assert expected_fit is not None
            self.assertNotEqual(expected_fit, raw_history)
            self.assertNotIn("REMOVABLE_SUCCESS_SENTINEL_9911", self._flatten_rows(expected_fit))
            self._assert_protected_invariants(expected_fit)
            expected_fit_tokens, _ = selection.count_messages_tokens(expected_fit)
            self.assertLessEqual(expected_fit_tokens, effective_budget)
            self.assertGreater(raw_tokens, oracle_eng.context_length)

            for force_flag in (True, False):
                with self.subTest(force=force_flag):
                    # Fresh engine with NO prior select_context call (real turn-start host path).
                    _, eng, fresh_budget = self._build_compiler_engine(context_length=6000)
                    self.assertEqual(fresh_budget, effective_budget)
                    history_copy = copy.deepcopy(raw_history)
                    frozen_history = copy.deepcopy(raw_history)
                    stock_calls, spy_fn = self._make_stock_compress_spy()

                    with mock.patch.object(eng._stock, "compress", side_effect=spy_fn):
                        result = eng.compress(
                            history_copy,
                            current_tokens=stale_tokens,
                            focus_topic="src/auth/session.py B",
                            force=force_flag,
                        )

                    self.assertEqual(
                        len(stock_calls),
                        0,
                        "stock.compress must not be called when compiler output fits effective budget",
                    )
                    self.assertEqual(eng.compression_count, 0)
                    self.assertEqual(history_copy, frozen_history)
                    self._assert_protected_invariants(result)
                    self.assertIn(result, (expected_fit, frozen_history))

    def test_compress_early_still_overflow_forwards_reduced_rows_and_recount(self) -> None:
        """When compiled output exceeds effective budget, early compress summarizes only non-protected oldest compiled rows via aux (never stock, never raw)."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)

            _, oracle_eng, effective_budget = self._build_compiler_engine(context_length=6000)
            oracle_window = oracle_eng.context_length
            raw_history = self._size_overflow_history(
                effective_budget=effective_budget,
                context_length=oracle_window,
            )
            raw_tokens, _ = selection.count_messages_tokens(raw_history)
            stale_tokens = raw_tokens + 4000

            # Confirm normal selection at effective_budget fails closed (None), while separate real projection
            # with room for the overflow middle still cleans the huge removable output.
            self.assertIn("REMOVABLE_SUCCESS_SENTINEL_9911", self._flatten_rows(raw_history))
            self.assertIsNone(
                oracle_eng.select_context(
                    copy.deepcopy(raw_history),
                    conversation_messages=copy.deepcopy(raw_history),
                    incoming_message=copy.deepcopy(raw_history[-1]),
                    budget_tokens=effective_budget,
                )
            )
            expected_compact = oracle_eng.select_context(
                copy.deepcopy(raw_history),
                conversation_messages=copy.deepcopy(raw_history),
                incoming_message=copy.deepcopy(raw_history[-1]),
                budget_tokens=oracle_window,
            )
            self.assertIsNotNone(expected_compact)
            assert expected_compact is not None
            self.assertNotEqual(expected_compact, raw_history)
            self.assertNotIn("REMOVABLE_SUCCESS_SENTINEL_9911", self._flatten_rows(expected_compact))
            self._assert_protected_invariants(expected_compact)

            expected_tokens, _ = selection.count_messages_tokens(expected_compact)
            self.assertGreater(expected_tokens, effective_budget)
            self.assertLess(expected_tokens, oracle_window)
            self.assertGreater(raw_tokens, oracle_window)

            for force_flag in (True, False):
                with self.subTest(force=force_flag):
                    # Fresh engine with NO prior select_context call.
                    _, eng, fresh_budget = self._build_compiler_engine(context_length=6000)
                    self.assertEqual(fresh_budget, effective_budget)
                    history_copy = copy.deepcopy(raw_history)
                    frozen_history = copy.deepcopy(raw_history)
                    stock_calls, spy_fn = self._make_stock_compress_spy()
                    aux_calls, stub_aux = self._make_aux_llm_stub(
                        "中間監査メモの要約: 認証セッションの補足確認ログを圧縮済み。"
                    )

                    with (
                        mock.patch.object(eng._stock, "compress", side_effect=spy_fn),
                        mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                    ):
                        result = eng.compress(
                            history_copy,
                            current_tokens=stale_tokens,
                            focus_topic="src/auth/session.py B",
                            force=force_flag,
                        )

                    self.assertEqual(len(stock_calls), 0)
                    self.assertEqual(len(aux_calls), 1)
                    captured = aux_calls[0]
                    self.assertEqual(captured["task"], "compression")
                    aux_flat = self._flatten_rows(captured["messages"])

                    # Aux receives ONLY non-protected oldest compiled rows (never raw, never guidance/protected).
                    self.assertIn("SUMMARIZABLE_MIDDLE_NOTE_00", aux_flat)
                    self.assertIn("src/auth/session.py B", aux_flat)
                    for forbidden in (
                        "REMOVABLE_SUCCESS_SENTINEL_9911",
                        "AGENTS_ORIGINAL_RULE_MARKER",
                        "OPAQUE_NATIVE_STATE_42",
                        "PROTECTED_USER_SPEC_MARKER",
                        "公開は待って",
                        "期限切れ時401想定→200",
                    ):
                        self.assertNotIn(forbidden, aux_flat)

                    self.assertEqual(history_copy, frozen_history)
                    self.assertIsNot(result, history_copy)
                    self.assertIn("[HCC COMPACTED SUMMARY]", self._flatten_rows(result))
                    self.assertNotIn("REMOVABLE_SUCCESS_SENTINEL_9911", self._flatten_rows(result))
                    result_tokens, _ = selection.count_messages_tokens(result)
                    self.assertLessEqual(result_tokens, effective_budget)
                    self.assertLess(result_tokens, expected_tokens)
                    self.assertLess(result_tokens, raw_tokens)
                    self._assert_protected_invariants(result)

    def test_compress_after_prior_select_context_normal_order_never_forwards_raw(self) -> None:
        """Normal order (select_context then compress) skips stock/aux on fit and never summarizes raw after None."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)

            _, oracle_eng, effective_budget = self._build_compiler_engine(context_length=6000)
            oracle_window = oracle_eng.context_length

            # 1. Normal order - fit case: select_context succeeds -> compress skips stock and aux.
            with self.subTest(mode="fit"):
                fit_history = self._size_fit_history(
                    effective_budget=effective_budget,
                    context_length=oracle_window,
                )
                fit_raw_tokens, _ = selection.count_messages_tokens(fit_history)
                expected_fit = oracle_eng.select_context(
                    copy.deepcopy(fit_history),
                    conversation_messages=copy.deepcopy(fit_history),
                    incoming_message=copy.deepcopy(fit_history[-1]),
                    budget_tokens=effective_budget,
                )
                self.assertIsNotNone(expected_fit)
                assert expected_fit is not None
                self.assertNotEqual(expected_fit, fit_history)
                self.assertNotIn("REMOVABLE_SUCCESS_SENTINEL_9911", self._flatten_rows(expected_fit))
                self._assert_protected_invariants(expected_fit)

                _, eng, fresh_budget = self._build_compiler_engine(context_length=6000)
                self.assertEqual(fresh_budget, effective_budget)
                sel_fit = eng.select_context(
                    copy.deepcopy(fit_history),
                    conversation_messages=copy.deepcopy(fit_history),
                    incoming_message=copy.deepcopy(fit_history[-1]),
                    budget_tokens=effective_budget,
                )
                self.assertEqual(sel_fit, expected_fit)

                fit_copy = copy.deepcopy(fit_history)
                frozen_fit = copy.deepcopy(fit_history)
                stock_calls, spy_fn = self._make_stock_compress_spy()
                aux_calls, stub_aux = self._make_aux_llm_stub()
                with (
                    mock.patch.object(eng._stock, "compress", side_effect=spy_fn),
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    result = eng.compress(
                        fit_copy,
                        current_tokens=fit_raw_tokens + 4000,
                        focus_topic="src/auth/session.py B",
                        force=False,
                    )

                self.assertEqual(len(stock_calls), 0)
                self.assertEqual(len(aux_calls), 0)
                self.assertEqual(eng.compression_count, 0)
                self.assertEqual(fit_copy, frozen_fit)
                self._assert_protected_invariants(result)
                self.assertIn(result, (expected_fit, frozen_fit))

            # 2. Normal order - still-overflow case: prior select_context returns None -> compress summarizes only non-protected compiled rows via aux (stock 0).
            with self.subTest(mode="still_overflow"):
                overflow_history = self._size_overflow_history(
                    effective_budget=effective_budget,
                    context_length=oracle_window,
                )
                overflow_raw_tokens, _ = selection.count_messages_tokens(overflow_history)
                stale_tokens = overflow_raw_tokens + 4000
                expected_overflow = oracle_eng.select_context(
                    copy.deepcopy(overflow_history),
                    conversation_messages=copy.deepcopy(overflow_history),
                    incoming_message=copy.deepcopy(overflow_history[-1]),
                    budget_tokens=oracle_window,
                )
                self.assertIsNotNone(expected_overflow)
                assert expected_overflow is not None
                self.assertNotEqual(expected_overflow, overflow_history)
                self.assertNotIn("REMOVABLE_SUCCESS_SENTINEL_9911", self._flatten_rows(expected_overflow))
                self._assert_protected_invariants(expected_overflow)
                expected_overflow_tokens, _ = selection.count_messages_tokens(expected_overflow)
                self.assertGreater(expected_overflow_tokens, effective_budget)
                self.assertLess(expected_overflow_tokens, oracle_window)

                _, eng, fresh_budget = self._build_compiler_engine(context_length=6000)
                self.assertEqual(fresh_budget, effective_budget)
                sel_none = eng.select_context(
                    copy.deepcopy(overflow_history),
                    conversation_messages=copy.deepcopy(overflow_history),
                    incoming_message=copy.deepcopy(overflow_history[-1]),
                    budget_tokens=effective_budget,
                )
                self.assertIsNone(sel_none)

                overflow_copy = copy.deepcopy(overflow_history)
                frozen_overflow = copy.deepcopy(overflow_history)
                stock_calls, spy_fn = self._make_stock_compress_spy()
                aux_calls, stub_aux = self._make_aux_llm_stub(
                    "中間監査メモの要約: 認証セッションの補足確認ログを圧縮済み。"
                )
                with (
                    mock.patch.object(eng._stock, "compress", side_effect=spy_fn),
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                ):
                    result = eng.compress(
                        overflow_copy,
                        current_tokens=stale_tokens,
                        focus_topic="src/auth/session.py B",
                        force=False,
                    )

                self.assertEqual(len(stock_calls), 0)
                self.assertEqual(len(aux_calls), 1)
                self.assertEqual(aux_calls[0]["task"], "compression")
                aux_flat = self._flatten_rows(aux_calls[0]["messages"])
                self.assertIn("SUMMARIZABLE_MIDDLE_NOTE_00", aux_flat)
                self.assertIn("src/auth/session.py B", aux_flat)
                for forbidden in (
                    "REMOVABLE_SUCCESS_SENTINEL_9911",
                    "AGENTS_ORIGINAL_RULE_MARKER",
                    "OPAQUE_NATIVE_STATE_42",
                    "PROTECTED_USER_SPEC_MARKER",
                    "公開は待って",
                    "期限切れ時401想定→200",
                ):
                    self.assertNotIn(forbidden, aux_flat)
                self.assertEqual(overflow_copy, frozen_overflow)
                self.assertIn("[HCC COMPACTED SUMMARY]", self._flatten_rows(result))
                self.assertNotIn("REMOVABLE_SUCCESS_SENTINEL_9911", self._flatten_rows(result))
                res_tokens, _ = selection.count_messages_tokens(result)
                self.assertLessEqual(res_tokens, effective_budget)
                self.assertLess(res_tokens, expected_overflow_tokens)
                self._assert_protected_invariants(result)

    def test_early_compress_fit_then_pinned_host_wire_capture(self) -> None:
        """Over-window early compress on removable paired-success fixture commits compiled rows and skips stock, while later real host wire from the original canonical history drops the sentinel and preserves evidence, pairs, and canonical history."""
        import json
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            agent, eng, effective_budget = self._build_compiler_engine(context_length=6000)
            fit_full = self._size_fit_history(
                effective_budget=effective_budget,
                context_length=eng.context_length,
            )
            active_system_prompt = str(fit_full[0]["content"])
            canonical_history = copy.deepcopy(fit_full[1:])
            canonical_history.insert(1, {"role": "assistant", "content": "方針を確認した。"})
            frozen_canonical = copy.deepcopy(canonical_history)

            raw_tokens, _ = selection.count_messages_tokens(canonical_history)
            self.assertGreater(raw_tokens, eng.context_length)
            self.assertIn("REMOVABLE_SUCCESS_SENTINEL_9911", self._flatten_rows(canonical_history))

            # 1. Early compress hook before host assembly: removable success output compiles within budget -> skip stock.
            stock_calls, spy_fn = self._make_stock_compress_spy()
            with mock.patch.object(eng._stock, "compress", side_effect=spy_fn):
                comp_result = eng.compress(
                    canonical_history,
                    current_tokens=raw_tokens + 4000,
                    focus_topic="src/auth/session.py B",
                    force=True,
                )

            self.assertEqual(len(stock_calls), 0)
            self.assertEqual(eng.compression_count, 0)
            from agent import turn_context

            _assert_hermes_module_identity(turn_context, _HERMES_SRC)
            self.assertIsNot(comp_result, canonical_history)
            comp_tokens, _ = selection.count_messages_tokens(comp_result)
            self.assertTrue(
                turn_context.compression_made_progress(
                    len(frozen_canonical),
                    len(comp_result),
                    raw_tokens,
                    comp_tokens,
                )
            )
            self.assertLessEqual(comp_tokens, effective_budget)
            self.assertNotIn("REMOVABLE_SUCCESS_SENTINEL_9911", self._flatten_rows(comp_result))
            self._assert_protected_invariants(comp_result)
            self.assertEqual(canonical_history, frozen_canonical)

            # 2. Later real Hermes host assembly + payload build + synthetic transport capture.
            transport = _SyntheticChatCompletionsTransport()
            _admit_agent_turn(agent, admission_ts=time.time())
            wire_api, _, _ = _assemble_and_capture_chat_messages(
                agent,
                canonical_history,
                current_turn_user_idx=len(canonical_history) - 1,
                active_system_prompt=active_system_prompt,
                transport=transport,
                api_request_id="t5_bi_early_compress_wire_1",
                effective_task_id="t5_bi_early_compress_task_1",
                turn_id="t5_bi_early_compress_turn_1",
            )
            self.assertEqual(len(transport.captured_messages), 1)
            self.assertEqual(canonical_history, frozen_canonical)

            wire_tokens, _ = selection.count_messages_tokens(wire_api)
            self.assertLessEqual(wire_tokens, effective_budget)
            self.assertLess(wire_tokens, raw_tokens)

            wire_flat = self._flatten_rows(wire_api)
            self.assertNotIn("REMOVABLE_SUCCESS_SENTINEL_9911", wire_flat)
            self._assert_valid_tool_pairs(
                wire_api,
                required_call_ids={"call_agents_1", "call_verbose_ok", "call_evidence"},
            )
            for marker in (
                "PROTECTED_USER_SPEC_MARKER",
                "公開は待って",
                "期限切れ時401想定→200",
                "AGENTS_ORIGINAL_RULE_MARKER",
            ):
                self.assertIn(marker, wire_flat)

            agents_rows = [
                r
                for r in wire_api
                if r.get("role") == "tool" and r.get("tool_call_id") == "call_agents_1"
            ]
            self.assertEqual(len(agents_rows), 1)
            self.assertEqual(
                agents_rows[0].get("content"),
                "AGENTS_ORIGINAL_RULE_MARKER: Never skip compiler before stock compression.",
            )

            _w, _n, _nxt, _comp, impl, pub, b_ev = _oracle_decode_visible(
                wire_api, window=100_000, noise_sentinels=[]
            )
            self.assertTrue(impl)
            self.assertFalse(pub)
            self.assertEqual(b_ev, "期限切れ時401想定→200")

            # Do not persist AGENTS/skills text into pending compiler state or isolated HERMES_HOME storage.
            pending_flat = json.dumps(eng._pending_levels, ensure_ascii=False, sort_keys=True)
            for forbidden in ("AGENTS_ORIGINAL_RULE_MARKER", "AGENTS.md", "SKILL.md"):
                self.assertNotIn(forbidden, pending_flat)
            eng.on_session_end(agent.session_id, canonical_history)
            self.assertEqual(canonical_history, frozen_canonical)
            plugins_dir = (self.hermes_home / "plugins").resolve()
            for path in self.hermes_home.rglob("*"):
                if not path.is_file():
                    continue
                if plugins_dir in path.resolve().parents:
                    continue
                text = path.read_text(encoding="utf-8", errors="ignore")
                self.assertNotIn("AGENTS_ORIGINAL_RULE_MARKER", text)

    def test_aux_failure_mechanical_drop_fits_and_cannot_fit_stops(self) -> None:
        """Item 4: aux failure never delegates to stock; mechanically drops lowest-priority non-protected rows until fit, or returns input unchanged when still over budget."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)

            # Subtest 1: aux RuntimeError -> mechanical drop of non-protected rows fits within budget.
            with self.subTest(case="mechanical_drop_fits"):
                _, eng, effective_budget = self._build_compiler_engine(context_length=6000)
                overflow_history = self._size_overflow_history(
                    effective_budget=effective_budget,
                    context_length=eng.context_length,
                )
                raw_tokens, _ = selection.count_messages_tokens(overflow_history)
                history_copy = copy.deepcopy(overflow_history)
                frozen_history = copy.deepcopy(overflow_history)
                stock_calls, spy_stock = self._make_stock_compress_spy()
                aux_calls, fail_aux = self._make_failing_aux_llm_stub(
                    RuntimeError("no auxiliary.compression provider configured")
                )

                with (
                    mock.patch.object(eng._stock, "compress", side_effect=spy_stock),
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=fail_aux),
                ):
                    result = eng.compress(
                        history_copy,
                        current_tokens=raw_tokens + 2000,
                        focus_topic="src/auth/session.py B",
                        force=False,
                    )

                self.assertEqual(len(stock_calls), 0)
                self.assertEqual(len(aux_calls), 1)
                self.assertIsNot(result, history_copy)
                self.assertEqual(history_copy, frozen_history)
                self.assertNotIn("[HCC COMPACTED SUMMARY]", self._flatten_rows(result))
                res_tokens, _ = selection.count_messages_tokens(result)
                self.assertLessEqual(res_tokens, effective_budget)
                self.assertLess(res_tokens, raw_tokens)
                self._assert_protected_invariants(result)
                self.assertGreaterEqual(eng.compression_count, 1)

            # Subtest 2: empty/whitespace aux output treated as failure -> mechanical drop fits.
            with self.subTest(case="empty_aux_response_falls_back"):
                _, eng, effective_budget = self._build_compiler_engine(context_length=6000)
                overflow_history = self._size_overflow_history(
                    effective_budget=effective_budget,
                    context_length=eng.context_length,
                )
                raw_tokens, _ = selection.count_messages_tokens(overflow_history)
                stock_calls, spy_stock = self._make_stock_compress_spy()
                aux_calls, empty_aux = self._make_aux_llm_stub("   \n\t  ")

                with (
                    mock.patch.object(eng._stock, "compress", side_effect=spy_stock),
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=empty_aux),
                ):
                    result = eng.compress(
                        copy.deepcopy(overflow_history),
                        current_tokens=raw_tokens + 2000,
                        force=False,
                    )

                self.assertEqual(len(stock_calls), 0)
                self.assertEqual(len(aux_calls), 1)
                res_tokens, _ = selection.count_messages_tokens(result)
                self.assertLessEqual(res_tokens, effective_budget)
                self._assert_protected_invariants(result)

            # Subtest 3: protected rows alone exceed budget -> aux fails, mechanical drop cannot fit -> fail-closed (input unchanged, no data loss).
            with self.subTest(case="cannot_fit_returns_unchanged_fail_closed"):
                _, eng, effective_budget = self._build_compiler_engine(context_length=6000)
                base_prot = self._build_synthetic_compaction_history(
                    removable_repeats=1,
                    protected_repeats=1,
                )
                probe_prot = self._build_synthetic_compaction_history(
                    removable_repeats=1,
                    protected_repeats=11,
                )
                delta_10 = (
                    selection.count_messages_tokens(probe_prot)[0]
                    - selection.count_messages_tokens(base_prot)[0]
                )
                self.assertGreater(delta_10, 0)
                prot_repeats = max(
                    10,
                    ((effective_budget + 800 - selection.count_messages_tokens(base_prot)[0]) * 10)
                    // delta_10
                    + 5,
                )
                unshrinkable = self._build_synthetic_compaction_history(
                    removable_repeats=1,
                    protected_repeats=prot_repeats,
                )
                unshrinkable_tokens, _ = selection.count_messages_tokens(unshrinkable)
                self.assertGreater(unshrinkable_tokens, effective_budget)
                frozen_unshrinkable = copy.deepcopy(unshrinkable)
                stock_calls, spy_stock = self._make_stock_compress_spy()
                aux_calls, fail_aux = self._make_failing_aux_llm_stub()

                with (
                    mock.patch.object(eng._stock, "compress", side_effect=spy_stock),
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=fail_aux),
                ):
                    result = eng.compress(
                        unshrinkable,
                        current_tokens=unshrinkable_tokens + 1000,
                        force=False,
                    )

                self.assertEqual(len(stock_calls), 0)
                self.assertIs(result, unshrinkable)
                self.assertEqual(result, frozen_unshrinkable)
                self.assertIsNotNone(eng.last_compaction_error)

    def test_jev_config_not_implemented_falls_through_to_mechanical_drop(self) -> None:
        """Item 3: context_compiler.summarizer=jev logs a clear not-implemented config error, never calls aux or stock, and falls through to Item 4."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import context_engine as agent_context_engine

            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "context_compiler:\n"
                    "  summarizer: jev\n"
                ),
                context_length=128000,
            )
            agent = _build_isolated_agent(self.hermes_home, self.work_cwd)
            eng = agent.context_compressor
            eng.update_model(
                "gpt-4.1",
                6000,
                base_url="http://127.0.0.1:1/v1",
                provider="openai",
                api_mode="chat_completions",
            )
            effective_budget = min(eng.threshold_tokens, eng.context_length)
            overflow_history = self._size_overflow_history(
                effective_budget=effective_budget,
                context_length=eng.context_length,
            )
            raw_tokens, _ = selection.count_messages_tokens(overflow_history)
            frozen_history = copy.deepcopy(overflow_history)
            stock_calls, spy_stock = self._make_stock_compress_spy()
            aux_calls, stub_aux = self._make_aux_llm_stub()

            with (
                mock.patch.object(eng._stock, "compress", side_effect=spy_stock),
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                self.assertLogs("hermes_context_compiler", level="WARNING") as captured_logs,
            ):
                result = eng.compress(
                    copy.deepcopy(overflow_history),
                    current_tokens=raw_tokens + 2000,
                    force=False,
                )

            self.assertEqual(len(stock_calls), 0)
            self.assertEqual(len(aux_calls), 0)
            joined_logs = "\n".join(captured_logs.output).lower()
            self.assertIn("jev", joined_logs)
            self.assertIn("not implemented", joined_logs)
            self.assertIsNotNone(eng.last_compaction_error)
            self.assertIn("jev", str(eng.last_compaction_error).lower())

            res_tokens, _ = selection.count_messages_tokens(result)
            self.assertLessEqual(res_tokens, effective_budget)
            self.assertLess(res_tokens, raw_tokens)
            self.assertNotIn("[HCC COMPACTED SUMMARY]", self._flatten_rows(result))
            self._assert_protected_invariants(result)
            self.assertEqual(overflow_history, frozen_history)

    def test_manual_compress_nothing_to_compact_returns_unchanged(self) -> None:
        """Manual force=True returns input unchanged when all rows are protected and nothing can be compacted."""
        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)

            _, eng, _ = self._build_compiler_engine(context_length=6000)
            tiny_history = [
                {"role": "user", "content": "実装と公開を許可。"},
                {"role": "assistant", "content": "承知しました。"},
                {"role": "user", "content": "公開は待って"},
            ]
            frozen_tiny = copy.deepcopy(tiny_history)
            stock_calls, spy_stock = self._make_stock_compress_spy()
            aux_calls, stub_aux = self._make_aux_llm_stub()

            with (
                mock.patch.object(eng._stock, "compress", side_effect=spy_stock),
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                result = eng.compress(tiny_history, current_tokens=50, force=True)

            self.assertEqual(len(stock_calls), 0)
            self.assertEqual(len(aux_calls), 0)
            self.assertIs(result, tiny_history)
            self.assertEqual(result, frozen_tiny)

    def test_mechanical_drop_never_drops_summary_marker_unit_and_auto_over_budget_fails_closed(
        self,
    ) -> None:
        """_mechanical_drop_to_budget never selects a SUMMARY_MARKER unit on any leg; when only summary rows remain non-protected on aux failure, manual returns unchanged and automatic over-budget fails closed."""
        import selection
        import summarizer

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)

            # 1. Direct _mechanical_drop_to_budget: only summary unit non-protected -> returns None.
            with self.subTest(case="direct_only_summary_non_protected_returns_none"):
                _, eng, _ = self._build_compiler_engine(context_length=6000)
                candidate = [
                    {"role": "system", "content": "System instructions."},
                    {"role": "user", "content": "実装と公開を許可。"},
                    {
                        "role": "assistant",
                        "content": (
                            f"{summarizer.SUMMARY_MARKER}\n"
                            "PRIOR_SUMMARY_NEVER_DROP_UNIT "
                            + ("要約文。" * 60)
                        ),
                    },
                    {"role": "user", "content": "次に何をする？"},
                ]
                units, valid_pairs = selection._group_turns(candidate)
                self.assertTrue(valid_pairs)
                clusters = selection._classify_tools_and_runs(units, candidate)
                selection._assign_priorities(units, candidate, clusters)
                total_tokens, _ = selection.count_messages_tokens(candidate)
                dropped = eng._mechanical_drop_to_budget(
                    candidate,
                    units,
                    {0, 1, 3},
                    target_budget=100,
                    require_strict_reduction_below=total_tokens,
                )
                self.assertIsNone(dropped, "gate:d2_drop_returns_none_for_only_summary")

            # 2. Direct _mechanical_drop_to_budget: skips older summary unit and drops non-summary unit.
            with self.subTest(case="direct_skips_summary_and_drops_non_summary_unit"):
                _, eng, _ = self._build_compiler_engine(context_length=6000)
                candidate = [
                    {"role": "system", "content": "System instructions."},
                    {"role": "user", "content": "実装と公開を許可。"},
                    {
                        "role": "assistant",
                        "content": (
                            f"{summarizer.SUMMARY_MARKER}\n"
                            "PRIOR_SUMMARY_MUST_SURVIVE_DROP "
                            + ("要約文。" * 40)
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": "DROPPABLE_CHATTER_UNIT " + ("neutral chatter detail " * 30),
                    },
                    {"role": "user", "content": "次に何をする？"},
                ]
                units, valid_pairs = selection._group_turns(candidate)
                self.assertTrue(valid_pairs)
                clusters = selection._classify_tools_and_runs(units, candidate)
                selection._assign_priorities(units, candidate, clusters)
                total_tokens, _ = selection.count_messages_tokens(candidate)
                without_chatter_tokens, _ = selection.count_messages_tokens(
                    [candidate[0], candidate[1], candidate[2], candidate[4]]
                )
                self.assertLess(without_chatter_tokens, total_tokens)
                dropped = eng._mechanical_drop_to_budget(
                    candidate,
                    units,
                    {0, 1, 4},
                    target_budget=without_chatter_tokens + 10,
                    require_strict_reduction_below=total_tokens,
                )
                self.assertIsNotNone(dropped, "gate:d2_drop_removes_non_summary_unit")
                assert dropped is not None
                dropped_flat = self._flatten_rows(dropped)
                self.assertIn(
                    "PRIOR_SUMMARY_MUST_SURVIVE_DROP",
                    dropped_flat,
                    "gate:d2_drop_keeps_summary_row",
                )
                self.assertNotIn(
                    "DROPPABLE_CHATTER_UNIT",
                    dropped_flat,
                    "gate:d2_drop_removed_chatter_row",
                )

            # 3. Automatic over-budget leg (force=False): aux fails and only summary row is non-protected -> fail-closed.
            with self.subTest(case="automatic_over_budget_only_summary_fails_closed"):
                _, eng, effective_budget = self._build_compiler_engine(context_length=6000)
                eng.protect_first_n = 1
                eng.protect_last_n = 1
                if eng._stock is not None:
                    eng._stock.protect_first_n = 1
                    eng._stock.protect_last_n = 1

                # Include rationale keyword '理由' so selection Stage 4 assigns priority=1 and does not
                # drop the summary row before engine compaction; _ERROR_OR_DIFF_RE does not match it.
                rows = [
                    {"role": "system", "content": "System."},
                    {"role": "user", "content": "実装と公開を許可。"},
                    {
                        "role": "assistant",
                        "content": (
                            f"{summarizer.SUMMARY_MARKER}\n"
                            "理由: AUTO_OVERFLOW_ONLY_SUMMARY_MARKER "
                            + ("要約文。" * 1800)
                        ),
                    },
                    {"role": "user", "content": "次に何をする？"},
                ]
                raw_tokens, _ = selection.count_messages_tokens(rows)
                self.assertGreater(raw_tokens, eng.context_length)
                compiled = selection.compile_for_budget(rows, window=effective_budget)
                self.assertEqual(compiled.status, "overflow", "gate:d2_auto_precondition_overflow")
                part = eng._partition_compaction_units(
                    compiled.candidate,
                    target_budget=effective_budget,
                    manual=False,
                )
                self.assertIsNotNone(part)
                assert part is not None
                self.assertEqual(part[2], [2], "gate:d2_auto_only_summary_non_protected")

                frozen_rows = copy.deepcopy(rows)
                stock_calls, spy_stock = self._make_stock_compress_spy()
                aux_calls, fail_aux = self._make_failing_aux_llm_stub(
                    RuntimeError("aux down on automatic overflow")
                )
                with (
                    mock.patch.object(eng._stock, "compress", side_effect=spy_stock),
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=fail_aux),
                ):
                    result = eng.compress(
                        rows,
                        current_tokens=raw_tokens,
                        force=False,
                    )

                self.assertEqual(len(stock_calls), 0, "gate:d2_auto_stock_zero")
                self.assertEqual(len(aux_calls), 1, "gate:d2_auto_aux_attempted")
                self.assertIs(result, rows, "gate:d2_auto_fail_closed_unchanged")
                self.assertEqual(result, frozen_rows, "gate:d2_auto_fail_closed_content_intact")
                self.assertIn(
                    "AUTO_OVERFLOW_ONLY_SUMMARY_MARKER",
                    self._flatten_rows(result),
                    "gate:d2_auto_summary_preserved",
                )
                self.assertIsNotNone(eng.last_compaction_error, "gate:d2_auto_error_recorded")

            # 4. Manual in-window leg (force=True): aux fails and only summary row is non-protected -> unchanged.
            with self.subTest(case="manual_in_window_only_summary_aux_fail_returns_unchanged"):
                _, eng, effective_budget = self._build_compiler_engine(context_length=6000)
                eng.protect_first_n = 1
                eng.protect_last_n = 1
                if eng._stock is not None:
                    eng._stock.protect_first_n = 1
                    eng._stock.protect_last_n = 1

                rows = [
                    {"role": "system", "content": "System."},
                    {"role": "user", "content": "実装と公開を許可。"},
                    {
                        "role": "assistant",
                        "content": (
                            f"{summarizer.SUMMARY_MARKER}\n"
                            "MANUAL_FAIL_ONLY_SUMMARY_MARKER "
                            + ("要約文。" * 120)
                        ),
                    },
                    {"role": "user", "content": "次に何をする？"},
                ]
                raw_tokens, _ = selection.count_messages_tokens(rows)
                self.assertLess(raw_tokens, effective_budget)
                part = eng._partition_compaction_units(
                    rows,
                    target_budget=effective_budget,
                    manual=True,
                    require_strict_reduction_below=raw_tokens,
                    cand_tokens=raw_tokens,
                )
                self.assertIsNotNone(part)
                assert part is not None
                self.assertEqual(part[2], [2], "gate:d2_manual_only_summary_non_protected")

                frozen_rows = copy.deepcopy(rows)
                stock_calls, spy_stock = self._make_stock_compress_spy()
                aux_calls, fail_aux = self._make_failing_aux_llm_stub(
                    RuntimeError("aux down on manual compress")
                )
                with (
                    mock.patch.object(eng._stock, "compress", side_effect=spy_stock),
                    mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=fail_aux),
                ):
                    result = eng.compress(
                        rows,
                        current_tokens=raw_tokens,
                        force=True,
                    )

                self.assertEqual(len(stock_calls), 0, "gate:d2_manual_stock_zero")
                self.assertEqual(len(aux_calls), 1, "gate:d2_manual_aux_attempted")
                self.assertIs(result, rows, "gate:d2_manual_returns_unchanged")
                self.assertEqual(result, frozen_rows, "gate:d2_manual_content_intact")
                self.assertIn(
                    "MANUAL_FAIL_ONLY_SUMMARY_MARKER",
                    self._flatten_rows(result),
                    "gate:d2_manual_summary_preserved",
                )
                self.assertIsNotNone(eng.last_compaction_error, "gate:d2_manual_error_recorded")

    def test_m1_keyword_free_english_summary_survives_all_four_legs(self) -> None:
        """Keyword-free English SUMMARY_MARKER row is never silently dropped on auto over-window, provider-overflow recovery (bypass_cooldown=True), true overflow, or manual force=True over budget."""
        import selection
        import summarizer

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)

            s1_sentinel = "S1_ENGLISH_SENTINEL"
            english_body = (
                f"{s1_sentinel} prior summary of earlier turns: meeting at Aoba station "
                "north exit at 11:00, lunch under 3000 yen."
            )

            def _build_f1_history(*, user_rep: int, asst_rep: int) -> list[dict[str, Any]]:
                rows: list[dict[str, Any]] = [
                    {"role": "system", "content": "System."},
                    {"role": "user", "content": "H_USER_0: first request."},
                    {"role": "assistant", "content": "H_ASST_0: acknowledged."},
                    {"role": "user", "content": "H_USER_1: continue."},
                    {
                        "role": "assistant",
                        "content": f"{summarizer.SUMMARY_MARKER}\n{english_body}",
                    },
                ]
                for i in range(30):
                    rows.append(
                        {
                            "role": "user",
                            "content": f"MID_USER_{i:02d}: " + ("neutral planning detail " * user_rep),
                        }
                    )
                    rows.append(
                        {
                            "role": "assistant",
                            "content": f"MID_ASST_{i:02d}: " + ("neutral reply detail " * asst_rep),
                        }
                    )
                rows.append({"role": "user", "content": "H_LAST_USER: what next?"})
                return rows

            def _count_summaries(rows: list[dict[str, Any]]) -> int:
                return sum(
                    1
                    for r in rows
                    if selection._extract_plain_text(r).lstrip().startswith(summarizer.SUMMARY_MARKER)
                )

            legs = (
                ("auto_over_window", 3, 40, False, False, False),
                ("x2_bypass_cooldown", 3, 40, False, True, False),
                ("true_overflow", 40, 3, False, False, True),
                ("manual_over_budget_asst_heavy", 3, 40, True, False, True),
                ("manual_over_budget_user_heavy", 40, 3, True, False, True),
            )
            for leg_name, user_rep, asst_rep, force_flag, bypass_flag, expect_aux in legs:
                with self.subTest(leg=leg_name):
                    _, eng, effective_budget = self._build_compiler_engine(context_length=6000)
                    eng.protect_first_n = 3
                    eng.protect_last_n = 6
                    if eng._stock is not None:
                        eng._stock.protect_first_n = 3
                        eng._stock.protect_last_n = 6

                    rows = _build_f1_history(user_rep=user_rep, asst_rep=asst_rep)
                    raw_tokens, _ = selection.count_messages_tokens(rows)
                    self.assertGreater(
                        raw_tokens,
                        effective_budget,
                        f"gate:m1_{leg_name}_precondition_over_budget",
                    )
                    frozen_rows = copy.deepcopy(rows)
                    stock_calls, spy_stock = self._make_stock_compress_spy()
                    aux_calls, stub_aux = self._make_aux_llm_stub(
                        f"NEW_SUMMARY_SENTINEL_{leg_name} compact working memory."
                    )
                    with (
                        mock.patch.object(eng._stock, "compress", side_effect=spy_stock),
                        mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                    ):
                        result = eng.compress(
                            rows,
                            current_tokens=max(raw_tokens, eng.context_length + 500),
                            force=force_flag,
                            bypass_cooldown=bypass_flag,
                        )

                    self.assertEqual(len(stock_calls), 0, f"gate:m1_{leg_name}_stock_zero")
                    self.assertEqual(rows, frozen_rows, f"gate:m1_{leg_name}_input_unmutated")
                    self.assertIsNot(result, rows, f"gate:m1_{leg_name}_committed_no_hard_stop")
                    out_flat = self._flatten_rows(result)
                    aux_flat = (
                        self._flatten_rows(aux_calls[0]["messages"]) if aux_calls else ""
                    )
                    s1_in_aux = s1_sentinel in aux_flat
                    s1_in_out = s1_sentinel in out_flat
                    self.assertTrue(
                        s1_in_aux or s1_in_out,
                        f"gate:m1_{leg_name}_s1_in_aux_or_verbatim_out",
                    )
                    self.assertEqual(
                        _count_summaries(result),
                        1,
                        f"gate:m1_{leg_name}_exactly_one_summary_row",
                    )
                    if expect_aux:
                        self.assertEqual(len(aux_calls), 1, f"gate:m1_{leg_name}_aux_called_once")
                        self.assertTrue(s1_in_aux, f"gate:m1_{leg_name}_s1_reached_aux_input")
                        self.assertIn(
                            f"NEW_SUMMARY_SENTINEL_{leg_name}",
                            out_flat,
                            f"gate:m1_{leg_name}_new_summary_committed",
                        )
                        self.assertFalse(s1_in_out, f"gate:m1_{leg_name}_s1_replaced_by_new_summary")
                    else:
                        if aux_calls:
                            self.assertTrue(s1_in_aux, f"gate:m1_{leg_name}_s1_reached_aux_when_called")
                        else:
                            self.assertTrue(s1_in_out, f"gate:m1_{leg_name}_s1_survived_verbatim")

    def test_m2_prior_summary_excluded_from_protect_first_n_no_stacking(self) -> None:
        """After compile-stage drops shift a prior summary row into the first non-system positions, protect_first_n never pins it; aux receives S1 and output has exactly one summary row."""
        import selection
        import summarizer

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)

            _, eng, effective_budget = self._build_compiler_engine(context_length=6000)
            eng.protect_first_n = 3
            eng.protect_last_n = 6
            if eng._stock is not None:
                eng._stock.protect_first_n = 3
                eng._stock.protect_last_n = 6

            s1_sentinel = "S1_RATIONALE_SENTINEL"
            rows: list[dict[str, Any]] = [
                {"role": "system", "content": "System."},
                {"role": "user", "content": "H_USER_0: first request."},
                {"role": "assistant", "content": "H_ASST_0: acknowledged."},
                {"role": "user", "content": "H_USER_1: continue."},
                {
                    "role": "assistant",
                    "content": (
                        f"{summarizer.SUMMARY_MARKER}\n"
                        f"{s1_sentinel} 理由: 以前の要約。集合は青葉駅北口11時、昼食は3000円以内。"
                    ),
                },
            ]
            for i in range(30):
                rows.append(
                    {
                        "role": "user",
                        "content": f"MID_USER_{i:02d}: " + ("neutral planning detail " * 40),
                    }
                )
                rows.append(
                    {
                        "role": "assistant",
                        "content": f"MID_ASST_{i:02d}: " + ("neutral reply detail " * 3),
                    }
                )
            rows.append({"role": "user", "content": "H_LAST_USER: what next?"})

            raw_tokens, _ = selection.count_messages_tokens(rows)
            self.assertGreater(raw_tokens, eng.context_length, "gate:m2_precondition_over_window")
            compiled = selection.compile_for_budget(copy.deepcopy(rows), window=effective_budget)
            self.assertEqual(compiled.status, "overflow", "gate:m2_precondition_compile_overflow")
            self.assertIsNotNone(compiled.candidate)
            assert compiled.candidate is not None
            # Confirm Stage 4 dropped H_ASST_0 so S1 sits at index 3 (3rd non-system row, inside protect_first_n=3).
            s1_cand_idx = next(
                (i for i, r in enumerate(compiled.candidate) if s1_sentinel in str(r.get("content", ""))),
                None,
            )
            self.assertIsNotNone(s1_cand_idx, "gate:m2_precondition_s1_survived_compile")
            assert s1_cand_idx is not None
            non_sys_before_s1 = sum(
                1 for r in compiled.candidate[:s1_cand_idx] if r.get("role") != "system"
            )
            self.assertLess(
                non_sys_before_s1,
                eng.protect_first_n,
                "gate:m2_precondition_s1_within_protect_first_n_slot",
            )

            part = eng._partition_compaction_units(
                compiled.candidate,
                target_budget=effective_budget,
                manual=False,
            )
            self.assertIsNotNone(part)
            assert part is not None
            units, protected_set, non_protected_indices = part
            s1_unit_idx = next(
                u.unit_idx for u in units if s1_cand_idx in u.indices
            )
            self.assertNotIn(
                s1_unit_idx,
                protected_set,
                "gate:m2_s1_not_pinned_by_protect_first_n",
            )
            self.assertIn(
                s1_unit_idx,
                non_protected_indices,
                "gate:m2_s1_in_non_protected_summarizer_input",
            )

            stock_calls, spy_stock = self._make_stock_compress_spy()
            aux_calls, stub_aux = self._make_aux_llm_stub("NEW_SUMMARY_M2_SENTINEL 要約。")
            with (
                mock.patch.object(eng._stock, "compress", side_effect=spy_stock),
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                result = eng.compress(
                    rows,
                    current_tokens=max(raw_tokens, eng.context_length + 500),
                    force=False,
                )

            self.assertEqual(len(stock_calls), 0, "gate:m2_stock_zero")
            self.assertEqual(len(aux_calls), 1, "gate:m2_aux_called_once")
            aux_flat = self._flatten_rows(aux_calls[0]["messages"])
            self.assertIn(s1_sentinel, aux_flat, "gate:m2_s1_text_in_aux_input")
            summary_count = sum(
                1
                for r in result
                if selection._extract_plain_text(r).lstrip().startswith(summarizer.SUMMARY_MARKER)
            )
            self.assertEqual(summary_count, 1, "gate:m2_exactly_one_summary_row_no_stacking")
            res_flat = self._flatten_rows(result)
            self.assertIn("NEW_SUMMARY_M2_SENTINEL", res_flat, "gate:m2_new_summary_present")
            self.assertNotIn(s1_sentinel, res_flat, "gate:m2_prior_summary_replaced")

    def test_cm6_no_window_fallback_on_x2_manual_and_in_window_overflow(self) -> None:
        """Window-fallback negative controls: provider-overflow recovery (bypass_cooldown=True), manual (force=True), and in-window overflow (req_tokens <= ctx_len) reaching the overflow branch never pass window_fallback_budget and stay strictly on their effective_budget / overflow_budget targets."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)

            def _build_rows(*, tail_repeats: int, mid_repeats: int) -> list[dict[str, Any]]:
                rows: list[dict[str, Any]] = [
                    {"role": "system", "content": "System."},
                    {"role": "user", "content": "First user note."},
                ]
                for i in range(6):
                    rows.append(
                        {
                            "role": "user",
                            "content": f"Middle status note {i:02d}: " + ("neutral_item " * mid_repeats),
                        }
                    )
                    rows.append(
                        {
                            "role": "assistant",
                            "content": f"Ack {i:02d}.",
                        }
                    )
                rows.append(
                    {
                        "role": "user",
                        "content": "Current turn payload: " + ("current_turn_word " * tail_repeats),
                    }
                )
                return rows

            def _build_protected_only(tail_repeats: int) -> list[dict[str, Any]]:
                return [
                    {"role": "system", "content": "System."},
                    {"role": "user", "content": "First user note."},
                    {
                        "role": "user",
                        "content": "Current turn payload: " + ("current_turn_word " * tail_repeats),
                    },
                ]

            cases = (
                ("x2", False, True, True),
                ("manual", True, False, True),
                ("in_window", False, False, False),
            )
            for leg_name, force_flag, bypass_flag, over_window in cases:
                with self.subTest(leg=leg_name):
                    _, eng, effective_budget = self._build_compiler_engine(context_length=6000)
                    eng.protect_first_n = 1
                    eng.protect_last_n = 1
                    if eng._stock is not None:
                        eng._stock.protect_first_n = 1
                        eng._stock.protect_last_n = 1

                    ctx_len = eng.context_length
                    gap = ctx_len - effective_budget
                    self.assertGreater(gap, 300, f"gate:cm6_{leg_name}_precondition_gap")

                    # Calibrate hard-protected tail so protected_tokens lands strictly between
                    # effective_budget and ctx_len (a leaked window_fallback_budget would commit
                    # the aux summary, whereas strict target enforcement must reject fits_budget and return unchanged).
                    prot_target = effective_budget + min(180, max(80, gap // 5))
                    p_lo = selection.count_messages_tokens(_build_protected_only(10))[0]
                    p_hi = selection.count_messages_tokens(_build_protected_only(110))[0]
                    per_tail_rep = max(0.01, (p_hi - p_lo) / 100.0)
                    tail_repeats = max(1, int(round(10 + (prot_target - p_lo) / per_tail_rep)))
                    prot_tokens = selection.count_messages_tokens(_build_protected_only(tail_repeats))[0]
                    for _ in range(12):
                        if effective_budget + 60 <= prot_tokens <= effective_budget + (gap // 2):
                            break
                        delta = int(round((prot_target - prot_tokens) / per_tail_rep))
                        if delta == 0:
                            delta = 1 if prot_tokens < effective_budget + 60 else -1
                        tail_repeats = max(1, tail_repeats + delta)
                        prot_tokens = selection.count_messages_tokens(_build_protected_only(tail_repeats))[0]

                    self.assertGreater(
                        prot_tokens,
                        effective_budget,
                        f"gate:cm6_{leg_name}_precondition_prot_exceeds_budget",
                    )
                    self.assertLessEqual(
                        prot_tokens + 150,
                        ctx_len,
                        f"gate:cm6_{leg_name}_precondition_prot_fits_window_with_summary_room",
                    )

                    # Calibrate non-protected middle turns:
                    # - x2 / manual: raw_tokens > ctx_len (tests not bypass_cooldown / not force guards)
                    # - in_window: prot_tokens + 120 <= raw_tokens <= ctx_len (tests req_tokens > ctx_len guard)
                    if over_window:
                        target_raw = ctx_len + 600
                    else:
                        target_raw = min(
                            ctx_len - 100,
                            prot_tokens + max(250, (ctx_len - prot_tokens) // 2),
                        )
                    r_lo = selection.count_messages_tokens(
                        _build_rows(tail_repeats=tail_repeats, mid_repeats=1)
                    )[0]
                    r_hi = selection.count_messages_tokens(
                        _build_rows(tail_repeats=tail_repeats, mid_repeats=21)
                    )[0]
                    per_mid_rep = max(0.01, (r_hi - r_lo) / 20.0)
                    mid_repeats = max(1, int(round(1 + (target_raw - r_lo) / per_mid_rep)))
                    rows = _build_rows(tail_repeats=tail_repeats, mid_repeats=mid_repeats)
                    raw_tokens = selection.count_messages_tokens(rows)[0]
                    for _ in range(12):
                        if over_window:
                            if raw_tokens > ctx_len + 100:
                                break
                        else:
                            if prot_tokens + 120 <= raw_tokens <= ctx_len:
                                break
                        delta = int(round((target_raw - raw_tokens) / per_mid_rep))
                        if delta == 0:
                            delta = 1 if raw_tokens < target_raw else -1
                        mid_repeats = max(1, mid_repeats + delta)
                        rows = _build_rows(tail_repeats=tail_repeats, mid_repeats=mid_repeats)
                        raw_tokens = selection.count_messages_tokens(rows)[0]

                    if over_window:
                        self.assertGreater(
                            raw_tokens,
                            ctx_len,
                            f"gate:cm6_{leg_name}_precondition_req_over_window",
                        )
                    else:
                        self.assertGreater(
                            raw_tokens,
                            effective_budget,
                            f"gate:cm6_{leg_name}_precondition_raw_over_budget",
                        )
                        self.assertLessEqual(
                            raw_tokens,
                            ctx_len,
                            f"gate:cm6_{leg_name}_precondition_req_in_window",
                        )
                        self.assertGreater(
                            raw_tokens,
                            prot_tokens + 100,
                            f"gate:cm6_{leg_name}_precondition_aux_would_shrink_input",
                        )

                    compiled = selection.compile_for_budget(
                        copy.deepcopy(rows),
                        window=effective_budget,
                        allow_restart_hint=False,
                    )
                    self.assertEqual(
                        compiled.status,
                        "overflow",
                        f"gate:cm6_{leg_name}_precondition_compile_overflow",
                    )

                    frozen_rows = copy.deepcopy(rows)
                    stock_calls, spy_stock = self._make_stock_compress_spy()
                    aux_calls, stub_aux = self._make_aux_llm_stub(
                        "CM6 negative control compact summary."
                    )
                    compact_calls: list[dict[str, Any]] = []
                    orig_compact = eng._compact_with_summarizer_or_drop

                    def _spy_compact(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
                        compact_calls.append(dict(kwargs))
                        return orig_compact(*args, **kwargs)

                    with (
                        mock.patch.object(eng, "_compact_with_summarizer_or_drop", new=_spy_compact),
                        mock.patch.object(eng._stock, "compress", side_effect=spy_stock),
                        mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
                    ):
                        result = eng.compress(
                            rows,
                            current_tokens=raw_tokens,
                            force=force_flag,
                            bypass_cooldown=bypass_flag,
                        )

                    self.assertEqual(
                        len(compact_calls),
                        1,
                        f"gate:cm6_{leg_name}_overflow_branch_called_once",
                    )
                    self.assertIsNone(
                        compact_calls[0].get("window_fallback_budget"),
                        f"gate:cm6_no_window_fallback_{leg_name}",
                    )
                    self.assertIsNone(
                        compact_calls[0].get("window_fallback_strict_below"),
                        f"gate:cm6_no_window_fallback_strict_below_{leg_name}",
                    )
                    self.assertEqual(len(stock_calls), 0, f"gate:cm6_{leg_name}_stock_zero")
                    self.assertEqual(len(aux_calls), 1, f"gate:cm6_{leg_name}_aux_called_once")
                    self.assertIs(result, rows, f"gate:cm6_{leg_name}_cl2_return_unchanged")
                    self.assertEqual(result, frozen_rows, f"gate:cm6_{leg_name}_input_unmutated")
                    self.assertIsNotNone(eng.last_compaction_error, f"gate:cm6_{leg_name}_error_recorded")

    @staticmethod
    def _cn_count_tokens(rows: list[dict[str, Any]]) -> int:
        import selection

        return selection.count_messages_tokens(rows)[0]

    @classmethod
    def _cn_calibrate(
        cls,
        build: Any,
        target: int,
        *,
        lo: int = 1,
        hi: int = 4000,
    ) -> int:
        while lo < hi:
            mid = (lo + hi) // 2
            if cls._cn_count_tokens(build(mid)) >= target:
                hi = mid
            else:
                lo = mid + 1
        return lo

    @classmethod
    def _cn_sized_summary_stub(cls, target_tokens: int) -> str:
        import summarizer

        def _build_sum_row(n: int) -> list[dict[str, Any]]:
            body = "NEW_SUMMARY_SENTINEL " + ("summary_word " * n)
            return [summarizer.make_summary_row(body)]

        n = cls._cn_calibrate(_build_sum_row, target_tokens, lo=0, hi=20000)
        return ("NEW_SUMMARY_SENTINEL " + ("summary_word " * n)).strip()

    @staticmethod
    def _cn_rows_big_turn(mid_rep: int, tail_rep: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = [
            {"role": "system", "content": "System."},
            {"role": "user", "content": "First user note."},
        ]
        for i in range(6):
            rows.append(
                {
                    "role": "user",
                    "content": f"Middle status note {i:02d}: " + ("neutral_item " * mid_rep),
                }
            )
            rows.append({"role": "assistant", "content": f"Ack {i:02d}."})
        rows.append(
            {
                "role": "user",
                "content": "Current turn payload: " + ("current_turn_word " * tail_rep),
            }
        )
        return rows

    @staticmethod
    def _cn_rows_chatter(asst_rep: int = 40, pairs: int = 30) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = [
            {"role": "system", "content": "System."},
            {"role": "user", "content": "H_USER_0: first request."},
            {"role": "assistant", "content": "H_ASST_0: acknowledged."},
            {"role": "user", "content": "H_USER_1: continue."},
        ]
        for i in range(pairs):
            rows.append(
                {
                    "role": "user",
                    "content": f"MID_USER_{i:02d}: " + ("neutral planning detail " * 3),
                }
            )
            rows.append(
                {
                    "role": "assistant",
                    "content": f"MID_ASST_{i:02d}: " + ("neutral reply detail " * asst_rep),
                }
            )
        rows.append({"role": "user", "content": "H_LAST_USER: what next?"})
        return rows

    @staticmethod
    def _cn_count_summary_rows(rows: list[dict[str, Any]]) -> int:
        import selection
        import summarizer

        return sum(
            1
            for r in rows
            if selection._extract_plain_text(r).lstrip().startswith(summarizer.SUMMARY_MARKER)
        )

    def test_cn1a_window_fallback_subtracts_overhead_kills_g4(self) -> None:
        """Window fallback accounts for request overhead: when aux summary (~5,756) + overhead (300) > window (6,000) with protected tokens between threshold and window, input must be returned unchanged and nothing may commit above the window."""
        import selection
        import summarizer

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)

            _, eng, effective_budget = self._build_compiler_engine(context_length=6000)
            eng.protect_first_n = 1
            eng.protect_last_n = 1
            if eng._stock is not None:
                eng._stock.protect_first_n = 1
                eng._stock.protect_last_n = 1

            ctx_len = eng.context_length
            overhead = 300
            prot_target = effective_budget + 150
            tail_rep = self._cn_calibrate(
                lambda n: self._cn_rows_big_turn(1, n)[:2] + self._cn_rows_big_turn(1, n)[-1:],
                prot_target,
            )
            mid_rep = self._cn_calibrate(
                lambda n: self._cn_rows_big_turn(n, tail_rep),
                max(ctx_len + 400, prot_target + 900),
            )
            rows = self._cn_rows_big_turn(mid_rep, tail_rep)
            raw_tokens = self._cn_count_tokens(rows)

            compiled = selection.compile_for_budget(
                copy.deepcopy(rows),
                window=effective_budget,
                allow_restart_hint=False,
            )
            self.assertEqual(compiled.status, "overflow", "gate:cn1a_precondition_compile_overflow")
            self.assertIsNotNone(compiled.candidate)
            assert compiled.candidate is not None

            overflow_budget = min(effective_budget, max(0, ctx_len - overhead))
            part = eng._partition_compaction_units(
                compiled.candidate,
                target_budget=overflow_budget,
                manual=False,
                cand_tokens=compiled.tokens,
            )
            self.assertIsNotNone(part)
            assert part is not None
            units, protected_set, _non_protected_indices = part
            prot_rows = [
                compiled.candidate[idx]
                for u in units
                if u.unit_idx in protected_set
                for idx in u.indices
            ]
            prot_tokens = self._cn_count_tokens(prot_rows)

            stub = self._cn_sized_summary_stub(500)
            expected_sum_tokens = self._cn_count_tokens(
                prot_rows + [summarizer.make_summary_row(stub)]
            )

            self.assertGreater(raw_tokens, ctx_len, "gate:cn1a_precondition_raw_over_window")
            self.assertGreater(
                prot_tokens,
                effective_budget,
                "gate:cn1a_precondition_prot_over_threshold",
            )
            self.assertLess(
                prot_tokens,
                ctx_len - overhead,
                "gate:cn1a_precondition_prot_below_window_minus_overhead",
            )
            self.assertGreater(
                expected_sum_tokens + overhead,
                ctx_len,
                "gate:cn1a_precondition_sum_plus_overhead_exceeds_window",
            )
            self.assertLessEqual(
                expected_sum_tokens,
                ctx_len,
                "gate:cn1a_precondition_sum_fits_raw_window_for_g4",
            )
            self.assertLess(
                expected_sum_tokens,
                raw_tokens,
                "gate:cn1a_precondition_sum_strictly_shorter",
            )

            frozen_rows = copy.deepcopy(rows)
            stock_calls, spy_stock = self._make_stock_compress_spy()
            aux_calls, stub_aux = self._make_aux_llm_stub(stub)
            compact_calls: list[dict[str, Any]] = []
            orig_compact = eng._compact_with_summarizer_or_drop

            def _spy_compact(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
                compact_calls.append(dict(kwargs))
                return orig_compact(*args, **kwargs)

            with (
                mock.patch.object(eng, "_compact_with_summarizer_or_drop", new=_spy_compact),
                mock.patch.object(eng._stock, "compress", side_effect=spy_stock),
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                result = eng.compress(
                    rows,
                    current_tokens=raw_tokens + overhead,
                    force=False,
                )

            self.assertEqual(len(compact_calls), 1, "gate:cn1a_g4_overflow_branch_called_once")
            self.assertEqual(
                compact_calls[0].get("window_fallback_budget"),
                ctx_len - overhead,
                "gate:cn1a_g4_window_fallback_subtracts_overhead",
            )
            self.assertEqual(len(stock_calls), 0, "gate:cn1a_g4_stock_zero")
            self.assertEqual(len(aux_calls), 1, "gate:cn1a_g4_aux_called_once")
            self.assertIs(result, rows, "gate:cn1a_g4_returns_input_unchanged")
            self.assertEqual(result, frozen_rows, "gate:cn1a_g4_input_unmutated")
            self.assertTrue(
                result is rows or self._cn_count_tokens(result) + overhead <= ctx_len,
                "gate:cn1a_g4_never_commits_above_window",
            )
            self.assertIsNotNone(eng.last_compaction_error, "gate:cn1a_g4_error_recorded")

    def test_cn1b_window_fallback_prefers_smaller_aux_over_compiled_kills_g6(self) -> None:
        """Window fallback prefers the smaller window-fitting candidate: when aux (~4,823) < compiled (~5,031) and both fit the window above threshold, the smaller aux summary is committed rather than compiled rows."""
        import selection
        import summarizer

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)

            _, eng, effective_budget = self._build_compiler_engine(context_length=6000)
            eng.protect_first_n = 3
            eng.protect_last_n = 6
            if eng._stock is not None:
                eng._stock.protect_first_n = 3
                eng._stock.protect_last_n = 6

            ctx_len = eng.context_length
            rows = self._cn_rows_chatter(40, pairs=30)
            raw_tokens = self._cn_count_tokens(rows)

            comp = selection.compile_for_budget(
                copy.deepcopy(rows),
                window=effective_budget,
                allow_restart_hint=False,
            )
            self.assertEqual(comp.status, "fit_changed", "gate:cn1b_precondition_compile_fit_changed")
            self.assertIsNotNone(comp.rows)
            assert comp.rows is not None
            k = comp.tokens
            gap = ctx_len - k
            self.assertGreater(gap, 2, "gate:cn1b_precondition_gap_positive")

            overhead = max(1, gap // 2)
            x1_budget = effective_budget - overhead - 1
            window_budget = ctx_len - overhead

            part = eng._partition_compaction_units(
                comp.rows,
                target_budget=x1_budget,
                manual=False,
                require_strict_reduction_below=raw_tokens,
                cand_tokens=k,
            )
            self.assertIsNotNone(part)
            assert part is not None
            units, protected_set, _non_protected_indices = part
            prot_rows = [
                comp.rows[idx]
                for u in units
                if u.unit_idx in protected_set
                for idx in u.indices
            ]
            prot_tokens = self._cn_count_tokens(prot_rows)

            mid_sum = (x1_budget + min(k, window_budget)) // 2
            stub = self._cn_sized_summary_stub(max(50, mid_sum - prot_tokens))
            expected_sum_tokens = self._cn_count_tokens(
                prot_rows + [summarizer.make_summary_row(stub)]
            )

            self.assertGreater(raw_tokens, ctx_len, "gate:cn1b_precondition_raw_over_window")
            self.assertGreater(k, x1_budget, "gate:cn1b_precondition_compiled_over_x1_budget")
            self.assertLessEqual(k, window_budget, "gate:cn1b_precondition_compiled_fits_window")
            self.assertGreater(
                expected_sum_tokens,
                x1_budget,
                "gate:cn1b_precondition_aux_over_x1_budget",
            )
            self.assertLess(
                expected_sum_tokens,
                k,
                "gate:cn1b_precondition_aux_smaller_than_compiled",
            )
            self.assertLessEqual(
                expected_sum_tokens + overhead,
                ctx_len,
                "gate:cn1b_precondition_aux_fits_window",
            )

            frozen_rows = copy.deepcopy(rows)
            stock_calls, spy_stock = self._make_stock_compress_spy()
            aux_calls, stub_aux = self._make_aux_llm_stub(stub)
            with (
                mock.patch.object(eng._stock, "compress", side_effect=spy_stock),
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                result = eng.compress(
                    rows,
                    current_tokens=raw_tokens + overhead,
                    force=False,
                )

            self.assertEqual(len(stock_calls), 0, "gate:cn1b_g6_stock_zero")
            self.assertEqual(len(aux_calls), 1, "gate:cn1b_g6_aux_called_once")
            self.assertIsNot(result, rows, "gate:cn1b_g6_committed")
            self.assertEqual(rows, frozen_rows, "gate:cn1b_g6_input_unmutated")
            out_flat = self._flatten_rows(result)
            out_tokens = self._cn_count_tokens(result)
            self.assertIn("NEW_SUMMARY_SENTINEL", out_flat, "gate:cn1b_g6_aux_summary_committed")
            self.assertEqual(
                self._cn_count_summary_rows(result),
                1,
                "gate:cn1b_g6_exactly_one_summary_row",
            )
            self.assertNotEqual(result, comp.rows, "gate:cn1b_g6_not_compiled_rows")
            self.assertLess(out_tokens, k, "gate:cn1b_g6_smaller_than_compiled_rows")
            self.assertEqual(
                out_tokens,
                expected_sum_tokens,
                "gate:cn1b_g6_matches_expected_aux_tokens",
            )
            self.assertLessEqual(
                out_tokens + overhead,
                ctx_len,
                "gate:cn1b_g6_fits_window_with_overhead",
            )
            self.assertIsNone(eng.last_compaction_error, "gate:cn1b_g6_no_error_recorded")

    def test_cn1c_x2_host_estimator_fallbacks_use_engine_ratio(self) -> None:
        """Both fallbacks of _x2_token_cut_clears_host_margin (host estimator raises; host estimator returns non-int or non-positive) deterministically fall back to the 10% engine ratio, both directly and through bypass_cooldown=True Compiler.compress."""
        import engine as hcc_engine
        import selection
        import summarizer

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import model_metadata as agent_model_metadata

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_model_metadata, hermes_src)

            dummy_in = [{"role": "user", "content": "in"}]
            dummy_out = [{"role": "user", "content": "out"}]

            # Controls: valid positive ints from the patched host estimator govern the decision.
            with mock.patch.object(
                agent_model_metadata,
                "estimate_messages_tokens_rough",
                side_effect=lambda msgs: 1000 if msgs is dummy_in else 950,
            ):
                self.assertFalse(
                    hcc_engine._x2_token_cut_clears_host_margin(
                        dummy_in,
                        dummy_out,
                        input_tokens=1000,
                        compiled_tokens=800,
                    ),
                    "gate:cn1c_control_host_fails_overrides_engine_pass",
                )
            with mock.patch.object(
                agent_model_metadata,
                "estimate_messages_tokens_rough",
                side_effect=lambda msgs: 1000 if msgs is dummy_in else 900,
            ):
                self.assertTrue(
                    hcc_engine._x2_token_cut_clears_host_margin(
                        dummy_in,
                        dummy_out,
                        input_tokens=1000,
                        compiled_tokens=950,
                    ),
                    "gate:cn1c_control_host_clears_overrides_engine_fail",
                )

            def _raise_runtime(_msgs: Any) -> Any:
                raise RuntimeError("synthetic host estimator failure")

            def _raise_value(_msgs: Any) -> Any:
                raise ValueError("synthetic host estimator value error")

            def _raise_on_second(msgs: Any) -> Any:
                if msgs is dummy_in:
                    return 1000
                raise RuntimeError("synthetic host estimator second-call failure")

            fallback_estimators: tuple[tuple[str, Any], ...] = (
                ("raises_runtime", _raise_runtime),
                ("raises_value", _raise_value),
                ("raises_second_call", _raise_on_second),
                ("returns_none", lambda _m: None),
                ("returns_str", lambda _m: "1000"),
                ("returns_float", lambda _m: 1000.0),
                ("returns_bool_true", lambda _m: True),
                ("returns_bool_false", lambda _m: False),
                ("returns_zero", lambda _m: 0),
                ("returns_negative", lambda _m: -10),
                ("asym_out_zero", lambda m: 1000 if m is dummy_in else 0),
                ("asym_out_negative", lambda m: 1000 if m is dummy_in else -5),
                ("asym_out_none", lambda m: 1000 if m is dummy_in else None),
                ("asym_out_bool_false", lambda m: 1000 if m is dummy_in else False),
                ("asym_out_str", lambda m: 1000 if m is dummy_in else "900"),
                ("asym_in_bool_true", lambda m: True if m is dummy_in else 500),
                ("asym_in_zero", lambda m: 0 if m is dummy_in else 500),
                ("asym_in_str", lambda m: "1000" if m is dummy_in else 500),
            )
            for label, estimator_fn in fallback_estimators:
                with (
                    self.subTest(direct_fallback=label),
                    mock.patch.object(
                        agent_model_metadata,
                        "estimate_messages_tokens_rough",
                        side_effect=estimator_fn,
                    ),
                ):
                    self.assertTrue(
                        hcc_engine._x2_token_cut_clears_host_margin(
                            dummy_in,
                            dummy_out,
                            input_tokens=1000,
                            compiled_tokens=900,
                        ),
                        f"gate:cn1c_direct_{label}_engine_10pct_clears",
                    )
                    self.assertFalse(
                        hcc_engine._x2_token_cut_clears_host_margin(
                            dummy_in,
                            dummy_out,
                            input_tokens=1000,
                            compiled_tokens=901,
                        ),
                        f"gate:cn1c_direct_{label}_engine_sub10pct_fails",
                    )

            # End-to-end provider-overflow (bypass_cooldown=True) Compiler.compress verification for both fallback classes.
            def _build_x2_same_row_history(middle_words: int) -> list[dict[str, Any]]:
                removable_block = (
                    "exit_code=0\n"
                    + (
                        "REMOVABLE_SUCCESS_SENTINEL_9911 verbose ok build step log line\n"
                        * 30
                    )
                )
                rows: list[dict[str, Any]] = [
                    {"role": "system", "content": "System."},
                    {"role": "user", "content": "First user request."},
                ]
                for i in range(10):
                    rows.append(
                        {
                            "role": "user",
                            "content": f"Middle status note {i:02d}: " + ("neutral_item " * middle_words),
                        }
                    )
                    rows.append({"role": "assistant", "content": f"Ack {i:02d}."})
                rows.extend(
                    [
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_verbose_ok",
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
                            "tool_call_id": "call_verbose_ok",
                            "name": "terminal",
                            "content": removable_block,
                        },
                        {"role": "user", "content": "Final user question?"},
                    ]
                )
                return rows

            _, probe_eng, probe_eff = self._build_compiler_engine(context_length=12000)
            self.assertGreater(probe_eff, 8500, "gate:cn1c_precondition_eff_budget")

            w_ge = self._cn_calibrate(_build_x2_same_row_history, 2200)
            rows_ge = _build_x2_same_row_history(w_ge)
            raw_ge = self._cn_count_tokens(rows_ge)
            comp_ge = selection.compile_for_budget(
                copy.deepcopy(rows_ge),
                window=probe_eff,
                allow_restart_hint=False,
            )
            self.assertEqual(comp_ge.status, "fit_changed", "gate:cn1c_precondition_ge_fit_changed")
            self.assertIsNotNone(comp_ge.rows)
            assert comp_ge.rows is not None
            self.assertEqual(len(comp_ge.rows), len(rows_ge), "gate:cn1c_precondition_ge_same_rows")
            self.assertLessEqual(raw_ge, probe_eff, "gate:cn1c_precondition_ge_in_eff")
            self.assertLessEqual(
                comp_ge.tokens * 100,
                raw_ge * 90,
                "gate:cn1c_precondition_ge_engine_cut_ge_10pct",
            )

            w_lt = self._cn_calibrate(_build_x2_same_row_history, 7500)
            rows_lt = _build_x2_same_row_history(w_lt)
            raw_lt = self._cn_count_tokens(rows_lt)
            comp_lt = selection.compile_for_budget(
                copy.deepcopy(rows_lt),
                window=probe_eff,
                allow_restart_hint=False,
            )
            self.assertEqual(comp_lt.status, "fit_changed", "gate:cn1c_precondition_lt_fit_changed")
            self.assertIsNotNone(comp_lt.rows)
            assert comp_lt.rows is not None
            self.assertEqual(len(comp_lt.rows), len(rows_lt), "gate:cn1c_precondition_lt_same_rows")
            self.assertLessEqual(raw_lt, probe_eff, "gate:cn1c_precondition_lt_in_eff")
            self.assertLess(comp_lt.tokens, raw_lt, "gate:cn1c_precondition_lt_strictly_shorter")
            self.assertGreater(
                comp_lt.tokens * 100,
                raw_lt * 90,
                "gate:cn1c_precondition_lt_engine_cut_lt_10pct",
            )

            e2e_fallbacks: tuple[tuple[str, Any], ...] = (
                ("raises", _raise_runtime),
                ("non_positive_zero", lambda _m: 0),
                ("non_int_str", lambda _m: "not-an-int"),
                ("non_int_bool", lambda _m: True),
            )
            for fb_name, fb_fn in e2e_fallbacks:
                for cut_name, base_rows, raw_tok, expect_direct in (
                    ("engine_ge_10pct", rows_ge, raw_ge, True),
                    ("engine_lt_10pct", rows_lt, raw_lt, False),
                ):
                    with self.subTest(e2e_fallback=fb_name, cut=cut_name):
                        _, eng, _ = self._build_compiler_engine(context_length=12000)
                        eng.protect_first_n = 1
                        eng.protect_last_n = 1
                        if eng._stock is not None:
                            eng._stock.protect_first_n = 1
                            eng._stock.protect_last_n = 1

                        test_rows = copy.deepcopy(base_rows)
                        frozen = copy.deepcopy(base_rows)
                        stock_calls, spy_stock = self._make_stock_compress_spy()
                        aux_calls, stub_aux = self._make_aux_llm_stub(
                            "CN1C_X2_FALLBACK_SUMMARY compact working memory."
                        )
                        with (
                            mock.patch.object(
                                agent_model_metadata,
                                "estimate_messages_tokens_rough",
                                side_effect=fb_fn,
                            ),
                            mock.patch.object(eng._stock, "compress", side_effect=spy_stock),
                            mock.patch.object(
                                agent_auxiliary_client,
                                "call_llm",
                                side_effect=stub_aux,
                            ),
                        ):
                            result = eng.compress(
                                test_rows,
                                current_tokens=raw_tok,
                                bypass_cooldown=True,
                            )

                        self.assertEqual(
                            len(stock_calls),
                            0,
                            f"gate:cn1c_e2e_{fb_name}_{cut_name}_stock_zero",
                        )
                        self.assertEqual(
                            test_rows,
                            frozen,
                            f"gate:cn1c_e2e_{fb_name}_{cut_name}_input_unmutated",
                        )
                        self.assertIsNot(
                            result,
                            test_rows,
                            f"gate:cn1c_e2e_{fb_name}_{cut_name}_committed",
                        )
                        out_flat = self._flatten_rows(result)
                        if expect_direct:
                            self.assertEqual(
                                len(aux_calls),
                                0,
                                f"gate:cn1c_e2e_{fb_name}_{cut_name}_direct_aux_zero",
                            )
                            self.assertEqual(
                                len(result),
                                len(test_rows),
                                f"gate:cn1c_e2e_{fb_name}_{cut_name}_direct_same_row_count",
                            )
                            self.assertNotIn(
                                "REMOVABLE_SUCCESS_SENTINEL_9911",
                                out_flat,
                                f"gate:cn1c_e2e_{fb_name}_{cut_name}_direct_trimmed_noise",
                            )
                            self.assertNotIn(
                                summarizer.SUMMARY_MARKER,
                                out_flat,
                                f"gate:cn1c_e2e_{fb_name}_{cut_name}_direct_no_summary",
                            )
                        else:
                            self.assertEqual(
                                len(aux_calls),
                                1,
                                f"gate:cn1c_e2e_{fb_name}_{cut_name}_aux_called_once",
                            )
                            self.assertLess(
                                len(result),
                                len(test_rows),
                                f"gate:cn1c_e2e_{fb_name}_{cut_name}_aux_reduced_rows",
                            )
                            self.assertIn(
                                summarizer.SUMMARY_MARKER,
                                out_flat,
                                f"gate:cn1c_e2e_{fb_name}_{cut_name}_aux_summary_present",
                            )
                            self.assertIn(
                                "CN1C_X2_FALLBACK_SUMMARY",
                                out_flat,
                                f"gate:cn1c_e2e_{fb_name}_{cut_name}_aux_stub_committed",
                            )

    def test_cn2_n5_window_fitting_aux_summary_preempts_mechanical_drop(self) -> None:
        """On automatic over-window compaction, a window-fitting aux summary (~4,576 tokens, request >= 5,100) pre-empts mechanical drop even though mechanical drop would land below threshold."""
        import selection
        import summarizer

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)

            _, eng, effective_budget = self._build_compiler_engine(context_length=6000)
            eng.protect_first_n = 3
            eng.protect_last_n = 6
            if eng._stock is not None:
                eng._stock.protect_first_n = 3
                eng._stock.protect_last_n = 6

            ctx_len = eng.context_length
            rows = self._cn_rows_chatter(40, pairs=30)
            raw_tokens = self._cn_count_tokens(rows)

            comp = selection.compile_for_budget(
                copy.deepcopy(rows),
                window=effective_budget,
                allow_restart_hint=False,
            )
            self.assertEqual(comp.status, "fit_changed", "gate:cn2_precondition_compile_fit_changed")
            self.assertIsNotNone(comp.rows)
            assert comp.rows is not None
            k = comp.tokens
            gap = ctx_len - k
            self.assertGreater(gap, 0, "gate:cn2_precondition_gap_positive")

            overhead = gap + 5
            x1_budget = effective_budget - overhead - 1
            window_budget = ctx_len - overhead

            part = eng._partition_compaction_units(
                comp.rows,
                target_budget=x1_budget,
                manual=False,
                require_strict_reduction_below=raw_tokens,
                cand_tokens=k,
            )
            self.assertIsNotNone(part)
            assert part is not None
            units, protected_set, non_protected_indices = part
            prot_rows = [
                comp.rows[idx]
                for u in units
                if u.unit_idx in protected_set
                for idx in u.indices
            ]
            prot_tokens = self._cn_count_tokens(prot_rows)
            non_prot_row_count = sum(len(units[ui].indices) for ui in non_protected_indices)

            mid_sum = (x1_budget + min(k, window_budget)) // 2
            stub = self._cn_sized_summary_stub(max(50, mid_sum - prot_tokens))
            expected_sum_tokens = self._cn_count_tokens(
                prot_rows + [summarizer.make_summary_row(stub)]
            )

            # Prove mechanical drop could land strictly below threshold.
            mech_probe = eng._mechanical_drop_to_budget(
                copy.deepcopy(comp.rows),
                units,
                protected_set,
                target_budget=x1_budget,
                require_strict_reduction_below=raw_tokens,
            )
            self.assertIsNotNone(mech_probe, "gate:cn2_precondition_mech_drop_available")
            assert mech_probe is not None
            self.assertLess(
                self._cn_count_tokens(mech_probe) + overhead,
                effective_budget,
                "gate:cn2_precondition_mech_drop_below_threshold",
            )

            self.assertGreater(raw_tokens, ctx_len, "gate:cn2_precondition_raw_over_window")
            self.assertGreater(
                k + overhead,
                ctx_len,
                "gate:cn2_precondition_compiled_plus_overhead_over_window",
            )
            self.assertGreater(
                expected_sum_tokens,
                x1_budget,
                "gate:cn2_precondition_aux_over_x1_budget",
            )
            self.assertGreaterEqual(
                expected_sum_tokens + overhead,
                effective_budget,
                "gate:cn2_precondition_aux_request_ge_threshold",
            )
            self.assertLessEqual(
                expected_sum_tokens + overhead,
                ctx_len,
                "gate:cn2_precondition_aux_request_fits_window",
            )
            self.assertLess(
                expected_sum_tokens,
                raw_tokens,
                "gate:cn2_precondition_aux_strictly_shorter",
            )
            self.assertGreater(
                non_prot_row_count,
                0,
                "gate:cn2_precondition_non_protected_rows_exist",
            )

            frozen_rows = copy.deepcopy(rows)
            stock_calls, spy_stock = self._make_stock_compress_spy()
            aux_calls, stub_aux = self._make_aux_llm_stub(stub)
            with (
                mock.patch.object(
                    eng,
                    "_mechanical_drop_to_budget",
                    wraps=eng._mechanical_drop_to_budget,
                ) as mech_drop_spy,
                mock.patch.object(eng._stock, "compress", side_effect=spy_stock),
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                result = eng.compress(
                    rows,
                    current_tokens=raw_tokens + overhead,
                    force=False,
                )

            self.assertEqual(len(stock_calls), 0, "gate:cn2_n5_stock_zero")
            self.assertEqual(len(aux_calls), 1, "gate:cn2_n5_aux_called_once")
            self.assertIsNot(result, rows, "gate:cn2_n5_committed")
            self.assertEqual(rows, frozen_rows, "gate:cn2_n5_input_unmutated")
            out_flat = self._flatten_rows(result)
            out_tokens = self._cn_count_tokens(result)
            self.assertIn("NEW_SUMMARY_SENTINEL", out_flat, "gate:cn2_n5_aux_summary_committed")
            self.assertEqual(
                self._cn_count_summary_rows(result),
                1,
                "gate:cn2_n5_exactly_one_summary_row",
            )
            self.assertEqual(mech_drop_spy.call_count, 0, "gate:cn2_n5_no_mechanical_drop")
            self.assertEqual(
                len(result),
                len(prot_rows) + 1,
                "gate:cn2_n5_all_non_protected_summarized",
            )
            self.assertEqual(
                out_tokens,
                expected_sum_tokens,
                "gate:cn2_n5_matches_expected_aux_tokens",
            )
            self.assertGreaterEqual(
                out_tokens + overhead,
                effective_budget,
                "gate:cn2_n5_request_ge_threshold",
            )
            self.assertLessEqual(
                out_tokens + overhead,
                ctx_len,
                "gate:cn2_n5_request_fits_window",
            )
            self.assertIsNone(eng.last_compaction_error, "gate:cn2_n5_no_error_recorded")

    def test_fit_leg_window_fallback_accounts_for_overhead(self) -> None:
        """Fit-leg window fallback must subtract overhead: when aux summary fits ctx_len alone (~5,070) but aux + overhead (~974) > ctx_len (6,000), aux must not commit and output + overhead must fit ctx_len."""
        import selection
        import summarizer

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import auxiliary_client as agent_auxiliary_client

            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)

            _, eng, effective_budget = self._build_compiler_engine(context_length=6000)
            eng.protect_first_n = 3
            eng.protect_last_n = 6
            if eng._stock is not None:
                eng._stock.protect_first_n = 3
                eng._stock.protect_last_n = 6

            ctx_len = eng.context_length
            rows = self._cn_rows_chatter(40, pairs=30)
            raw_tokens = self._cn_count_tokens(rows)

            comp = selection.compile_for_budget(
                copy.deepcopy(rows),
                window=effective_budget,
                allow_restart_hint=False,
            )
            self.assertEqual(comp.status, "fit_changed", "gate:fit_overhead_precondition_fit_changed")
            self.assertIsNotNone(comp.rows)
            assert comp.rows is not None
            k = comp.tokens
            gap = ctx_len - k
            self.assertGreater(gap, 0, "gate:fit_overhead_precondition_gap_positive")

            overhead = gap + 5
            x1_budget = effective_budget - overhead - 1
            part = eng._partition_compaction_units(
                comp.rows,
                target_budget=x1_budget,
                manual=False,
                require_strict_reduction_below=raw_tokens,
                cand_tokens=k,
            )
            self.assertIsNotNone(part)
            assert part is not None
            units, protected_set, _non_protected_indices = part
            prot_rows = [
                comp.rows[idx]
                for u in units
                if u.unit_idx in protected_set
                for idx in u.indices
            ]
            prot_tokens = self._cn_count_tokens(prot_rows)

            stub = self._cn_sized_summary_stub(max(50, (k + 40) - prot_tokens))
            expected_sum_tokens = self._cn_count_tokens(
                prot_rows + [summarizer.make_summary_row(stub)]
            )

            self.assertGreater(raw_tokens, ctx_len, "gate:fit_overhead_precondition_raw_over_window")
            self.assertGreater(
                k + overhead,
                ctx_len,
                "gate:fit_overhead_precondition_compiled_plus_overhead_over_window",
            )
            self.assertLessEqual(
                expected_sum_tokens,
                ctx_len,
                "gate:fit_overhead_precondition_aux_fits_raw_window",
            )
            self.assertGreater(
                expected_sum_tokens + overhead,
                ctx_len,
                "gate:fit_overhead_precondition_aux_plus_overhead_over_window",
            )
            self.assertLess(
                expected_sum_tokens,
                raw_tokens,
                "gate:fit_overhead_precondition_aux_shorter_than_raw",
            )

            frozen_rows = copy.deepcopy(rows)
            stock_calls, spy_stock = self._make_stock_compress_spy()
            aux_calls, stub_aux = self._make_aux_llm_stub(stub)
            compact_calls: list[dict[str, Any]] = []
            orig_compact = eng._compact_with_summarizer_or_drop

            def _spy_compact(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
                compact_calls.append(dict(kwargs))
                return orig_compact(*args, **kwargs)

            with (
                mock.patch.object(eng, "_compact_with_summarizer_or_drop", new=_spy_compact),
                mock.patch.object(eng._stock, "compress", side_effect=spy_stock),
                mock.patch.object(agent_auxiliary_client, "call_llm", side_effect=stub_aux),
            ):
                result = eng.compress(
                    rows,
                    current_tokens=raw_tokens + overhead,
                    force=False,
                )

            self.assertEqual(len(stock_calls), 0, "gate:fit_overhead_stock_zero")
            self.assertEqual(len(aux_calls), 1, "gate:fit_overhead_aux_called_once")
            self.assertEqual(rows, frozen_rows, "gate:fit_overhead_input_unmutated")
            out_flat = self._flatten_rows(result)
            out_tokens = self._cn_count_tokens(result)
            self.assertNotIn("NEW_SUMMARY_SENTINEL", out_flat, "gate:fit_overhead_no_summary_sentinel")
            self.assertEqual(
                self._cn_count_summary_rows(result),
                0,
                "gate:fit_overhead_zero_summary_rows",
            )
            self.assertLessEqual(
                out_tokens + overhead,
                ctx_len,
                "gate:fit_overhead_out_plus_overhead_fits_window",
            )
            self.assertEqual(len(compact_calls), 1, "gate:fit_overhead_compact_called_once")
            self.assertEqual(
                compact_calls[0].get("window_fallback_budget"),
                ctx_len - overhead,
                "gate:fit_overhead_window_fallback_subtracts_overhead",
            )

    def test_overflow_token_cut_margin_import_failure_and_one_sided_types(self) -> None:
        """Token-cut host margin helper falls back to engine ratio on import failure and rejects one-sided non-int/bool host estimates."""
        import engine as hcc_engine

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import model_metadata as agent_model_metadata

            _assert_hermes_module_identity(agent_model_metadata, hermes_src)

            dummy_in = [{"role": "user", "content": "in"}]
            dummy_out = [{"role": "user", "content": "out"}]
            helper = hcc_engine._x2_token_cut_clears_host_margin

            # Import-failure branch: True at/under 10% engine cut, False just over.
            with mock.patch.dict(sys.modules, {"agent.model_metadata": None}):
                self.assertTrue(
                    helper(dummy_in, dummy_out, input_tokens=1000, compiled_tokens=900),
                    "gate:margin_import_failure_under_margin_true",
                )
                self.assertFalse(
                    helper(dummy_in, dummy_out, input_tokens=1000, compiled_tokens=901),
                    "gate:margin_import_failure_over_margin_false",
                )

            # One-sided non-int / bool host estimates with a valid int on the other side
            # must fall back to the engine ratio (False at 901/1000, True at 900/1000).
            one_sided_cases: tuple[tuple[str, Any, Any], ...] = (
                ("in_float_out_int", 1000.0, 500),
                ("in_int_out_float", 1000, 500.0),
                ("in_int_out_bool_true", 1000, True),
            )
            for label, val_in, val_out in one_sided_cases:
                with (
                    self.subTest(one_sided=label),
                    mock.patch.object(
                        agent_model_metadata,
                        "estimate_messages_tokens_rough",
                        side_effect=lambda m, vin=val_in, vout=val_out: vin if m is dummy_in else vout,
                    ),
                ):
                    self.assertFalse(
                        helper(dummy_in, dummy_out, input_tokens=1000, compiled_tokens=901),
                        f"gate:margin_one_sided_{label}_901_false",
                    )
                    self.assertTrue(
                        helper(dummy_in, dummy_out, input_tokens=1000, compiled_tokens=900),
                        f"gate:margin_one_sided_{label}_900_true",
                    )

    def test_opaque_reasoning_not_classified_as_compaction_checkpoint(self) -> None:
        """Only genuine type=='compaction' checkpoints are protected as compaction state; opaque reasoning metadata is not."""
        import engine as hcc_engine
        import selection

        non_checkpoint_rows: tuple[tuple[str, dict[str, Any]], ...] = (
            ("row_encrypted_content", {"role": "assistant", "content": "ok", "encrypted_content": "enc_1"}),
            (
                "codex_reasoning_encrypted",
                {
                    "role": "assistant",
                    "content": "ok",
                    "codex_reasoning_items": [{"type": "reasoning", "encrypted_content": "enc_2"}],
                },
            ),
            (
                "reasoning_details_text",
                {
                    "role": "assistant",
                    "content": "ok",
                    "reasoning_details": [{"type": "reasoning.text", "text": "thought"}],
                },
            ),
            (
                "anthropic_thinking_signature",
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "step", "signature": "sig_1"},
                        {"type": "text", "text": "ok"},
                    ],
                },
            ),
            (
                "anthropic_redacted_thinking",
                {
                    "role": "assistant",
                    "content": [
                        {"type": "redacted_thinking", "data": "red_1"},
                        {"type": "text", "text": "ok"},
                    ],
                },
            ),
        )
        for label, row in non_checkpoint_rows:
            with self.subTest(non_checkpoint=label):
                self.assertFalse(
                    selection._row_has_native_state(row),
                    f"gate:selection_not_compaction_{label}",
                )
                self.assertFalse(
                    hcc_engine._row_has_compaction_state(row),
                    f"gate:engine_not_compaction_{label}",
                )

        checkpoint_rows: tuple[tuple[str, dict[str, Any]], ...] = (
            ("row_type_compaction", {"role": "assistant", "type": "compaction", "encrypted_content": "ckpt_1"}),
            (
                "codex_item_compaction",
                {
                    "role": "assistant",
                    "content": "checkpoint",
                    "codex_reasoning_items": [{"type": "compaction", "encrypted_content": "ckpt_2"}],
                },
            ),
            (
                "reasoning_details_compaction",
                {
                    "role": "assistant",
                    "content": "checkpoint",
                    "reasoning_details": [{"type": "compaction", "encrypted_content": "ckpt_3"}],
                },
            ),
            (
                "content_part_compaction",
                {
                    "role": "assistant",
                    "content": [{"type": "compaction", "encrypted_content": "ckpt_4"}],
                },
            ),
        )
        for label, row in checkpoint_rows:
            with self.subTest(checkpoint=label):
                self.assertTrue(
                    selection._row_has_native_state(row),
                    f"gate:selection_is_compaction_{label}",
                )
                self.assertTrue(
                    hcc_engine._row_has_compaction_state(row),
                    f"gate:engine_is_compaction_{label}",
                )


if __name__ == "__main__":
    unittest.main()
