"""Real-session manual compaction, truthful rejection logging, and automatic-path regression tests.

Loads the frozen real reasoning-model fixture ``tests/fixtures/reasoning_model_conversation.json``
read-only relative to this file and exercises both direct ``Compiler.compress(..., force=True)``
and pinned Hermes ``agent.conversation_compression_manual.compress_now`` using an offline
synthetic auxiliary summarizer stub (zero network, zero live inference, zero stock compaction).
"""

from __future__ import annotations

import copy
import inspect
import json
import os
import pathlib
import tempfile
import time
import unittest
from typing import Any
from unittest import mock

# Import helper functions/classes ONLY (never import unittest.TestCase subclasses
# into module scope so unittest discovery does not replay prior suites).
from tests.test_automatic_turn_start import (
    _apply_manual_compress_result,
    _canonical_conversation_rows,
    _flatten_rows,
    _invoke_compress_now,
    _make_aux_llm_stub,
    _make_failing_aux_llm_stub,
    _make_signature_preserving_compress_observer,
    _strip_row_id,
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
_FIXTURE_PATH = (
    pathlib.Path(__file__).resolve().parent / "fixtures" / "reasoning_model_conversation.json"
)

_STUB_SUMMARY_200_WORDS = (
    "Weekend outing planning summary for two people (user and friend Mika) meeting at Aoba Station "
    "North Exit. Original meeting time was 09:00 and was later revised to 11:00 while keeping Aoba "
    "Station North Exit unchanged; the exact landmark outside the north ticket gate remains undecided. "
    "Mika has a strict shrimp allergy, so every dish containing shrimp, shrimp broth, shrimp powder, "
    "or shared frying oil and cooking pots must be avoided and confirmed by phone beforehand. Lunch "
    "budget is within 3000 yen per person, with Japanese cuisine preferred. Among the twelve candidate "
    "cafes near Aoba Station, Blue Harbor was excluded due to its signature shrimp sandwich, KUJIRA "
    "was excluded because it is a board-game group cafe, and Hidamari-sha was excluded because it has "
    "two cats and allergy caution reviews. The top relaxed cafe candidates retained within budget are "
    "Komorebi Coffee (three minutes on foot, 800 yen average, quiet old-house window greenery, closed "
    "Monday), Tsukiakari (seven minutes, 1160 yen, calm daytime space, closed Friday), and Cafe Ripple "
    "(five minutes, 1790 yen, riverside glass view suitable even in rain, closed Friday). Open details "
    "still to finalize are Saturday versus Sunday, the north-exit meeting landmark, specific Japanese "
    "lunch restaurant names, and weekend museum hours."
)

_SUMMARY_MARKER = "[HCC COMPACTED SUMMARY]"


def _load_real_session_fixture() -> list[dict[str, Any]]:
    raw = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw or not all(isinstance(r, dict) for r in raw):
        raise AssertionError(f"Expected non-empty list of message dicts in {_FIXTURE_PATH}")
    return raw


def _bind_host_protection_window(
    eng: Any,
    *,
    protect_first_n: int = 3,
    protect_last_n: int = 20,
) -> None:
    """Ensure the engine carries the host stock-compressor protection bounds (3, 20)."""
    stock = getattr(eng, "_stock", None)
    if stock is not None:
        if getattr(stock, "protect_first_n", None) != protect_first_n:
            setattr(stock, "protect_first_n", protect_first_n)
        if getattr(stock, "protect_last_n", None) != protect_last_n:
            setattr(stock, "protect_last_n", protect_last_n)
        if callable(getattr(eng, "_sync_from_stock", None)):
            eng._sync_from_stock()
    if getattr(eng, "protect_first_n", None) != protect_first_n:
        eng.protect_first_n = protect_first_n
    if getattr(eng, "protect_last_n", None) != protect_last_n:
        eng.protect_last_n = protect_last_n


def _persist_fixture_history(
    db: Any,
    session_id: str,
    rows: list[dict[str, Any]],
) -> None:
    """Persist fixture rows to SessionDB, forwarding any metadata kwargs supported by append_message."""
    sig = inspect.signature(db.append_message)
    params = sig.parameters
    for row in rows:
        role = str(row["role"])
        content = str(row.get("content", ""))
        extra: dict[str, Any] = {}
        for key in ("finish_reason", "reasoning", "reasoning_content", "reasoning_details"):
            if key in row and row[key] is not None and key in params:
                extra[key] = row[key]
        if role == "tool":
            db.append_message(
                session_id,
                role,
                content,
                tool_name=row.get("name"),
                tool_call_id=row.get("tool_call_id"),
                **extra,
            )
        elif role == "assistant" and row.get("tool_calls"):
            db.append_message(
                session_id,
                role,
                content,
                tool_calls=row["tool_calls"],
                **extra,
            )
        else:
            db.append_message(session_id, role, content, **extra)


def _attach_fixture_reasoning_metadata(
    persisted_rows: list[dict[str, Any]],
    fixture_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Ensure live in-memory rows retain the provider reasoning fields from the fixture."""
    live_rows = copy.deepcopy(persisted_rows)
    for live_row, fix_row in zip(live_rows, fixture_rows):
        for key in ("finish_reason", "reasoning", "reasoning_content", "reasoning_details"):
            if key in fix_row and key not in live_row:
                live_row[key] = copy.deepcopy(fix_row[key])
    return live_rows


class TestManualRealSessionCompaction(unittest.TestCase):
    """Real reasoning-session manual compaction, truthful logging, and auto-path regression."""

    def setUp(self) -> None:
        self._net_guard = OfflineNetworkGuard(allow_loopback=False)
        self._net_guard.start()
        self.addCleanup(self._net_guard.stop)

        self._orig_cwd = os.getcwd()
        self.addCleanup(os.chdir, self._orig_cwd)

        self._orig_tempdir = tempfile.tempdir
        _require_isolated_offline_host_env()
        isolated_tmpdir = os.path.realpath(os.environ["TMPDIR"])
        self._tmp = tempfile.TemporaryDirectory(prefix="hcc_ck_manual_", dir=isolated_tmpdir)
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(setattr, tempfile, "tempdir", self._orig_tempdir)
        tempfile.tempdir = None

        self.root = pathlib.Path(os.path.realpath(self._tmp.name))
        self.hermes_home = self.root / "hermes_home"
        self.work_cwd = self.root / "fixture_cwd"
        self.hermes_home.mkdir(mode=0o700, exist_ok=True)
        self.work_cwd.mkdir(mode=0o700, exist_ok=True)
        os.chdir(str(self.work_cwd))
        _install_candidate_plugin(self.hermes_home)

    def _isolated_env(
        self,
        hermes_home: pathlib.Path | None = None,
    ) -> dict[str, str]:
        return _isolated_roots_env(
            self.root,
            self.hermes_home if hermes_home is None else hermes_home,
        )

    def _assert_originals_ordered_subsequence(
        self,
        originals: list[dict[str, Any]],
        full_view: list[dict[str, Any]],
        committed_rows: list[dict[str, Any]],
        *,
        gate_name: str,
    ) -> None:
        from tests import test_automatic_turn_start as _ats

        _ats.TestAutomaticTurnStartCompaction._assert_originals_ordered_subsequence(
            self,
            originals,
            full_view,
            committed_rows,
            gate_name=gate_name,
        )

    def _count_summary_rows(self, rows: list[dict[str, Any]]) -> int:
        return sum(
            1
            for r in rows
            if isinstance(r.get("content"), str) and _SUMMARY_MARKER in r["content"]
        )

    def _assert_aux_excluded_protected_rows(
        self,
        aux_messages: list[dict[str, Any]],
        retained_rows: list[dict[str, Any]],
        *,
        gate_prefix: str,
    ) -> None:
        aux_user_prompt = "\n".join(
            str(m.get("content", ""))
            for m in aux_messages
            if isinstance(m, dict) and m.get("role") == "user"
        )
        for row in retained_rows:
            content = str(row.get("content", "")).strip()
            if not content or _SUMMARY_MARKER in content:
                continue
            self.assertNotIn(
                content,
                aux_user_prompt,
                f"gate:{gate_prefix}_aux_excluded_protected_row",
            )

    def test_real_session_engine_compress_force_true(self) -> None:
        """Direct engine.compress(force=True) compacts the real 26-row reasoning fixture with protect_first_n=3, protect_last_n=20."""
        import selection

        fixture_rows = _load_real_session_fixture()
        self.assertEqual(len(fixture_rows), 26, "gate:fixture_has_26_rows")
        self.assertTrue(
            all(
                bool(r.get("reasoning_details")) and not selection._row_has_native_state(r)
                for r in fixture_rows
                if r.get("role") == "assistant"
            ),
            "gate:fixture_assistant_rows_have_reasoning_not_compaction_state",
        )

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
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            agent = _build_isolated_agent(self.hermes_home, self.work_cwd)
            eng = agent.context_compressor
            self.assertEqual(eng.name, "hermes-context-compiler")
            self.assertIsNotNone(eng._stock)
            _bind_host_protection_window(eng, protect_first_n=3, protect_last_n=20)
            self.assertEqual(eng.protect_first_n, 3)
            self.assertEqual(eng.protect_last_n, 20)

            input_rows = copy.deepcopy(fixture_rows)
            frozen_input = copy.deepcopy(fixture_rows)
            raw_tokens, _ = selection.count_messages_tokens(input_rows)
            effective_budget = min(eng.threshold_tokens, eng.context_length)
            self.assertLess(raw_tokens, effective_budget, "gate:real_session_within_window")

            aux_calls, stub_aux = _make_aux_llm_stub(_STUB_SUMMARY_200_WORDS)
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
                self.assertLogs("hermes_context_compiler.engine", level="INFO") as cap_logs,
            ):
                result = eng.compress(
                    input_rows,
                    current_tokens=raw_tokens,
                    force=True,
                )
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:direct_manual_stock_zero")
            self.assertEqual(len(aux_calls), 1, "gate:direct_manual_aux_once")
            self.assertEqual(aux_calls[0]["task"], "compression", "gate:direct_manual_aux_task")
            self.assertIsNot(result, input_rows, "gate:direct_manual_committed_new_list")
            self.assertEqual(input_rows, frozen_input, "gate:direct_manual_input_unmutated")
            self.assertIsNone(eng.last_compaction_error, "gate:direct_manual_no_error")
            self.assertGreaterEqual(eng.compression_count, 1, "gate:direct_manual_count_inc")

            self.assertEqual(
                self._count_summary_rows(result),
                1,
                "gate:direct_manual_single_summary_row",
            )
            out_tokens, _ = selection.count_messages_tokens(result)
            self.assertLess(out_tokens, raw_tokens, "gate:direct_manual_fewer_tokens")

            # Aux received only non-protected rows (e.g., unit 4 & unit 6), never protected rows or last user turn.
            aux_flat = _flatten_rows(aux_calls[0]["messages"])
            self.assertIn(str(frozen_input[4]["content"]), aux_flat, "gate:direct_aux_has_unit_4")
            self.assertIn(str(frozen_input[6]["content"]), aux_flat, "gate:direct_aux_has_unit_6")
            self.assertNotIn(
                str(frozen_input[24]["content"]),
                aux_flat,
                "gate:direct_aux_excludes_last_user",
            )
            self._assert_aux_excluded_protected_rows(
                aux_calls[0]["messages"],
                result,
                gate_prefix="direct_manual",
            )

            # Current/last user row (unit 24) present once at the tail, followed by its reply (unit 25).
            last_user_content = str(frozen_input[24]["content"])
            last_user_matches = [
                r
                for r in result
                if r.get("role") == "user" and r.get("content") == last_user_content
            ]
            self.assertEqual(len(last_user_matches), 1, "gate:direct_manual_last_user_once")
            self.assertEqual(
                _canonical_conversation_rows(result[-2:]),
                _canonical_conversation_rows(frozen_input[-2:]),
                "gate:direct_manual_tail_intact",
            )
            self.assertEqual(
                _canonical_conversation_rows(result[:3]),
                _canonical_conversation_rows(frozen_input[:3]),
                "gate:direct_manual_protect_first_n_intact",
            )

            # Manual partition summary logged without leaking row content.
            joined_info = "\n".join(cap_logs.output)
            self.assertIn("protected_units=", joined_info, "gate:k1_partition_log_protected_units")
            self.assertIn(
                "non_protected_units=",
                joined_info,
                "gate:k1_partition_log_non_protected_units",
            )
            self.assertNotIn("海老アレルギー", joined_info, "gate:k1_partition_log_no_row_content")
            self.assertNotIn("青葉駅", joined_info, "gate:k1_partition_log_no_row_content_station")

    def test_real_session_compress_now_empty_here_2_and_focus_topic(self) -> None:
        """Pinned agent.conversation_compression_manual.compress_now with '', 'here 2', and focus_topic on real 26-row fixture."""
        import selection

        fixture_rows = _load_real_session_fixture()
        self.assertEqual(len(fixture_rows), 26)
        focus_marker = "mika_shrimp_allergy_focus_238"

        variants = (
            ("empty_args", "", False, None),
            ("here_2", "here 2", True, None),
            ("focus_topic", focus_marker, False, focus_marker),
        )

        for label, raw_args, is_here_2, expected_focus in variants:
            variant_hermes_home = self.root / f"hermes_home_{label}"
            with (
                self.subTest(variant=label),
                mock.patch.dict(os.environ, self._isolated_env(variant_hermes_home)),
            ):
                variant_hermes_home.mkdir(mode=0o700, exist_ok=True)
                _install_candidate_plugin(variant_hermes_home)
                hermes_src = _require_isolated_offline_host_env()
                import hermes_state
                from agent import auxiliary_client as agent_auxiliary_client
                from agent import context_engine as agent_context_engine
                from agent import conversation_compression as agent_conv_comp
                from agent import conversation_compression_manual as agent_manual_comp

                _assert_hermes_module_identity(hermes_state, hermes_src)
                _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
                _assert_hermes_module_identity(agent_context_engine, hermes_src)
                _assert_hermes_module_identity(agent_conv_comp, hermes_src)
                _assert_hermes_module_identity(agent_manual_comp, hermes_src)

                _write_config(
                    variant_hermes_home,
                    (
                        "context:\n"
                        "  engine: hermes-context-compiler\n"
                        "memory:\n"
                        "  provider: ''\n"
                        "compression:\n"
                        "  enabled: false\n"
                    ),
                    context_length=64000,
                )

                db_path = variant_hermes_home / "state.db"
                session_id = f"ck_real_session_{label}"
                db = hermes_state.SessionDB(db_path)
                db_closed = False
                compress_calls: list[dict[str, Any]] = []
                captured_engine_inputs: list[list[dict[str, Any]]] = []
                try:
                    db.create_session(session_id, "cli")
                    agent = _build_isolated_agent(
                        variant_hermes_home,
                        self.work_cwd,
                        session_db=db,
                        session_id=session_id,
                    )
                    eng = agent.context_compressor
                    self.assertEqual(eng.name, "hermes-context-compiler")
                    self.assertIsNotNone(eng._stock)
                    _bind_host_protection_window(eng, protect_first_n=3, protect_last_n=20)
                    self.assertEqual(eng.protect_first_n, 3)
                    self.assertEqual(eng.protect_last_n, 20)

                    _persist_fixture_history(db, session_id, fixture_rows)
                    persisted_history = db.get_messages_as_conversation(
                        session_id,
                        include_row_ids=True,
                    )
                    self.assertEqual(len(persisted_history), len(fixture_rows))
                    frozen_persisted_stripped = _strip_row_id(copy.deepcopy(persisted_history))
                    live_history = _attach_fixture_reasoning_metadata(
                        persisted_history,
                        fixture_rows,
                    )
                    self.assertTrue(
                        all(
                            bool(r.get("reasoning_details")) and not selection._row_has_native_state(r)
                            for r in live_history
                            if r.get("role") == "assistant"
                        ),
                        f"gate:{label}_live_assistant_rows_have_reasoning_not_compaction_state",
                    )

                    raw_tokens, _ = selection.count_messages_tokens(live_history)
                    effective_budget = min(eng.threshold_tokens, eng.context_length)
                    self.assertLess(raw_tokens, effective_budget, f"gate:{label}_within_window")

                    _admit_agent_turn(agent, admission_ts=time.time())
                    orig_compress = eng.compress
                    orig_sig = inspect.signature(orig_compress)

                    def _capture_compress(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
                        bound = orig_sig.bind(*args, **kwargs)
                        bound.apply_defaults()
                        in_msgs = bound.arguments.get("messages")
                        if isinstance(in_msgs, list):
                            captured_engine_inputs.append(copy.deepcopy(in_msgs))
                        return orig_compress(*args, **kwargs)

                    _capture_compress.__signature__ = orig_sig  # type: ignore[attr-defined]
                    _capture_compress.__wrapped__ = orig_compress  # type: ignore[attr-defined]
                    observe_compress = _make_signature_preserving_compress_observer(
                        _capture_compress,
                        compress_calls,
                    )

                    aux_calls, stub_aux = _make_aux_llm_stub(_STUB_SUMMARY_200_WORDS)
                    manual_request = agent_manual_comp.parse_compress_args(raw_args)
                    prev_session_id = agent.session_id

                    with (
                        mock.patch.object(eng, "compress", new=observe_compress),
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
                        manual_result = _invoke_compress_now(
                            agent_manual_comp.compress_now,
                            agent=agent,
                            conversation_history=live_history,
                            request=manual_request,
                            task_id=session_id,
                        )
                        _apply_manual_compress_result(
                            agent=agent,
                            result=manual_result,
                            prev_session_id=prev_session_id,
                            conv_comp_mod=agent_conv_comp,
                        )
                        stock_calls = stock_spy.call_count

                    db.close()
                    db_closed = True
                finally:
                    if not db_closed:
                        db.close()

                self.assertEqual(stock_calls, 0, f"gate:{label}_stock_zero")
                self.assertEqual(
                    manual_result.status,
                    "compressed",
                    f"gate:{label}_status_compressed",
                )
                self.assertIsInstance(
                    manual_result.after_messages,
                    list,
                    f"gate:{label}_after_messages_list",
                )
                self.assertEqual(len(compress_calls), 1, f"gate:{label}_engine_compress_once")
                self.assertTrue(compress_calls[0]["force"], f"gate:{label}_engine_forced")
                self.assertTrue(
                    compress_calls[0]["returned_new_list"],
                    f"gate:{label}_returned_new_list",
                )
                self.assertEqual(len(aux_calls), 1, f"gate:{label}_aux_once")
                self.assertEqual(aux_calls[0]["task"], "compression", f"gate:{label}_aux_task")

                effective_out = manual_result.after_messages
                self.assertEqual(
                    self._count_summary_rows(effective_out),
                    1,
                    f"gate:{label}_single_summary_row",
                )
                out_tokens, _ = selection.count_messages_tokens(effective_out)
                self.assertLess(out_tokens, raw_tokens, f"gate:{label}_fewer_tokens")

                aux_flat = _flatten_rows(aux_calls[0]["messages"])
                self.assertIn(
                    str(fixture_rows[4]["content"]),
                    aux_flat,
                    f"gate:{label}_aux_has_non_protected_unit_4",
                )
                self.assertNotIn(
                    str(fixture_rows[24]["content"]),
                    aux_flat,
                    f"gate:{label}_aux_excludes_last_user",
                )
                self._assert_aux_excluded_protected_rows(
                    aux_calls[0]["messages"],
                    effective_out,
                    gate_prefix=label,
                )
                if expected_focus is not None:
                    self.assertIn(
                        expected_focus,
                        aux_flat,
                        f"gate:{label}_focus_topic_in_aux_prompt",
                    )

                last_user_content = str(fixture_rows[24]["content"])
                last_user_matches = [
                    r
                    for r in effective_out
                    if r.get("role") == "user" and r.get("content") == last_user_content
                ]
                self.assertEqual(len(last_user_matches), 1, f"gate:{label}_last_user_once")
                self.assertEqual(
                    _canonical_conversation_rows(effective_out[-2:]),
                    _canonical_conversation_rows(frozen_persisted_stripped[-2:]),
                    f"gate:{label}_last_turn_at_tail",
                )

                reopened_db = hermes_state.SessionDB(db_path)
                try:
                    reopened_active = reopened_db.get_messages_as_conversation(session_id)
                    reopened_full = reopened_db.get_messages_as_conversation(
                        session_id,
                        include_compacted=True,
                    )
                finally:
                    reopened_db.close()

                if is_here_2:
                    self.assertEqual(len(captured_engine_inputs), 1, "gate:here_2_head_captured")
                    head_received = captured_engine_inputs[0]
                    self.assertLess(
                        len(head_received),
                        len(frozen_persisted_stripped),
                        "gate:here_2_engine_received_only_head",
                    )
                    tail_split_len = len(frozen_persisted_stripped) - len(head_received)
                    self.assertGreaterEqual(tail_split_len, 4, "gate:here_2_tail_two_exchanges")
                    expected_verbatim_tail = frozen_persisted_stripped[len(head_received) :]
                    self.assertEqual(
                        _canonical_conversation_rows(effective_out[-tail_split_len:]),
                        _canonical_conversation_rows(expected_verbatim_tail),
                        "gate:here_2_verbatim_tail_untouched_output",
                    )
                    self.assertEqual(
                        _canonical_conversation_rows(reopened_active[-tail_split_len:]),
                        _canonical_conversation_rows(expected_verbatim_tail),
                        "gate:here_2_verbatim_tail_untouched_db",
                    )
                    # Head's own last user turn must never be sent to aux either.
                    head_last_user = next(
                        r for r in reversed(head_received) if r.get("role") == "user"
                    )
                    self.assertNotIn(
                        str(head_last_user["content"]),
                        aux_flat,
                        "gate:here_2_aux_excludes_head_last_user",
                    )

                self._assert_originals_ordered_subsequence(
                    frozen_persisted_stripped,
                    _strip_row_id(reopened_full),
                    effective_out,
                    gate_name=f"gate:{label}_originals_ordered_subsequence",
                )

    def test_k1_truthful_logging_on_fits_strict_rejection_and_mechanical_fallback(
        self,
    ) -> None:
        """When aux summary fails fits_strict (while fitting budget) on manual in-window, log names fits_strict with numbers and truthful 'falling back to mechanical drop' action and shrinks strictly; aux failure also falls back to mechanical drop with stock 0."""
        import selection

        fixture_rows = _load_real_session_fixture()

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
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            agent = _build_isolated_agent(self.hermes_home, self.work_cwd)
            eng = agent.context_compressor
            _bind_host_protection_window(eng, protect_first_n=3, protect_last_n=20)

            input_rows = copy.deepcopy(fixture_rows)
            frozen_input = copy.deepcopy(fixture_rows)
            raw_tokens, _ = selection.count_messages_tokens(input_rows)
            effective_budget = min(eng.threshold_tokens, eng.context_length)
            self.assertLess(raw_tokens, effective_budget)

            # Long summary (~7,300 rough tokens): sum_tokens > raw_tokens (fits_strict=False)
            # while sum_tokens <= effective_budget (~54,400, fits_budget=True).
            oversized_summary = (
                "Synthetic oversized compaction summary padding sentence without fixture text. "
                * 400
            )
            aux_calls, stub_aux = _make_aux_llm_stub(oversized_summary)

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
                self.assertLogs("hermes_context_compiler.engine", level="WARNING") as warn_logs,
            ):
                result = eng.compress(
                    input_rows,
                    current_tokens=raw_tokens,
                    force=True,
                )
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:k1_fits_strict_stock_zero")
            self.assertEqual(len(aux_calls), 1, "gate:k1_fits_strict_aux_once")
            self.assertEqual(input_rows, frozen_input, "gate:k1_fits_strict_input_unmutated")

            joined_warn = "\n".join(warn_logs.output)
            self.assertIn("fits_strict", joined_warn, "gate:k1_log_names_fits_strict")
            self.assertIn(
                "falling back to mechanical drop",
                joined_warn,
                "gate:k1_log_truthful_next_action_mechanical_drop",
            )
            self.assertNotIn(
                "returning input unchanged",
                joined_warn,
                "gate:k1_log_not_unchanged_when_dropped",
            )
            self.assertNotIn(
                "did not fit compaction budget",
                joined_warn,
                "gate:k1_log_not_misleading_budget_msg",
            )
            self.assertNotIn(
                "fits_budget",
                joined_warn,
                "gate:k1_log_does_not_blame_fits_budget",
            )
            for required_field in (
                "sum_tokens=",
                f"target_budget={effective_budget}",
                f"require_strict_reduction_below={raw_tokens}",
                f"cand_tokens={raw_tokens}",
                "protected_tokens=",
                "non_protected_tokens=",
                "protected_units=",
                "non_protected_units=",
            ):
                self.assertIn(
                    required_field,
                    joined_warn,
                    f"gate:k1_log_has_{required_field}",
                )
            # No row content or summary body leaked into warning logs.
            self.assertNotIn("海老アレルギー", joined_warn, "gate:k1_warn_no_row_content")
            self.assertNotIn("Synthetic oversized", joined_warn, "gate:k1_warn_no_summary_content")

            self.assertIsNotNone(eng.last_compaction_error, "gate:k1_error_recorded")
            err_text = str(eng.last_compaction_error)
            self.assertIn("fits_strict", err_text, "gate:k1_error_names_fits_strict")
            self.assertIn(
                "falling back to mechanical drop",
                err_text,
                "gate:k1_error_truthful_next_action_mechanical_drop",
            )
            self.assertNotIn(
                "returning input unchanged",
                err_text,
                "gate:k1_error_not_unchanged_when_dropped",
            )
            self.assertNotIn(
                "did not fit compaction budget",
                err_text,
                "gate:k1_error_not_misleading_budget_msg",
            )

            # Oversized summary on manual in-window falls back to mechanical drop and shrinks strictly.
            self.assertIsNot(result, input_rows, "gate:d1_fits_strict_commits_mechanical_drop")
            self.assertEqual(
                self._count_summary_rows(result),
                0,
                "gate:d1_fits_strict_no_summary_row",
            )
            rej_out_tokens, _ = selection.count_messages_tokens(result)
            self.assertLess(rej_out_tokens, raw_tokens, "gate:d1_fits_strict_fewer_tokens")
            self.assertGreaterEqual(eng.compression_count, 1, "gate:d1_fits_strict_count_inc")
            self.assertEqual(
                _canonical_conversation_rows(result[-2:]),
                _canonical_conversation_rows(frozen_input[-2:]),
                "gate:d1_fits_strict_tail_intact",
            )
            self.assertEqual(
                _canonical_conversation_rows(result[:3]),
                _canonical_conversation_rows(frozen_input[:3]),
                "gate:d1_fits_strict_head_intact",
            )

            # Aux failure on manual leg still falls back to mechanical drop without calling stock.
            fail_input = copy.deepcopy(fixture_rows)
            fail_aux_calls, fail_aux = _make_failing_aux_llm_stub(
                RuntimeError("synthetic aux unavailable on real fixture")
            )
            with (
                mock.patch.object(
                    eng._stock,
                    "compress",
                    wraps=eng._stock.compress,
                ) as fail_stock_spy,
                mock.patch.object(
                    agent_auxiliary_client,
                    "call_llm",
                    side_effect=fail_aux,
                ),
                self.assertLogs("hermes_context_compiler.engine", level="WARNING") as fail_warn_logs,
            ):
                fail_result = eng.compress(
                    fail_input,
                    current_tokens=raw_tokens,
                    force=True,
                )
                fail_stock_calls = fail_stock_spy.call_count

            self.assertEqual(fail_stock_calls, 0, "gate:k1_aux_fail_stock_zero")
            self.assertEqual(len(fail_aux_calls), 1, "gate:k1_aux_fail_aux_once")
            self.assertIn(
                "falling back to mechanical drop",
                "\n".join(fail_warn_logs.output),
                "gate:k1_aux_fail_log_truthful_mechanical_drop",
            )
            self.assertIsNot(fail_result, fail_input, "gate:k1_mechanical_fallback_committed")
            self.assertEqual(
                self._count_summary_rows(fail_result),
                0,
                "gate:k1_mechanical_fallback_no_summary_row",
            )
            fail_out_tokens, _ = selection.count_messages_tokens(fail_result)
            self.assertLess(fail_out_tokens, raw_tokens, "gate:k1_mechanical_fallback_fewer_tokens")
            self.assertEqual(
                _canonical_conversation_rows(fail_result[-2:]),
                _canonical_conversation_rows(frozen_input[-2:]),
                "gate:k1_mechanical_fallback_tail_intact",
            )
            self.assertEqual(
                _canonical_conversation_rows(fail_result[:3]),
                _canonical_conversation_rows(frozen_input[:3]),
                "gate:k1_mechanical_fallback_head_intact",
            )

    def test_automatic_path_regression_real_session_within_window_defers(self) -> None:
        """Automatic-path regression: same real 26-row fixture with force=False within window still defers unchanged, and automatic partition keeps has_native_state protection unchanged."""
        import selection

        fixture_rows = _load_real_session_fixture()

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
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            agent = _build_isolated_agent(self.hermes_home, self.work_cwd)
            eng = agent.context_compressor
            _bind_host_protection_window(eng, protect_first_n=3, protect_last_n=20)

            input_rows = copy.deepcopy(fixture_rows)
            frozen_input = copy.deepcopy(fixture_rows)
            raw_tokens, _ = selection.count_messages_tokens(input_rows)
            effective_budget = min(eng.threshold_tokens, eng.context_length)
            self.assertLess(raw_tokens, effective_budget)

            aux_calls, stub_aux = _make_aux_llm_stub(_STUB_SUMMARY_200_WORDS)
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
                deferred = eng.compress(
                    input_rows,
                    current_tokens=raw_tokens,
                    force=False,
                )
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:auto_regression_stock_zero")
            self.assertEqual(len(aux_calls), 0, "gate:auto_regression_aux_zero")
            self.assertIs(deferred, input_rows, "gate:auto_regression_defers_same_list")
            self.assertEqual(deferred, frozen_input, "gate:auto_regression_input_unchanged")
            self.assertEqual(eng.compression_count, 0, "gate:auto_regression_count_zero")

            # Verify automatic-mode partition (manual=False) does not pin old reasoning_details rows outside head/tail/current turn.
            auto_part = eng._partition_compaction_units(
                frozen_input,
                target_budget=effective_budget,
            )
            self.assertIsNotNone(auto_part, "gate:auto_partition_present")
            assert auto_part is not None
            auto_units, auto_protected, auto_non_protected = auto_part
            self.assertEqual(len(auto_units), 26)
            self.assertEqual(len(auto_protected), 23, "gate:auto_partition_protected_count")
            self.assertEqual(auto_non_protected, [3, 4, 5], "gate:auto_partition_non_protected")

    def test_manual_mode_preserves_genuine_compaction_state_and_prior_summary(self) -> None:
        """Manual mode summarizes old reasoning-metadata rows and re-summarizes prior [HCC COMPACTED SUMMARY] into one new summary while keeping genuine native compaction checkpoints hard-protected."""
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
                    "compression:\n"
                    "  enabled: true\n"
                ),
                context_length=64000,
            )
            agent = _build_isolated_agent(self.hermes_home, self.work_cwd)
            eng = agent.context_compressor
            _bind_host_protection_window(eng, protect_first_n=1, protect_last_n=20)

            prior_summary_marker = "PRIOR_SUMMARY_MUST_STAY_VERBATIM_CK"
            opaque_blob = "OPAQUE_CK_NATIVE_CHECKPOINT_99"
            rows: list[dict[str, Any]] = [
                {"role": "user", "content": "Head turn 0: initial planning request."},
                {
                    "role": "assistant",
                    "content": f"{_SUMMARY_MARKER}\n{prior_summary_marker}",
                },
                {
                    "role": "assistant",
                    "content": "Checkpoint preserved.",
                    "codex_reasoning_items": [
                        {"type": "compaction", "encrypted_content": opaque_blob}
                    ],
                },
            ]
            for i in range(6):
                rows.append(
                    {
                        "role": "user",
                        "content": f"SUMMARIZABLE_USER_{i:02d}: " + ("neutral planning detail " * 30),
                    }
                )
                rows.append(
                    {
                        "role": "assistant",
                        "content": f"SUMMARIZABLE_ASST_{i:02d}: " + ("neutral reply detail " * 35),
                        "reasoning": f"internal chain of thought {i:02d}",
                        "reasoning_content": f"internal chain of thought {i:02d}",
                        "reasoning_details": [
                            {
                                "type": "reasoning.text",
                                "text": f"internal chain of thought {i:02d}",
                                "format": "unknown",
                                "index": 0,
                            }
                        ],
                    }
                )
            rows.extend(
                [
                    {"role": "user", "content": "CURRENT_TAIL_USER_CK: final question."},
                    {
                        "role": "assistant",
                        "content": "CURRENT_TAIL_ASST_CK: final answer.",
                        "reasoning_details": [
                            {"type": "reasoning.text", "text": "tail thought", "index": 0}
                        ],
                    },
                ]
            )

            raw_tokens, _ = selection.count_messages_tokens(rows)
            new_summary_body = "Compact summary of neutral middle exchanges."
            aux_calls, stub_aux = _make_aux_llm_stub(new_summary_body)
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
                result = eng.compress(rows, current_tokens=raw_tokens, force=True)
                stock_calls = stock_spy.call_count

            self.assertEqual(stock_calls, 0, "gate:k2a_stock_zero")
            self.assertEqual(len(aux_calls), 1, "gate:k2a_aux_once")
            aux_flat = _flatten_rows(aux_calls[0]["messages"])
            self.assertIn("SUMMARIZABLE_ASST_00", aux_flat, "gate:k2a_old_reasoning_asst_summarized")
            self.assertIn(prior_summary_marker, aux_flat, "gate:k2a_prior_summary_in_aux_for_resummarization")
            self.assertNotIn(opaque_blob, aux_flat, "gate:k2a_compaction_checkpoint_not_in_aux")
            self.assertNotIn("CURRENT_TAIL_USER_CK", aux_flat, "gate:k2a_tail_not_in_aux")

            res_flat = _flatten_rows(result)
            self.assertEqual(
                self._count_summary_rows(result),
                1,
                "gate:k2a_single_summary_row_after_resummarize",
            )
            self.assertIn(new_summary_body, res_flat, "gate:k2a_new_summary_present")
            self.assertNotIn(prior_summary_marker, res_flat, "gate:k2a_prior_summary_replaced")
            self.assertIn(opaque_blob, res_flat, "gate:k2a_compaction_checkpoint_kept")
            self.assertIn("CURRENT_TAIL_USER_CK", res_flat, "gate:k2a_tail_user_kept")
            self.assertIn("CURRENT_TAIL_ASST_CK", res_flat, "gate:k2a_tail_asst_kept")
            out_tokens, _ = selection.count_messages_tokens(result)
            self.assertLess(out_tokens, raw_tokens, "gate:k2a_fewer_tokens")

    def _build_twice_seed_history(self, *, pairs: int = 18) -> list[dict[str, Any]]:
        """Build an in-window neutral multi-turn conversation suitable for consecutive /compress tests."""
        rows: list[dict[str, Any]] = []
        for i in range(pairs):
            rows.append(
                {
                    "role": "user",
                    "content": f"TWICE_USER_{i:02d}: " + ("neutral planning detail for review. " * 6),
                }
            )
            rows.append(
                {
                    "role": "assistant",
                    "content": f"TWICE_ASST_{i:02d}: " + ("neutral response summary detail here. " * 7),
                }
            )
        return rows

    def _run_compress_now_step(
        self,
        *,
        agent: Any,
        db: Any,
        session_id: str,
        raw_args: str,
        aux_stub: Any,
        agent_auxiliary_client: Any,
        agent_conv_comp: Any,
        agent_manual_comp: Any,
    ) -> dict[str, Any]:
        """Run one pinned compress_now pass with stock/compress observers and apply host result."""
        eng = agent.context_compressor
        history = db.get_messages_as_conversation(session_id, include_row_ids=True)
        before_stripped = _strip_row_id(copy.deepcopy(history))
        _admit_agent_turn(agent, admission_ts=time.time())

        compress_calls: list[dict[str, Any]] = []
        observe_compress = _make_signature_preserving_compress_observer(
            eng.compress,
            compress_calls,
        )
        manual_request = agent_manual_comp.parse_compress_args(raw_args)
        prev_session_id = agent.session_id

        with (
            mock.patch.object(eng, "compress", new=observe_compress),
            mock.patch.object(
                eng._stock,
                "compress",
                wraps=eng._stock.compress,
            ) as stock_spy,
            mock.patch.object(
                agent_auxiliary_client,
                "call_llm",
                side_effect=aux_stub,
            ),
        ):
            manual_result = _invoke_compress_now(
                agent_manual_comp.compress_now,
                agent=agent,
                conversation_history=history,
                request=manual_request,
                task_id=session_id,
            )
            _apply_manual_compress_result(
                agent=agent,
                result=manual_result,
                prev_session_id=prev_session_id,
                conv_comp_mod=agent_conv_comp,
            )
            stock_calls = stock_spy.call_count

        return {
            "result": manual_result,
            "before_stripped": before_stripped,
            "compress_calls": compress_calls,
            "stock_calls": stock_calls,
            "render_lines": agent_manual_comp.render_compress_result(manual_result),
        }

    def test_d3a_manual_in_window_longer_summary_falls_back_to_mechanical_drop(self) -> None:
        """Manual in-window /compress with a longer summary falls back to mechanical drop and shrinks strictly (aux 1, stock 0)."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import context_engine as agent_context_engine
            from agent import conversation_compression as agent_conv_comp
            from agent import conversation_compression_manual as agent_manual_comp

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_conv_comp, hermes_src)
            _assert_hermes_module_identity(agent_manual_comp, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: false\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "ck3_d3a_small_longer_session"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                self.assertEqual(eng.name, "hermes-context-compiler")
                _bind_host_protection_window(eng, protect_first_n=3, protect_last_n=20)

                seed_rows: list[dict[str, Any]] = []
                for i in range(12):
                    seed_rows.append(
                        {"role": "user", "content": f"SMALL_NOTE_{i:02d}: 仕様の補足メモです。"}
                    )
                    seed_rows.append(
                        {"role": "assistant", "content": f"SMALL_ACK_{i:02d}: 確認しました。"}
                    )
                _persist_fixture_history(db, session_id, seed_rows)

                raw_tokens, _ = selection.count_messages_tokens(seed_rows)
                effective_budget = min(eng.threshold_tokens, eng.context_length)
                self.assertLess(raw_tokens, effective_budget, "gate:d3a_within_window")

                aux_calls, stub_aux = _make_aux_llm_stub(
                    "SMALL_SUMMARY_SENTINEL " + ("要約文。" * 200)
                )
                with self.assertLogs("hermes_context_compiler.engine", level="WARNING") as warn_logs:
                    step = self._run_compress_now_step(
                        agent=agent,
                        db=db,
                        session_id=session_id,
                        raw_args="",
                        aux_stub=stub_aux,
                        agent_auxiliary_client=agent_auxiliary_client,
                        agent_conv_comp=agent_conv_comp,
                        agent_manual_comp=agent_manual_comp,
                    )

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

            manual_result = step["result"]
            before_stripped = step["before_stripped"]
            self.assertEqual(step["stock_calls"], 0, "gate:d3a_stock_zero")
            self.assertEqual(len(aux_calls), 1, "gate:d3a_aux_called_once")
            self.assertEqual(aux_calls[0]["task"], "compression", "gate:d3a_aux_task")
            self.assertEqual(len(step["compress_calls"]), 1, "gate:d3a_engine_compress_once")
            self.assertTrue(step["compress_calls"][0]["force"], "gate:d3a_engine_forced")
            self.assertTrue(
                step["compress_calls"][0]["returned_new_list"],
                "gate:d3a_engine_committed_mechanical_drop",
            )
            self.assertTrue(
                bool(getattr(manual_result, "committed", False)),
                "gate:d3a_host_committed",
            )
            self.assertFalse(
                bool((manual_result.summary or {}).get("noop")),
                "gate:d3a_host_not_noop",
            )
            out_tokens, _ = selection.count_messages_tokens(manual_result.after_messages)
            self.assertLess(out_tokens, raw_tokens, "gate:d3a_output_strictly_shorter")
            self.assertEqual(
                self._count_summary_rows(manual_result.after_messages),
                0,
                "gate:d3a_no_summary_inserted",
            )

            joined_warn = "\n".join(warn_logs.output)
            self.assertIn("fits_strict", joined_warn, "gate:d3a_warn_names_fits_strict")
            self.assertIn(
                "falling back to mechanical drop",
                joined_warn,
                "gate:d3a_warn_truthful_mechanical_drop",
            )

            reopened_db = hermes_state.SessionDB(db_path)
            try:
                reopened_active = reopened_db.get_messages_as_conversation(session_id)
                reopened_full = reopened_db.get_messages_as_conversation(
                    session_id,
                    include_compacted=True,
                )
            finally:
                reopened_db.close()

            self.assertEqual(
                _canonical_conversation_rows(reopened_active),
                _canonical_conversation_rows(manual_result.after_messages),
                "gate:d3a_db_default_view_updated",
            )
            self.assertLess(
                selection.count_messages_tokens(reopened_active)[0],
                raw_tokens,
                "gate:d3a_db_active_fewer_tokens",
            )
            self.assertGreaterEqual(
                len(reopened_full),
                len(before_stripped),
                "gate:d3a_db_full_preserves_archived",
            )

    def test_d3b_manual_twice_second_summary_not_shorter_preserves_summary(self) -> None:
        """Two consecutive /compress calls where the second summary is not shorter fall back to mechanical drop of non-summary rows while preserving S1 in output and DB."""
        import selection
        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import context_engine as agent_context_engine
            from agent import conversation_compression as agent_conv_comp
            from agent import conversation_compression_manual as agent_manual_comp

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_conv_comp, hermes_src)
            _assert_hermes_module_identity(agent_manual_comp, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: false\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "ck3_d3b_twice_longer_session"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                _bind_host_protection_window(eng, protect_first_n=3, protect_last_n=20)

                seed_rows = self._build_twice_seed_history(pairs=18)
                _persist_fixture_history(db, session_id, seed_rows)

                # Pass 1: commits S1.
                aux1, stub1 = _make_aux_llm_stub(
                    "FIRST_SUMMARY_SENTINEL " + ("要約文。" * 80)
                )
                step1 = self._run_compress_now_step(
                    agent=agent,
                    db=db,
                    session_id=session_id,
                    raw_args="",
                    aux_stub=stub1,
                    agent_auxiliary_client=agent_auxiliary_client,
                    agent_conv_comp=agent_conv_comp,
                    agent_manual_comp=agent_manual_comp,
                )
                self.assertEqual(step1["stock_calls"], 0, "gate:d3b_pass1_stock_zero")
                self.assertEqual(len(aux1), 1, "gate:d3b_pass1_aux_once")
                self.assertTrue(
                    bool(getattr(step1["result"], "committed", False)),
                    "gate:d3b_pass1_committed",
                )
                self.assertEqual(
                    self._count_summary_rows(step1["result"].after_messages),
                    1,
                    "gate:d3b_pass1_single_summary",
                )
                self.assertIn(
                    "FIRST_SUMMARY_SENTINEL",
                    _flatten_rows(step1["result"].after_messages),
                    "gate:d3b_pass1_s1_present",
                )

                # Append 2 short follow-up exchanges before second /compress.
                for i in range(2):
                    db.append_message(session_id, "user", f"FOLLOWUP_USER_{i}: 状況を教えて。")
                    db.append_message(session_id, "assistant", f"FOLLOWUP_ASST_{i}: 継続中です。")

                # Pass 2: valid summary that is NOT shorter -> mechanical drop of non-summary rows, S1 still present.
                aux2, stub2 = _make_aux_llm_stub(
                    "SECOND_SUMMARY_SENTINEL " + ("要約文。" * 500)
                )
                with self.assertLogs("hermes_context_compiler.engine", level="WARNING") as warn_logs:
                    step2 = self._run_compress_now_step(
                        agent=agent,
                        db=db,
                        session_id=session_id,
                        raw_args="",
                        aux_stub=stub2,
                        agent_auxiliary_client=agent_auxiliary_client,
                        agent_conv_comp=agent_conv_comp,
                        agent_manual_comp=agent_manual_comp,
                    )

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

            res2 = step2["result"]
            before2 = step2["before_stripped"]
            self.assertEqual(step2["stock_calls"], 0, "gate:d3b_pass2_stock_zero")
            self.assertEqual(len(aux2), 1, "gate:d3b_pass2_aux_once")
            self.assertIn(
                "FIRST_SUMMARY_SENTINEL",
                _flatten_rows(aux2[0]["messages"]),
                "gate:d3b_pass2_s1_sent_to_aux",
            )
            self.assertTrue(
                bool(getattr(res2, "committed", False)),
                "gate:d3b_pass2_committed_mechanical_drop",
            )
            self.assertFalse(bool((res2.summary or {}).get("noop")), "gate:d3b_pass2_not_noop")
            self.assertEqual(
                self._count_summary_rows(res2.after_messages),
                1,
                "gate:d3b_pass2_summary_still_present",
            )
            flat2 = _flatten_rows(res2.after_messages)
            self.assertIn("FIRST_SUMMARY_SENTINEL", flat2, "gate:d3b_pass2_s1_still_present")
            self.assertNotIn("SECOND_SUMMARY_SENTINEL", flat2, "gate:d3b_pass2_s2_not_committed")
            before2_tokens, _ = selection.count_messages_tokens(before2)
            out2_tokens, _ = selection.count_messages_tokens(res2.after_messages)
            self.assertLess(out2_tokens, before2_tokens, "gate:d3b_pass2_fewer_tokens")
            joined_warn = "\n".join(warn_logs.output)
            self.assertIn("fits_strict", joined_warn, "gate:d3b_pass2_warn_fits_strict")
            self.assertIn(
                "falling back to mechanical drop",
                joined_warn,
                "gate:d3b_pass2_warn_mechanical_drop",
            )

            reopened_db = hermes_state.SessionDB(db_path)
            try:
                reopened_active = reopened_db.get_messages_as_conversation(session_id)
            finally:
                reopened_db.close()

            self.assertEqual(
                _canonical_conversation_rows(reopened_active),
                _canonical_conversation_rows(res2.after_messages),
                "gate:d3b_pass2_db_updated",
            )
            self.assertLess(
                selection.count_messages_tokens(reopened_active)[0],
                before2_tokens,
                "gate:d3b_pass2_db_fewer_tokens",
            )
            self.assertEqual(
                self._count_summary_rows(reopened_active),
                1,
                "gate:d3b_pass2_db_summary_present",
            )
            self.assertIn(
                "FIRST_SUMMARY_SENTINEL",
                _flatten_rows(reopened_active),
                "gate:d3b_pass2_db_s1_present",
            )

    def test_d3c_manual_twice_second_aux_failure_preserves_s1(self) -> None:
        """Second /compress with aux RuntimeError never drops S1 (S1 remains in output and DB default view, stock 0)."""
        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import context_engine as agent_context_engine
            from agent import conversation_compression as agent_conv_comp
            from agent import conversation_compression_manual as agent_manual_comp

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_conv_comp, hermes_src)
            _assert_hermes_module_identity(agent_manual_comp, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: false\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "ck3_d3c_twice_aux_fail_session"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                _bind_host_protection_window(eng, protect_first_n=3, protect_last_n=20)

                seed_rows = self._build_twice_seed_history(pairs=18)
                _persist_fixture_history(db, session_id, seed_rows)

                # Pass 1: commits S1.
                aux1, stub1 = _make_aux_llm_stub(
                    "FIRST_SUMMARY_SENTINEL " + ("要約文。" * 80)
                )
                step1 = self._run_compress_now_step(
                    agent=agent,
                    db=db,
                    session_id=session_id,
                    raw_args="",
                    aux_stub=stub1,
                    agent_auxiliary_client=agent_auxiliary_client,
                    agent_conv_comp=agent_conv_comp,
                    agent_manual_comp=agent_manual_comp,
                )
                self.assertEqual(step1["stock_calls"], 0, "gate:d3c_pass1_stock_zero")
                self.assertEqual(len(aux1), 1, "gate:d3c_pass1_aux_once")
                self.assertEqual(
                    self._count_summary_rows(step1["result"].after_messages),
                    1,
                    "gate:d3c_pass1_single_summary",
                )
                self.assertIn(
                    "FIRST_SUMMARY_SENTINEL",
                    _flatten_rows(step1["result"].after_messages),
                    "gate:d3c_pass1_s1_present",
                )

                # Append 2 short follow-up exchanges before second /compress.
                for i in range(2):
                    db.append_message(session_id, "user", f"FOLLOWUP_USER_{i}: 状況を教えて。")
                    db.append_message(session_id, "assistant", f"FOLLOWUP_ASST_{i}: 継続中です。")

                # Pass 2: aux fails with RuntimeError -> mechanical drop skips S1, S1 stays present.
                aux2, fail_stub2 = _make_failing_aux_llm_stub(
                    RuntimeError("synthetic aux failure on second manual compress")
                )
                step2 = self._run_compress_now_step(
                    agent=agent,
                    db=db,
                    session_id=session_id,
                    raw_args="",
                    aux_stub=fail_stub2,
                    agent_auxiliary_client=agent_auxiliary_client,
                    agent_conv_comp=agent_conv_comp,
                    agent_manual_comp=agent_manual_comp,
                )

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

            res2 = step2["result"]
            self.assertEqual(step2["stock_calls"], 0, "gate:d3c_pass2_stock_zero")
            self.assertEqual(len(aux2), 1, "gate:d3c_pass2_aux_attempted_once")
            self.assertEqual(
                self._count_summary_rows(res2.after_messages),
                1,
                "gate:d3c_pass2_summary_row_preserved",
            )
            self.assertIn(
                "FIRST_SUMMARY_SENTINEL",
                _flatten_rows(res2.after_messages),
                "gate:d3c_pass2_s1_still_present_output",
            )

            reopened_db = hermes_state.SessionDB(db_path)
            try:
                reopened_active = reopened_db.get_messages_as_conversation(session_id)
            finally:
                reopened_db.close()

            self.assertEqual(
                self._count_summary_rows(reopened_active),
                1,
                "gate:d3c_pass2_db_summary_row_preserved",
            )
            self.assertIn(
                "FIRST_SUMMARY_SENTINEL",
                _flatten_rows(reopened_active),
                "gate:d3c_pass2_s1_still_present_db",
            )

    def test_d3d_manual_twice_second_success_resummarizes_s1_into_single_summary(
        self,
    ) -> None:
        """Second /compress success sends S1 text to aux and replaces it with exactly one new summary row."""
        import selection

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import hermes_state
            from agent import auxiliary_client as agent_auxiliary_client
            from agent import context_engine as agent_context_engine
            from agent import conversation_compression as agent_conv_comp
            from agent import conversation_compression_manual as agent_manual_comp

            _assert_hermes_module_identity(hermes_state, hermes_src)
            _assert_hermes_module_identity(agent_auxiliary_client, hermes_src)
            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_conv_comp, hermes_src)
            _assert_hermes_module_identity(agent_manual_comp, hermes_src)

            _write_config(
                self.hermes_home,
                (
                    "context:\n"
                    "  engine: hermes-context-compiler\n"
                    "memory:\n"
                    "  provider: ''\n"
                    "compression:\n"
                    "  enabled: false\n"
                ),
                context_length=64000,
            )

            db_path = self.hermes_home / "state.db"
            session_id = "ck3_d3d_twice_shorter_session"
            db = hermes_state.SessionDB(db_path)
            db_closed = False
            try:
                db.create_session(session_id, "cli")
                agent = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_db=db,
                    session_id=session_id,
                )
                eng = agent.context_compressor
                _bind_host_protection_window(eng, protect_first_n=3, protect_last_n=20)

                seed_rows = self._build_twice_seed_history(pairs=18)
                _persist_fixture_history(db, session_id, seed_rows)

                # Pass 1: commits S1.
                aux1, stub1 = _make_aux_llm_stub(
                    "FIRST_SUMMARY_SENTINEL " + ("要約文。" * 80)
                )
                step1 = self._run_compress_now_step(
                    agent=agent,
                    db=db,
                    session_id=session_id,
                    raw_args="",
                    aux_stub=stub1,
                    agent_auxiliary_client=agent_auxiliary_client,
                    agent_conv_comp=agent_conv_comp,
                    agent_manual_comp=agent_manual_comp,
                )
                self.assertEqual(step1["stock_calls"], 0, "gate:d3d_pass1_stock_zero")
                self.assertEqual(len(aux1), 1, "gate:d3d_pass1_aux_once")
                self.assertEqual(
                    self._count_summary_rows(step1["result"].after_messages),
                    1,
                    "gate:d3d_pass1_single_summary",
                )

                # Append 2 short follow-up exchanges before second /compress.
                for i in range(2):
                    db.append_message(session_id, "user", f"FOLLOWUP_USER_{i}: 状況を教えて。")
                    db.append_message(session_id, "assistant", f"FOLLOWUP_ASST_{i}: 継続中です。")

                # Pass 2: shorter S2 replaces S1 (S1 text sent to aux; single summary row after).
                aux2, stub2 = _make_aux_llm_stub(
                    "SECOND_SUMMARY_SENTINEL " + ("要約文。" * 30)
                )
                step2 = self._run_compress_now_step(
                    agent=agent,
                    db=db,
                    session_id=session_id,
                    raw_args="",
                    aux_stub=stub2,
                    agent_auxiliary_client=agent_auxiliary_client,
                    agent_conv_comp=agent_conv_comp,
                    agent_manual_comp=agent_manual_comp,
                )

                db.close()
                db_closed = True
            finally:
                if not db_closed:
                    db.close()

            res2 = step2["result"]
            before2 = step2["before_stripped"]
            self.assertEqual(step2["stock_calls"], 0, "gate:d3d_pass2_stock_zero")
            self.assertEqual(len(aux2), 1, "gate:d3d_pass2_aux_once")
            self.assertIn(
                "FIRST_SUMMARY_SENTINEL",
                _flatten_rows(aux2[0]["messages"]),
                "gate:d3d_pass2_aux_input_contained_s1",
            )
            self.assertTrue(
                bool(getattr(res2, "committed", False)),
                "gate:d3d_pass2_committed",
            )
            self.assertEqual(
                self._count_summary_rows(res2.after_messages),
                1,
                "gate:d3d_pass2_single_summary_row",
            )
            flat2 = _flatten_rows(res2.after_messages)
            self.assertIn("SECOND_SUMMARY_SENTINEL", flat2, "gate:d3d_pass2_s2_present")
            self.assertNotIn("FIRST_SUMMARY_SENTINEL", flat2, "gate:d3d_pass2_s1_replaced")
            before2_tokens, _ = selection.count_messages_tokens(before2)
            out2_tokens, _ = selection.count_messages_tokens(res2.after_messages)
            self.assertLess(out2_tokens, before2_tokens, "gate:d3d_pass2_fewer_tokens")

            reopened_db = hermes_state.SessionDB(db_path)
            try:
                reopened_active = reopened_db.get_messages_as_conversation(session_id)
            finally:
                reopened_db.close()

            self.assertEqual(
                self._count_summary_rows(reopened_active),
                1,
                "gate:d3d_pass2_db_single_summary",
            )
            active_flat = _flatten_rows(reopened_active)
            self.assertIn("SECOND_SUMMARY_SENTINEL", active_flat, "gate:d3d_pass2_db_s2_present")
            self.assertNotIn("FIRST_SUMMARY_SENTINEL", active_flat, "gate:d3d_pass2_db_s1_replaced")


if __name__ == "__main__":
    unittest.main()
