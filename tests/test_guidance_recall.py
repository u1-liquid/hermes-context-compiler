"""Offline regression tests for OV recall and prefix stability on AGENTS.md/agents.md."""

from __future__ import annotations

import copy
import os
import pathlib
import tempfile
import unittest
from typing import Any

import engine
import selection

if __package__:
    from . import test_guidance_boundary as guidance_fx
    from . import test_openviking as ov_fx
    from . import test_prefix_reuse as prefix_fx
else:
    import test_guidance_boundary as guidance_fx
    import test_openviking as ov_fx
    import test_prefix_reuse as prefix_fx

_TARGET = guidance_fx._TARGET
_V1_RAW_MARKER = "OLD_RAW_GUIDANCE_BODY_V1_9101"
_V1_RAW_GRANT = "OLD_RAW_TEMPORARY_GRANT_V1_9102"
_STALE_OV_GRANT = "STALE_OV_OVERVIEW_GRANT_9201"
_V2_CURRENT_MARKER = "CURRENT_GUIDANCE_BODY_V2_9301"
_ORDINARY_RAW_MARKER = "ORDINARY_ARCHIVE_RAW_BODY_9401"
_ORDINARY_OV_FACT = "ORDINARY_OV_SUMMARY_FACT_9402"

_V1_LINES = (
    "# Synthetic Guidance v1",
    f"{_V1_RAW_MARKER}: Verify staging checklist before any release step.",
    f"{_V1_RAW_GRANT}: Legacy temporary release grant for prior milestone.",
    *(f"Rule {i:02d}: Confirm synthetic staging artifact checklist item {i:02d} in order." for i in range(1, 13)),
)
_V2_LINES = ("# Synthetic Guidance v2", f"{_V2_CURRENT_MARKER}: Require fresh branch verification before release.")
_ORDINARY_LINES = (
    "# Synthetic Architecture Notes",
    f"{_ORDINARY_RAW_MARKER}: Background notes on legacy token layout.",
    *(f"Note {i:02d}: Archived background design remark {i:02d} for reference only." for i in range(1, 14)),
)


def _with_uids(rows: list[dict[str, Any]], prefix: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    history = [dict(copy.deepcopy(row), message_uid=f"{prefix}_{idx}") for idx, row in enumerate(rows)]
    assembled = [{k: v for k, v in row.items() if k != "message_uid"} for row in history]
    return history, assembled


def _numbered_read(path: pathlib.Path, lines: tuple[str, ...]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(f"{i}| {line}" for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1))


class TestGuidanceRecallAndPrefix(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hcc_guidance_recall_")
        self.addCleanup(self._tmp.cleanup)
        root = os.path.realpath(self._tmp.name)
        self.home = os.path.join(root, "hermes_home")
        self.repo = pathlib.Path(root) / "repo"
        os.makedirs(self.home, mode=0o700, exist_ok=True)
        os.chmod(self.home, 0o700)
        self.repo.mkdir(mode=0o700, exist_ok=True)

    def _new_compiler(self, sid: str, *, ov_enabled: bool) -> engine.Compiler:
        comp = engine.Compiler(config_override={"memory": {"provider": "openviking" if ov_enabled else ""}})
        comp.on_session_start(sid, hermes_home=self.home, platform="local")
        return comp

    def _deliver_ov_and_select(
        self,
        sid: str,
        raw_rows: list[dict[str, Any]],
        span: tuple[int, int],
        ov_fact: str,
        uid_prefix: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, int]:
        history, assembled = _with_uids(raw_rows, uid_prefix)
        frozen_history, frozen_assembled = copy.deepcopy(history), copy.deepcopy(assembled)
        ov_rows = assembled[: span[0]] + [{"role": "assistant", "content": ov_fact}] + assembled[span[1] :]
        orig_tok = selection.count_messages_tokens(assembled)[0]
        budget = selection.count_messages_tokens(ov_rows)[0] + 80
        self.assertLess(budget, orig_tok)

        comp = self._new_compiler(sid, ov_enabled=True)
        epoch, scope = comp._ov_cache.current_ticket()
        self.assertIsNotNone(scope)
        assert scope is not None
        wm = ov_fx._valid_working_memory(scope, history, span, overview_text=f"# Archive Summary\n\n{ov_fact}")
        self.assertTrue(comp.submit_ov_working_memory(epoch, scope, wm))
        selected = comp.select_context(assembled, conversation_messages=history, budget_tokens=budget)
        self.assertEqual(history, frozen_history)
        self.assertEqual(assembled, frozen_assembled)
        return assembled, selected, budget

    def _archive_rows(
        self,
        path: pathlib.Path,
        read_text: str,
        cause: str,
        call_id: str,
        extra: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": "未解決の根拠と制約を正確に保持すること。"},
            {"role": "user", "content": f"{_TARGET} の B を確認して。公開は保留。"},
            *guidance_fx._tool_turn(call_id, "read_file", {"path": str(path)}, read_text),
            *guidance_fx._work_turn("call_work_1", cause),
            *(extra or []),
            {"role": "user", "content": f"{_TARGET} の B の原因を詳しく調査して。"},
        ]

    def test_ov_recall_rejects_stale_guidance_archive_changed_and_deleted(self) -> None:
        """Scoped OV archive over historical AGENTS.md/agents.md read_file must not inject stale summary or keep raw v1."""
        ov_fact = f"{_STALE_OV_GRANT}: Legacy temporary release grant retained from archived guidance."
        cases = (("AGENTS.md", "changed"), ("agents.md", "changed"), ("AGENTS.md", "deleted"), ("agents.md", "deleted"))
        for idx, (filename, mode) in enumerate(cases):
            with self.subTest(filename=filename, mode=mode):
                sid, cause = f"sess_ov_guid_{mode}_{idx}", f"期限切れ時401想定→200 / clock_skew_ov_950{idx}"
                path = self.repo / sid / filename
                v1_text = _numbered_read(path, _V1_LINES)
                if mode == "changed":
                    v2_text = _numbered_read(path, _V2_LINES)
                    extra = guidance_fx._tool_turn("call_guid_v2", "read_file", {"path": str(path)}, v2_text)
                else:
                    path.unlink()
                    self.assertFalse(path.exists())
                    extra = []
                raw_rows = self._archive_rows(path, v1_text, cause, "call_guid_v1", extra)
                assembled, selected, _budget = self._deliver_ov_and_select(sid, raw_rows, (2, 4), ov_fact, f"g_{idx}")
                effective = assembled if selected is None else selected
                vis = guidance_fx._flatten_text(effective)
                self.assertNotIn(_STALE_OV_GRANT, vis, "stale OV guidance summary substituted into model-bound rows")
                self.assertNotIn(_V1_RAW_MARKER, vis, "old raw guidance body retained in model-bound rows")
                self.assertNotIn(_V1_RAW_GRANT, vis, "old raw guidance grant retained in model-bound rows")
                self.assertIn("公開は保留", vis)
                self.assertIn(cause, vis)
                self.assertEqual([r for r in effective if r.get("role") == "user"], [r for r in assembled if r.get("role") == "user"])
                if mode == "changed":
                    self.assertIn(_V2_CURRENT_MARKER, vis)

    def test_positive_control_ordinary_non_guidance_archive_substitutes_under_pressure(self) -> None:
        """Matched ordinary non-guidance read_file archive must actually substitute under pressure while keeping evidence."""
        sid, cause = "sess_ov_ordinary_pos", "期限切れ時401想定→200 / clock_skew_ov_pos_9601"
        path = self.repo / sid / "docs" / "architecture_notes.md"
        ov_fact = f"{_ORDINARY_OV_FACT}: Legacy token layout background notes archived cleanly."
        raw_rows = self._archive_rows(path, _numbered_read(path, _ORDINARY_LINES), cause, "call_notes_v1")
        assembled, selected, budget = self._deliver_ov_and_select(sid, raw_rows, (2, 4), ov_fact, "ord")
        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertLessEqual(selection.count_messages_tokens(selected)[0], budget)
        vis = guidance_fx._flatten_text(selected)
        self.assertIn(_ORDINARY_OV_FACT, vis)
        self.assertNotIn(_ORDINARY_RAW_MARKER, vis)
        self.assertNotIn("# Archive Summary", vis)
        self.assertIn("公開は保留", vis)
        self.assertIn(cause, vis)
        self.assertEqual([r for r in selected if r.get("role") == "user"], [r for r in assembled if r.get("role") == "user"])

    def test_prefix_unchanged_guidance_preserves_prefix_content_and_order(self) -> None:
        """Unchanged guidance preserves exact cached prefix content and message order across neutral turns."""
        cause = "期限切れ時401想定→200 / clock_skew_prefix_9701"
        sys_v1 = {"role": "system", "content": f"Guidance: {_V1_RAW_MARKER}. 未解決の根拠と制約を正確に保持すること。"}
        u1 = {"role": "user", "content": f"{_TARGET} の B を確認して。公開は保留。"}
        work, noise = guidance_fx._work_turn("call_pref_work", cause), prefix_fx._noise_turn("call_pref_noise", lines=55)
        u2 = {"role": "user", "content": f"{_TARGET} の B の原因を詳しく調査して。"}
        suffix = [{"role": "assistant", "content": "候補箇所の整理を進めました。"}, {"role": "user", "content": "了解。引き続き続けて。"}]
        rows_t1 = [sys_v1, u1, *work, *noise, u2]
        rows_t2 = copy.deepcopy(rows_t1) + copy.deepcopy(suffix)
        window = selection.count_messages_tokens([sys_v1, u1, *work, u2, *suffix])[0] + 140
        self.assertLess(window, selection.count_messages_tokens(rows_t1)[0])

        comp = self._new_compiler("sess_pref_stable", ov_enabled=False)
        ver = comp._cache.version
        sel1 = comp.select_context(rows_t1, budget_tokens=window)
        sel2 = comp.select_context(rows_t2, budget_tokens=window)
        self.assertIsNotNone(sel1)
        self.assertIsNotNone(sel2)
        assert sel1 is not None and sel2 is not None
        self.assertEqual(sel2[: len(sel1)], sel1)
        self.assertEqual(sel2[len(sel1) :], suffix)
        self.assertEqual(comp._cache.version, ver)
        vis2 = guidance_fx._flatten_text(sel2)
        self.assertIn(_V1_RAW_MARKER, vis2)
        self.assertIn("公開は保留", vis2)
        self.assertIn(cause, vis2)
        self.assertNotIn("lint_check_item_000.py", vis2)

    def test_prefix_updated_guidance_invalidates_old_without_blanket_flush(self) -> None:
        """Updated guidance invalidates prior guidance while keeping unchanged non-guidance rows and cache state intact."""
        cause = "期限切れ時401想定→200 / clock_skew_prefix_upd_9801"
        u1 = {"role": "user", "content": f"{_TARGET} の B を確認して。公開は保留。"}
        work, noise = guidance_fx._work_turn("call_upd_work", cause), prefix_fx._noise_turn("call_upd_noise", lines=55)
        u2 = {"role": "user", "content": f"{_TARGET} の B の原因を詳しく調査して。"}
        suffix = [{"role": "assistant", "content": "候補箇所の整理を進めました。"}, {"role": "user", "content": "了解。引き続き続けて。"}]

        with self.subTest(update_kind="system_guidance_update"):
            sys_v1 = {"role": "system", "content": f"Guidance: {_V1_RAW_MARKER}. 未解決の根拠と制約を正確に保持すること。"}
            sys_v2 = {"role": "system", "content": f"Guidance: {_V2_CURRENT_MARKER}. 未解決の根拠と制約を正確に保持すること。"}
            rows_t1 = [sys_v1, u1, *work, *noise, u2]
            rows_t2 = copy.deepcopy(rows_t1) + copy.deepcopy(suffix)
            rows_upd = [sys_v2, *copy.deepcopy(rows_t1[1:]), *copy.deepcopy(suffix)]
            window = max(
                selection.count_messages_tokens([sys_v1, u1, *work, u2, *suffix])[0],
                selection.count_messages_tokens([sys_v2, u1, *work, u2, *suffix])[0],
            ) + 140
            self.assertLess(window, selection.count_messages_tokens(rows_t1)[0])
            comp = self._new_compiler("sess_pref_sys_upd", ov_enabled=False)
            ver = comp._cache.version
            self.assertIsNotNone(comp.select_context(rows_t1, budget_tokens=window))
            sel_same = comp.select_context(rows_t2, budget_tokens=window)
            sel_upd = comp.select_context(rows_upd, budget_tokens=window)
            self.assertIsNotNone(sel_same)
            self.assertIsNotNone(sel_upd)
            assert sel_same is not None and sel_upd is not None
            self.assertEqual(sel_upd[0], sys_v2)
            self.assertEqual(sel_upd[1:], sel_same[1:])
            self.assertNotIn(_V1_RAW_MARKER, guidance_fx._flatten_text(sel_upd))
            self.assertIn(_V2_CURRENT_MARKER, guidance_fx._flatten_text(sel_upd))
            self.assertEqual(comp._cache.version, ver)
            self.assertEqual(comp.select_context(rows_t2, budget_tokens=window), sel_same)

        with self.subTest(update_kind="read_file_guidance_update"):
            path = self.repo / "sess_pref_read_upd" / "AGENTS.md"
            read_v1 = guidance_fx._tool_turn("call_pref_guid_v1", "read_file", {"path": str(path)}, _numbered_read(path, _V1_LINES))
            read_v2 = guidance_fx._tool_turn("call_pref_guid_v2", "read_file", {"path": str(path)}, _numbered_read(path, _V2_LINES))
            sys_row = {"role": "system", "content": "未解決の根拠と制約を正確に保持すること。"}
            u3 = {"role": "user", "content": "了解。引き続き続けて。"}
            rows_r1 = [sys_row, u1, *read_v1, *work, *noise, u2]
            rows_r2 = copy.deepcopy(rows_r1) + copy.deepcopy(read_v2) + [copy.deepcopy(u3)]
            window = selection.count_messages_tokens([sys_row, u1, *read_v1, *work, u2, *read_v2, u3])[0] + 140
            self.assertLess(window, selection.count_messages_tokens(rows_r1)[0])
            comp = self._new_compiler("sess_pref_read_upd", ov_enabled=False)
            ver = comp._cache.version
            sel_r1 = comp.select_context(rows_r1, budget_tokens=window)
            self.assertIsNotNone(sel_r1)
            assert sel_r1 is not None
            self.assertIn(_V1_RAW_MARKER, guidance_fx._flatten_text(sel_r1))
            sel_r2 = comp.select_context(rows_r2, budget_tokens=window)
            eff_r2 = rows_r2 if sel_r2 is None else sel_r2
            vis_r2 = guidance_fx._flatten_text(eff_r2)
            self.assertIn(_V2_CURRENT_MARKER, vis_r2)
            self.assertNotIn(_V1_RAW_MARKER, vis_r2, "old AGENTS.md read_file body survived guidance update")
            self.assertNotIn(_V1_RAW_GRANT, vis_r2, "old AGENTS.md grant survived guidance update")
            self.assertIn(cause, vis_r2)
            self.assertEqual([r for r in eff_r2 if r.get("role") == "user"], [u1, u2, u3])
            self.assertEqual(comp._cache.version, ver)


if __name__ == "__main__":
    unittest.main()
