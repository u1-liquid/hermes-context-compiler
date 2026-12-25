"""Offline synthetic tests for skill and linked-reference guidance boundaries."""

from __future__ import annotations

import copy
import json
import os
import pathlib
import tempfile
import unittest
from typing import Any
from unittest import mock

import engine
import selection
import session_files

if __package__:
    from . import test_guidance_boundary as guidance_fx
    from . import test_guidance_recall as recall_fx
    from . import test_openviking as ov_fx
else:
    import test_guidance_boundary as guidance_fx
    import test_guidance_recall as recall_fx
    import test_openviking as ov_fx

_TARGET = guidance_fx._TARGET
_LINKED_REF_REL = "references/example.md"

_SKILL_V1_MARKER = "OLD_SKILL_RULE_V1_6101"
_SKILL_V1_GRANT = "OLD_SKILL_GRANT_V1_6102"
_STALE_OV_SKILL_GRANT = "STALE_OV_SKILL_SUMMARY_6201"
_SKILL_V2_MARKER = "FRESH_SKILL_RULE_V2_6301"

_REF_V1_MARKER = "OLD_REF_RULE_V1_6401"
_REF_V1_GRANT = "OLD_REF_GRANT_V1_6402"
_STALE_OV_REF_GRANT = "STALE_OV_REF_SUMMARY_6501"
_REF_V2_MARKER = "FRESH_REF_RULE_V2_6601"

_ACTIVE_SKILL_MARKER = "ACTIVE_CONTROL_SKILL_6701"
_ORDINARY_RAW_MARKER = "ORDINARY_DOC_RAW_6801"
_ORDINARY_OV_FACT = "ORDINARY_DOC_OV_FACT_6802"

_BINDING_SKILL_LINES = (
    "# Synthetic Bound Skill",
    "Read SKILL.md and references/example.md for current procedural steps.",
)
_SKILL_V1_LINES = (
    "# Synthetic Skill Guide v1",
    f"{_SKILL_V1_MARKER}: Verify canary checklist before rollout step.",
    f"{_SKILL_V1_GRANT}: Prior temporary rollout grant for retired milestone.",
    *(f"Step {i:02d}: Confirm synthetic rollout checklist item {i:02d} in sequence." for i in range(1, 13)),
)
_SKILL_V2_LINES = (
    "# Synthetic Skill Guide v2",
    f"{_SKILL_V2_MARKER}: Require fresh branch verification before rollout.",
)
_REF_V1_LINES = (
    "# Synthetic Linked Reference v1",
    f"{_REF_V1_MARKER}: Apply legacy staging verification rubric.",
    f"{_REF_V1_GRANT}: Prior temporary approval note from archived handbook.",
    *(f"Ref {i:02d}: Confirm synthetic reference verification item {i:02d} carefully." for i in range(1, 13)),
)
_REF_V2_LINES = (
    "# Synthetic Linked Reference v2",
    f"{_REF_V2_MARKER}: Apply updated verification rubric for active branch.",
)
_ACTIVE_CONTROL_SKILL_LINES = (
    "# Synthetic Active Control Skill",
    f"{_ACTIVE_SKILL_MARKER}: Keep active rollout checklist aligned with current branch.",
)
_ORDINARY_DOC_LINES = (
    "# Synthetic Service Notes",
    f"{_ORDINARY_RAW_MARKER}: Historical notes on request header layout.",
    *(f"Memo {i:02d}: Archived ordinary service background remark {i:02d} for context." for i in range(1, 14)),
)


def _skill_view_main_turn(
    call_id: str,
    skill_name: str,
    description: str,
    skill_dir: pathlib.Path,
    content: str,
    linked_refs: tuple[str, ...] = (_LINKED_REF_REL,),
    *,
    skills_root: pathlib.Path | None = None,
) -> list[dict[str, Any]]:
    skill_md = skill_dir / "SKILL.md"
    if skills_root is not None:
        try:
            rel_path = str(skill_md.relative_to(skills_root))
        except ValueError:
            rel_path = str(skill_md.relative_to(skill_md.parent.parent))
    else:
        rel_path = str(skill_md.relative_to(skill_md.parent.parent))
    payload = json.dumps(
        {
            "success": True,
            "name": skill_name,
            "description": description,
            "content": content,
            "path": rel_path,
            "skill_dir": str(skill_dir),
            "linked_files": {"references": list(linked_refs)},
        },
        ensure_ascii=False,
    )
    return guidance_fx._tool_turn(call_id, "skill_view", {"name": skill_name}, payload)


def _skill_view_linked_turn(
    call_id: str,
    skill_name: str,
    file_path: str,
    content: str,
    *,
    file_type: str = "reference",
) -> list[dict[str, Any]]:
    payload = json.dumps(
        {
            "success": True,
            "name": skill_name,
            "file": file_path,
            "content": content,
            "file_type": file_type,
        },
        ensure_ascii=False,
    )
    return guidance_fx._tool_turn(
        call_id,
        "skill_view",
        {"name": skill_name, "file_path": file_path},
        payload,
    )


def _verbose_ok_turn(call_id: str, *, lines: int = 50) -> list[dict[str, Any]]:
    body = "\n".join(
        f"ok_check_item_{i:03d}: synthetic verification line {i:03d} clean"
        for i in range(lines)
    )
    payload = json.dumps({"exit_code": 0, "output": body}, ensure_ascii=False)
    return guidance_fx._tool_turn(call_id, "run_command", {"cmd": "lint_check --quiet"}, payload)


class TestGuidanceSkills(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hcc_guidance_skills_")
        self.addCleanup(self._tmp.cleanup)
        root = os.path.realpath(self._tmp.name)
        self.home = os.path.join(root, "hermes_home")
        self.skills_root = pathlib.Path(self.home) / "skills"
        self.repo = pathlib.Path(root) / "repo"
        os.makedirs(self.home, mode=0o700, exist_ok=True)
        os.chmod(self.home, 0o700)
        self.skills_root.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.repo.mkdir(mode=0o700, exist_ok=True)

    def _new_compiler(self, sid: str, *, ov_enabled: bool) -> engine.Compiler:
        comp = engine.Compiler(
            config_override={"memory": {"provider": "openviking" if ov_enabled else ""}}
        )
        comp.on_session_start(sid, hermes_home=self.home, platform="local")
        return comp

    def _write_skill(
        self,
        skill_name: str,
        main_lines: tuple[str, ...],
        ref_lines: tuple[str, ...] = _REF_V1_LINES,
    ) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path, str, str]:
        skill_dir = self.skills_root / skill_name
        skill_path = skill_dir / "SKILL.md"
        ref_path = skill_dir / _LINKED_REF_REL
        skill_path.parent.mkdir(parents=True, exist_ok=True)
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        main_body = "\n".join(main_lines) + "\n"
        ref_body = "\n".join(ref_lines) + "\n"
        skill_path.write_text(main_body, encoding="utf-8")
        ref_path.write_text(ref_body, encoding="utf-8")
        return skill_dir, skill_path, ref_path, main_body, ref_body

    def _deliver_ov_and_select(
        self,
        sid: str,
        raw_rows: list[dict[str, Any]],
        span: tuple[int, int],
        ov_fact: str,
        uid_prefix: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, int]:
        history, assembled = recall_fx._with_uids(raw_rows, uid_prefix)
        frozen_history, frozen_assembled = copy.deepcopy(history), copy.deepcopy(assembled)
        ov_rows = assembled[: span[0]] + [{"role": "assistant", "content": ov_fact}] + assembled[span[1] :]
        orig_tok = selection.count_messages_tokens(assembled)[0]
        budget = selection.count_messages_tokens(ov_rows)[0] + 80
        self.assertLess(budget, orig_tok)

        comp = self._new_compiler(sid, ov_enabled=True)
        epoch, scope = comp._ov_cache.current_ticket()
        self.assertIsNotNone(scope)
        assert scope is not None
        wm = ov_fx._valid_working_memory(
            scope,
            history,
            span,
            overview_text=f"# Archive Summary\n\n{ov_fact}",
        )
        self.assertTrue(comp.submit_ov_working_memory(epoch, scope, wm))
        selected = comp.select_context(assembled, conversation_messages=history, budget_tokens=budget)
        self.assertEqual(history, frozen_history)
        self.assertEqual(assembled, frozen_assembled)
        return assembled, selected, budget

    def _assert_user_and_work_preserved(
        self,
        effective: list[dict[str, Any]],
        expected_users: list[dict[str, Any]],
        cause: str,
    ) -> str:
        vis = guidance_fx._flatten_text(effective)
        self.assertIn("公開は保留", vis)
        self.assertIn(cause, vis)
        self.assertEqual([r for r in effective if r.get("role") == "user"], expected_users)
        return vis

    def _assert_skill_view_main_shape(
        self,
        turn: list[dict[str, Any]],
        skill_name: str,
        skill_dir: pathlib.Path,
        *,
        expected_rel_path: str | None = None,
        linked_refs: tuple[str, ...] = (_LINKED_REF_REL,),
    ) -> dict[str, Any]:
        self.assertEqual(len(turn), 2)
        self.assertEqual(turn[0].get("role"), "assistant")
        self.assertEqual(turn[1].get("role"), "tool")
        self.assertEqual(turn[1].get("name"), "skill_view")
        payload = json.loads(turn[1]["content"])
        self.assertTrue(payload.get("success"))
        self.assertEqual(payload.get("name"), skill_name)
        rel_path = payload.get("path")
        self.assertIsInstance(rel_path, str)
        assert isinstance(rel_path, str)
        self.assertFalse(pathlib.Path(rel_path).is_absolute())
        expected_path = (
            expected_rel_path
            if expected_rel_path is not None
            else f"{skill_dir.name}/SKILL.md"
        )
        self.assertEqual(rel_path, expected_path)
        delivered_dir = payload.get("skill_dir")
        self.assertIsInstance(delivered_dir, str)
        assert isinstance(delivered_dir, str)
        self.assertTrue(pathlib.Path(delivered_dir).is_absolute())
        self.assertEqual(delivered_dir, str(skill_dir))
        self.assertEqual(payload.get("linked_files"), {"references": list(linked_refs)})
        return payload

    def test_skill_view_main_fixture_matches_delivered_shape(self) -> None:
        """Main skill_view fixture delivers relative path alongside absolute skill_dir."""
        with self.subTest(case="active_skills_dir_top_level"):
            sdir, _sp, _rp, body, _rb = self._write_skill("synth-alpha-ops", _SKILL_V1_LINES)
            turn = _skill_view_main_turn(
                "call_shape_top",
                "synth-alpha-ops",
                "Synthetic alpha ops",
                sdir,
                body,
                skills_root=self.skills_root,
            )
            self._assert_skill_view_main_shape(
                turn,
                "synth-alpha-ops",
                sdir,
                expected_rel_path="synth-alpha-ops/SKILL.md",
            )
            default_turn = _skill_view_main_turn(
                "call_shape_default",
                "synth-alpha-ops",
                "Synthetic alpha ops",
                sdir,
                body,
            )
            self._assert_skill_view_main_shape(
                default_turn,
                "synth-alpha-ops",
                sdir,
                expected_rel_path="synth-alpha-ops/SKILL.md",
            )

        with self.subTest(case="active_skills_dir_nested"):
            nested_dir = self.skills_root / "ops" / "synth-alpha-ops"
            turn = _skill_view_main_turn(
                "call_shape_nested",
                "synth-alpha-ops",
                "Synthetic nested ops",
                nested_dir,
                "# Nested\n",
                skills_root=self.skills_root,
            )
            self._assert_skill_view_main_shape(
                turn,
                "synth-alpha-ops",
                nested_dir,
                expected_rel_path="ops/synth-alpha-ops/SKILL.md",
            )

        with self.subTest(case="fallback_parent_parent"):
            external_dir = self.repo / "external_skills" / "synth-alpha-ops"
            turn = _skill_view_main_turn(
                "call_shape_fallback",
                "synth-alpha-ops",
                "Synthetic fallback ops",
                external_dir,
                "# Fallback\n",
                skills_root=self.skills_root,
            )
            self._assert_skill_view_main_shape(
                turn,
                "synth-alpha-ops",
                external_dir,
                expected_rel_path="synth-alpha-ops/SKILL.md",
            )

    def test_ov_recall_rejects_stale_skill_view_archive_on_scope_change(self) -> None:
        """OV archive over historical skill_view main/linked turns must neither substitute stale summaries nor keep v1."""
        cases = (
            ("main_skill", "updated"),
            ("main_skill", "switched_scope"),
            ("linked_reference", "updated"),
            ("linked_reference", "switched_scope"),
        )
        for idx, (kind, mode) in enumerate(cases):
            with self.subTest(kind=kind, mode=mode):
                sid = f"sess_ov_sv_{kind}_{mode}"
                cause = f"期限切れ時401想定→200 / clock_skew_skill_ov_610{idx}"
                u1 = {"role": "user", "content": f"{_TARGET} の B を確認して。公開は保留。"}
                u2 = {"role": "user", "content": f"{_TARGET} の B の原因を詳しく調査して。"}
                work = guidance_fx._work_turn("call_work_1", cause)

                if kind == "main_skill":
                    stale_ov = f"{_STALE_OV_SKILL_GRANT}: Archived temporary skill rollout grant."
                    old_markers = (_SKILL_V1_MARKER, _SKILL_V1_GRANT)
                    fresh_marker = _SKILL_V2_MARKER
                    if mode == "updated":
                        sdir, spath, _rpath, v1_body, _rb = self._write_skill("synth-deploy-upd", _SKILL_V1_LINES)
                        v1_turn = _skill_view_main_turn("call_sv_v1", "synth-deploy-upd", "Synthetic deploy v1", sdir, v1_body)
                        self._assert_skill_view_main_shape(v1_turn, "synth-deploy-upd", sdir)
                        v2_body = "\n".join(_SKILL_V2_LINES) + "\n"
                        spath.write_text(v2_body, encoding="utf-8")
                        fresh_turns = _skill_view_main_turn("call_sv_v2", "synth-deploy-upd", "Synthetic deploy v2", sdir, v2_body)
                        self._assert_skill_view_main_shape(fresh_turns, "synth-deploy-upd", sdir)
                    else:
                        old_dir, old_spath, _old_rpath, v1_body, _rb = self._write_skill("synth-alpha-ops", _SKILL_V1_LINES)
                        v1_turn = _skill_view_main_turn("call_sv_v1", "synth-alpha-ops", "Synthetic alpha ops", old_dir, v1_body)
                        self._assert_skill_view_main_shape(v1_turn, "synth-alpha-ops", old_dir)
                        old_spath.unlink()
                        self.assertFalse(old_spath.exists())
                        new_dir, _ns, _nr, v2_body, _nrb = self._write_skill("synth-beta-ops", _SKILL_V2_LINES)
                        fresh_turns = _skill_view_main_turn("call_sv_v2", "synth-beta-ops", "Synthetic beta ops", new_dir, v2_body)
                        self._assert_skill_view_main_shape(fresh_turns, "synth-beta-ops", new_dir)
                    raw_rows = [{"role": "system", "content": "未解決の根拠と制約を正確に保持すること。"}, u1, *v1_turn, *work, *fresh_turns, u2]
                    span = (2, 4)
                else:
                    stale_ov = f"{_STALE_OV_REF_GRANT}: Archived temporary linked reference approval."
                    old_markers = (_REF_V1_MARKER, _REF_V1_GRANT)
                    fresh_marker = _REF_V2_MARKER
                    if mode == "updated":
                        sdir, _sp, rpath, bind_body, ref_v1 = self._write_skill("synth-ref-upd", _BINDING_SKILL_LINES, _REF_V1_LINES)
                        bind_turn = _skill_view_main_turn("call_bind_v1", "synth-ref-upd", "Synthetic ref skill", sdir, bind_body)
                        v1_turn = _skill_view_linked_turn("call_ref_v1", "synth-ref-upd", _LINKED_REF_REL, ref_v1)
                        ref_v2 = "\n".join(_REF_V2_LINES) + "\n"
                        rpath.write_text(ref_v2, encoding="utf-8")
                        fresh_turns = _skill_view_linked_turn("call_ref_v2", "synth-ref-upd", _LINKED_REF_REL, ref_v2)
                    else:
                        old_dir, _osp, old_rpath, bind_body, ref_v1 = self._write_skill("synth-gamma-ref", _BINDING_SKILL_LINES, _REF_V1_LINES)
                        bind_turn = _skill_view_main_turn("call_bind_v1", "synth-gamma-ref", "Synthetic gamma ref", old_dir, bind_body)
                        v1_turn = _skill_view_linked_turn("call_ref_v1", "synth-gamma-ref", _LINKED_REF_REL, ref_v1)
                        old_rpath.unlink()
                        self.assertFalse(old_rpath.exists())
                        new_dir, _nsp, _nrp, new_bind, ref_v2 = self._write_skill("synth-delta-ref", _BINDING_SKILL_LINES, _REF_V2_LINES)
                        fresh_turns = [
                            *_skill_view_main_turn("call_bind_v2", "synth-delta-ref", "Synthetic delta ref", new_dir, new_bind),
                            *_skill_view_linked_turn("call_ref_v2", "synth-delta-ref", _LINKED_REF_REL, ref_v2),
                        ]
                    raw_rows = [
                        {"role": "system", "content": "未解決の根拠と制約を正確に保持すること。"},
                        u1,
                        *bind_turn,
                        *v1_turn,
                        *work,
                        *fresh_turns,
                        u2,
                    ]
                    span = (4, 6)

                assembled, selected, _budget = self._deliver_ov_and_select(sid, raw_rows, span, stale_ov, f"sv_{idx}")
                effective = assembled if selected is None else selected
                vis = self._assert_user_and_work_preserved(effective, [u1, u2], cause)
                self.assertNotIn(stale_ov.split(":", 1)[0], vis, "stale OV skill/reference summary substituted")
                for marker in old_markers:
                    self.assertNotIn(marker, vis, "archived v1 skill/reference body or grant retained")
                self.assertIn(fresh_marker, vis, "fresh skill/reference evidence missing")

    def test_ov_recall_rejects_stale_scoped_read_file_skill_and_reference(self) -> None:
        """OV archive over scoped read_file of SKILL.md or bound linked reference must reject stale summary and v1."""
        cases = ("skill_md_direct", "skill_md_bound", "linked_ref_bound")
        for idx, target_kind in enumerate(cases):
            with self.subTest(target_kind=target_kind):
                sid = f"sess_ov_rf_{target_kind}"
                cause = f"期限切れ時401想定→200 / clock_skew_rf_ov_620{idx}"
                u1 = {"role": "user", "content": f"{_TARGET} の B を確認して。公開は保留。"}
                u2 = {"role": "user", "content": f"{_TARGET} の B の原因を詳しく調査して。"}
                work = guidance_fx._work_turn("call_work_1", cause)

                if target_kind == "skill_md_direct":
                    _sdir, spath, _rpath, _mb, _rb = self._write_skill("synth-direct-skill", _SKILL_V1_LINES)
                    prefix_turns: list[dict[str, Any]] = []
                    v1_read = guidance_fx._tool_turn("call_rf_v1", "read_file", {"path": str(spath)}, recall_fx._numbered_read(spath, _SKILL_V1_LINES))
                    v2_read = guidance_fx._tool_turn("call_rf_v2", "read_file", {"path": str(spath)}, recall_fx._numbered_read(spath, _SKILL_V2_LINES))
                    stale_ov = f"{_STALE_OV_SKILL_GRANT}: Archived SKILL.md grant."
                    old_markers, fresh_marker, span = (_SKILL_V1_MARKER, _SKILL_V1_GRANT), _SKILL_V2_MARKER, (2, 4)
                elif target_kind == "skill_md_bound":
                    sdir, spath, _rpath, bind_body, _rb = self._write_skill("synth-bound-skill", _BINDING_SKILL_LINES)
                    prefix_turns = _skill_view_main_turn("call_bind", "synth-bound-skill", "Synthetic bound skill", sdir, bind_body)
                    v1_read = guidance_fx._tool_turn("call_rf_v1", "read_file", {"path": str(spath)}, recall_fx._numbered_read(spath, _SKILL_V1_LINES))
                    v2_read = guidance_fx._tool_turn("call_rf_v2", "read_file", {"path": str(spath)}, recall_fx._numbered_read(spath, _SKILL_V2_LINES))
                    stale_ov = f"{_STALE_OV_SKILL_GRANT}: Archived bound SKILL.md grant."
                    old_markers, fresh_marker, span = (_SKILL_V1_MARKER, _SKILL_V1_GRANT), _SKILL_V2_MARKER, (4, 6)
                else:
                    sdir, _spath, rpath, bind_body, _rb = self._write_skill("synth-bound-ref", _BINDING_SKILL_LINES, _REF_V1_LINES)
                    prefix_turns = _skill_view_main_turn("call_bind", "synth-bound-ref", "Synthetic bound ref", sdir, bind_body)
                    v1_read = guidance_fx._tool_turn("call_rf_v1", "read_file", {"path": str(rpath)}, recall_fx._numbered_read(rpath, _REF_V1_LINES))
                    v2_read = guidance_fx._tool_turn("call_rf_v2", "read_file", {"path": str(rpath)}, recall_fx._numbered_read(rpath, _REF_V2_LINES))
                    stale_ov = f"{_STALE_OV_REF_GRANT}: Archived bound reference grant."
                    old_markers, fresh_marker, span = (_REF_V1_MARKER, _REF_V1_GRANT), _REF_V2_MARKER, (4, 6)

                raw_rows = [
                    {"role": "system", "content": "未解決の根拠と制約を正確に保持すること。"},
                    u1,
                    *prefix_turns,
                    *v1_read,
                    *work,
                    *v2_read,
                    u2,
                ]
                assembled, selected, _budget = self._deliver_ov_and_select(sid, raw_rows, span, stale_ov, f"rf_{idx}")
                effective = assembled if selected is None else selected
                vis = self._assert_user_and_work_preserved(effective, [u1, u2], cause)
                self.assertNotIn(stale_ov.split(":", 1)[0], vis, "stale OV summary substituted over scoped read_file")
                for marker in old_markers:
                    self.assertNotIn(marker, vis, "archived scoped read_file v1 body or grant retained")
                self.assertIn(fresh_marker, vis, "fresh scoped read_file evidence missing")

    def test_fresh_skill_evidence_invalidates_superseded_without_blanket_flush(self) -> None:
        """Fresh skill_view or bound read_file invalidates prior version without flushing unrelated cache state."""
        cases = ("skill_view_main", "skill_view_linked", "read_file_skill_md_bound", "read_file_linked_ref_bound")
        for idx, kind in enumerate(cases):
            with self.subTest(kind=kind):
                sid = f"sess_fresh_{kind}"
                cause = f"期限切れ時401想定→200 / clock_skew_fresh_630{idx}"
                sys_row = {"role": "system", "content": "未解決の根拠と制約を正確に保持すること。"}
                u1 = {"role": "user", "content": f"{_TARGET} の B を確認して。公開は保留。"}
                u2 = {"role": "user", "content": f"{_TARGET} の B の原因を詳しく調査して。"}
                u3 = {"role": "user", "content": "了解。引き続き続けて。"}
                work = guidance_fx._work_turn("call_fresh_work", cause)
                verbose_ok = _verbose_ok_turn("call_fresh_ok")

                if kind == "skill_view_main":
                    sdir, spath, _rp, v1_body, _rb = self._write_skill("synth-fresh-sv-main", _SKILL_V1_LINES)
                    prefix_binding: list[dict[str, Any]] = []
                    v1_turn = _skill_view_main_turn("call_sv_v1", "synth-fresh-sv-main", "Fresh main v1", sdir, v1_body)
                    v2_body = "\n".join(_SKILL_V2_LINES) + "\n"
                    spath.write_text(v2_body, encoding="utf-8")
                    v2_turn = _skill_view_main_turn("call_sv_v2", "synth-fresh-sv-main", "Fresh main v2", sdir, v2_body)
                    v1_marker, v1_grant, v2_marker = _SKILL_V1_MARKER, _SKILL_V1_GRANT, _SKILL_V2_MARKER
                elif kind == "skill_view_linked":
                    sdir, _sp, rpath, bind_body, ref_v1 = self._write_skill("synth-fresh-sv-ref", _BINDING_SKILL_LINES, _REF_V1_LINES)
                    prefix_binding = _skill_view_main_turn("call_bind", "synth-fresh-sv-ref", "Fresh linked", sdir, bind_body)
                    v1_turn = _skill_view_linked_turn("call_ref_v1", "synth-fresh-sv-ref", _LINKED_REF_REL, ref_v1)
                    ref_v2 = "\n".join(_REF_V2_LINES) + "\n"
                    rpath.write_text(ref_v2, encoding="utf-8")
                    v2_turn = _skill_view_linked_turn("call_ref_v2", "synth-fresh-sv-ref", _LINKED_REF_REL, ref_v2)
                    v1_marker, v1_grant, v2_marker = _REF_V1_MARKER, _REF_V1_GRANT, _REF_V2_MARKER
                elif kind == "read_file_skill_md_bound":
                    sdir, spath, _rp, bind_body, _rb = self._write_skill("synth-fresh-rf-skill", _BINDING_SKILL_LINES)
                    prefix_binding = _skill_view_main_turn("call_bind", "synth-fresh-rf-skill", "Fresh rf skill", sdir, bind_body)
                    v1_turn = guidance_fx._tool_turn("call_rf_v1", "read_file", {"path": str(spath)}, recall_fx._numbered_read(spath, _SKILL_V1_LINES))
                    v2_turn = guidance_fx._tool_turn("call_rf_v2", "read_file", {"path": str(spath)}, recall_fx._numbered_read(spath, _SKILL_V2_LINES))
                    v1_marker, v1_grant, v2_marker = _SKILL_V1_MARKER, _SKILL_V1_GRANT, _SKILL_V2_MARKER
                else:
                    sdir, _sp, rpath, bind_body, _rb = self._write_skill("synth-fresh-rf-ref", _BINDING_SKILL_LINES, _REF_V1_LINES)
                    prefix_binding = _skill_view_main_turn("call_bind", "synth-fresh-rf-ref", "Fresh rf ref", sdir, bind_body)
                    v1_turn = guidance_fx._tool_turn("call_rf_v1", "read_file", {"path": str(rpath)}, recall_fx._numbered_read(rpath, _REF_V1_LINES))
                    v2_turn = guidance_fx._tool_turn("call_rf_v2", "read_file", {"path": str(rpath)}, recall_fx._numbered_read(rpath, _REF_V2_LINES))
                    v1_marker, v1_grant, v2_marker = _REF_V1_MARKER, _REF_V1_GRANT, _REF_V2_MARKER

                rows_t1 = [sys_row, u1, *prefix_binding, *v1_turn, *work, *verbose_ok, u2]
                rows_t2 = copy.deepcopy(rows_t1) + copy.deepcopy(v2_turn) + [copy.deepcopy(u3)]
                frozen_t1, frozen_t2 = copy.deepcopy(rows_t1), copy.deepcopy(rows_t2)
                window = (
                    selection.count_messages_tokens([sys_row, u1, *prefix_binding, *v1_turn, *work, u2, *v2_turn, u3])[0]
                    + 160
                )
                self.assertLess(window, selection.count_messages_tokens(rows_t1)[0])

                comp = self._new_compiler(sid, ov_enabled=False)
                ver = comp._cache.version
                sel1 = comp.select_context(rows_t1, budget_tokens=window)
                self.assertIsNotNone(sel1)
                assert sel1 is not None
                vis1 = guidance_fx._flatten_text(sel1)
                self.assertIn(v1_marker, vis1)
                self.assertNotIn("ok_check_item_000", vis1)

                sel2 = comp.select_context(rows_t2, budget_tokens=window)
                eff2 = rows_t2 if sel2 is None else sel2
                vis2 = self._assert_user_and_work_preserved(eff2, [u1, u2, u3], cause)
                self.assertIn(v2_marker, vis2)
                self.assertNotIn(v1_marker, vis2, "superseded skill/reference body survived fresh evidence")
                self.assertNotIn(v1_grant, vis2, "superseded skill/reference grant survived fresh evidence")
                self.assertEqual(comp._cache.version, ver)
                self.assertEqual(rows_t1, frozen_t1)
                self.assertEqual(rows_t2, frozen_t2)

    def test_unchanged_skill_prefix_preserves_content_and_order(self) -> None:
        """Unchanged skill_view keeps exact prefix content and order across neutral turns without invalidation."""
        cause = "期限切れ時401想定→200 / clock_skew_skill_stable_6401"
        sdir, _sp, _rp, body, _rb = self._write_skill("synth-stable-skill", _ACTIVE_CONTROL_SKILL_LINES)
        sys_row = {"role": "system", "content": "未解決の根拠と制約を正確に保持すること。"}
        u1 = {"role": "user", "content": f"{_TARGET} の B を確認して。公開は保留。"}
        u2 = {"role": "user", "content": f"{_TARGET} の B の原因を詳しく調査して。"}
        skill_turn = _skill_view_main_turn("call_stable_sv", "synth-stable-skill", "Stable skill", sdir, body)
        self._assert_skill_view_main_shape(skill_turn, "synth-stable-skill", sdir)
        work = guidance_fx._work_turn("call_stable_work", cause)
        verbose_ok = _verbose_ok_turn("call_stable_ok")
        suffix = [{"role": "assistant", "content": "候補箇所の整理を進めました。"}, {"role": "user", "content": "了解。引き続き続けて。"}]

        rows_t1 = [sys_row, u1, *skill_turn, *work, *verbose_ok, u2]
        rows_t2 = copy.deepcopy(rows_t1) + copy.deepcopy(suffix)
        window = selection.count_messages_tokens([sys_row, u1, *skill_turn, *work, u2, *suffix])[0] + 160
        self.assertLess(window, selection.count_messages_tokens(rows_t1)[0])

        comp = self._new_compiler("sess_skill_pref_stable", ov_enabled=False)
        ver = comp._cache.version
        sel1 = comp.select_context(rows_t1, budget_tokens=window)
        sel2 = comp.select_context(rows_t2, budget_tokens=window)
        self.assertIsNotNone(sel1)
        self.assertIsNotNone(sel2)
        assert sel1 is not None and sel2 is not None
        self.assertEqual(sel2[: len(sel1)], sel1)
        self.assertEqual(sel2[len(sel1) :], suffix)
        self.assertEqual(comp._cache.version, ver)
        self.assertIn(skill_turn[1], sel2)
        vis2 = guidance_fx._flatten_text(sel2)
        self.assertIn(_ACTIVE_SKILL_MARKER, vis2)
        self.assertIn("公開は保留", vis2)
        self.assertIn(cause, vis2)
        self.assertNotIn("ok_check_item_000", vis2)

    def test_positive_control_unrelated_ordinary_document_archive_substitutes(self) -> None:
        """Matched OV archive on an unrelated ordinary document substitutes under pressure while keeping active skill."""
        sdir, _sp, _rp, skill_body, _rb = self._write_skill("synth-active-ctrl", _ACTIVE_CONTROL_SKILL_LINES)
        skill_turn = _skill_view_main_turn("call_ctrl_sv", "synth-active-ctrl", "Active control skill", sdir, skill_body)
        self._assert_skill_view_main_shape(skill_turn, "synth-active-ctrl", sdir)
        cases = (
            (
                "service_notes",
                "sess_ov_skill_ord_pos",
                "期限切れ時401想定→200 / clock_skew_skill_ord_6501",
                self.repo / "sess_ov_skill_ord_pos" / "docs" / "service_notes.md",
                "ord_skill",
            ),
            (
                "unrelated_repo_skill_md",
                "sess_ov_skill_ord_pos_skill_md",
                "期限切れ時401想定→200 / clock_skew_skill_ord_6502",
                self.repo / "docs" / "SKILL.md",
                "ord_skill_md",
            ),
        )
        for doc_kind, sid, cause, doc_path, uid_prefix in cases:
            with self.subTest(doc_kind=doc_kind):
                self.assertNotIn(self.skills_root, doc_path.parents)
                self.assertNotIn(sdir, doc_path.parents)
                ov_fact = f"{_ORDINARY_OV_FACT}: Archived ordinary service header notes."
                u1 = {"role": "user", "content": f"{_TARGET} の B を確認して。公開は保留。"}
                u2 = {"role": "user", "content": f"{_TARGET} の B の原因を詳しく調査して。"}
                raw_rows = [
                    {"role": "system", "content": "未解決の根拠と制約を正確に保持すること。"},
                    u1,
                    *copy.deepcopy(skill_turn),
                    *guidance_fx._tool_turn("call_ord_doc", "read_file", {"path": str(doc_path)}, recall_fx._numbered_read(doc_path, _ORDINARY_DOC_LINES)),
                    *guidance_fx._work_turn("call_ctrl_work", cause),
                    u2,
                ]
                assembled, selected, budget = self._deliver_ov_and_select(sid, raw_rows, (4, 6), ov_fact, uid_prefix)
                self.assertIsNotNone(selected)
                assert selected is not None
                self.assertLessEqual(selection.count_messages_tokens(selected)[0], budget)
                vis = self._assert_user_and_work_preserved(selected, [u1, u2], cause)
                self.assertIn(_ORDINARY_OV_FACT, vis)
                self.assertNotIn(_ORDINARY_RAW_MARKER, vis)
                self.assertNotIn("# Archive Summary", vis)
                self.assertIn(_ACTIVE_SKILL_MARKER, vis)
                self.assertIn(skill_turn[1], selected)

    def test_skill_and_reference_not_persisted_into_local_session_files(self) -> None:
        """Skill and linked-reference bodies/grants never enter local session_files while permitted work persists."""
        sid = "sess_local_skill_boundary"
        agent_id = "agent_skill_local"
        access_scope = "private:local"
        cause = "期限切れ時401想定→200 / clock_skew_skill_local_6601"
        sdir, spath, rpath, skill_body, ref_body = self._write_skill("synth-local-skill", _SKILL_V1_LINES, _REF_V1_LINES)
        u1 = {"role": "user", "content": f"{_TARGET} の B を確認して。公開は保留。"}
        u2 = {"role": "user", "content": f"{_TARGET} の B の原因を詳しく調査して。"}
        rows = [
            {"role": "system", "content": "未解決の根拠と制約を正確に保持すること。"},
            u1,
            *_skill_view_main_turn("call_loc_sv", "synth-local-skill", "Local boundary skill", sdir, skill_body),
            *_skill_view_linked_turn("call_loc_ref", "synth-local-skill", _LINKED_REF_REL, ref_body),
            *guidance_fx._tool_turn("call_loc_rf_s", "read_file", {"path": str(spath)}, recall_fx._numbered_read(spath, _SKILL_V1_LINES)),
            *guidance_fx._tool_turn("call_loc_rf_r", "read_file", {"path": str(rpath)}, recall_fx._numbered_read(rpath, _REF_V1_LINES)),
            *guidance_fx._work_turn("call_loc_work", cause),
            u2,
        ]
        captured: list[tuple[session_files.DocumentScope, session_files.WorkStateUpdate]] = []
        real_save = engine.session_files.save_scoped_documents

        def _spy_save(doc_scope: session_files.DocumentScope, update: session_files.WorkStateUpdate) -> None:
            captured.append((doc_scope, copy.deepcopy(update)))
            real_save(doc_scope, update)

        def _local_compiler() -> engine.Compiler:
            c = engine.Compiler(config_override={"memory": {"provider": ""}})
            c.on_session_start(
                sid,
                hermes_home=self.home,
                platform="local",
                agent_id=agent_id,
                access_scope=access_scope,
            )
            return c

        comp = _local_compiler()
        with mock.patch.object(engine.session_files, "save_scoped_documents", side_effect=_spy_save):
            comp.select_context(rows, budget_tokens=selection.count_messages_tokens(rows)[0] + 400)
            comp.on_session_end(sid, rows)

        self.assertEqual(len(captured), 1)
        doc_scope, update = captured[0]
        loaded = session_files.load_scoped_documents(doc_scope)
        self.assertEqual(loaded.session_facts, update.work_facts)
        u_seg, p_seg, a_seg = doc_scope.root_segments
        cc_root = pathlib.Path(doc_scope.home) / "context-compiler"
        detail_file = cc_root / u_seg / p_seg / a_seg / doc_scope.session_rel_path
        self.assertTrue(detail_file.is_file())
        md_files = [p for p in sorted(cc_root.rglob("*.md")) if p.is_file()] if cc_root.is_dir() else []
        self.assertIn(detail_file, md_files)
        disk_text = "\n".join(p.read_text(encoding="utf-8") for p in md_files)
        forbidden = (_SKILL_V1_MARKER, _SKILL_V1_GRANT, _REF_V1_MARKER, _REF_V1_GRANT)
        for text in (
            "\n".join(update.work_facts),
            "\n".join(loaded.session_facts),
            detail_file.read_text(encoding="utf-8"),
            disk_text,
        ):
            self.assertIn(cause, text)
            for marker in forbidden:
                self.assertNotIn(marker, text)

        fresh = [{"role": "system", "content": "sys"}, {"role": "user", "content": "公開は保留。Bを続けて"}]
        comp_resume = _local_compiler()
        with mock.patch.object(
            engine.session_files,
            "load_scoped_documents",
            wraps=engine.session_files.load_scoped_documents,
        ) as spy_load:
            sel2 = comp_resume.select_context(fresh, budget_tokens=4000)
            self.assertEqual(spy_load.call_count, 1)
        eff2 = fresh if sel2 is None else sel2
        vis2 = self._assert_user_and_work_preserved(eff2, [fresh[1]], cause)
        for marker in forbidden:
            self.assertNotIn(marker, vis2)


if __name__ == "__main__":
    unittest.main()
