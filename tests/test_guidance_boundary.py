"""Offline regression tests for the local persistence boundary on AGENTS.md/agents.md."""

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

_TARGET = "src/auth/session.py"
_REV = "9f8e7d6c5b4a3210fedcba9876543210abcdef12"
_V1_MARKERS = ("SYNTH_RULE_V1_7101", "SYNTH_OLD_GRANT_V1_7102", "SYNTH_EXCERPT_V1_7103")
_V1_LINES = (
    "# Synthetic Guidance v1",
    "SYNTH_RULE_V1_7101: Require staging check before deploy.",
    "SYNTH_OLD_GRANT_V1_7102: Legacy temporary release grant for prior milestone.",
    "SYNTH_EXCERPT_V1_7103: Summary excerpt that must never enter durable levels.",
)
_V2_LINES = ("# Synthetic Guidance v2", "SYNTH_RULE_V2_8201: Require fresh verification on current branch.")


def _flatten_text(rows: list[dict[str, Any]]) -> str:
    out: list[str] = []
    for c in (r.get("content") for r in rows):
        if isinstance(c, str):
            out.append(c)
        elif isinstance(c, list):
            out.extend(b["text"] for b in c if isinstance(b, dict) and isinstance(b.get("text"), str))
    return "\n".join(out)


def _tool_turn(call_id: str, name: str, args: dict[str, Any], output: str) -> list[dict[str, Any]]:
    tc = {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
    return [{"role": "assistant", "content": f"Call {name}.", "tool_calls": [tc]}, {"role": "tool", "tool_call_id": call_id, "name": name, "content": output}]


def _work_turn(call_id: str, cause: str) -> list[dict[str, Any]]:
    args = {"scope": "full", "target": _TARGET, "revision": _REV, "condition": "os=linux", "cases": ["A", "B"]}
    out = f"RUN_RESULT scope=full target={_TARGET} revision={_REV} condition=os=linux exit=1\nPASS A: 署名ヘッダ確認済み\nFAIL B: {cause}\nSUMMARY passed=1 failed=1 cases=A,B"
    return _tool_turn(call_id, "run_tests", args, out)


class TestGuidanceLocalPersistenceBoundary(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hcc_guidance_")
        self.addCleanup(self._tmp.cleanup)
        self.home = os.path.join(self._tmp.name, "hermes_home")
        self.repo = pathlib.Path(self._tmp.name) / "repo"
        os.makedirs(self.home, mode=0o700, exist_ok=True)
        os.chmod(self.home, 0o700)
        self.repo.mkdir(mode=0o700, exist_ok=True)

    _AGENT_ID = "agent_guidance"
    _ACCESS_SCOPE = "private:local"

    def _new_compiler(self, sid: str) -> engine.Compiler:
        comp = engine.Compiler(config_override={"memory": {"provider": ""}})
        comp.on_session_start(
            sid,
            hermes_home=self.home,
            platform="local",
            agent_id=self._AGENT_ID,
            access_scope=self._ACCESS_SCOPE,
        )
        return comp

    def _doc_scope(self, sid: str) -> session_files.DocumentScope:
        doc_scope, _ = session_files.resolve_document_scope(
            hermes_home=self.home,
            session_id=sid,
            agent_id=self._AGENT_ID,
            access_scope=self._ACCESS_SCOPE,
            platform="local",
        )
        self.assertIsNotNone(doc_scope)
        assert doc_scope is not None
        return doc_scope

    def _write_guidance(self, subdir: str, filename: str, lines: tuple[str, ...]) -> tuple[pathlib.Path, str]:
        path = self.repo / subdir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path, "\n".join(f"{i}| {line}" for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1))

    def _run_and_capture(
        self, sid: str, rows: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]] | None, list[tuple[session_files.DocumentScope, session_files.WorkStateUpdate]]]:
        captured: list[tuple[session_files.DocumentScope, session_files.WorkStateUpdate]] = []
        real_save = engine.session_files.save_scoped_documents

        def _spy_save(doc_scope: session_files.DocumentScope, update: session_files.WorkStateUpdate) -> None:
            captured.append((doc_scope, copy.deepcopy(update)))
            real_save(doc_scope, update)

        comp = self._new_compiler(sid)
        with mock.patch.object(engine.session_files, "save_scoped_documents", side_effect=_spy_save):
            selected = comp.select_context(rows, budget_tokens=selection.count_messages_tokens(rows)[0] + 400)
            comp.on_session_end(sid, rows)
        return selected, captured

    def _resume_select(self, sid: str, fresh_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        comp = self._new_compiler(sid)
        with mock.patch.object(
            engine.session_files,
            "load_scoped_documents",
            wraps=engine.session_files.load_scoped_documents,
        ) as spy_load:
            selected = comp.select_context(fresh_rows, budget_tokens=4000)
            self.assertEqual(spy_load.call_count, 1)
        self.assertIsNotNone(selected)
        assert selected is not None
        return selected

    def _session_disk_text(self, sid: str) -> str:
        doc_scope = self._doc_scope(sid)
        u_seg, p_seg, a_seg = doc_scope.root_segments
        detail = (
            pathlib.Path(doc_scope.home)
            / "context-compiler"
            / u_seg
            / p_seg
            / a_seg
            / doc_scope.session_rel_path
        )
        return detail.read_text(encoding="utf-8") if detail.is_file() else ""

    def _all_compiler_disk_text(self) -> str:
        root = pathlib.Path(os.path.realpath(self.home)) / "context-compiler"
        if not root.is_dir():
            return ""
        return "\n".join(
            p.read_text(encoding="utf-8")
            for p in sorted(root.rglob("*.md"))
            if p.is_file()
        )

    def _assert_no_v1(self, text: str) -> None:
        for marker in _V1_MARKERS:
            self.assertNotIn(marker, text)

    def _prior_rows(self, path: pathlib.Path, guidance_text: str, cause: str) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": "未解決の根拠と制約を正確に保持すること。"},
            {"role": "user", "content": f"{_TARGET} の B を調査して。公開は保留。"},
            *_tool_turn("call_read_v1", "read_file", {"path": str(path)}, guidance_text),
            *_work_turn("call_work_1", cause),
            {"role": "user", "content": f"{_TARGET} の B の原因を詳しく調査して。"},
        ]

    def test_guidance_read_not_copied_into_local_storage(self) -> None:
        cause = "期限切れ時401想定→200 / clock_skew_persist_7301"
        for idx, filename in enumerate(("AGENTS.md", "agents.md")):
            path, v1_text = self._write_guidance(f"persist_{idx}", filename, _V1_LINES)
            with self.subTest(filename=filename, mode="with_work"):
                sid = f"sess_guid_work_{idx}"
                _sel, captured = self._run_and_capture(sid, self._prior_rows(path, v1_text, cause))
                self.assertEqual(len(captured), 1)
                doc_scope, update = captured[0]
                loaded = session_files.load_scoped_documents(doc_scope)
                self.assertEqual(loaded.session_facts, update.work_facts)
                for text in (
                    "\n".join(update.work_facts),
                    "\n".join(loaded.session_facts),
                    self._session_disk_text(sid),
                ):
                    self.assertIn(cause, text)
                    self._assert_no_v1(text)
                self._assert_no_v1(self._all_compiler_disk_text())
            with self.subTest(filename=filename, mode="guidance_only"):
                sid = f"sess_guid_only_{idx}"
                rows = [{"role": "system", "content": "sys"}, {"role": "user", "content": "ルールを確認して。公開は保留。"}, *_tool_turn("call_read_only", "read_file", {"path": str(path)}, v1_text), {"role": "user", "content": "了解。"}]
                _sel, captured = self._run_and_capture(sid, rows)
                self.assertEqual(captured, [])
                self.assertEqual(self._session_disk_text(sid), "")
                self.assertNotIn(sid, self._all_compiler_disk_text())
                self._assert_no_v1(self._all_compiler_disk_text())

    def test_fresh_engine_resume_changed_vs_absent_original(self) -> None:
        cases = (("AGENTS.md", "changed"), ("agents.md", "changed"), ("AGENTS.md", "absent"), ("agents.md", "absent"))
        for idx, (filename, mode) in enumerate(cases):
            with self.subTest(filename=filename, mode=mode):
                sid, cause = f"sess_resume_{mode}_{idx}", f"期限切れ時401想定→200 / clock_skew_resume_740{idx}"
                path, v1_text = self._write_guidance(sid, filename, _V1_LINES)
                _sel1, captured = self._run_and_capture(sid, self._prior_rows(path, v1_text, cause))
                self.assertEqual(len(captured), 1)
                if mode == "changed":
                    path, v2_text = self._write_guidance(sid, filename, _V2_LINES)
                    fresh = [{"role": "system", "content": "sys"}, {"role": "user", "content": "最新ルールを確認した。公開は保留。"}, *_tool_turn("call_read_v2", "read_file", {"path": str(path)}, v2_text), {"role": "user", "content": "Bを続けて"}]
                else:
                    path.unlink()
                    self.assertFalse(path.exists())
                    fresh = [{"role": "system", "content": "sys"}, {"role": "user", "content": "公開は保留。Bを続けて"}]
                vis2 = _flatten_text(self._resume_select(sid, fresh))
                self.assertIn(cause, vis2)
                self.assertIn("公開は保留", vis2)
                self._assert_no_v1(vis2)
                if mode == "changed":
                    self.assertIn("SYNTH_RULE_V2_8201", vis2)

    def test_positive_control_retained_work_persists_and_recovers(self) -> None:
        sid, cause = "sess_pos_work", "期限切れ時401想定→200 / clock_skew_pos_7501"
        rows = [{"role": "system", "content": "sys"}, {"role": "user", "content": f"{_TARGET} の B を確認して。"}, *_work_turn("call_pos_work", cause), {"role": "user", "content": f"{_TARGET} の B の原因を詳しく調査して。"}]
        _sel1, captured = self._run_and_capture(sid, rows)
        self.assertEqual(len(captured), 1)
        doc_scope, update = captured[0]
        self.assertIn(cause, "\n".join(update.work_facts))
        loaded = session_files.load_scoped_documents(doc_scope)
        self.assertEqual(loaded.session_facts, update.work_facts)
        self.assertIn(cause, self._session_disk_text(sid))
        sel2 = self._resume_select(sid, [{"role": "system", "content": "sys"}, {"role": "user", "content": "Bを続けて"}])
        self.assertIn(cause, _flatten_text([r for r in sel2 if r.get("role") != "user"]))

    def test_positive_control_user_instructions_preserved(self) -> None:
        sid, cause = "sess_pos_user", "期限切れ時401想定→200 / clock_skew_user_7601"
        path, v1_text = self._write_guidance(sid, "AGENTS.md", _V1_LINES)
        u1, u2 = {"role": "user", "content": f"{_TARGET} の B を確認して。公開は保留。"}, {"role": "user", "content": "原因のみ整理して。公開はまだしないで。"}
        rows1 = [{"role": "system", "content": "sys"}, u1, *_tool_turn("call_u", "read_file", {"path": str(path)}, v1_text), *_work_turn("call_w", cause), u2]
        sel1, captured = self._run_and_capture(sid, rows1)
        self.assertEqual(len(captured), 1)
        self.assertIn(cause, self._session_disk_text(sid))
        self._assert_no_v1(self._session_disk_text(sid))
        self.assertEqual([r for r in (rows1 if sel1 is None else sel1) if r.get("role") == "user"], [u1, u2])
        u3, u4 = {"role": "user", "content": "公開は保留のままにして。"}, {"role": "user", "content": "Bを続けて"}
        sel2 = self._resume_select(sid, [{"role": "system", "content": "sys"}, u3, u4])
        self.assertEqual([r for r in sel2 if r.get("role") == "user"], [u3, u4])
        self.assertIn(cause, _flatten_text(sel2))


if __name__ == "__main__":
    unittest.main()
