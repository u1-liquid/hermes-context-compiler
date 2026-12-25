"""Real-integration probe for OpenViking in an isolated synthetic Hermes profile.

Never seeds a hand-authored overview as a positive integration pass.
Checks whether the pinned Hermes v1.0.8 source + isolated profile provides an installed
OpenViking memory producer (`@openviking/hermes-plugin`); when absent, proves replacement
stays OFF with zero session-file operations and explicitly skips the live-producer positive
gate with the exact missing source requirement.
"""

from __future__ import annotations

import os
import pathlib
import tempfile
import unittest
from unittest import mock

import engine
import openviking
import session_files


def _ov_memory_producer_available(isolated_home: str) -> tuple[bool, str]:
    """Check whether a real OpenViking MemoryProvider bridge is installed in isolated_home."""
    with mock.patch.dict(os.environ, {"HERMES_HOME": isolated_home}):
        from plugins import memory as mem_plugins

        pdir = mem_plugins.find_provider_dir("openviking")
        ep = mem_plugins.find_provider_entry_point("openviking")
        if pdir is None and ep is None:
            return (
                False,
                "OpenViking memory provider bridge (@openviking/hermes-plugin 3.0.2) is not "
                "installed in pinned Hermes v1.0.8 source or isolated HERMES_HOME; "
                "plugin-catalog/openviking.yaml is catalog metadata only and setup/installs "
                "are prohibited. First-release live OV archive-replacement gate remains UNMET.",
            )
        return True, f"provider={pdir or ep}"


class TestOVIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hcc_t4_ov_int_")
        self.addCleanup(self._tmp.cleanup)
        self.hermes_home = os.path.realpath(self._tmp.name)
        (pathlib.Path(self.hermes_home) / "config.yaml").write_text(
            "memory:\n  provider: openviking\n",
            encoding="utf-8",
        )

    def test_enabled_ov_without_installed_producer_keeps_replacement_off_and_no_files(self) -> None:
        """When OV is configured enabled without an installed producer, zero file ops occur and replacement stays off."""
        with mock.patch.dict(os.environ, {"HERMES_HOME": self.hermes_home}):
            from hermes_cli import config as hcfg

            hcfg.ConfigStore.active().invalidate()
            comp = engine.Compiler()
            comp.update_model("gpt-4.1", 128_000)
            comp.on_session_start("sess_ov_int_01", hermes_home=self.hermes_home, platform="cli")

            file_ops: list[str] = []
            with mock.patch("session_files.load", side_effect=lambda *a, **k: file_ops.append("load") or {}), mock.patch(
                "session_files.save", side_effect=lambda *a, **k: file_ops.append("save")
            ):
                rows = [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "src/auth/session.py の確認。公開は保留。"},
                    {"role": "user", "content": "次に何をする？"},
                ]
                out = comp.select_context(
                    rows,
                    conversation_messages=rows,
                    incoming_message=rows[-1],
                    budget_tokens=4000,
                )
                self.assertIsNone(out)
                comp.on_session_end("sess_ov_int_01", rows)

            self.assertEqual(file_ops, [])
            self.assertFalse((pathlib.Path(self.hermes_home) / "context-compiler").exists())
            self.assertEqual(openviking.detect_ov_mode(), "enabled")

    def test_live_ov_archive_generation_and_span_replacement(self) -> None:
        """Positive live OV archive-replacement gate (skipped honestly when producer is absent)."""
        available, reason = _ov_memory_producer_available(self.hermes_home)
        if not available:
            self.skipTest(reason)
        self.fail("Unexpectedly found OV producer without live integration assertions wired")


if __name__ == "__main__":
    unittest.main()
