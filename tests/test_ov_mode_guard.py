"""Guard tests for OpenViking mode detection and session-file eligibility."""

from __future__ import annotations

import copy
import unittest
from typing import Any, NamedTuple

import openviking


class _SyntheticFailedReadDict(dict):
    """Clearly synthetic dict subclass carrying read-failure metadata."""

    def __init__(
        self,
        values: dict[str, Any],
        *,
        read_error: BaseException,
        fallback: str | None,
        cache_key: tuple[Any, ...] | None,
    ) -> None:
        super().__init__(values)
        self.read_error = read_error
        self.fallback = fallback
        self.cache_key = cache_key


class _ModeCase(NamedTuple):
    name: str
    config: dict[str, Any]
    expected_mode: str
    expected_allows_session_files: bool


_EMPTY_PROVIDER_VALUES: dict[str, Any] = {"memory": {"provider": ""}}
_DISABLED_PLUGIN_VALUES: dict[str, Any] = {
    "memory": {"provider": "openviking"},
    "plugins": {"disabled": ["openviking"]},
}
_ENABLED_VALUES: dict[str, Any] = {
    "memory": {"provider": "openviking"},
    "plugins": {"disabled": []},
}


class OpenVikingModeGuardTests(unittest.TestCase):
    def test_detect_ov_mode_and_session_file_guard(self) -> None:
        cases = (
            _ModeCase(
                name="ordinary_empty_provider",
                config=copy.deepcopy(_EMPTY_PROVIDER_VALUES),
                expected_mode="disabled",
                expected_allows_session_files=True,
            ),
            _ModeCase(
                name="failed_defaults_empty_provider",
                config=_SyntheticFailedReadDict(
                    copy.deepcopy(_EMPTY_PROVIDER_VALUES),
                    read_error=OSError("config read failed"),
                    fallback="defaults",
                    cache_key=None,
                ),
                expected_mode="ambiguous",
                expected_allows_session_files=False,
            ),
            _ModeCase(
                name="ordinary_disabled_plugin",
                config=copy.deepcopy(_DISABLED_PLUGIN_VALUES),
                expected_mode="disabled",
                expected_allows_session_files=True,
            ),
            _ModeCase(
                name="failed_last_known_good_disabled_plugin",
                config=_SyntheticFailedReadDict(
                    copy.deepcopy(_DISABLED_PLUGIN_VALUES),
                    read_error=ValueError("config parse failed"),
                    fallback=None,
                    cache_key=None,
                ),
                expected_mode="ambiguous",
                expected_allows_session_files=False,
            ),
            _ModeCase(
                name="ordinary_enabled_control",
                config=copy.deepcopy(_ENABLED_VALUES),
                expected_mode="enabled",
                expected_allows_session_files=False,
            ),
        )

        for case in cases:
            before_items = copy.deepcopy(dict(case.config))
            before_attrs = (
                dict(vars(case.config))
                if hasattr(case.config, "__dict__")
                else None
            )

            mode = openviking.detect_ov_mode(case.config)
            allows = openviking.allows_session_files(mode)

            with self.subTest(case=case.name, check="mode"):
                self.assertEqual(mode, case.expected_mode)

            with self.subTest(case=case.name, check="allows_session_files"):
                self.assertIs(allows, case.expected_allows_session_files)

            with self.subTest(case=case.name, check="no_mutation"):
                self.assertEqual(dict(case.config), before_items)
                if before_attrs is not None:
                    self.assertEqual(vars(case.config), before_attrs)
