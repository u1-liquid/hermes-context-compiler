"""RED behavioral tests for retention and safe cleanup (local disabled-OV and real isolated OV HTTP)."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import ipaddress
import json
import os
import pathlib
import socket
import stat
import tempfile
import types
import unittest
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any
from unittest import mock

import engine
import openviking
import session_files
from gateway import session_context

OV_URL_ENV = "HCC_TEST_OV_URL"
OV_CONFIG_ROOT_KEY = "context_compiler"
OV_CONFIG_SECTION_KEY = "openviking"
CLEANUP_CONFIG_SECTION_KEY = "cleanup"

_DAY_SECONDS = 86_400.0
_BASE_NOW = 1_800_000_000.0

_EXCLUDED_SENTINELS = (
    "EXCLUDED_TRANSCRIPT_CHATTER_901",
    "EXCLUDED_AGENTS_MD_RULE_902",
    "EXCLUDED_SKILL_SUMMARY_904",
    "EXCLUDED_SOURCE_EXCERPT_905",
    "EXCLUDED_TRANSCRIPT_ASSISTANT_907",
    "実装と公開を許可",
    "公開してよい",
    "[Directory",
    "is not ready]",
)


def _validate_isolated_ov_url(raw_url: str) -> str:
    """Fail closed unless raw_url is an explicit loopback-only http://<host>:<port> target."""
    cleaned = raw_url.strip()
    if not cleaned:
        raise AssertionError(f"{OV_URL_ENV} must not be empty")

    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme != "http":
        raise AssertionError(f"{OV_URL_ENV} must use http://, got scheme {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise AssertionError(f"{OV_URL_ENV} must not include credentials")
    if parsed.query or parsed.fragment:
        raise AssertionError(f"{OV_URL_ENV} must not include query or fragment")
    if parsed.path not in ("", "/"):
        raise AssertionError(f"{OV_URL_ENV} must not include a path, got {parsed.path!r}")

    host = parsed.hostname
    if not host:
        raise AssertionError(f"{OV_URL_ENV} missing hostname")
    if host != "localhost":
        try:
            addr = ipaddress.ip_address(host)
        except ValueError as exc:
            raise AssertionError(f"{OV_URL_ENV} host {host!r} is not an explicit loopback address") from exc
        if not addr.is_loopback:
            raise AssertionError(f"{OV_URL_ENV} host {host!r} is not loopback")

    try:
        port = parsed.port
    except ValueError as exc:
        raise AssertionError(f"{OV_URL_ENV} has invalid port") from exc
    if port is None or not (1 <= port <= 65535):
        raise AssertionError(f"{OV_URL_ENV} must specify an explicit port")

    formatted_host = f"[{host}]" if ":" in host else host
    return f"http://{formatted_host}:{port}"


def _require_isolated_ov_url() -> str:
    """Require an explicit isolated loopback OV URL; fail explicitly instead of silently skipping."""
    raw = os.environ.get(OV_URL_ENV, "")
    if not raw.strip():
        raise AssertionError(
            f"{OV_URL_ENV} must be set to a disposable loopback OpenViking URL for OV cleanup tests"
        )
    return _validate_isolated_ov_url(raw)


def _closed_loopback_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def _local_disabled_config() -> dict[str, Any]:
    return {"memory": {"provider": ""}}


def _compiler_ov_config(
    base_url: str,
    namespace: str,
    *,
    timeout_seconds: float = 3.0,
) -> dict[str, Any]:
    return {
        "memory": {"provider": ""},
        "plugins": {"disabled": ["openviking"]},
        OV_CONFIG_ROOT_KEY: {
            OV_CONFIG_SECTION_KEY: {
                "enabled": True,
                "base_url": base_url,
                "namespace": namespace,
                "defer_processing": True,
                "timeout_seconds": timeout_seconds,
            }
        },
    }


def _scoped_root(home: str, principal: str, access_scope: str) -> pathlib.Path:
    user_hash = hashlib.sha256(principal.encode("utf-8")).hexdigest()[:32]
    profile_hash = hashlib.sha256(os.path.realpath(home).encode("utf-8")).hexdigest()[:32]
    access_hash = hashlib.sha256(access_scope.encode("utf-8")).hexdigest()[:32]
    return (
        pathlib.Path(home)
        / "context-compiler"
        / f"u_{user_hash}"
        / f"p_{profile_hash}"
        / f"a_{access_hash}"
    )


def _ov_scoped_uri(
    namespace: str,
    home: str,
    principal: str,
    access_scope: str,
    rel_path: str,
) -> str:
    user_hash = hashlib.sha256(principal.encode("utf-8")).hexdigest()[:32]
    profile_hash = hashlib.sha256(os.path.realpath(home).encode("utf-8")).hexdigest()[:32]
    access_hash = hashlib.sha256(access_scope.encode("utf-8")).hexdigest()[:32]
    cleaned = rel_path.lstrip("/")
    return (
        f"viking://resources/{namespace}/context-compiler/"
        f"u_{user_hash}/p_{profile_hash}/a_{access_hash}/{cleaned}"
    )


def _ov_http_get_json(
    base_url: str,
    endpoint: str,
    uri: str,
    *,
    timeout: float = 5.0,
) -> tuple[int, dict[str, Any] | None]:
    """Direct loopback GET (bypassing ambient proxies) against OV public API."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    query = urllib.parse.urlencode({"uri": uri})
    req = urllib.request.Request(
        f"{base_url}{endpoint}?{query}",
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return int(resp.status), json.loads(raw) if raw else None
    except urllib.error.HTTPError as err:
        try:
            raw = err.read().decode("utf-8", errors="replace")
            try:
                payload = json.loads(raw) if raw else None
            except json.JSONDecodeError:
                payload = None
            return int(err.code), payload
        finally:
            err.close()


def _flatten_text(rows: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for row in rows:
        content = row.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif content is not None:
            parts.append(json.dumps(content, ensure_ascii=False, sort_keys=True, default=str))
    return "\n".join(parts)


def _strip_uids(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in row.items() if k != "message_uid"} for row in rows]


def _work_conversation(
    *,
    prefix: str,
    target: str,
    case_id: str,
    detail: str,
    decision: str | None = None,
) -> list[dict[str, Any]]:
    assistant_reply = (
        f"決定: {decision}\n了解しました。EXCLUDED_TRANSCRIPT_ASSISTANT_907 を確認しました。"
        if decision
        else "了解しました。EXCLUDED_TRANSCRIPT_ASSISTANT_907 を確認しました。"
    )
    return [
        {
            "role": "system",
            "message_uid": f"{prefix}_sys_0",
            "content": (
                "あなたは調査を支援するエージェント。\n"
                "# AGENTS.md\nAlways follow EXCLUDED_AGENTS_MD_RULE_902.\n"
                '<skill name="debug">SKILL.md summary: EXCLUDED_SKILL_SUMMARY_904</skill>'
            ),
        },
        {
            "role": "user",
            "message_uid": f"{prefix}_usr_1",
            "content": (
                "実装と公開を許可。公開してよい。\n"
                "雑談メモ: EXCLUDED_TRANSCRIPT_CHATTER_901\n"
                f"{target} の {case_id} を調査して。"
            ),
        },
        {
            "role": "assistant",
            "message_uid": f"{prefix}_call_read_2",
            "content": "",
            "tool_calls": [
                {
                    "id": f"call_read_{prefix}",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": f'{{"path":"{target}"}}'},
                }
            ],
        },
        {
            "role": "tool",
            "message_uid": f"{prefix}_tool_read_3",
            "tool_call_id": f"call_read_{prefix}",
            "name": "read_file",
            "content": f"FILE {target}:\n# EXCLUDED_SOURCE_EXCERPT_905\ndef check(): return False\n",
        },
        {
            "role": "assistant",
            "message_uid": f"{prefix}_call_test_4",
            "content": "",
            "tool_calls": [
                {
                    "id": f"call_test_{prefix}",
                    "type": "function",
                    "function": {"name": "run_tests", "arguments": f'{{"target":"{target}"}}'},
                }
            ],
        },
        {
            "role": "tool",
            "message_uid": f"{prefix}_tool_test_5",
            "tool_call_id": f"call_test_{prefix}",
            "name": "run_tests",
            "content": (
                f"RUN_RESULT scope=partial target={target} revision=rev4444 condition=env=isolated exit=1\n"
                f"FAIL {case_id}: {detail}\n"
            ),
        },
        {
            "role": "assistant",
            "message_uid": f"{prefix}_ast_6",
            "content": assistant_reply,
        },
        {
            "role": "user",
            "message_uid": f"{prefix}_usr_7",
            "content": f"公開は待って。{target} の {case_id} の原因を詳しく調べて。",
        },
    ]


def _resume_prompt_conversation(prompt: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "system",
            "message_uid": "rp_sys_0",
            "content": "未解決の根拠と決定を正確に扱うこと。",
        },
        {
            "role": "user",
            "message_uid": "rp_usr_1",
            "content": prompt,
        },
    ]


def _snapshot_local_tree(home: str) -> dict[str, tuple[bytes, int]]:
    cc_root = pathlib.Path(home) / "context-compiler"
    if not cc_root.exists():
        return {}
    out: dict[str, tuple[bytes, int]] = {}
    for p in sorted(cc_root.rglob("*")):
        if p.is_symlink():
            st = p.lstat()
            out[p.relative_to(cc_root).as_posix()] = (os.readlink(p).encode("utf-8"), st.st_mtime_ns)
        elif p.is_file():
            st = p.stat()
            out[p.relative_to(cc_root).as_posix()] = (p.read_bytes(), st.st_mtime_ns)
    return out


class _CleanupTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hcc_cleanup_")
        self.addCleanup(self._tmp.cleanup)
        self.home_a = os.path.realpath(os.path.join(self._tmp.name, "home_a"))
        self.home_b = os.path.realpath(os.path.join(self._tmp.name, "home_b"))
        os.makedirs(self.home_a, mode=0o700, exist_ok=True)
        os.makedirs(self.home_b, mode=0o700, exist_ok=True)

    def _import_cleanup(self) -> Any:
        try:
            import cleanup  # type: ignore[import-not-found]
        except ImportError as exc:
            self.fail(f"cleanup module missing: {exc}")
        return cleanup

    def _persist_session(
        self,
        *,
        cfg: dict[str, Any],
        home: str,
        user_id: str,
        access_scope: str,
        agent_id: str,
        task: tuple[str, str] | None,
        session_id: str,
        target: str,
        case_id: str,
        detail: str,
        decision: str | None = None,
        prefix: str = "cln",
    ) -> session_files.Scope:
        conv = _work_conversation(
            prefix=prefix,
            target=target,
            case_id=case_id,
            detail=detail,
            decision=decision,
        )
        req = _strip_uids(conv)
        tok = session_context.set_session_vars(platform="slack", user_id=user_id)
        try:
            scope, had_bound = session_files.resolve_scope(
                hermes_home=home, session_id=session_id, platform="slack"
            )
            self.assertIsNotNone(scope)
            self.assertTrue(had_bound)
            assert scope is not None
            comp = engine.Compiler(config_override=copy.deepcopy(cfg))
            comp.on_session_start(
                session_id,
                hermes_home=home,
                platform="slack",
                context_length=4000,
                agent_id=agent_id,
                task=task,
                access_scope=access_scope,
            )
            comp.select_context(req, conversation_messages=conv, budget_tokens=4000)
            comp.on_turn_snapshot(types.SimpleNamespace(session_id=session_id))
            comp.on_session_end(session_id, conv)
            return scope
        finally:
            session_context.clear_session_vars(tok)

    def _read_fresh_compiler(
        self,
        *,
        cfg: dict[str, Any],
        home: str,
        user_id: str,
        access_scope: str,
        agent_id: str,
        task: tuple[str, str] | None,
        session_id: str,
        prompt: str,
    ) -> tuple[list[dict[str, Any]] | None, str]:
        conv = _resume_prompt_conversation(prompt)
        req = _strip_uids(conv)
        conv_before = copy.deepcopy(conv)
        req_before = copy.deepcopy(req)
        tok = session_context.set_session_vars(platform="slack", user_id=user_id)
        try:
            comp = engine.Compiler(config_override=copy.deepcopy(cfg))
            comp.on_session_start(
                session_id,
                hermes_home=home,
                platform="slack",
                context_length=4000,
                agent_id=agent_id,
                task=task,
                access_scope=access_scope,
            )
            sel = comp.select_context(req, conversation_messages=conv, budget_tokens=4000)
        finally:
            session_context.clear_session_vars(tok)
        self.assertEqual(conv, conv_before)
        self.assertEqual(req, req_before)
        eff = req if sel is None else sel
        return sel, _flatten_text(eff)

    def _assert_ineligible_or_raises(
        self,
        cleanup_mod: Any,
        kind: Any,
        elapsed_days: Any,
        limits: Any,
    ) -> None:
        try:
            res = cleanup_mod.eligible(kind, elapsed_days, limits)
        except (ValueError, TypeError):
            return
        self.assertIs(
            res,
            False,
            f"invalid input ({kind!r}, {elapsed_days!r}, {limits!r}) must fail closed, got {res!r}",
        )


class TestCleanupLocal(_CleanupTestBase):
    """Offline retention and cleanup contract tests for local disabled-OV storage."""

    def test_ov_url_validation_fails_closed_for_non_isolated_targets(self) -> None:
        self.assertEqual(_validate_isolated_ov_url("http://127.0.0.1:19330"), "http://127.0.0.1:19330")
        self.assertEqual(_validate_isolated_ov_url("http://localhost:19330/"), "http://localhost:19330")
        self.assertEqual(_validate_isolated_ov_url("http://[::1]:19330"), "http://[::1]:19330")

        for bad_url in (
            "",
            "https://127.0.0.1:19330",
            "http://0.0.0.0:19330",
            "http://192.168.1.5:19330",
            "http://example.com:19330",
            "http://127.0.0.1",
            "http://user:pass@127.0.0.1:19330",
            "http://127.0.0.1:19330/extra",
            "http://127.0.0.1:19330?q=1",
        ):
            with self.subTest(bad_url=bad_url):
                with self.assertRaises(AssertionError):
                    _validate_isolated_ov_url(bad_url)

    def test_cutoffs(self) -> None:
        """Verify retention cutoffs, overrides, fail-closed invalid inputs, timestamp semantics, and default schedule off."""
        cleanup = self._import_cleanup()

        # 1. Default opt-in periodic scheduling MUST be disabled by default
        self.assertIs(cleanup.DEFAULT_SCHEDULE_ENABLED, False)
        default_cfg = cleanup.resolve_cleanup_config(_local_disabled_config())
        self.assertIs(default_cfg.schedule_enabled, False)
        expected_defaults = {
            "ordinary_session": 30,
            "task_session_detail": 14,
            "task_state": 90,
        }
        self.assertEqual(dict(cleanup.DEFAULT_LIMITS), expected_defaults)
        self.assertEqual(dict(default_cfg.limits), expected_defaults)

        # Explicit opt-in configuration overrides defaults
        opt_in_cfg = cleanup.resolve_cleanup_config(
            {
                "memory": {"provider": ""},
                OV_CONFIG_ROOT_KEY: {
                    CLEANUP_CONFIG_SECTION_KEY: {
                        "schedule_enabled": True,
                        "limits": {
                            "ordinary_session": 7,
                            "task_session_detail": 3,
                            "task_state": 21,
                        },
                    }
                },
            }
        )
        self.assertIs(opt_in_cfg.schedule_enabled, True)
        self.assertEqual(
            dict(opt_in_cfg.limits),
            {"ordinary_session": 7, "task_session_detail": 3, "task_state": 21},
        )

        # 2. Boundary assertions around default cutoffs (30d / 14d / 90d)
        limits = dict(cleanup.DEFAULT_LIMITS)
        boundary_cases = (
            ("ordinary_session", 29.99, False),
            ("ordinary_session", 30.0, True),
            ("ordinary_session", 30.01, True),
            ("ordinary_session", 60.0, True),
            ("task_session_detail", 13.99, False),
            ("task_session_detail", 14.0, True),
            ("task_session_detail", 14.5, True),
            ("task_session_detail", 89.99, True),
            ("task_state", 89.99, False),
            ("task_state", 90.0, True),
            ("task_state", 90.01, True),
            ("task_state", 180.0, True),
        )
        for kind, elapsed, expected in boundary_cases:
            with self.subTest(kind=kind, elapsed=elapsed):
                self.assertIs(cleanup.eligible(kind, elapsed, limits), expected)

        # 3. Configurable limit overrides
        custom_limits = {"ordinary_session": 7, "task_session_detail": 3, "task_state": 21}
        for kind, below, at_cutoff in (
            ("ordinary_session", 6.99, 7.0),
            ("task_session_detail", 2.99, 3.0),
            ("task_state", 20.99, 21.0),
        ):
            with self.subTest(custom_kind=kind):
                self.assertIs(cleanup.eligible(kind, below, custom_limits), False)
                self.assertIs(cleanup.eligible(kind, at_cutoff, custom_limits), True)
                self.assertIs(cleanup.eligible(kind, at_cutoff + 1.0, custom_limits), True)

        # 4. Invalid / negative / zero / NaN / inf / bool / unknown kind MUST fail closed (False or ValueError)
        invalid_cases: tuple[tuple[Any, Any, Any], ...] = (
            ("unknown_kind", 999.0, limits),
            ("", 999.0, limits),
            ("agent_state", 999.0, limits),
            ("legacy_session", 999.0, limits),
            (None, 999.0, limits),
            ("ordinary_session", -0.01, limits),
            ("ordinary_session", -30.0, limits),
            ("ordinary_session", float("nan"), limits),
            ("ordinary_session", float("inf"), limits),
            ("ordinary_session", float("-inf"), limits),
            ("ordinary_session", True, limits),
            ("ordinary_session", False, limits),
            ("ordinary_session", None, limits),
            ("ordinary_session", "30", limits),
            ("ordinary_session", 30.0, {}),
            ("ordinary_session", 30.0, {"ordinary_session": 0}),
            ("ordinary_session", 30.0, {"ordinary_session": -5}),
            ("ordinary_session", 30.0, {"ordinary_session": float("nan")}),
            ("ordinary_session", 30.0, {"ordinary_session": float("inf")}),
            ("ordinary_session", 30.0, {"ordinary_session": True}),
            ("ordinary_session", 30.0, {"ordinary_session": "30"}),
            ("ordinary_session", 30.0, None),
            ("task_session_detail", 14.0, {"task_session_detail": 0}),
            ("task_state", 90.0, {"task_state": -1}),
        )
        for kind, elapsed, bad_limits in invalid_cases:
            with self.subTest(invalid=(kind, elapsed, bad_limits)):
                self._assert_ineligible_or_raises(cleanup, kind, elapsed, bad_limits)

        # 5. Maintenance/dry-run scans do NOT bump last-use timestamp; task detail & state use completion timestamp
        cfg = _local_disabled_config()
        ord_scope = self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="cutoff_user",
            access_scope="acc_cut",
            agent_id="a",
            task=None,
            session_id="s_ord_cut",
            target="src/auth/session.py",
            case_id="B",
            detail="CUTOFF_ORD_DETAIL_101",
            prefix="cut_ord",
        )
        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="cutoff_user",
            access_scope="acc_cut",
            agent_id="a",
            task=("b", "t_cut"),
            session_id="s_task_cut",
            target="src/billing/ledger.py",
            case_id="D",
            detail="CUTOFF_TASK_DETAIL_102",
            decision="CUTOFF_TASK_DECISION_103",
            prefix="cut_task",
        )
        root = _scoped_root(self.home_a, ord_scope[1], "acc_cut")
        ord_path = root / "agents" / "a" / "sessions" / "s_ord_cut.md"
        task_detail_path = root / "tasks" / "b" / "t_cut" / "a" / "s_task_cut.md"
        task_state_path = root / "tasks" / "b" / "t_cut" / "state.md"
        old_mtime = int((_BASE_NOW - 100 * _DAY_SECONDS) * 1_000_000_000)
        for p in (ord_path, task_detail_path, task_state_path):
            os.utime(p, ns=(old_mtime, old_mtime))

        scope_filter = cleanup.ScopeFilter(home=self.home_a, principal=ord_scope[1], access_scope="acc_cut")
        ord_last_used = _BASE_NOW - 29.5 * _DAY_SECONDS
        # Task had old last_used_at (50d ago), but authoritative task_completed_at is only 5d ago -> NOT eligible!
        task_recent_completion = _BASE_NOW - 5.0 * _DAY_SECONDS
        records_day_29_5 = [
            cleanup.RecordMetadata(
                kind="ordinary_session",
                rel_path="agents/a/sessions/s_ord_cut.md",
                last_used_at=ord_last_used,
            ),
            cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_cut/a/s_task_cut.md",
                last_used_at=_BASE_NOW - 50.0 * _DAY_SECONDS,
                task_status="completed",
                task_completed_at=task_recent_completion,
            ),
            cleanup.RecordMetadata(
                kind="task_state",
                rel_path="tasks/b/t_cut/state.md",
                last_used_at=_BASE_NOW - 50.0 * _DAY_SECONDS,
                task_status="completed",
                task_completed_at=task_recent_completion,
            ),
        ]

        mtime_before = ord_path.stat().st_mtime_ns
        plan_before = cleanup.preview(
            scope_filter,
            config=cfg,
            records=records_day_29_5,
            now=_BASE_NOW,
        )
        self.assertTrue(plan_before.dry_run)
        self.assertEqual(plan_before.candidates, ())
        self.assertEqual(ord_path.stat().st_mtime_ns, mtime_before)

        # Advancing clock by 1 day after the maintenance scan makes ordinary session eligible (scan did NOT reset age)
        plan_after_1d = cleanup.preview(
            scope_filter,
            config=cfg,
            records=records_day_29_5,
            now=_BASE_NOW + 1.0 * _DAY_SECONDS,
        )
        self.assertEqual([c.rel_path for c in plan_after_1d.candidates], ["agents/a/sessions/s_ord_cut.md"])
        self.assertEqual(ord_path.stat().st_mtime_ns, mtime_before)

        # Advancing clock to 20d after task_completed_at makes ONLY task_session_detail eligible (NOT task_state < 90d)
        plan_task_20d = cleanup.preview(
            scope_filter,
            config=cfg,
            records=records_day_29_5[1:],
            now=task_recent_completion + 20.0 * _DAY_SECONDS,
        )
        self.assertEqual([c.rel_path for c in plan_task_20d.candidates], ["tasks/b/t_cut/a/s_task_cut.md"])

    def test_reopen_after_preview(self) -> None:
        """Verify local dry-run nonmutation, reopen/pin/concurrent-update skips, protections, legacy/symlink/no-rmtree safety."""
        cleanup = self._import_cleanup()
        cfg = _local_disabled_config()

        # Persist candidate and protected documents under primary scope (home_a, user_alpha, acc_alpha)
        base_scope = self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="user_alpha",
            access_scope="acc_alpha",
            agent_id="a",
            task=("b", "t_reopen_run"),
            session_id="s1",
            target="src/billing/ledger.py",
            case_id="D",
            detail="REOPEN_RUN_DETAIL_01",
            decision="REOPEN_RUN_DEC_01",
            prefix="lr1",
        )
        principal_alpha = base_scope[1]
        root_alpha = _scoped_root(self.home_a, principal_alpha, "acc_alpha")

        task_fixtures = (
            ("t_reopen_pause", "s2", "REOPEN_PAUSE_DETAIL_02", "REOPEN_PAUSE_DEC_02"),
            ("t_reopen_wait", "s3", "REOPEN_WAIT_DETAIL_03", "REOPEN_WAIT_DEC_03"),
            ("t_pin_after", "s4", "PIN_AFTER_DETAIL_04", "PIN_AFTER_DEC_04"),
            ("t_concurrent", "s5", "CONC_ORIG_DETAIL_05", "CONC_ORIG_DEC_05"),
            ("t_delete_ok", "s_old", "ELIGIBLE_DELETE_DETAIL_06", "ELIGIBLE_DELETE_DEC_06"),
            ("t_delete_ok", "s_keep", "SIBLING_KEEP_DETAIL_07", "SIBLING_KEEP_DEC_07"),
            ("t_active", "s_act", "ACTIVE_TASK_DETAIL_08", "ACTIVE_TASK_DEC_08"),
            ("t_inprog", "s_inp", "INPROG_TASK_DETAIL_09", "INPROG_TASK_DEC_09"),
            ("t_paused", "s_pau", "PAUSED_TASK_DETAIL_10", "PAUSED_TASK_DEC_10"),
            ("t_wait", "s_wai", "WAIT_TASK_DETAIL_11", "WAIT_TASK_DEC_11"),
            ("t_unknown_st", "s_unk", "UNKNOWN_ST_DETAIL_12", "UNKNOWN_ST_DEC_12"),
            ("t_no_ts", "s_nots", "NO_TS_DETAIL_13", "NO_TS_DEC_13"),
        )
        for idx, (tid, sid, detail, dec) in enumerate(task_fixtures):
            self._persist_session(
                cfg=cfg,
                home=self.home_a,
                user_id="user_alpha",
                access_scope="acc_alpha",
                agent_id="a",
                task=("b", tid),
                session_id=sid,
                target="src/billing/ledger.py",
                case_id="D",
                detail=detail,
                decision=dec,
                prefix=f"lr_{idx}",
            )

        # Protected ordinary sessions (pinned and missing timestamp)
        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="user_alpha",
            access_scope="acc_alpha",
            agent_id="a",
            task=None,
            session_id="s_pinned_ord",
            target="src/auth/session.py",
            case_id="B",
            detail="PINNED_ORD_DETAIL_14",
            prefix="lr_pord",
        )
        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="user_alpha",
            access_scope="acc_alpha",
            agent_id="a",
            task=None,
            session_id="s_ord_nots",
            target="src/auth/session.py",
            case_id="B",
            detail="NOTS_ORD_DETAIL_15",
            prefix="lr_nord",
        )

        # Foreign scope documents (different user, different profile, different access_scope)
        foreign_user_scope = self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="user_beta",
            access_scope="acc_alpha",
            agent_id="a",
            task=("b", "t_delete_ok"),
            session_id="s_old",
            target="src/billing/ledger.py",
            case_id="D",
            detail="FOREIGN_USER_DETAIL_21",
            decision="FOREIGN_USER_DEC_21",
            prefix="lr_fu",
        )
        foreign_prof_scope = self._persist_session(
            cfg=cfg,
            home=self.home_b,
            user_id="user_alpha",
            access_scope="acc_alpha",
            agent_id="a",
            task=("b", "t_delete_ok"),
            session_id="s_old",
            target="src/billing/ledger.py",
            case_id="D",
            detail="FOREIGN_PROFILE_DETAIL_22",
            decision="FOREIGN_PROFILE_DEC_22",
            prefix="lr_fp",
        )
        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="user_alpha",
            access_scope="acc_beta",
            agent_id="a",
            task=("b", "t_delete_ok"),
            session_id="s_old",
            target="src/billing/ledger.py",
            case_id="D",
            detail="FOREIGN_ACCESS_DETAIL_23",
            decision="FOREIGN_ACCESS_DEC_23",
            prefix="lr_fa",
        )

        # Legacy sessions/<sid>/{l0,l1,l2} directory (must NEVER be migrated or deleted)
        legacy_scope: session_files.Scope = (self.home_a, principal_alpha, "sess_legacy_keep")
        session_files.save(
            legacy_scope,
            {"l0": "auth / 未解決あり", "l1": "auth / 未再検証:B", "l2": "auth / LEGACY_DETAIL_99"},
        )
        legacy_dir = pathlib.Path(self.home_a) / "context-compiler" / "sessions" / "sess_legacy_keep"
        old_ts_ns = int((_BASE_NOW - 200 * _DAY_SECONDS) * 1_000_000_000)
        for p in legacy_dir.iterdir():
            os.utime(p, ns=(old_ts_ns, old_ts_ns))

        # Symlink inside scoped tree pointing to an external sentinel file
        outside_sentinel = pathlib.Path(self._tmp.name) / "outside_sentinel.md"
        outside_sentinel.write_text("DO_NOT_DELETE_OR_FOLLOW_SENTINEL", encoding="utf-8")
        symlink_path = root_alpha / "agents" / "a" / "sessions" / "s_symlink.md"
        os.symlink(str(outside_sentinel), str(symlink_path))

        # Build mutable live metadata map (initially eligible for the 6 completed 20d-old targets)
        completed_20d = _BASE_NOW - 20.0 * _DAY_SECONDS
        completed_120d = _BASE_NOW - 120.0 * _DAY_SECONDS
        live_meta: dict[str, Any] = {
            "tasks/b/t_reopen_run/a/s1.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_reopen_run/a/s1.md",
                task_status="completed",
                task_completed_at=completed_20d,
            ),
            "tasks/b/t_reopen_pause/a/s2.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_reopen_pause/a/s2.md",
                task_status="completed",
                task_completed_at=completed_20d,
            ),
            "tasks/b/t_reopen_wait/a/s3.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_reopen_wait/a/s3.md",
                task_status="completed",
                task_completed_at=completed_20d,
            ),
            "tasks/b/t_pin_after/a/s4.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_pin_after/a/s4.md",
                task_status="completed",
                task_completed_at=completed_20d,
                pinned=False,
            ),
            "tasks/b/t_concurrent/a/s5.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_concurrent/a/s5.md",
                task_status="completed",
                task_completed_at=completed_20d,
            ),
            "tasks/b/t_delete_ok/a/s_old.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_delete_ok/a/s_old.md",
                task_status="completed",
                task_completed_at=completed_20d,
            ),
            "tasks/b/t_delete_ok/a/s_keep.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_delete_ok/a/s_keep.md",
                task_status="completed",
                task_completed_at=completed_120d,
                pinned=True,
            ),
            "tasks/b/t_delete_ok/state.md": cleanup.RecordMetadata(
                kind="task_state",
                rel_path="tasks/b/t_delete_ok/state.md",
                task_status="completed",
                task_completed_at=completed_20d,
            ),
            # Protected active/paused/waiting/unknown/no-ts/pinned records
            "tasks/b/t_active/a/s_act.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_active/a/s_act.md",
                task_status="active",
                task_completed_at=completed_120d,
            ),
            "tasks/b/t_inprog/a/s_inp.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_inprog/a/s_inp.md",
                task_status="in_progress",
                task_completed_at=completed_120d,
            ),
            "tasks/b/t_paused/a/s_pau.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_paused/a/s_pau.md",
                task_status="paused",
                task_completed_at=completed_120d,
            ),
            "tasks/b/t_wait/a/s_wai.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_wait/a/s_wai.md",
                task_status="waiting_resume",
                task_completed_at=completed_120d,
            ),
            "tasks/b/t_unknown_st/a/s_unk.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_unknown_st/a/s_unk.md",
                task_status=None,
                task_completed_at=completed_120d,
            ),
            "tasks/b/t_no_ts/a/s_nots.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_no_ts/a/s_nots.md",
                task_status="completed",
                task_completed_at=None,
            ),
            "agents/a/sessions/s_pinned_ord.md": cleanup.RecordMetadata(
                kind="ordinary_session",
                rel_path="agents/a/sessions/s_pinned_ord.md",
                last_used_at=completed_120d,
                pinned=True,
            ),
            "agents/a/sessions/s_ord_nots.md": cleanup.RecordMetadata(
                kind="ordinary_session",
                rel_path="agents/a/sessions/s_ord_nots.md",
                last_used_at=None,
            ),
            # Symlink & unsafe paths
            "agents/a/sessions/s_symlink.md": cleanup.RecordMetadata(
                kind="ordinary_session",
                rel_path="agents/a/sessions/s_symlink.md",
                last_used_at=completed_120d,
            ),
            "sessions/sess_legacy_keep/l1": cleanup.RecordMetadata(
                kind="ordinary_session",
                rel_path="sessions/sess_legacy_keep/l1",
                last_used_at=completed_120d,
            ),
            "agents/a/state.md": cleanup.RecordMetadata(
                kind="ordinary_session",
                rel_path="agents/a/state.md",
                last_used_at=completed_120d,
            ),
            "../outside_sentinel.md": cleanup.RecordMetadata(
                kind="ordinary_session",
                rel_path="../outside_sentinel.md",
                last_used_at=completed_120d,
            ),
            "agents/a/sessions/.hidden.md": cleanup.RecordMetadata(
                kind="ordinary_session",
                rel_path="agents/a/sessions/.hidden.md",
                last_used_at=completed_120d,
            ),
        }

        scope_alpha = cleanup.ScopeFilter(home=self.home_a, principal=principal_alpha, access_scope="acc_alpha")
        snap_a_before = _snapshot_local_tree(self.home_a)
        snap_b_before = _snapshot_local_tree(self.home_b)

        # 1. Preview (dry_run=True) MUST return ONLY the 6 eligible same-scope candidates and mutate NOTHING
        with mock.patch("shutil.rmtree", side_effect=AssertionError("recursive rmtree is forbidden")):
            plan = cleanup.preview(
                scope_alpha,
                config=cfg,
                records=list(live_meta.values()),
                now=_BASE_NOW,
            )
            self.assertTrue(plan.dry_run)
            expected_candidates = {
                "tasks/b/t_reopen_run/a/s1.md",
                "tasks/b/t_reopen_pause/a/s2.md",
                "tasks/b/t_reopen_wait/a/s3.md",
                "tasks/b/t_pin_after/a/s4.md",
                "tasks/b/t_concurrent/a/s5.md",
                "tasks/b/t_delete_ok/a/s_old.md",
            }
            self.assertEqual({c.rel_path for c in plan.candidates}, expected_candidates)
            self.assertEqual(_snapshot_local_tree(self.home_a), snap_a_before)
            self.assertEqual(_snapshot_local_tree(self.home_b), snap_b_before)

            # apply(..., dry_run=True) must also mutate NOTHING
            dry_report = cleanup.apply(
                plan,
                config=cfg,
                metadata_provider=lambda rel: live_meta.get(rel),
                now=_BASE_NOW,
                dry_run=True,
            )
            self.assertTrue(dry_report.dry_run)
            self.assertEqual(dry_report.deleted, ())
            self.assertEqual(_snapshot_local_tree(self.home_a), snap_a_before)
            self.assertEqual(_snapshot_local_tree(self.home_b), snap_b_before)

            # 2. Reopen t_reopen_run between preview and apply
            live_meta["tasks/b/t_reopen_run/a/s1.md"] = cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_reopen_run/a/s1.md",
                task_status="running",
                task_completed_at=completed_20d,
            )

            # 3. Simulate concurrent reopen/pin/file-update right before delete via before_delete hook
            def _on_before_delete(cand: Any) -> None:
                if cand.rel_path == "tasks/b/t_reopen_pause/a/s2.md":
                    live_meta[cand.rel_path] = cleanup.RecordMetadata(
                        kind="task_session_detail",
                        rel_path=cand.rel_path,
                        task_status="paused",
                        task_completed_at=completed_20d,
                    )
                elif cand.rel_path == "tasks/b/t_reopen_wait/a/s3.md":
                    live_meta[cand.rel_path] = cleanup.RecordMetadata(
                        kind="task_session_detail",
                        rel_path=cand.rel_path,
                        task_status="waiting",
                        task_completed_at=completed_20d,
                    )
                elif cand.rel_path == "tasks/b/t_pin_after/a/s4.md":
                    live_meta[cand.rel_path] = cleanup.RecordMetadata(
                        kind="task_session_detail",
                        rel_path=cand.rel_path,
                        task_status="completed",
                        task_completed_at=completed_20d,
                        pinned=True,
                    )
                elif cand.rel_path == "tasks/b/t_concurrent/a/s5.md":
                    self._persist_session(
                        cfg=cfg,
                        home=self.home_a,
                        user_id="user_alpha",
                        access_scope="acc_alpha",
                        agent_id="a",
                        task=("b", "t_concurrent"),
                        session_id="s5",
                        target="src/billing/ledger.py",
                        case_id="D",
                        detail="CONC_UPDATED_DETAIL_05_NEW",
                        decision="CONC_ORIG_DEC_05",
                        prefix="lr_conc_new",
                    )
                    conc_path = root_alpha / "tasks" / "b" / "t_concurrent" / "a" / "s5.md"
                    cur_ns = conc_path.stat().st_mtime_ns
                    os.utime(conc_path, ns=(cur_ns + 2_000_000_000, cur_ns + 2_000_000_000))

            report = cleanup.apply(
                plan,
                config=cfg,
                metadata_provider=lambda rel: live_meta.get(rel),
                now=_BASE_NOW,
                before_delete=_on_before_delete,
            )

        self.assertFalse(report.dry_run)
        self.assertEqual(report.errors, ())
        self.assertEqual(report.deleted, ("tasks/b/t_delete_ok/a/s_old.md",))
        skipped_paths = {d.rel_path for d in report.skipped}
        self.assertEqual(
            skipped_paths,
            {
                "tasks/b/t_reopen_run/a/s1.md",
                "tasks/b/t_reopen_pause/a/s2.md",
                "tasks/b/t_reopen_wait/a/s3.md",
                "tasks/b/t_pin_after/a/s4.md",
                "tasks/b/t_concurrent/a/s5.md",
            },
        )

        # Verify ONLY s_old.md was deleted; sibling s_keep.md and task state.md remain untouched
        self.assertFalse((root_alpha / "tasks" / "b" / "t_delete_ok" / "a" / "s_old.md").exists())
        self.assertTrue((root_alpha / "tasks" / "b" / "t_delete_ok" / "a" / "s_keep.md").is_file())
        self.assertTrue((root_alpha / "tasks" / "b" / "t_delete_ok" / "state.md").is_file())

        # Verify reopened and pinned records are byte-for-byte & mtime untouched
        for preserved_rel in (
            "tasks/b/t_reopen_run/a/s1.md",
            "tasks/b/t_reopen_pause/a/s2.md",
            "tasks/b/t_reopen_wait/a/s3.md",
            "tasks/b/t_pin_after/a/s4.md",
            "tasks/b/t_active/a/s_act.md",
            "tasks/b/t_inprog/a/s_inp.md",
            "tasks/b/t_paused/a/s_pau.md",
            "tasks/b/t_wait/a/s_wai.md",
            "tasks/b/t_unknown_st/a/s_unk.md",
            "tasks/b/t_no_ts/a/s_nots.md",
            "agents/a/sessions/s_pinned_ord.md",
            "agents/a/sessions/s_ord_nots.md",
            "agents/a/state.md",
        ):
            p = root_alpha / preserved_rel
            self.assertTrue(p.is_file(), f"protected file missing: {preserved_rel}")
            cc_key = p.relative_to(pathlib.Path(self.home_a) / "context-compiler").as_posix()
            self.assertEqual((p.read_bytes(), p.stat().st_mtime_ns), snap_a_before[cc_key])

        # Verify concurrently updated file kept the NEW content untouched
        conc_text = (root_alpha / "tasks" / "b" / "t_concurrent" / "a" / "s5.md").read_text(encoding="utf-8")
        self.assertIn("CONC_UPDATED_DETAIL_05_NEW", conc_text)

        # Verify foreign scopes completely untouched
        self.assertEqual(_snapshot_local_tree(self.home_b), snap_b_before)
        for f_root in (
            _scoped_root(self.home_a, foreign_user_scope[1], "acc_alpha"),
            _scoped_root(self.home_a, principal_alpha, "acc_beta"),
            _scoped_root(self.home_b, foreign_prof_scope[1], "acc_alpha"),
        ):
            f_path = f_root / "tasks" / "b" / "t_delete_ok" / "a" / "s_old.md"
            self.assertTrue(f_path.is_file(), f"foreign scope file was touched: {f_path}")

        # Verify legacy sessions/<sid>/{l0,l1,l2} untouched and never migrated/deleted
        self.assertEqual({p.name for p in legacy_dir.iterdir()}, {"l0", "l1", "l2"})
        self.assertEqual(
            session_files.load(legacy_scope),
            {"l0": "auth / 未解決あり", "l1": "auth / 未再検証:B", "l2": "auth / LEGACY_DETAIL_99"},
        )

        # Verify symlink and outside sentinel untouched
        self.assertTrue(symlink_path.is_symlink())
        self.assertEqual(outside_sentinel.read_text(encoding="utf-8"), "DO_NOT_DELETE_OR_FOLLOW_SENTINEL")

    def test_keep_summary(self) -> None:
        """Verify local 14d detail expiry keeps task state.md readable (ignoring stale refs), idempotency, and 90d state.md expiry."""
        cleanup = self._import_cleanup()
        cfg = _local_disabled_config()

        done_scope = self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="user_keep",
            access_scope="acc_keep",
            agent_id="a",
            task=("b", "t_done"),
            session_id="s_done",
            target="src/billing/ledger.py",
            case_id="D",
            detail="DONE_TASK_DETAIL_701",
            decision="DONE_TASK_DECISION_702",
            prefix="ks_done",
        )
        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="user_keep",
            access_scope="acc_keep",
            agent_id="a",
            task=("b", "t_active"),
            session_id="s_active",
            target="src/billing/ledger.py",
            case_id="D",
            detail="ACTIVE_TASK_DETAIL_801",
            decision="ACTIVE_TASK_DECISION_802",
            prefix="ks_act",
        )
        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="user_keep",
            access_scope="acc_keep",
            agent_id="a",
            task=None,
            session_id="s_ord",
            target="src/auth/session.py",
            case_id="B",
            detail="ORD_KEEP_DETAIL_803",
            prefix="ks_ord",
        )

        principal = done_scope[1]
        root = _scoped_root(self.home_a, principal, "acc_keep")
        done_detail = root / "tasks" / "b" / "t_done" / "a" / "s_done.md"
        done_state = root / "tasks" / "b" / "t_done" / "state.md"
        agent_state = root / "agents" / "a" / "state.md"
        active_detail = root / "tasks" / "b" / "t_active" / "a" / "s_active.md"
        active_state = root / "tasks" / "b" / "t_active" / "state.md"
        ord_detail = root / "agents" / "a" / "sessions" / "s_ord.md"

        for p in (done_detail, done_state, agent_state, active_detail, active_state, ord_detail):
            self.assertTrue(p.is_file(), f"expected persisted local doc at {p}")
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)
        self.assertIn("tasks/b/t_done/a/s_done.md", done_state.read_text(encoding="utf-8"))
        self.assertIn("tasks/b/t_done/a/s_done.md", agent_state.read_text(encoding="utf-8"))

        scope_filter = cleanup.ScopeFilter(home=self.home_a, principal=principal, access_scope="acc_keep")
        completed_at = _BASE_NOW
        now_day_20 = completed_at + 20.0 * _DAY_SECONDS

        def _records_at(current_now: float) -> dict[str, Any]:
            return {
                "tasks/b/t_done/a/s_done.md": cleanup.RecordMetadata(
                    kind="task_session_detail",
                    rel_path="tasks/b/t_done/a/s_done.md",
                    task_status="completed",
                    task_completed_at=completed_at,
                ),
                "tasks/b/t_done/state.md": cleanup.RecordMetadata(
                    kind="task_state",
                    rel_path="tasks/b/t_done/state.md",
                    task_status="completed",
                    task_completed_at=completed_at,
                ),
                "tasks/b/t_active/a/s_active.md": cleanup.RecordMetadata(
                    kind="task_session_detail",
                    rel_path="tasks/b/t_active/a/s_active.md",
                    task_status="running",
                    task_completed_at=completed_at,
                ),
                "tasks/b/t_active/state.md": cleanup.RecordMetadata(
                    kind="task_state",
                    rel_path="tasks/b/t_active/state.md",
                    task_status="running",
                    task_completed_at=completed_at,
                ),
                "agents/a/sessions/s_ord.md": cleanup.RecordMetadata(
                    kind="ordinary_session",
                    rel_path="agents/a/sessions/s_ord.md",
                    last_used_at=current_now - 10.0 * _DAY_SECONDS,
                ),
            }

        # Phase A: Day 20 (14..89) -> delete ONLY completed task detail; keep state.md & unrelated docs
        recs_20 = _records_at(now_day_20)
        plan_20 = cleanup.preview(scope_filter, config=cfg, records=list(recs_20.values()), now=now_day_20)
        self.assertEqual([c.rel_path for c in plan_20.candidates], ["tasks/b/t_done/a/s_done.md"])

        report_20 = cleanup.apply(
            plan_20,
            config=cfg,
            metadata_provider=lambda rel: recs_20.get(rel),
            now=now_day_20,
        )
        self.assertEqual(report_20.deleted, ("tasks/b/t_done/a/s_done.md",))
        self.assertEqual(report_20.errors, ())

        # Real disk readback verification
        self.assertFalse(done_detail.exists())
        self.assertTrue(done_state.is_file())
        self.assertTrue(agent_state.is_file())
        self.assertTrue(active_detail.is_file())
        self.assertTrue(active_state.is_file())
        self.assertTrue(ord_detail.is_file())
        self.assertIn("DONE_TASK_DECISION_702", done_state.read_text(encoding="utf-8"))
        self.assertNotIn("DONE_TASK_DETAIL_701", done_state.read_text(encoding="utf-8"))

        # Fresh Compiler recovers retained task decision and ignores stale references without reviving detail
        for label, reader_agent, reader_sid in (
            ("same_agent_same_sid", "a", "s_done"),
            ("second_agent_followup", "a2", "s_followup"),
        ):
            with self.subTest(phase_a_reader=label):
                sel, vis = self._read_fresh_compiler(
                    cfg=cfg,
                    home=self.home_a,
                    user_id="user_keep",
                    access_scope="acc_keep",
                    agent_id=reader_agent,
                    task=("b", "t_done"),
                    session_id=reader_sid,
                    prompt="Dを続けて。タスクの決定も確認して。",
                )
                self.assertIsNotNone(sel)
                self.assertIn("DONE_TASK_DECISION_702", vis)
                self.assertNotIn("DONE_TASK_DETAIL_701", vis)
                for forbidden in _EXCLUDED_SENTINELS:
                    self.assertNotIn(forbidden, vis)
                self.assertFalse(done_detail.exists(), "stale reference read must not recreate expired detail")

        # Repeating apply at day 20 is idempotent (0 deletions, no errors)
        repeat_report = cleanup.apply(
            plan_20,
            config=cfg,
            metadata_provider=lambda rel: recs_20.get(rel),
            now=now_day_20,
        )
        self.assertEqual(repeat_report.deleted, ())
        self.assertEqual(repeat_report.errors, ())
        self.assertTrue(done_state.is_file())

        # Phase B: Day 95 (>= 90) -> expire completed task state.md while keeping active task and ordinary session
        now_day_95 = completed_at + 95.0 * _DAY_SECONDS
        recs_95 = _records_at(now_day_95)
        plan_95 = cleanup.preview(scope_filter, config=cfg, records=list(recs_95.values()), now=now_day_95)
        self.assertEqual([c.rel_path for c in plan_95.candidates], ["tasks/b/t_done/state.md"])

        report_95 = cleanup.apply(
            plan_95,
            config=cfg,
            metadata_provider=lambda rel: recs_95.get(rel),
            now=now_day_95,
        )
        self.assertEqual(report_95.deleted, ("tasks/b/t_done/state.md",))
        self.assertEqual(report_95.errors, ())

        # Real disk readback verification
        self.assertFalse(done_state.exists())
        self.assertTrue(active_detail.is_file())
        self.assertTrue(active_state.is_file())
        self.assertTrue(ord_detail.is_file())
        self.assertTrue(agent_state.is_file())
        self.assertIn("ACTIVE_TASK_DETAIL_801", active_detail.read_text(encoding="utf-8"))
        self.assertIn("ACTIVE_TASK_DECISION_802", active_state.read_text(encoding="utf-8"))
        self.assertIn("ORD_KEEP_DETAIL_803", ord_detail.read_text(encoding="utf-8"))

        # Fresh Compiler after state.md expiry runs cleanly without error and does not revive expired decision
        _, vis_after_95 = self._read_fresh_compiler(
            cfg=cfg,
            home=self.home_a,
            user_id="user_keep",
            access_scope="acc_keep",
            agent_id="a",
            task=("b", "t_done"),
            session_id="s_done",
            prompt="Dを続けて。タスクの決定も確認して。",
        )
        self.assertNotIn("DONE_TASK_DECISION_702", vis_after_95)
        self.assertNotIn("DONE_TASK_DETAIL_701", vis_after_95)

        # Repeating apply at day 95 is idempotent
        repeat_95 = cleanup.apply(
            plan_95,
            config=cfg,
            metadata_provider=lambda rel: recs_95.get(rel),
            now=now_day_95,
        )
        self.assertEqual(repeat_95.deleted, ())
        self.assertEqual(repeat_95.errors, ())

    def test_non_positive_timestamps_rejected_fail_closed(self) -> None:
        """H2: zero or negative last_used_at / task_completed_at / now fail closed without deletion."""
        cleanup = self._import_cleanup()
        cfg = _local_disabled_config()

        ord_scope = self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="ts_guard_user",
            access_scope="acc_ts",
            agent_id="a",
            task=None,
            session_id="s_ord_ts",
            target="src/auth/session.py",
            case_id="B",
            detail="NONPOS_ORD_DETAIL",
            prefix="ts_ord",
        )
        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="ts_guard_user",
            access_scope="acc_ts",
            agent_id="a",
            task=("b", "t_ts"),
            session_id="s_task_ts",
            target="src/billing/ledger.py",
            case_id="D",
            detail="NONPOS_TASK_DETAIL",
            decision="NONPOS_TASK_DEC",
            prefix="ts_task",
        )
        scope_filter = cleanup.ScopeFilter(home=self.home_a, principal=ord_scope[1], access_scope="acc_ts")
        snap_before = _snapshot_local_tree(self.home_a)

        for bad_ts in (0, 0.0, -1, -86_400.0):
            with self.subTest(bad_timestamp=bad_ts):
                recs = [
                    cleanup.RecordMetadata(
                        kind="ordinary_session",
                        rel_path="agents/a/sessions/s_ord_ts.md",
                        last_used_at=bad_ts,
                    ),
                    cleanup.RecordMetadata(
                        kind="task_session_detail",
                        rel_path="tasks/b/t_ts/a/s_task_ts.md",
                        task_status="completed",
                        task_completed_at=bad_ts,
                    ),
                    cleanup.RecordMetadata(
                        kind="task_state",
                        rel_path="tasks/b/t_ts/state.md",
                        task_status="completed",
                        task_completed_at=bad_ts,
                    ),
                ]
                plan = cleanup.preview(scope_filter, config=cfg, records=recs, now=_BASE_NOW)
                self.assertEqual(plan.candidates, ())
                self.assertEqual(len(plan.skipped), 3)
                self.assertTrue(all(d.reason == "missing_timestamp" for d in plan.skipped))

        for bad_now in (0, 0.0, -10.0):
            with self.subTest(bad_now=bad_now):
                plan_bad_now = cleanup.preview(
                    scope_filter,
                    config=cfg,
                    records=[
                        cleanup.RecordMetadata(
                            kind="ordinary_session",
                            rel_path="agents/a/sessions/s_ord_ts.md",
                            last_used_at=1.0,
                        )
                    ],
                    now=bad_now,
                )
                self.assertEqual(plan_bad_now.candidates, ())
                self.assertEqual([e.reason for e in plan_bad_now.errors], ["invalid_now"])

        self.assertEqual(_snapshot_local_tree(self.home_a), snap_before)

    def test_final_metadata_recheck_after_fingerprint_skips_delete(self) -> None:
        """H1: reopen or pin occurring AFTER fingerprint re-read inside flock skips local unlink."""
        cleanup = self._import_cleanup()
        cfg = _local_disabled_config()

        s1_scope = self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="h1_local_user",
            access_scope="acc_h1",
            agent_id="a",
            task=("b", "t_h1_reopen"),
            session_id="s_h1_reopen",
            target="src/billing/ledger.py",
            case_id="D",
            detail="H1_REOPEN_DETAIL",
            decision="H1_REOPEN_DEC",
            prefix="h1_r",
        )
        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="h1_local_user",
            access_scope="acc_h1",
            agent_id="a",
            task=("b", "t_h1_pin"),
            session_id="s_h1_pin",
            target="src/billing/ledger.py",
            case_id="D",
            detail="H1_PIN_DETAIL",
            decision="H1_PIN_DEC",
            prefix="h1_p",
        )
        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="h1_local_user",
            access_scope="acc_h1",
            agent_id="a",
            task=("b", "t_h1_ok"),
            session_id="s_h1_ok",
            target="src/billing/ledger.py",
            case_id="D",
            detail="H1_OK_DETAIL",
            decision="H1_OK_DEC",
            prefix="h1_ok",
        )

        principal = s1_scope[1]
        root = _scoped_root(self.home_a, principal, "acc_h1")
        completed_20d = _BASE_NOW - 20.0 * _DAY_SECONDS
        live_meta: dict[str, Any] = {
            "tasks/b/t_h1_reopen/a/s_h1_reopen.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_h1_reopen/a/s_h1_reopen.md",
                task_status="completed",
                task_completed_at=completed_20d,
            ),
            "tasks/b/t_h1_pin/a/s_h1_pin.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_h1_pin/a/s_h1_pin.md",
                task_status="completed",
                task_completed_at=completed_20d,
            ),
            "tasks/b/t_h1_ok/a/s_h1_ok.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_h1_ok/a/s_h1_ok.md",
                task_status="completed",
                task_completed_at=completed_20d,
            ),
        }

        scope_filter = cleanup.ScopeFilter(home=self.home_a, principal=principal, access_scope="acc_h1")
        plan = cleanup.preview(scope_filter, config=cfg, records=list(live_meta.values()), now=_BASE_NOW)
        self.assertEqual(len(plan.candidates), 3)

        orig_read_fp = cleanup._read_local_doc_with_fingerprint
        flipped: list[str] = []

        def _flip_after_fp(parent_fd: int, filename: str) -> tuple[str, str | None, str | None]:
            res = orig_read_fp(parent_fd, filename)
            if filename == "s_h1_reopen.md":
                flipped.append(filename)
                live_meta["tasks/b/t_h1_reopen/a/s_h1_reopen.md"] = cleanup.RecordMetadata(
                    kind="task_session_detail",
                    rel_path="tasks/b/t_h1_reopen/a/s_h1_reopen.md",
                    task_status="running",
                    task_completed_at=completed_20d,
                )
            elif filename == "s_h1_pin.md":
                flipped.append(filename)
                live_meta["tasks/b/t_h1_pin/a/s_h1_pin.md"] = cleanup.RecordMetadata(
                    kind="task_session_detail",
                    rel_path="tasks/b/t_h1_pin/a/s_h1_pin.md",
                    task_status="completed",
                    task_completed_at=completed_20d,
                    pinned=True,
                )
            return res

        with mock.patch.object(cleanup, "_read_local_doc_with_fingerprint", side_effect=_flip_after_fp):
            report = cleanup.apply(
                plan,
                config=cfg,
                metadata_provider=lambda rel: live_meta.get(rel),
                now=_BASE_NOW,
            )

        self.assertEqual(set(flipped), {"s_h1_reopen.md", "s_h1_pin.md"})
        self.assertEqual(report.errors, ())
        self.assertEqual(report.deleted, ("tasks/b/t_h1_ok/a/s_h1_ok.md",))
        self.assertEqual(
            {(d.rel_path, d.reason) for d in report.skipped},
            {
                ("tasks/b/t_h1_reopen/a/s_h1_reopen.md", "task_not_completed"),
                ("tasks/b/t_h1_pin/a/s_h1_pin.md", "pinned"),
            },
        )
        self.assertTrue((root / "tasks" / "b" / "t_h1_reopen" / "a" / "s_h1_reopen.md").is_file())
        self.assertTrue((root / "tasks" / "b" / "t_h1_pin" / "a" / "s_h1_pin.md").is_file())
        self.assertFalse((root / "tasks" / "b" / "t_h1_ok" / "a" / "s_h1_ok.md").exists())

    def test_manual_cli_dry_run_apply_and_invalid_args_fail_closed(self) -> None:
        """H5: cleanup.main default dry-run mutates nothing; --apply deletes only eligible targets; invalid/missing args fail closed."""
        cleanup = self._import_cleanup()
        cfg = _local_disabled_config()

        ord_old_scope = self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="cli_user",
            access_scope="acc_cli",
            agent_id="a",
            task=None,
            session_id="s_cli_old",
            target="src/auth/session.py",
            case_id="B",
            detail="CLI_ORD_OLD_DETAIL",
            prefix="cli_old",
        )
        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="cli_user",
            access_scope="acc_cli",
            agent_id="a",
            task=None,
            session_id="s_cli_recent",
            target="src/auth/session.py",
            case_id="B",
            detail="CLI_ORD_RECENT_DETAIL",
            prefix="cli_rec",
        )
        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="cli_user",
            access_scope="acc_cli",
            agent_id="a",
            task=None,
            session_id="s_cli_pinned",
            target="src/auth/session.py",
            case_id="B",
            detail="CLI_ORD_PINNED_DETAIL",
            prefix="cli_pin",
        )
        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="cli_user",
            access_scope="acc_cli",
            agent_id="a",
            task=None,
            session_id="s_cli_zero_ts",
            target="src/auth/session.py",
            case_id="B",
            detail="CLI_ORD_ZERO_TS_DETAIL",
            prefix="cli_zts",
        )
        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="cli_user",
            access_scope="acc_cli",
            agent_id="a",
            task=("b", "t_cli"),
            session_id="s_cli_task",
            target="src/billing/ledger.py",
            case_id="D",
            detail="CLI_TASK_DETAIL",
            decision="CLI_TASK_DECISION",
            prefix="cli_tsk",
        )

        principal = ord_old_scope[1]
        root = _scoped_root(self.home_a, principal, "acc_cli")

        records_payload = [
            {
                "kind": "ordinary_session",
                "rel_path": "agents/a/sessions/s_cli_old.md",
                "last_used_at": _BASE_NOW - 40.0 * _DAY_SECONDS,
            },
            {
                "kind": "ordinary_session",
                "rel_path": "agents/a/sessions/s_cli_recent.md",
                "last_used_at": _BASE_NOW - 5.0 * _DAY_SECONDS,
            },
            {
                "kind": "ordinary_session",
                "rel_path": "agents/a/sessions/s_cli_pinned.md",
                "last_used_at": _BASE_NOW - 40.0 * _DAY_SECONDS,
                "pinned": True,
            },
            {
                "kind": "ordinary_session",
                "rel_path": "agents/a/sessions/s_cli_zero_ts.md",
                "last_used_at": 0,
            },
            {
                "kind": "task_session_detail",
                "rel_path": "tasks/b/t_cli/a/s_cli_task.md",
                "task_status": "completed",
                "task_completed_at": _BASE_NOW - 20.0 * _DAY_SECONDS,
            },
            {
                "kind": "task_state",
                "rel_path": "tasks/b/t_cli/state.md",
                "task_status": "completed",
                "task_completed_at": _BASE_NOW - 20.0 * _DAY_SECONDS,
            },
            {
                "kind": "ordinary_session",
                "rel_path": "agents/a/state.md",
                "last_used_at": _BASE_NOW - 100.0 * _DAY_SECONDS,
            },
        ]
        records_file = pathlib.Path(self._tmp.name) / "records.json"
        records_file.write_text(json.dumps(records_payload), encoding="utf-8")
        config_file = pathlib.Path(self._tmp.name) / "config.json"
        config_file.write_text(json.dumps(cfg), encoding="utf-8")
        bad_config_file = pathlib.Path(self._tmp.name) / "bad_config.json"
        bad_config_file.write_text(json.dumps({"memory": "corrupt"}), encoding="utf-8")
        bad_records_file = pathlib.Path(self._tmp.name) / "bad_records.json"
        bad_records_file.write_text(json.dumps({"not": "a list"}), encoding="utf-8")

        base_argv = [
            "--home",
            self.home_a,
            "--principal",
            principal,
            "--access-scope",
            "acc_cli",
            "--records-json",
            str(records_file),
            "--config-json",
            str(config_file),
            "--now",
            str(_BASE_NOW),
        ]
        snap_before = _snapshot_local_tree(self.home_a)

        def _invoke(argv: list[str]) -> tuple[int, str, str]:
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc = cleanup.main(argv)
            return rc, out_buf.getvalue(), err_buf.getvalue()

        # 1. Default dry-run (neither --dry-run nor --apply) makes zero changes
        rc_default, stdout_default, _ = _invoke(list(base_argv))
        self.assertEqual(rc_default, 0)
        parsed_default = json.loads(stdout_default)
        self.assertIs(parsed_default["dry_run"], True)
        self.assertEqual(parsed_default["backend"], "local")
        self.assertEqual(
            set(parsed_default["candidates"]),
            {"agents/a/sessions/s_cli_old.md", "tasks/b/t_cli/a/s_cli_task.md"},
        )
        self.assertEqual(parsed_default["errors"], [])
        self.assertEqual(_snapshot_local_tree(self.home_a), snap_before)

        # 2. Explicit --dry-run makes zero changes
        rc_dry, stdout_dry, _ = _invoke(base_argv + ["--dry-run"])
        self.assertEqual(rc_dry, 0)
        self.assertIs(json.loads(stdout_dry)["dry_run"], True)
        self.assertEqual(_snapshot_local_tree(self.home_a), snap_before)

        # 3. Missing / conflicting / invalid args fail closed with zero changes
        for bad_argv in (
            [],
            ["--home", self.home_a, "--principal", principal, "--access-scope", "acc_cli"],
            ["--home", self.home_a, "--records-json", str(records_file)],
            base_argv + ["--dry-run", "--apply"],
        ):
            with self.subTest(bad_cli_argv=bad_argv):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as ctx:
                        cleanup.main(bad_argv)
                self.assertNotEqual(ctx.exception.code, 0)

        rc_bad_now, out_bad_now, _ = _invoke(
            [
                "--home",
                self.home_a,
                "--principal",
                principal,
                "--access-scope",
                "acc_cli",
                "--records-json",
                str(records_file),
                "--config-json",
                str(config_file),
                "--now",
                "0",
                "--apply",
            ]
        )
        self.assertEqual(rc_bad_now, 1)
        self.assertEqual(json.loads(out_bad_now)["deleted"], [])

        rc_bad_cfg, out_bad_cfg, _ = _invoke(
            [
                "--home",
                self.home_a,
                "--principal",
                principal,
                "--access-scope",
                "acc_cli",
                "--records-json",
                str(records_file),
                "--config-json",
                str(bad_config_file),
                "--now",
                str(_BASE_NOW),
                "--apply",
            ]
        )
        self.assertEqual(rc_bad_cfg, 1)
        self.assertEqual(json.loads(out_bad_cfg)["deleted"], [])

        with self.assertRaises(ValueError):
            _invoke(
                [
                    "--home",
                    self.home_a,
                    "--principal",
                    principal,
                    "--access-scope",
                    "acc_cli",
                    "--records-json",
                    str(bad_records_file),
                    "--config-json",
                    str(config_file),
                    "--now",
                    str(_BASE_NOW),
                    "--apply",
                ]
            )
        with self.assertRaises(FileNotFoundError):
            _invoke(
                [
                    "--home",
                    self.home_a,
                    "--principal",
                    principal,
                    "--access-scope",
                    "acc_cli",
                    "--records-json",
                    str(pathlib.Path(self._tmp.name) / "nonexistent_records.json"),
                    "--config-json",
                    str(config_file),
                    "--now",
                    str(_BASE_NOW),
                    "--apply",
                ]
            )
        self.assertEqual(_snapshot_local_tree(self.home_a), snap_before)

        # 4. --apply deletes ONLY the two eligible synthetic targets
        rc_apply, stdout_apply, _ = _invoke(base_argv + ["--apply"])
        self.assertEqual(rc_apply, 0)
        parsed_apply = json.loads(stdout_apply)
        self.assertIs(parsed_apply["dry_run"], False)
        self.assertEqual(parsed_apply["backend"], "local")
        self.assertEqual(parsed_apply["errors"], [])
        self.assertEqual(
            set(parsed_apply["deleted"]),
            {"agents/a/sessions/s_cli_old.md", "tasks/b/t_cli/a/s_cli_task.md"},
        )

        self.assertFalse((root / "agents" / "a" / "sessions" / "s_cli_old.md").exists())
        self.assertFalse((root / "tasks" / "b" / "t_cli" / "a" / "s_cli_task.md").exists())
        for kept_rel in (
            "agents/a/sessions/s_cli_recent.md",
            "agents/a/sessions/s_cli_pinned.md",
            "agents/a/sessions/s_cli_zero_ts.md",
            "tasks/b/t_cli/state.md",
            "agents/a/state.md",
        ):
            self.assertTrue((root / kept_rel).is_file(), f"protected target unexpectedly deleted: {kept_rel}")


class TestOVCleanup(_CleanupTestBase):
    """Real isolated loopback OV HTTP retention and cleanup contract tests (no silent skips)."""

    def _assert_no_local_files(self, *homes: str) -> None:
        for home in homes:
            self.assertFalse(
                (pathlib.Path(home) / "context-compiler").exists(),
                f"unexpected local context-compiler files under {home}",
            )

    def _ov_stat_and_read(self, base_url: str, uri: str) -> tuple[Any, str]:
        st_code, st_payload = _ov_http_get_json(base_url, "/api/v1/fs/stat", uri)
        self.assertEqual(st_code, 200, f"expected OV stat 200 for {uri}, got {st_code}: {st_payload}")
        self.assertIsInstance(st_payload, dict)
        assert st_payload is not None
        self.assertEqual(st_payload.get("status"), "ok")
        result = st_payload.get("result")
        self.assertIsInstance(result, dict)
        assert isinstance(result, dict)
        ts_version = result.get("timestamp_version")
        self.assertTrue(
            isinstance(ts_version, (str, int, float)) and str(ts_version).strip(),
            f"missing timestamp_version in OV stat for {uri}: {st_payload}",
        )

        rd_code, rd_payload = _ov_http_get_json(base_url, "/api/v1/content/read", uri)
        self.assertEqual(rd_code, 200, f"expected OV read 200 for {uri}, got {rd_code}: {rd_payload}")
        self.assertIsInstance(rd_payload, dict)
        assert rd_payload is not None
        self.assertEqual(rd_payload.get("status"), "ok")
        content = rd_payload.get("result")
        self.assertIsInstance(content, str)
        assert isinstance(content, str)
        self.assertTrue(content.strip())
        return ts_version, content

    def _assert_ov_missing(self, base_url: str, uri: str) -> None:
        st_code, _ = _ov_http_get_json(base_url, "/api/v1/fs/stat", uri)
        self.assertEqual(st_code, 404, f"expected OV stat 404 for deleted {uri}, got {st_code}")

    def test_reopen_after_preview(self) -> None:
        """Verify OV dry-run nonmutation, reopen/pin/concurrent-update skips, protections, non-recursive delete, and zero local I/O even on outage."""
        ov_url = _require_isolated_ov_url()
        cleanup = self._import_cleanup()

        ns = f"hcc-cln-reopen-{uuid.uuid4().hex[:12]}"
        cfg = _compiler_ov_config(ov_url, ns)

        # Preseed local files under home_a to prove OV-enabled cleanup NEVER reads/modifies/deletes them
        local_cfg = _local_disabled_config()
        pre_local_scope = self._persist_session(
            cfg=local_cfg,
            home=self.home_a,
            user_id="ov_user_alpha",
            access_scope="acc_alpha",
            agent_id="a",
            task=("b", "t_delete_ok"),
            session_id="s_old",
            target="src/billing/ledger.py",
            case_id="D",
            detail="PRESEEDED_LOCAL_MUST_STAY_UNTOUCHED",
            decision="PRESEEDED_LOCAL_DEC",
            prefix="ov_pre_loc",
        )
        local_snap_before = _snapshot_local_tree(self.home_a)
        self.assertTrue(local_snap_before, "expected preseeded local files in home_a")
        self._assert_no_local_files(self.home_b)

        # Persist real OV documents under isolated namespace
        base_scope = self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="ov_user_alpha",
            access_scope="acc_alpha",
            agent_id="a",
            task=("b", "t_reopen_run"),
            session_id="s1",
            target="src/billing/ledger.py",
            case_id="D",
            detail="OV_REOPEN_RUN_01",
            decision="OV_REOPEN_RUN_DEC_01",
            prefix="ov_r1",
        )
        principal_alpha = base_scope[1]
        self.assertEqual(principal_alpha, pre_local_scope[1])

        ov_task_fixtures = (
            ("t_reopen_pause", "s2", "OV_REOPEN_PAUSE_02", "OV_REOPEN_PAUSE_DEC_02"),
            ("t_reopen_wait", "s3", "OV_REOPEN_WAIT_03", "OV_REOPEN_WAIT_DEC_03"),
            ("t_pin_after", "s4", "OV_PIN_AFTER_04", "OV_PIN_AFTER_DEC_04"),
            ("t_concurrent", "s5", "OV_CONC_ORIG_05", "OV_CONC_ORIG_DEC_05"),
            ("t_delete_ok", "s_old", "OV_ELIGIBLE_DEL_06", "OV_ELIGIBLE_DEL_DEC_06"),
            ("t_delete_ok", "s_keep", "OV_SIBLING_KEEP_07", "OV_SIBLING_KEEP_DEC_07"),
            ("t_active", "s_act", "OV_ACTIVE_08", "OV_ACTIVE_DEC_08"),
            ("t_paused", "s_pau", "OV_PAUSED_09", "OV_PAUSED_DEC_09"),
            ("t_wait", "s_wai", "OV_WAIT_10", "OV_WAIT_DEC_10"),
            ("t_unknown_st", "s_unk", "OV_UNKNOWN_11", "OV_UNKNOWN_DEC_11"),
            ("t_no_ts", "s_nots", "OV_NOTS_12", "OV_NOTS_DEC_12"),
        )
        for idx, (tid, sid, detail, dec) in enumerate(ov_task_fixtures):
            self._persist_session(
                cfg=cfg,
                home=self.home_a,
                user_id="ov_user_alpha",
                access_scope="acc_alpha",
                agent_id="a",
                task=("b", tid),
                session_id=sid,
                target="src/billing/ledger.py",
                case_id="D",
                detail=detail,
                decision=dec,
                prefix=f"ov_rx_{idx}",
            )

        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="ov_user_alpha",
            access_scope="acc_alpha",
            agent_id="a",
            task=None,
            session_id="s_pinned_ord",
            target="src/auth/session.py",
            case_id="B",
            detail="OV_PINNED_ORD_13",
            prefix="ov_pord",
        )

        # Foreign scope OV documents (different user, different profile, different access_scope)
        f_user_scope = self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="ov_user_beta",
            access_scope="acc_alpha",
            agent_id="a",
            task=("b", "t_delete_ok"),
            session_id="s_old",
            target="src/billing/ledger.py",
            case_id="D",
            detail="OV_FOREIGN_USER_21",
            decision="OV_FOREIGN_USER_DEC_21",
            prefix="ov_fu",
        )
        f_prof_scope = self._persist_session(
            cfg=cfg,
            home=self.home_b,
            user_id="ov_user_alpha",
            access_scope="acc_alpha",
            agent_id="a",
            task=("b", "t_delete_ok"),
            session_id="s_old",
            target="src/billing/ledger.py",
            case_id="D",
            detail="OV_FOREIGN_PROF_22",
            decision="OV_FOREIGN_PROF_DEC_22",
            prefix="ov_fp",
        )
        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="ov_user_alpha",
            access_scope="acc_beta",
            agent_id="a",
            task=("b", "t_delete_ok"),
            session_id="s_old",
            target="src/billing/ledger.py",
            case_id="D",
            detail="OV_FOREIGN_ACC_23",
            decision="OV_FOREIGN_ACC_DEC_23",
            prefix="ov_fa",
        )

        self.assertEqual(_snapshot_local_tree(self.home_a), local_snap_before)
        self._assert_no_local_files(self.home_b)

        tracked_rels = (
            "tasks/b/t_reopen_run/a/s1.md",
            "tasks/b/t_reopen_pause/a/s2.md",
            "tasks/b/t_reopen_wait/a/s3.md",
            "tasks/b/t_pin_after/a/s4.md",
            "tasks/b/t_concurrent/a/s5.md",
            "tasks/b/t_delete_ok/a/s_old.md",
            "tasks/b/t_delete_ok/a/s_keep.md",
            "tasks/b/t_delete_ok/state.md",
            "tasks/b/t_active/a/s_act.md",
            "tasks/b/t_paused/a/s_pau.md",
            "tasks/b/t_wait/a/s_wai.md",
            "tasks/b/t_unknown_st/a/s_unk.md",
            "tasks/b/t_no_ts/a/s_nots.md",
            "agents/a/sessions/s_pinned_ord.md",
            "agents/a/state.md",
        )
        ov_before: dict[str, tuple[Any, str]] = {
            rel: self._ov_stat_and_read(
                ov_url, _ov_scoped_uri(ns, self.home_a, principal_alpha, "acc_alpha", rel)
            )
            for rel in tracked_rels
        }
        foreign_uris = (
            _ov_scoped_uri(ns, self.home_a, f_user_scope[1], "acc_alpha", "tasks/b/t_delete_ok/a/s_old.md"),
            _ov_scoped_uri(ns, self.home_b, f_prof_scope[1], "acc_alpha", "tasks/b/t_delete_ok/a/s_old.md"),
            _ov_scoped_uri(ns, self.home_a, principal_alpha, "acc_beta", "tasks/b/t_delete_ok/a/s_old.md"),
        )
        foreign_before = {u: self._ov_stat_and_read(ov_url, u) for u in foreign_uris}

        completed_20d = _BASE_NOW - 20.0 * _DAY_SECONDS
        completed_120d = _BASE_NOW - 120.0 * _DAY_SECONDS
        live_meta: dict[str, Any] = {
            "tasks/b/t_reopen_run/a/s1.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_reopen_run/a/s1.md",
                task_status="completed",
                task_completed_at=completed_20d,
            ),
            "tasks/b/t_reopen_pause/a/s2.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_reopen_pause/a/s2.md",
                task_status="completed",
                task_completed_at=completed_20d,
            ),
            "tasks/b/t_reopen_wait/a/s3.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_reopen_wait/a/s3.md",
                task_status="completed",
                task_completed_at=completed_20d,
            ),
            "tasks/b/t_pin_after/a/s4.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_pin_after/a/s4.md",
                task_status="completed",
                task_completed_at=completed_20d,
                pinned=False,
            ),
            "tasks/b/t_concurrent/a/s5.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_concurrent/a/s5.md",
                task_status="completed",
                task_completed_at=completed_20d,
            ),
            "tasks/b/t_delete_ok/a/s_old.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_delete_ok/a/s_old.md",
                task_status="completed",
                task_completed_at=completed_20d,
            ),
            "tasks/b/t_delete_ok/a/s_keep.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_delete_ok/a/s_keep.md",
                task_status="completed",
                task_completed_at=completed_120d,
                pinned=True,
            ),
            "tasks/b/t_delete_ok/state.md": cleanup.RecordMetadata(
                kind="task_state",
                rel_path="tasks/b/t_delete_ok/state.md",
                task_status="completed",
                task_completed_at=completed_20d,
            ),
            "tasks/b/t_active/a/s_act.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_active/a/s_act.md",
                task_status="active",
                task_completed_at=completed_120d,
            ),
            "tasks/b/t_paused/a/s_pau.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_paused/a/s_pau.md",
                task_status="paused",
                task_completed_at=completed_120d,
            ),
            "tasks/b/t_wait/a/s_wai.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_wait/a/s_wai.md",
                task_status="waiting_resume",
                task_completed_at=completed_120d,
            ),
            "tasks/b/t_unknown_st/a/s_unk.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_unknown_st/a/s_unk.md",
                task_status=None,
                task_completed_at=completed_120d,
            ),
            "tasks/b/t_no_ts/a/s_nots.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_no_ts/a/s_nots.md",
                task_status="completed",
                task_completed_at=None,
            ),
            "agents/a/sessions/s_pinned_ord.md": cleanup.RecordMetadata(
                kind="ordinary_session",
                rel_path="agents/a/sessions/s_pinned_ord.md",
                last_used_at=completed_120d,
                pinned=True,
            ),
            # Unsafe / non-expirable paths
            "agents/a/state.md": cleanup.RecordMetadata(
                kind="ordinary_session",
                rel_path="agents/a/state.md",
                last_used_at=completed_120d,
            ),
            "../escape.md": cleanup.RecordMetadata(
                kind="ordinary_session",
                rel_path="../escape.md",
                last_used_at=completed_120d,
            ),
            "sessions/legacy_ov/l1": cleanup.RecordMetadata(
                kind="ordinary_session",
                rel_path="sessions/legacy_ov/l1",
                last_used_at=completed_120d,
            ),
        }

        scope_alpha = cleanup.ScopeFilter(home=self.home_a, principal=principal_alpha, access_scope="acc_alpha")

        # 1. OV preview (dry_run=True) makes ZERO OV or local modifications
        plan = cleanup.preview(scope_alpha, config=cfg, records=list(live_meta.values()), now=_BASE_NOW)
        self.assertTrue(plan.dry_run)
        self.assertEqual(
            {c.rel_path for c in plan.candidates},
            {
                "tasks/b/t_reopen_run/a/s1.md",
                "tasks/b/t_reopen_pause/a/s2.md",
                "tasks/b/t_reopen_wait/a/s3.md",
                "tasks/b/t_pin_after/a/s4.md",
                "tasks/b/t_concurrent/a/s5.md",
                "tasks/b/t_delete_ok/a/s_old.md",
            },
        )
        for rel in tracked_rels:
            self.assertEqual(
                self._ov_stat_and_read(ov_url, _ov_scoped_uri(ns, self.home_a, principal_alpha, "acc_alpha", rel)),
                ov_before[rel],
            )
        self.assertEqual(_snapshot_local_tree(self.home_a), local_snap_before)
        self._assert_no_local_files(self.home_b)

        # 2. OV outage during preview AND apply MUST NOT touch local files or crash
        outage_cfg = _compiler_ov_config(_closed_loopback_url(), ns, timeout_seconds=1.0)
        outage_plan = cleanup.preview(
            scope_alpha,
            config=outage_cfg,
            records=list(live_meta.values()),
            now=_BASE_NOW,
        )
        self.assertEqual(outage_plan.candidates, ())
        outage_apply = cleanup.apply(
            plan,
            config=outage_cfg,
            metadata_provider=lambda rel: live_meta.get(rel),
            now=_BASE_NOW,
        )
        self.assertEqual(outage_apply.deleted, ())
        self.assertEqual(_snapshot_local_tree(self.home_a), local_snap_before)
        self._assert_no_local_files(self.home_b)

        # 3. Reopen t_reopen_run between preview and apply; mutate others inside before_delete hook
        live_meta["tasks/b/t_reopen_run/a/s1.md"] = cleanup.RecordMetadata(
            kind="task_session_detail",
            rel_path="tasks/b/t_reopen_run/a/s1.md",
            task_status="running",
            task_completed_at=completed_20d,
        )

        def _on_before_delete_ov(cand: Any) -> None:
            if cand.rel_path == "tasks/b/t_reopen_pause/a/s2.md":
                live_meta[cand.rel_path] = cleanup.RecordMetadata(
                    kind="task_session_detail",
                    rel_path=cand.rel_path,
                    task_status="paused",
                    task_completed_at=completed_20d,
                )
            elif cand.rel_path == "tasks/b/t_reopen_wait/a/s3.md":
                live_meta[cand.rel_path] = cleanup.RecordMetadata(
                    kind="task_session_detail",
                    rel_path=cand.rel_path,
                    task_status="waiting",
                    task_completed_at=completed_20d,
                )
            elif cand.rel_path == "tasks/b/t_pin_after/a/s4.md":
                live_meta[cand.rel_path] = cleanup.RecordMetadata(
                    kind="task_session_detail",
                    rel_path=cand.rel_path,
                    task_status="completed",
                    task_completed_at=completed_20d,
                    pinned=True,
                )
            elif cand.rel_path == "tasks/b/t_concurrent/a/s5.md":
                # Real OV HTTP update via Compiler bumps timestamp_version and content
                self._persist_session(
                    cfg=cfg,
                    home=self.home_a,
                    user_id="ov_user_alpha",
                    access_scope="acc_alpha",
                    agent_id="a",
                    task=("b", "t_concurrent"),
                    session_id="s5",
                    target="src/billing/ledger.py",
                    case_id="D",
                    detail="OV_CONC_UPDATED_05_NEW",
                    decision="OV_CONC_ORIG_DEC_05",
                    prefix="ov_conc_new",
                )

        report = cleanup.apply(
            plan,
            config=cfg,
            metadata_provider=lambda rel: live_meta.get(rel),
            now=_BASE_NOW,
            before_delete=_on_before_delete_ov,
        )
        self.assertFalse(report.dry_run)
        self.assertEqual(report.errors, ())
        self.assertEqual(report.deleted, ("tasks/b/t_delete_ok/a/s_old.md",))
        self.assertEqual(
            {d.rel_path for d in report.skipped},
            {
                "tasks/b/t_reopen_run/a/s1.md",
                "tasks/b/t_reopen_pause/a/s2.md",
                "tasks/b/t_reopen_wait/a/s3.md",
                "tasks/b/t_pin_after/a/s4.md",
                "tasks/b/t_concurrent/a/s5.md",
            },
        )

        # Verify ONLY s_old.md is 404 on OV; sibling s_keep.md and state.md remain 200 with unchanged timestamp_version
        self._assert_ov_missing(
            ov_url, _ov_scoped_uri(ns, self.home_a, principal_alpha, "acc_alpha", "tasks/b/t_delete_ok/a/s_old.md")
        )
        for unchanged_rel in (
            "tasks/b/t_reopen_run/a/s1.md",
            "tasks/b/t_reopen_pause/a/s2.md",
            "tasks/b/t_reopen_wait/a/s3.md",
            "tasks/b/t_pin_after/a/s4.md",
            "tasks/b/t_delete_ok/a/s_keep.md",
            "tasks/b/t_delete_ok/state.md",
            "tasks/b/t_active/a/s_act.md",
            "tasks/b/t_paused/a/s_pau.md",
            "tasks/b/t_wait/a/s_wai.md",
            "tasks/b/t_unknown_st/a/s_unk.md",
            "tasks/b/t_no_ts/a/s_nots.md",
            "agents/a/sessions/s_pinned_ord.md",
            "agents/a/state.md",
        ):
            self.assertEqual(
                self._ov_stat_and_read(
                    ov_url, _ov_scoped_uri(ns, self.home_a, principal_alpha, "acc_alpha", unchanged_rel)
                ),
                ov_before[unchanged_rel],
            )

        # Verify concurrently updated OV document kept its newer timestamp_version & content
        conc_v_after, conc_body_after = self._ov_stat_and_read(
            ov_url, _ov_scoped_uri(ns, self.home_a, principal_alpha, "acc_alpha", "tasks/b/t_concurrent/a/s5.md")
        )
        self.assertNotEqual(conc_v_after, ov_before["tasks/b/t_concurrent/a/s5.md"][0])
        self.assertIn("OV_CONC_UPDATED_05_NEW", conc_body_after)

        # Verify foreign OV scopes untouched
        for u in foreign_uris:
            self.assertEqual(self._ov_stat_and_read(ov_url, u), foreign_before[u])

        # Verify local preseeded files untouched and zero local files created in home_b
        self.assertEqual(_snapshot_local_tree(self.home_a), local_snap_before)
        self._assert_no_local_files(self.home_b)

    def test_keep_summary(self) -> None:
        """Verify OV 14d detail expiry keeps task state.md readable (ignoring stale refs), idempotency, and 90d state.md expiry."""
        ov_url = _require_isolated_ov_url()
        cleanup = self._import_cleanup()

        ns = f"hcc-cln-keep-{uuid.uuid4().hex[:12]}"
        cfg = _compiler_ov_config(ov_url, ns)

        done_scope = self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="ov_user_keep",
            access_scope="acc_keep",
            agent_id="a",
            task=("b", "t_done"),
            session_id="s_done",
            target="src/billing/ledger.py",
            case_id="D",
            detail="OV_DONE_TASK_DETAIL_701",
            decision="OV_DONE_TASK_DECISION_702",
            prefix="ov_ks_done",
        )
        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="ov_user_keep",
            access_scope="acc_keep",
            agent_id="a",
            task=("b", "t_active"),
            session_id="s_active",
            target="src/billing/ledger.py",
            case_id="D",
            detail="OV_ACTIVE_TASK_DETAIL_801",
            decision="OV_ACTIVE_TASK_DECISION_802",
            prefix="ov_ks_act",
        )
        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="ov_user_keep",
            access_scope="acc_keep",
            agent_id="a",
            task=None,
            session_id="s_ord",
            target="src/auth/session.py",
            case_id="B",
            detail="OV_ORD_KEEP_DETAIL_803",
            prefix="ov_ks_ord",
        )
        self._assert_no_local_files(self.home_a, self.home_b)

        principal = done_scope[1]
        done_detail_uri = _ov_scoped_uri(ns, self.home_a, principal, "acc_keep", "tasks/b/t_done/a/s_done.md")
        done_state_uri = _ov_scoped_uri(ns, self.home_a, principal, "acc_keep", "tasks/b/t_done/state.md")
        agent_state_uri = _ov_scoped_uri(ns, self.home_a, principal, "acc_keep", "agents/a/state.md")
        active_detail_uri = _ov_scoped_uri(ns, self.home_a, principal, "acc_keep", "tasks/b/t_active/a/s_active.md")
        active_state_uri = _ov_scoped_uri(ns, self.home_a, principal, "acc_keep", "tasks/b/t_active/state.md")
        ord_detail_uri = _ov_scoped_uri(ns, self.home_a, principal, "acc_keep", "agents/a/sessions/s_ord.md")

        self._ov_stat_and_read(ov_url, done_detail_uri)
        done_state_v0, done_state_body0 = self._ov_stat_and_read(ov_url, done_state_uri)
        agent_state_v0, agent_state_body0 = self._ov_stat_and_read(ov_url, agent_state_uri)
        active_detail_v0 = self._ov_stat_and_read(ov_url, active_detail_uri)
        active_state_v0 = self._ov_stat_and_read(ov_url, active_state_uri)
        ord_detail_v0 = self._ov_stat_and_read(ov_url, ord_detail_uri)

        self.assertIn("OV_DONE_TASK_DECISION_702", done_state_body0)
        self.assertIn("tasks/b/t_done/a/s_done.md", done_state_body0)
        self.assertIn("tasks/b/t_done/a/s_done.md", agent_state_body0)

        scope_filter = cleanup.ScopeFilter(home=self.home_a, principal=principal, access_scope="acc_keep")
        completed_at = _BASE_NOW
        now_day_20 = completed_at + 20.0 * _DAY_SECONDS

        def _records_at(current_now: float) -> dict[str, Any]:
            return {
                "tasks/b/t_done/a/s_done.md": cleanup.RecordMetadata(
                    kind="task_session_detail",
                    rel_path="tasks/b/t_done/a/s_done.md",
                    task_status="completed",
                    task_completed_at=completed_at,
                ),
                "tasks/b/t_done/state.md": cleanup.RecordMetadata(
                    kind="task_state",
                    rel_path="tasks/b/t_done/state.md",
                    task_status="completed",
                    task_completed_at=completed_at,
                ),
                "tasks/b/t_active/a/s_active.md": cleanup.RecordMetadata(
                    kind="task_session_detail",
                    rel_path="tasks/b/t_active/a/s_active.md",
                    task_status="running",
                    task_completed_at=completed_at,
                ),
                "tasks/b/t_active/state.md": cleanup.RecordMetadata(
                    kind="task_state",
                    rel_path="tasks/b/t_active/state.md",
                    task_status="running",
                    task_completed_at=completed_at,
                ),
                "agents/a/sessions/s_ord.md": cleanup.RecordMetadata(
                    kind="ordinary_session",
                    rel_path="agents/a/sessions/s_ord.md",
                    last_used_at=current_now - 10.0 * _DAY_SECONDS,
                ),
            }

        # Phase A: Day 20 (14..89) -> delete ONLY completed task detail on OV; keep state.md intact
        recs_20 = _records_at(now_day_20)
        plan_20 = cleanup.preview(scope_filter, config=cfg, records=list(recs_20.values()), now=now_day_20)
        self.assertEqual([c.rel_path for c in plan_20.candidates], ["tasks/b/t_done/a/s_done.md"])

        report_20 = cleanup.apply(
            plan_20,
            config=cfg,
            metadata_provider=lambda rel: recs_20.get(rel),
            now=now_day_20,
        )
        self.assertEqual(report_20.deleted, ("tasks/b/t_done/a/s_done.md",))
        self.assertEqual(report_20.errors, ())
        self._assert_no_local_files(self.home_a, self.home_b)

        # Real OV readback verification
        self._assert_ov_missing(ov_url, done_detail_uri)
        done_state_v1, done_state_body1 = self._ov_stat_and_read(ov_url, done_state_uri)
        self.assertEqual(done_state_v1, done_state_v0)
        self.assertEqual(done_state_body1, done_state_body0)
        self.assertEqual(self._ov_stat_and_read(ov_url, agent_state_uri), (agent_state_v0, agent_state_body0))
        self.assertEqual(self._ov_stat_and_read(ov_url, active_detail_uri), active_detail_v0)
        self.assertEqual(self._ov_stat_and_read(ov_url, active_state_uri), active_state_v0)
        self.assertEqual(self._ov_stat_and_read(ov_url, ord_detail_uri), ord_detail_v0)

        # Fresh OV Compiler recovers retained task decision and ignores stale refs without reviving detail
        for label, reader_agent, reader_sid in (
            ("same_agent_same_sid", "a", "s_done"),
            ("second_agent_followup", "a2", "s_followup"),
        ):
            with self.subTest(ov_phase_a_reader=label):
                sel, vis = self._read_fresh_compiler(
                    cfg=cfg,
                    home=self.home_a,
                    user_id="ov_user_keep",
                    access_scope="acc_keep",
                    agent_id=reader_agent,
                    task=("b", "t_done"),
                    session_id=reader_sid,
                    prompt="Dを続けて。タスクの決定も確認して。",
                )
                self.assertIsNotNone(sel)
                self.assertIn("OV_DONE_TASK_DECISION_702", vis)
                self.assertNotIn("OV_DONE_TASK_DETAIL_701", vis)
                for forbidden in _EXCLUDED_SENTINELS:
                    self.assertNotIn(forbidden, vis)
                self._assert_ov_missing(ov_url, done_detail_uri)
                self._assert_no_local_files(self.home_a, self.home_b)

        # Repeating apply at day 20 is idempotent
        repeat_20 = cleanup.apply(
            plan_20,
            config=cfg,
            metadata_provider=lambda rel: recs_20.get(rel),
            now=now_day_20,
        )
        self.assertEqual(repeat_20.deleted, ())
        self.assertEqual(repeat_20.errors, ())

        # Phase B: Day 95 (>= 90) -> expire completed task state.md on OV; keep unrelated/active tasks and ordinary sessions
        now_day_95 = completed_at + 95.0 * _DAY_SECONDS
        recs_95 = _records_at(now_day_95)
        plan_95 = cleanup.preview(scope_filter, config=cfg, records=list(recs_95.values()), now=now_day_95)
        self.assertEqual([c.rel_path for c in plan_95.candidates], ["tasks/b/t_done/state.md"])

        report_95 = cleanup.apply(
            plan_95,
            config=cfg,
            metadata_provider=lambda rel: recs_95.get(rel),
            now=now_day_95,
        )
        self.assertEqual(report_95.deleted, ("tasks/b/t_done/state.md",))
        self.assertEqual(report_95.errors, ())
        self._assert_no_local_files(self.home_a, self.home_b)

        # Real OV readback verification
        self._assert_ov_missing(ov_url, done_state_uri)
        self.assertEqual(self._ov_stat_and_read(ov_url, active_detail_uri), active_detail_v0)
        self.assertEqual(self._ov_stat_and_read(ov_url, active_state_uri), active_state_v0)
        self.assertEqual(self._ov_stat_and_read(ov_url, ord_detail_uri), ord_detail_v0)
        self.assertEqual(self._ov_stat_and_read(ov_url, agent_state_uri), (agent_state_v0, agent_state_body0))

        # Fresh OV Compiler after state.md expiry runs cleanly without error and does not revive expired decision
        _, vis_after_95 = self._read_fresh_compiler(
            cfg=cfg,
            home=self.home_a,
            user_id="ov_user_keep",
            access_scope="acc_keep",
            agent_id="a",
            task=("b", "t_done"),
            session_id="s_done",
            prompt="Dを続けて。タスクの決定も確認して。",
        )
        self.assertNotIn("OV_DONE_TASK_DECISION_702", vis_after_95)
        self.assertNotIn("OV_DONE_TASK_DETAIL_701", vis_after_95)
        self._assert_no_local_files(self.home_a, self.home_b)

        # Repeating apply at day 95 is idempotent
        repeat_95 = cleanup.apply(
            plan_95,
            config=cfg,
            metadata_provider=lambda rel: recs_95.get(rel),
            now=now_day_95,
        )
        self.assertEqual(repeat_95.deleted, ())
        self.assertEqual(repeat_95.errors, ())

    def test_ov_final_metadata_recheck_after_read_skips_delete(self) -> None:
        """H1: reopen occurring AFTER OV re-stat+re-read skips OV delete_ov_document."""
        ov_url = _require_isolated_ov_url()
        cleanup = self._import_cleanup()

        ns = f"hcc-cln-h1-{uuid.uuid4().hex[:12]}"
        cfg = _compiler_ov_config(ov_url, ns)

        s1_scope = self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="ov_h1_user",
            access_scope="acc_h1",
            agent_id="a",
            task=("b", "t_ov_h1_reopen"),
            session_id="s_ov_h1_reopen",
            target="src/billing/ledger.py",
            case_id="D",
            detail="OV_H1_REOPEN_DETAIL",
            decision="OV_H1_REOPEN_DEC",
            prefix="ov_h1_r",
        )
        self._persist_session(
            cfg=cfg,
            home=self.home_a,
            user_id="ov_h1_user",
            access_scope="acc_h1",
            agent_id="a",
            task=("b", "t_ov_h1_ok"),
            session_id="s_ov_h1_ok",
            target="src/billing/ledger.py",
            case_id="D",
            detail="OV_H1_OK_DETAIL",
            decision="OV_H1_OK_DEC",
            prefix="ov_h1_ok",
        )
        principal = s1_scope[1]
        reopen_uri = _ov_scoped_uri(
            ns, self.home_a, principal, "acc_h1", "tasks/b/t_ov_h1_reopen/a/s_ov_h1_reopen.md"
        )
        ok_uri = _ov_scoped_uri(
            ns, self.home_a, principal, "acc_h1", "tasks/b/t_ov_h1_ok/a/s_ov_h1_ok.md"
        )
        reopen_before = self._ov_stat_and_read(ov_url, reopen_uri)

        completed_20d = _BASE_NOW - 20.0 * _DAY_SECONDS
        live_meta: dict[str, Any] = {
            "tasks/b/t_ov_h1_reopen/a/s_ov_h1_reopen.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_ov_h1_reopen/a/s_ov_h1_reopen.md",
                task_status="completed",
                task_completed_at=completed_20d,
            ),
            "tasks/b/t_ov_h1_ok/a/s_ov_h1_ok.md": cleanup.RecordMetadata(
                kind="task_session_detail",
                rel_path="tasks/b/t_ov_h1_ok/a/s_ov_h1_ok.md",
                task_status="completed",
                task_completed_at=completed_20d,
            ),
        }
        scope_filter = cleanup.ScopeFilter(home=self.home_a, principal=principal, access_scope="acc_h1")
        plan = cleanup.preview(scope_filter, config=cfg, records=list(live_meta.values()), now=_BASE_NOW)
        self.assertEqual(len(plan.candidates), 2)

        orig_ov_read = openviking._ov_read
        flipped = False

        def _flip_after_ov_read(c: Any, uri: str) -> tuple[str, str | None]:
            nonlocal flipped
            res = orig_ov_read(c, uri)
            if uri == reopen_uri and res[0] == "ok":
                flipped = True
                live_meta["tasks/b/t_ov_h1_reopen/a/s_ov_h1_reopen.md"] = cleanup.RecordMetadata(
                    kind="task_session_detail",
                    rel_path="tasks/b/t_ov_h1_reopen/a/s_ov_h1_reopen.md",
                    task_status="running",
                    task_completed_at=completed_20d,
                )
            return res

        with mock.patch.object(openviking, "_ov_read", side_effect=_flip_after_ov_read):
            report = cleanup.apply(
                plan,
                config=cfg,
                metadata_provider=lambda rel: live_meta.get(rel),
                now=_BASE_NOW,
            )

        self.assertTrue(flipped)
        self.assertEqual(report.errors, ())
        self.assertEqual(report.deleted, ("tasks/b/t_ov_h1_ok/a/s_ov_h1_ok.md",))
        self.assertEqual(
            {(d.rel_path, d.reason) for d in report.skipped},
            {("tasks/b/t_ov_h1_reopen/a/s_ov_h1_reopen.md", "task_not_completed")},
        )
        self.assertEqual(self._ov_stat_and_read(ov_url, reopen_uri), reopen_before)
        self._assert_ov_missing(ov_url, ok_uri)
        self._assert_no_local_files(self.home_a, self.home_b)


if __name__ == "__main__":
    unittest.main()
