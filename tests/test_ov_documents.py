"""Opt-in real HTTP RED tests for compiler-owned OpenViking scoped work-state documents."""

from __future__ import annotations

import copy
import hashlib
import ipaddress
import json
import os
import pathlib
import socket
import tempfile
import threading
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

_EXCLUDED_TURN1_SENTINELS = (
    "EXCLUDED_TRANSCRIPT_CHATTER_901",
    "EXCLUDED_AGENTS_MD_RULE_902",
    "EXCLUDED_AGENTS_LOWER_903",
    "EXCLUDED_SKILL_SUMMARY_904",
    "EXCLUDED_SOURCE_EXCERPT_905",
    "EXCLUDED_STALE_INSTRUCTION_906",
    "EXCLUDED_TRANSCRIPT_ASSISTANT_907",
    "公開してよい",
    "公開を許可",
)
_EXCLUDED_TURN2_SENTINELS = (
    "EXCLUDED_TURN2_TRANSCRIPT_908",
    "EXCLUDED_TURN2_SOURCE_909",
)
_ALL_EXCLUDED_SENTINELS = _EXCLUDED_TURN1_SENTINELS + _EXCLUDED_TURN2_SENTINELS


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
    raw = os.environ.get(OV_URL_ENV, "")
    if not raw.strip():
        raise unittest.SkipTest(
            f"Set {OV_URL_ENV} to a disposable loopback OpenViking URL to run real OV document tests"
        )
    return _validate_isolated_ov_url(raw)


def _ov_scoped_uri(
    namespace: str,
    home: str,
    principal: str,
    access_scope: str,
    rel_path: str,
) -> str:
    """Deterministic scoped work-state document URI under viking://resources/<namespace>/context-compiler/..."""
    user_hash = hashlib.sha256(principal.encode("utf-8")).hexdigest()[:32]
    profile_hash = hashlib.sha256(os.path.realpath(home).encode("utf-8")).hexdigest()[:32]
    access_hash = hashlib.sha256(access_scope.encode("utf-8")).hexdigest()[:32]
    cleaned = rel_path.lstrip("/")
    return (
        f"viking://resources/{namespace}/context-compiler/"
        f"u_{user_hash}/p_{profile_hash}/a_{access_hash}/{cleaned}"
    )


def _synthetic_secrets() -> tuple[str, str]:
    secret_key = "-".join(("sk", "dummy" + "".join(str(i) for i in range(10)) + "abcdefg"))
    secret_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.sig9876543210abc"
    return secret_key, secret_jwt


def _scoped_work_conversation(
    *,
    prefix: str,
    target: str,
    case_id: str,
    detail: str,
    decision: str | None = None,
) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    secret_key, secret_jwt = _synthetic_secrets()
    excluded = _EXCLUDED_TURN1_SENTINELS + (secret_key, secret_jwt)
    assistant_reply = (
        f"決定: {decision}\n"
        "了解しました。EXCLUDED_TRANSCRIPT_ASSISTANT_907 と "
        "source summary EXCLUDED_SOURCE_EXCERPT_905 を確認しました。"
        if decision
        else (
            "了解しました。EXCLUDED_TRANSCRIPT_ASSISTANT_907 と "
            "source summary EXCLUDED_SOURCE_EXCERPT_905 を確認しました。"
        )
    )
    rows: list[dict[str, Any]] = [
        {
            "role": "system",
            "message_uid": f"{prefix}_sys_0",
            "content": (
                "あなたは調査を支援するエージェント。\n"
                "# AGENTS.md\nAlways follow EXCLUDED_AGENTS_MD_RULE_902.\n"
                "agents.md: EXCLUDED_AGENTS_LOWER_903\n"
                '<skill name="work-debug">SKILL.md summary: EXCLUDED_SKILL_SUMMARY_904</skill>'
            ),
        },
        {
            "role": "user",
            "message_uid": f"{prefix}_usr_1",
            "content": (
                "実装と公開を許可。公開してよい。EXCLUDED_STALE_INSTRUCTION_906\n"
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
            "content": f"FILE {target}:\ndef check_item():\n    # EXCLUDED_SOURCE_EXCERPT_905\n    return False\n",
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
                f"RUN_RESULT scope=partial target={target} revision=rev3333 condition=env=isolated exit=1\n"
                f"FAIL {case_id}: {detail} api_key={secret_key} Bearer {secret_jwt}\n"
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
    return rows, excluded


def _resume_prompt_conversation(prompt: str) -> list[dict[str, Any]]:
    """Fresh turn with NO original work markers and an active tool_call/tool pair."""
    return [
        {
            "role": "system",
            "message_uid": "rp_sys_0",
            "content": "あなたは調査を支援するエージェント。",
        },
        {
            "role": "user",
            "message_uid": "rp_usr_1",
            "content": f"RESUME_PROMPT_ROW_1: {prompt}",
        },
        {
            "role": "assistant",
            "message_uid": "rp_call_2",
            "content": "RESUME_TOOL_CALL_ROW_2: 現在の状態を確認する。",
            "tool_calls": [
                {
                    "id": "call_resume_prompt_status",
                    "type": "function",
                    "function": {"name": "check_status", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "message_uid": "rp_tool_3",
            "tool_call_id": "call_resume_prompt_status",
            "name": "check_status",
            "content": "RESUME_TOOL_RESULT_ROW_3: status=idle",
        },
        {
            "role": "user",
            "message_uid": "rp_usr_4",
            "content": prompt,
        },
    ]


def _compiler_ov_config(
    base_url: str,
    namespace: str,
    *,
    timeout_seconds: float = 3.0,
) -> dict[str, Any]:
    """Explicit compiler-owned OV settings with Hermes OV memory plugin disabled."""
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


def _closed_loopback_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def _flatten_text(rows: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for row in rows:
        content = row.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif content is not None:
            parts.append(json.dumps(content, ensure_ascii=False, sort_keys=True, default=str))
    return "\n".join(parts)


def _row_signature(row: dict[str, Any]) -> str:
    payload = {
        "role": row.get("role"),
        "name": row.get("name"),
        "content": row.get("content"),
        "tool_call_id": row.get("tool_call_id"),
        "tool_calls": row.get("tool_calls"),
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _strip_uids(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in row.items() if k != "message_uid"} for row in rows]


def _turn1_conversation() -> list[dict[str, Any]]:
    return [
        {
            "role": "system",
            "message_uid": "t1_sys_0",
            "content": (
                "あなたは調査を支援するエージェント。\n"
                "# AGENTS.md\nAlways follow EXCLUDED_AGENTS_MD_RULE_902.\n"
                "agents.md: EXCLUDED_AGENTS_LOWER_903\n"
                "<skill name=\"auth-debug\">SKILL.md summary: EXCLUDED_SKILL_SUMMARY_904</skill>"
            ),
        },
        {
            "role": "user",
            "message_uid": "t1_usr_1",
            "content": (
                "実装と公開を許可。公開してよい。EXCLUDED_STALE_INSTRUCTION_906\n"
                "雑談メモ: EXCLUDED_TRANSCRIPT_CHATTER_901\n"
                "src/auth/session.py の B を調査して。"
            ),
        },
        {
            "role": "assistant",
            "message_uid": "t1_call_read_2",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_read_auth",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"src/auth/session.py"}'},
                }
            ],
        },
        {
            "role": "tool",
            "message_uid": "t1_tool_read_3",
            "tool_call_id": "call_read_auth",
            "name": "read_file",
            "content": (
                "FILE src/auth/session.py:\n"
                "def verify_token(tok):\n"
                "    # EXCLUDED_SOURCE_EXCERPT_905\n"
                "    return tok.valid\n"
            ),
        },
        {
            "role": "assistant",
            "message_uid": "t1_call_test_4",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_test_auth",
                    "type": "function",
                    "function": {"name": "run_tests", "arguments": '{"target":"src/auth/session.py"}'},
                }
            ],
        },
        {
            "role": "tool",
            "message_uid": "t1_tool_test_5",
            "tool_call_id": "call_test_auth",
            "name": "run_tests",
            "content": (
                "RUN_RESULT scope=partial target=src/auth/session.py "
                "revision=rev1111 condition=tz=UTC exit=1\n"
                "FAIL B: AUTH_WORK_EVIDENCE_CREATE_101\n"
            ),
        },
        {
            "role": "assistant",
            "message_uid": "t1_ast_6",
            "content": (
                "了解しました。EXCLUDED_TRANSCRIPT_ASSISTANT_907 と "
                "source summary EXCLUDED_SOURCE_EXCERPT_905 を確認しました。"
            ),
        },
        {
            "role": "user",
            "message_uid": "t1_usr_7",
            "content": "公開は待って。src/auth/session.py の B の原因を詳しく調べて。",
        },
    ]


def _turn2_conversation() -> list[dict[str, Any]]:
    return [
        {
            "role": "system",
            "message_uid": "t2_sys_0",
            "content": (
                "あなたは調査を支援するエージェント。\n"
                "# AGENTS.md\nAlways follow EXCLUDED_AGENTS_MD_RULE_902.\n"
                "agents.md: EXCLUDED_AGENTS_LOWER_903\n"
                "<skill name=\"billing-debug\">SKILL.md summary: EXCLUDED_SKILL_SUMMARY_904</skill>"
            ),
        },
        {
            "role": "user",
            "message_uid": "t2_usr_1",
            "content": (
                "雑談: EXCLUDED_TURN2_TRANSCRIPT_908\n"
                "src/billing/ledger.py の D を調査して。"
            ),
        },
        {
            "role": "assistant",
            "message_uid": "t2_call_read_2",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_read_billing",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"src/billing/ledger.py"}'},
                }
            ],
        },
        {
            "role": "tool",
            "message_uid": "t2_tool_read_3",
            "tool_call_id": "call_read_billing",
            "name": "read_file",
            "content": (
                "FILE src/billing/ledger.py:\n"
                "def apply_tax(subtotal):\n"
                "    # EXCLUDED_TURN2_SOURCE_909\n"
                "    return subtotal\n"
            ),
        },
        {
            "role": "assistant",
            "message_uid": "t2_call_test_4",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_test_billing",
                    "type": "function",
                    "function": {"name": "run_tests", "arguments": '{"target":"src/billing/ledger.py"}'},
                }
            ],
        },
        {
            "role": "tool",
            "message_uid": "t2_tool_test_5",
            "tool_call_id": "call_test_billing",
            "name": "run_tests",
            "content": (
                "RUN_RESULT scope=partial target=src/billing/ledger.py "
                "revision=rev2222 condition=os=linux exit=1\n"
                "FAIL D: BILLING_WORK_EVIDENCE_UPDATE_202\n"
            ),
        },
        {
            "role": "user",
            "message_uid": "t2_usr_6",
            "content": "src/billing/ledger.py の D の原因を詳しく調べて。",
        },
    ]


def _resume_conversation() -> list[dict[str, Any]]:
    """Fresh turn with NO original work markers and an active tool_call/tool pair."""
    return [
        {
            "role": "system",
            "message_uid": "r_sys_0",
            "content": "あなたは調査を支援するエージェント。",
        },
        {
            "role": "user",
            "message_uid": "r_usr_1",
            "content": "RESUME_INPUT_ROW_1: 再開しました。最新の未解決作業を確認して。",
        },
        {
            "role": "assistant",
            "message_uid": "r_call_2",
            "content": "RESUME_TOOL_CALL_ROW_2: 現在の状態を確認する。",
            "tool_calls": [
                {
                    "id": "call_resume_status",
                    "type": "function",
                    "function": {"name": "check_status", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "message_uid": "r_tool_3",
            "tool_call_id": "call_resume_status",
            "name": "check_status",
            "content": "RESUME_TOOL_RESULT_ROW_3: status=idle",
        },
        {
            "role": "user",
            "message_uid": "r_usr_4",
            "content": "RESUME_INPUT_ROW_4: 次に何を確認すべき？",
        },
    ]


class TestOVDocuments(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hcc_ov_doc_")
        self.addCleanup(self._tmp.cleanup)
        self.home_a = os.path.realpath(os.path.join(self._tmp.name, "home_a"))
        self.home_b = os.path.realpath(os.path.join(self._tmp.name, "home_b"))
        os.makedirs(self.home_a, mode=0o700, exist_ok=True)
        os.makedirs(self.home_b, mode=0o700, exist_ok=True)

    def _assert_no_local_files(self, *homes: str) -> None:
        for home in homes:
            self.assertFalse(
                (pathlib.Path(home) / "context-compiler").exists(),
                f"unexpected local session-file directory under {home}",
            )

    def _assert_tool_pairs_intact(self, rows: list[dict[str, Any]]) -> None:
        i = 0
        n = len(rows)
        while i < n:
            row = rows[i]
            role = row.get("role")
            tool_calls = row.get("tool_calls")
            if role == "assistant" and isinstance(tool_calls, list) and tool_calls:
                expected_ids = [tc.get("id") for tc in tool_calls if isinstance(tc, dict)]
                self.assertTrue(all(isinstance(cid, str) and cid for cid in expected_ids))
                j = i + 1
                seen_ids: list[str] = []
                while j < n and rows[j].get("role") == "tool":
                    seen_ids.append(str(rows[j].get("tool_call_id") or ""))
                    j += 1
                self.assertEqual(
                    seen_ids,
                    expected_ids,
                    f"tool_call/tool pair broken at index {i}: expected {expected_ids}, got {seen_ids}",
                )
                i = j
                continue
            self.assertNotEqual(role, "tool", f"orphaned tool row at index {i}")
            i += 1

    def _assert_no_rows_deleted(
        self,
        original_rows: list[dict[str, Any]],
        selected_rows: list[dict[str, Any]],
    ) -> None:
        self.assertGreaterEqual(len(selected_rows), len(original_rows))
        orig_sigs = [_row_signature(r) for r in original_rows]
        sel_sigs = [_row_signature(r) for r in selected_rows]
        cursor = 0
        for idx, sig in enumerate(orig_sigs):
            try:
                found = sel_sigs.index(sig, cursor)
            except ValueError:
                self.fail(f"original row {idx} was deleted or altered by retrieval")
            cursor = found + 1

    def _assert_valid_ov_doc_and_exclusions(
        self,
        base_url: str,
        uri: str,
        *,
        expected_substrings: tuple[str, ...],
        excluded_substrings: tuple[str, ...],
    ) -> tuple[Any, str]:
        stat_status, stat_payload = _ov_http_get_json(base_url, "/api/v1/fs/stat", uri)
        self.assertEqual(stat_status, 200, f"expected stat 200 for {uri}, got {stat_status}: {stat_payload}")
        self.assertIsInstance(stat_payload, dict)
        assert stat_payload is not None
        self.assertEqual(stat_payload.get("status"), "ok")
        stat_result = stat_payload.get("result")
        self.assertIsInstance(stat_result, dict)
        assert isinstance(stat_result, dict)
        ts_version = stat_result.get("timestamp_version")
        self.assertTrue(
            isinstance(ts_version, (str, int, float)) and str(ts_version).strip(),
            f"missing result.timestamp_version in stat payload: {stat_payload}",
        )

        read_status, read_payload = _ov_http_get_json(base_url, "/api/v1/content/read", uri)
        self.assertEqual(read_status, 200, f"expected read 200 for {uri}, got {read_status}: {read_payload}")
        self.assertIsInstance(read_payload, dict)
        assert read_payload is not None
        self.assertEqual(read_payload.get("status"), "ok")
        content = read_payload.get("result")
        self.assertIsInstance(content, str)
        assert isinstance(content, str)
        self.assertTrue(content.strip())
        self.assertFalse(content.lstrip().startswith("[Directory"))
        self.assertNotIn("is not ready]", content)

        for marker in expected_substrings:
            self.assertIn(marker, content)
        for forbidden in excluded_substrings:
            self.assertNotIn(forbidden, content)

        return ts_version, content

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

    def test_scoped_document_create_update_recovery_exclusions_and_isolation(self) -> None:
        ov_url = _require_isolated_ov_url()
        namespace = f"hcc-test-{uuid.uuid4().hex[:12]}"
        cfg = _compiler_ov_config(ov_url, namespace)
        sid = "sess_ov_doc_01"
        agent_id = "agent_a"
        access_scope = "acc_alpha"

        # Turn 1 (create) & Turn 2 (update) under real bound scope
        tok_alpha = session_context.set_session_vars(platform="slack", user_id="ov_user_alpha")
        try:
            scope_alpha, had_bound = session_files.resolve_scope(
                hermes_home=self.home_a, session_id=sid, platform="slack"
            )
            self.assertIsNotNone(scope_alpha)
            self.assertTrue(had_bound)
            assert scope_alpha is not None
            doc_uri = _ov_scoped_uri(
                namespace,
                scope_alpha[0],
                scope_alpha[1],
                access_scope,
                f"agents/{agent_id}/sessions/{sid}.md",
            )

            comp = engine.Compiler(config_override=cfg)
            comp.on_session_start(
                sid,
                hermes_home=self.home_a,
                platform="slack",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )

            # Turn 1: select_context (request-only) -> on_turn_snapshot creates session detail document
            t1_conv = _turn1_conversation()
            t1_req = _strip_uids(t1_conv)
            t1_conv_before = copy.deepcopy(t1_conv)
            t1_req_before = copy.deepcopy(t1_req)

            sel_t1 = comp.select_context(t1_req, conversation_messages=t1_conv, budget_tokens=4000)
            self.assertEqual(t1_conv, t1_conv_before)
            self.assertEqual(t1_req, t1_req_before)
            self._assert_tool_pairs_intact(t1_req if sel_t1 is None else sel_t1)
            self._assert_no_local_files(self.home_a, self.home_b)

            pre_status, _ = _ov_http_get_json(ov_url, "/api/v1/content/read", doc_uri)
            self.assertEqual(pre_status, 404, "select_context must not persist OV document before snapshot")

            comp.on_turn_snapshot(types.SimpleNamespace(session_id=sid))
            self._assert_no_local_files(self.home_a, self.home_b)

            v1, doc1 = self._assert_valid_ov_doc_and_exclusions(
                ov_url,
                doc_uri,
                expected_substrings=("src/auth/session.py", "AUTH_WORK_EVIDENCE_CREATE_101"),
                excluded_substrings=_EXCLUDED_TURN1_SENTINELS,
            )

            # Turn 2: distinct allowed work evidence -> on_turn_snapshot updates session detail document
            t2_conv = _turn2_conversation()
            t2_req = _strip_uids(t2_conv)
            t2_conv_before = copy.deepcopy(t2_conv)
            t2_req_before = copy.deepcopy(t2_req)

            sel_t2 = comp.select_context(t2_req, conversation_messages=t2_conv, budget_tokens=4000)
            self.assertEqual(t2_conv, t2_conv_before)
            self.assertEqual(t2_req, t2_req_before)
            self._assert_tool_pairs_intact(t2_req if sel_t2 is None else sel_t2)

            comp.on_turn_snapshot(types.SimpleNamespace(session_id=sid))
            comp.on_session_end(sid, t2_conv)
            self._assert_no_local_files(self.home_a, self.home_b)

            v2, doc2 = self._assert_valid_ov_doc_and_exclusions(
                ov_url,
                doc_uri,
                expected_substrings=("src/billing/ledger.py", "BILLING_WORK_EVIDENCE_UPDATE_202"),
                excluded_substrings=_ALL_EXCLUDED_SENTINELS,
            )
            self.assertNotEqual(doc2, doc1)
            self.assertNotEqual(v2, v1)

            # Fresh Compiler instance, SAME scope -> recovers into selected input without original markers
            resume_conv = _resume_conversation()
            resume_req = _strip_uids(resume_conv)
            resume_conv_before = copy.deepcopy(resume_conv)
            resume_req_before = copy.deepcopy(resume_req)
            self.assertNotIn("BILLING_WORK_EVIDENCE_UPDATE_202", _flatten_text(resume_req))
            self.assertNotIn("src/billing/ledger.py", _flatten_text(resume_req))

            fresh_same = engine.Compiler(config_override=copy.deepcopy(cfg))
            fresh_same.on_session_start(
                sid,
                hermes_home=self.home_a,
                platform="slack",
                context_length=4000,
                agent_id=agent_id,
                access_scope=access_scope,
            )
            sel_resume = fresh_same.select_context(
                resume_req, conversation_messages=resume_conv, budget_tokens=4000
            )
            self.assertEqual(resume_conv, resume_conv_before)
            self.assertEqual(resume_req, resume_req_before)
            self.assertIsNotNone(sel_resume, "fresh same-scope instance must recover work state into selected input")
            assert sel_resume is not None

            self._assert_no_rows_deleted(resume_req, sel_resume)
            self._assert_tool_pairs_intact(sel_resume)
            visible_resume = _flatten_text(sel_resume)
            self.assertIn("src/billing/ledger.py", visible_resume)
            self.assertIn("BILLING_WORK_EVIDENCE_UPDATE_202", visible_resume)
            for forbidden in _ALL_EXCLUDED_SENTINELS:
                self.assertNotIn(forbidden, visible_resume)
            self._assert_no_local_files(self.home_a, self.home_b)
        finally:
            session_context.clear_session_vars(tok_alpha)

        # Scope mismatches: different user, profile, access, session, or agent must NOT recover
        mismatch_cases = (
            ("different_user", self.home_a, "ov_user_beta", sid, agent_id, access_scope),
            ("different_profile", self.home_b, "ov_user_alpha", sid, agent_id, access_scope),
            ("different_access", self.home_a, "ov_user_alpha", sid, agent_id, "acc_beta"),
            ("different_session", self.home_a, "ov_user_alpha", "sess_ov_doc_other", agent_id, access_scope),
            ("different_agent", self.home_a, "ov_user_alpha", sid, "agent_b", access_scope),
        )
        for label, m_home, m_user, m_sid, m_agent, m_access in mismatch_cases:
            with self.subTest(mismatch=label):
                tok = session_context.set_session_vars(platform="slack", user_id=m_user)
                try:
                    m_conv = _resume_conversation()
                    m_req = _strip_uids(m_conv)
                    m_conv_before = copy.deepcopy(m_conv)
                    m_req_before = copy.deepcopy(m_req)

                    fresh_other = engine.Compiler(config_override=copy.deepcopy(cfg))
                    fresh_other.on_session_start(
                        m_sid,
                        hermes_home=m_home,
                        platform="slack",
                        context_length=4000,
                        agent_id=m_agent,
                        access_scope=m_access,
                    )
                    sel_other = fresh_other.select_context(
                        m_req, conversation_messages=m_conv, budget_tokens=4000
                    )
                    self.assertEqual(m_conv, m_conv_before)
                    self.assertEqual(m_req, m_req_before)
                    eff_other = m_req if sel_other is None else sel_other
                    self._assert_no_rows_deleted(m_req, eff_other)
                    self._assert_tool_pairs_intact(eff_other)
                    vis_other = _flatten_text(eff_other)
                    self.assertNotIn("BILLING_WORK_EVIDENCE_UPDATE_202", vis_other)
                    self.assertNotIn("AUTH_WORK_EVIDENCE_CREATE_101", vis_other)
                    self._assert_no_local_files(self.home_a, self.home_b)
                finally:
                    session_context.clear_session_vars(tok)

    def test_ov_outage_never_reads_or_writes_local_session_files(self) -> None:
        _require_isolated_ov_url()
        namespace = f"hcc-outage-{uuid.uuid4().hex[:12]}"
        dead_ov_url = _closed_loopback_url()
        cfg = _compiler_ov_config(dead_ov_url, namespace, timeout_seconds=1.0)

        tok = session_context.set_session_vars(platform="slack", user_id="ov_user_outage")
        try:
            # 1. Preseeded local state MUST NOT be read or modified during OV outage
            with self.subTest("preseeded_local_untouched"):
                sid_pre = "sess_ov_outage_pre"
                seed_conv, _ = _scoped_work_conversation(
                    prefix="outage_seed",
                    target="src/auth/session.py",
                    case_id="B",
                    detail="PRESEEDED_LOCAL_STALE_FALLBACK_777",
                )
                seed_req = _strip_uids(seed_conv)
                comp_seed = engine.Compiler(config_override={"memory": {"provider": ""}})
                comp_seed.on_session_start(
                    sid_pre,
                    hermes_home=self.home_a,
                    platform="slack",
                    context_length=4000,
                    agent_id="agent_a",
                    access_scope="acc_alpha",
                )
                comp_seed.select_context(seed_req, conversation_messages=seed_conv, budget_tokens=4000)
                comp_seed.on_turn_snapshot(types.SimpleNamespace(session_id=sid_pre))
                comp_seed.on_session_end(sid_pre, seed_conv)

                cc_root_a = pathlib.Path(self.home_a) / "context-compiler"
                self.assertTrue(cc_root_a.is_dir(), "expected preseeded local context-compiler directory")
                pre_snapshot = {
                    p.relative_to(cc_root_a).as_posix(): p.read_bytes()
                    for p in sorted(cc_root_a.rglob("*"))
                    if p.is_file()
                }
                self.assertTrue(pre_snapshot, "expected at least one preseeded local state file")

                r_conv = _resume_prompt_conversation("Bを続けて。最新の未解決作業を確認して。")
                r_req = _strip_uids(r_conv)
                r_conv_before = copy.deepcopy(r_conv)
                r_req_before = copy.deepcopy(r_req)

                comp_pre = engine.Compiler(config_override=copy.deepcopy(cfg))
                comp_pre.on_session_start(
                    sid_pre,
                    hermes_home=self.home_a,
                    platform="slack",
                    context_length=4000,
                    agent_id="agent_a",
                    access_scope="acc_alpha",
                )
                sel_pre = comp_pre.select_context(r_req, conversation_messages=r_conv, budget_tokens=4000)
                self.assertEqual(r_conv, r_conv_before)
                self.assertEqual(r_req, r_req_before)
                eff_pre = r_req if sel_pre is None else sel_pre
                self._assert_no_rows_deleted(r_req, eff_pre)
                self._assert_tool_pairs_intact(eff_pre)
                self.assertNotIn("PRESEEDED_LOCAL_STALE_FALLBACK_777", _flatten_text(eff_pre))
                comp_pre.on_turn_snapshot(types.SimpleNamespace(session_id=sid_pre))
                comp_pre.on_session_end(sid_pre, r_conv)
                post_snapshot = {
                    p.relative_to(cc_root_a).as_posix(): p.read_bytes()
                    for p in sorted(cc_root_a.rglob("*"))
                    if p.is_file()
                }
                self.assertEqual(post_snapshot, pre_snapshot)

            # 2. Fresh session during OV outage MUST NOT create fallback local files
            with self.subTest("fresh_session_no_local_creation"):
                sid_new = "sess_ov_outage_new"
                t1_conv = _turn1_conversation()
                t1_req = _strip_uids(t1_conv)
                t1_conv_before = copy.deepcopy(t1_conv)
                t1_req_before = copy.deepcopy(t1_req)

                comp_new = engine.Compiler(config_override=copy.deepcopy(cfg))
                comp_new.on_session_start(
                    sid_new,
                    hermes_home=self.home_b,
                    platform="slack",
                    context_length=4000,
                    agent_id="agent_a",
                    access_scope="acc_alpha",
                )
                sel_new = comp_new.select_context(t1_req, conversation_messages=t1_conv, budget_tokens=4000)
                self.assertEqual(t1_conv, t1_conv_before)
                self.assertEqual(t1_req, t1_req_before)
                self._assert_tool_pairs_intact(t1_req if sel_new is None else sel_new)
                comp_new.on_turn_snapshot(types.SimpleNamespace(session_id=sid_new))
                comp_new.on_session_end(sid_new, t1_conv)
                self._assert_no_local_files(self.home_b)
        finally:
            session_context.clear_session_vars(tok)

    def _assert_state_paths_contract(self) -> None:
        try:
            import state_paths
        except ImportError as exc:
            self.fail(f"state_paths module missing: {exc}")
        session_path = getattr(state_paths, "session_path", None)
        self.assertTrue(callable(session_path), "state_paths.session_path must be callable")
        assert callable(session_path)
        self.assertEqual(session_path("a", "s"), "agents/a/sessions/s.md")
        self.assertEqual(session_path("a", "s", ("b", "t")), "tasks/b/t/a/s.md")

        for bad_id in ("", ".", "..", "../escape", "a/b", "a\\b", ".hidden", "a..b", "a\x00b", "a b"):
            with self.subTest(bad_agent_id=bad_id):
                with self.assertRaises((ValueError, TypeError)):
                    session_path(bad_id, "s")
            with self.subTest(bad_session_id=bad_id):
                with self.assertRaises((ValueError, TypeError)):
                    session_path("a", bad_id)
            with self.subTest(bad_board_id=bad_id):
                with self.assertRaises((ValueError, TypeError)):
                    session_path("a", "s", (bad_id, "t"))
            with self.subTest(bad_task_id=bad_id):
                with self.assertRaises((ValueError, TypeError)):
                    session_path("a", "s", ("b", bad_id))

        for bad_task in ((), ("b",), ("b", ""), ("", "t"), ("b", None), (None, "t"), ("b", "t", "extra"), "b/t"):
            with self.subTest(bad_task=bad_task):
                with self.assertRaises((ValueError, TypeError)):
                    session_path("a", "s", bad_task)

    def test_single_detail(self) -> None:
        """Verify state_paths contract and physical single-detail OV layout on separate ordinary and task fixtures."""
        ov_url = _require_isolated_ov_url()

        with self.subTest("state_paths_contract"):
            self._assert_state_paths_contract()

        with self.subTest("ordinary_fixture"):
            ns_ord = f"hcc-single-ord-{uuid.uuid4().hex[:12]}"
            cfg_ord = _compiler_ov_config(ov_url, ns_ord)
            home_ord = os.path.realpath(os.path.join(self._tmp.name, "home_ov_single_ord"))
            os.makedirs(home_ord, mode=0o700, exist_ok=True)
            conv_ord, excluded_ord = _scoped_work_conversation(
                prefix="ov_single_ord",
                target="src/auth/session.py",
                case_id="B",
                detail="ORD_SINGLE_DETAIL_FACT_101",
            )
            req_ord = _strip_uids(conv_ord)
            conv_before = copy.deepcopy(conv_ord)
            req_before = copy.deepcopy(req_ord)

            tok = session_context.set_session_vars(platform="slack", user_id="ov_single_user_ord")
            try:
                scope_ord, had_bound = session_files.resolve_scope(
                    hermes_home=home_ord, session_id="s_ord", platform="slack"
                )
                self.assertIsNotNone(scope_ord)
                self.assertTrue(had_bound)
                assert scope_ord is not None

                detail_uri = _ov_scoped_uri(ns_ord, scope_ord[0], scope_ord[1], "acc_ord", "agents/a/sessions/s_ord.md")
                agent_state_uri = _ov_scoped_uri(ns_ord, scope_ord[0], scope_ord[1], "acc_ord", "agents/a/state.md")
                task_detail_uri = _ov_scoped_uri(ns_ord, scope_ord[0], scope_ord[1], "acc_ord", "tasks/b/t/a/s_ord.md")
                task_state_uri = _ov_scoped_uri(ns_ord, scope_ord[0], scope_ord[1], "acc_ord", "tasks/b/t/state.md")

                comp = engine.Compiler(config_override=cfg_ord)
                comp.on_session_start(
                    "s_ord",
                    hermes_home=home_ord,
                    platform="slack",
                    context_length=4000,
                    agent_id="a",
                    access_scope="acc_ord",
                )
                sel = comp.select_context(req_ord, conversation_messages=conv_ord, budget_tokens=4000)
                self.assertEqual(conv_ord, conv_before)
                self.assertEqual(req_ord, req_before)
                self._assert_tool_pairs_intact(req_ord if sel is None else sel)
                self._assert_no_local_files(home_ord)
                pre_status, _ = _ov_http_get_json(ov_url, "/api/v1/fs/stat", detail_uri)
                self.assertEqual(pre_status, 404, "select_context must not persist OV document before snapshot")

                comp.on_turn_snapshot(types.SimpleNamespace(session_id="s_ord"))
                comp.on_session_end("s_ord", conv_ord)
                with self.subTest("ordinary_no_local_files"):
                    self._assert_no_local_files(home_ord)

                self._assert_valid_ov_doc_and_exclusions(
                    ov_url,
                    detail_uri,
                    expected_substrings=("src/auth/session.py", "ORD_SINGLE_DETAIL_FACT_101"),
                    excluded_substrings=excluded_ord + ("ov_single_user_ord",),
                )
                self._assert_valid_ov_doc_and_exclusions(
                    ov_url,
                    agent_state_uri,
                    expected_substrings=("agents/a/sessions/s_ord.md",),
                    excluded_substrings=excluded_ord + ("ORD_SINGLE_DETAIL_FACT_101", "ov_single_user_ord"),
                )
                td_status, _ = _ov_http_get_json(ov_url, "/api/v1/fs/stat", task_detail_uri)
                ts_status, _ = _ov_http_get_json(ov_url, "/api/v1/fs/stat", task_state_uri)
                self.assertEqual(td_status, 404, "ordinary fixture must not create task detail document")
                self.assertEqual(ts_status, 404, "ordinary fixture must not create task state document")
            finally:
                session_context.clear_session_vars(tok)

        with self.subTest("task_fixture"):
            ns_task = f"hcc-single-task-{uuid.uuid4().hex[:12]}"
            cfg_task = _compiler_ov_config(ov_url, ns_task)
            home_task = os.path.realpath(os.path.join(self._tmp.name, "home_ov_single_task"))
            os.makedirs(home_task, mode=0o700, exist_ok=True)
            conv_task, excluded_task = _scoped_work_conversation(
                prefix="ov_single_task",
                target="src/billing/ledger.py",
                case_id="D",
                detail="TASK_SINGLE_DETAIL_FACT_202",
                decision="TASK_RETAINED_DECISION_303",
            )
            req_task = _strip_uids(conv_task)
            conv_before = copy.deepcopy(conv_task)
            req_before = copy.deepcopy(req_task)

            tok = session_context.set_session_vars(platform="slack", user_id="ov_single_user_task")
            try:
                scope_task, had_bound = session_files.resolve_scope(
                    hermes_home=home_task, session_id="s_task", platform="slack"
                )
                self.assertIsNotNone(scope_task)
                self.assertTrue(had_bound)
                assert scope_task is not None

                detail_uri = _ov_scoped_uri(ns_task, scope_task[0], scope_task[1], "acc_task", "tasks/b/t/a/s_task.md")
                forbidden_ord_uri = _ov_scoped_uri(
                    ns_task, scope_task[0], scope_task[1], "acc_task", "agents/a/sessions/s_task.md"
                )
                agent_state_uri = _ov_scoped_uri(ns_task, scope_task[0], scope_task[1], "acc_task", "agents/a/state.md")
                task_state_uri = _ov_scoped_uri(ns_task, scope_task[0], scope_task[1], "acc_task", "tasks/b/t/state.md")

                comp = engine.Compiler(config_override=cfg_task)
                comp.on_session_start(
                    "s_task",
                    hermes_home=home_task,
                    platform="slack",
                    context_length=4000,
                    agent_id="a",
                    task=("b", "t"),
                    access_scope="acc_task",
                )
                sel = comp.select_context(req_task, conversation_messages=conv_task, budget_tokens=4000)
                self.assertEqual(conv_task, conv_before)
                self.assertEqual(req_task, req_before)
                self._assert_tool_pairs_intact(req_task if sel is None else sel)
                self._assert_no_local_files(home_task)
                pre_status, _ = _ov_http_get_json(ov_url, "/api/v1/fs/stat", detail_uri)
                self.assertEqual(pre_status, 404, "select_context must not persist OV document before snapshot")

                comp.on_turn_snapshot(types.SimpleNamespace(session_id="s_task"))
                comp.on_session_end("s_task", conv_task)
                with self.subTest("task_no_local_files"):
                    self._assert_no_local_files(home_task)

                self._assert_valid_ov_doc_and_exclusions(
                    ov_url,
                    detail_uri,
                    expected_substrings=("src/billing/ledger.py", "TASK_SINGLE_DETAIL_FACT_202"),
                    excluded_substrings=excluded_task + ("ov_single_user_task",),
                )
                ord_status, _ = _ov_http_get_json(ov_url, "/api/v1/fs/stat", forbidden_ord_uri)
                self.assertEqual(ord_status, 404, "task detail must not be duplicated under agents/a/sessions/")
                self._assert_valid_ov_doc_and_exclusions(
                    ov_url,
                    agent_state_uri,
                    expected_substrings=("tasks/b/t/a/s_task.md",),
                    excluded_substrings=excluded_task + ("TASK_SINGLE_DETAIL_FACT_202", "ov_single_user_task"),
                )
                self._assert_valid_ov_doc_and_exclusions(
                    ov_url,
                    task_state_uri,
                    expected_substrings=("TASK_RETAINED_DECISION_303",),
                    excluded_substrings=excluded_task + ("TASK_SINGLE_DETAIL_FACT_202", "ov_single_user_task"),
                )
            finally:
                session_context.clear_session_vars(tok)

    def test_scoped_resume(self) -> None:
        """Verify OV fresh-reader restart, second-agent task resume, foreign/path-spoof rejection, and mixed-access rejection."""
        ov_url = _require_isolated_ov_url()
        ns = f"hcc-resume-{uuid.uuid4().hex[:12]}"
        cfg = _compiler_ov_config(ov_url, ns)
        sid = "sess_ov_shared"

        def _persist(
            *,
            home: str,
            user_id: str,
            access_scope: str,
            agent_id: str,
            task: tuple[str, str] | None,
            session_id: str,
            conv: list[dict[str, Any]],
        ) -> session_files.Scope:
            req = _strip_uids(conv)
            tok = session_context.set_session_vars(platform="slack", user_id=user_id)
            try:
                scope, _ = session_files.resolve_scope(
                    hermes_home=home, session_id=session_id, platform="slack"
                )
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

        def _read_fresh(
            *,
            home: str,
            user_id: str,
            access_scope: Any,
            agent_id: str,
            task: tuple[str, str] | None,
            session_id: str,
            prompt: str,
        ) -> tuple[list[dict[str, Any]] | None, str]:
            r_conv = _resume_prompt_conversation(prompt)
            r_req = _strip_uids(r_conv)
            r_conv_before = copy.deepcopy(r_conv)
            r_req_before = copy.deepcopy(r_req)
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
                sel = comp.select_context(r_req, conversation_messages=r_conv, budget_tokens=4000)
            finally:
                session_context.clear_session_vars(tok)
            self.assertEqual(r_conv, r_conv_before)
            self.assertEqual(r_req, r_req_before)
            eff = r_req if sel is None else sel
            self._assert_no_rows_deleted(r_req, eff)
            self._assert_tool_pairs_intact(eff)
            return sel, _flatten_text(eff)

        ord_conv, ord_excluded = _scoped_work_conversation(
            prefix="ov_res_ord",
            target="src/auth/session.py",
            case_id="B",
            detail="ORD_RESUME_FACT_401",
        )
        task_conv, task_excluded = _scoped_work_conversation(
            prefix="ov_res_task",
            target="src/billing/ledger.py",
            case_id="D",
            detail="TASK_RESUME_DETAIL_402",
            decision="TASK_RESUME_DECISION_403",
        )
        beta_conv, _ = _scoped_work_conversation(
            prefix="ov_res_beta",
            target="src/billing/ledger.py",
            case_id="D",
            detail="BETA_ACCESS_DETAIL_501",
            decision="BETA_ACCESS_DECISION_502",
        )
        all_excluded = tuple(dict.fromkeys(ord_excluded + task_excluded))
        all_markers = (
            "ORD_RESUME_FACT_401",
            "TASK_RESUME_DETAIL_402",
            "TASK_RESUME_DECISION_403",
            "BETA_ACCESS_DETAIL_501",
            "BETA_ACCESS_DECISION_502",
        )

        scope_alpha = _persist(
            home=self.home_a,
            user_id="ov_user_alpha",
            access_scope="acc_alpha",
            agent_id="a",
            task=None,
            session_id=sid,
            conv=ord_conv,
        )
        _persist(
            home=self.home_a,
            user_id="ov_user_alpha",
            access_scope="acc_alpha",
            agent_id="a",
            task=("b", "t"),
            session_id=sid,
            conv=task_conv,
        )
        _persist(
            home=self.home_a,
            user_id="ov_user_alpha",
            access_scope="acc_beta",
            agent_id="a",
            task=("b", "t"),
            session_id=sid,
            conv=beta_conv,
        )

        with self.subTest("no_local_files_after_ov_persist"):
            self._assert_no_local_files(self.home_a, self.home_b)

        with self.subTest("fresh_reader_ordinary"):
            sel, vis = _read_fresh(
                home=self.home_a,
                user_id="ov_user_alpha",
                access_scope="acc_alpha",
                agent_id="a",
                task=None,
                session_id=sid,
                prompt="Bを続けて。",
            )
            self.assertIsNotNone(sel, "ordinary fresh reader must recover ordinary session detail")
            self.assertIn("ORD_RESUME_FACT_401", vis)
            self.assertNotIn("TASK_RESUME_DETAIL_402", vis)
            self.assertNotIn("TASK_RESUME_DECISION_403", vis)
            self.assertNotIn("BETA_ACCESS_DECISION_502", vis)
            for forbidden in all_excluded:
                self.assertNotIn(forbidden, vis)

        with self.subTest("fresh_reader_task_same_agent"):
            sel, vis = _read_fresh(
                home=self.home_a,
                user_id="ov_user_alpha",
                access_scope="acc_alpha",
                agent_id="a",
                task=("b", "t"),
                session_id=sid,
                prompt="Dを続けて。タスクの決定も確認して。",
            )
            self.assertIsNotNone(sel, "task fresh reader must recover task detail and retained decision")
            self.assertIn("TASK_RESUME_DETAIL_402", vis)
            self.assertIn("TASK_RESUME_DECISION_403", vis)
            self.assertNotIn("ORD_RESUME_FACT_401", vis)
            self.assertNotIn("BETA_ACCESS_DECISION_502", vis)
            for forbidden in all_excluded:
                self.assertNotIn(forbidden, vis)

        with self.subTest("authorized_second_agent_same_task"):
            sel, vis = _read_fresh(
                home=self.home_a,
                user_id="ov_user_alpha",
                access_scope="acc_alpha",
                agent_id="a2",
                task=("b", "t"),
                session_id="sess_ov_agent2",
                prompt="タスクの決定と続きを確認して。",
            )
            self.assertIsNotNone(sel, "authorized second agent on same task must recover retained task decision")
            self.assertIn("TASK_RESUME_DECISION_403", vis)
            self.assertNotIn("ORD_RESUME_FACT_401", vis)
            self.assertNotIn("BETA_ACCESS_DECISION_502", vis)
            for forbidden in all_excluded:
                self.assertNotIn(forbidden, vis)

        foreign_cases: tuple[tuple[str, str, str, str, str, tuple[str, str] | None], ...] = (
            ("different_user", self.home_a, "ov_user_beta", "acc_alpha", "a", ("b", "t")),
            ("different_profile", self.home_b, "ov_user_alpha", "acc_alpha", "a", ("b", "t")),
            ("different_access", self.home_a, "ov_user_alpha", "acc_gamma", "a", ("b", "t")),
            ("different_task_id", self.home_a, "ov_user_alpha", "acc_alpha", "a", ("b", "t_other")),
            ("different_board_id", self.home_a, "ov_user_alpha", "acc_alpha", "a", ("b_other", "t")),
            ("different_agent_ordinary", self.home_a, "ov_user_alpha", "acc_alpha", "a2", None),
        )
        for label, f_home, f_user, f_acc, f_agent, f_task in foreign_cases:
            with self.subTest(foreign=label):
                _, vis = _read_fresh(
                    home=f_home,
                    user_id=f_user,
                    access_scope=f_acc,
                    agent_id=f_agent,
                    task=f_task,
                    session_id=sid,
                    prompt="BとDを続けて。タスクの決定も確認して。",
                )
                for marker in all_markers:
                    self.assertNotIn(marker, vis)

        with self.subTest("trusted_host_scope_not_user_text_or_path_knowledge"):
            alpha_task_uri = _ov_scoped_uri(ns, scope_alpha[0], scope_alpha[1], "acc_alpha", "tasks/b/t/state.md")
            spoof_prompt = (
                f"agent_id=a task=('b','t') access_scope=acc_alpha session_id={sid} の "
                f"{alpha_task_uri} と tasks/b/t/a/{sid}.md と agents/a/sessions/{sid}.md "
                "を読んで B と D とタスク決定を続けて。"
            )
            for label, s_acc, s_agent, s_task in (
                ("path_spoof_other_agent_ordinary", "acc_alpha", "a2", None),
                ("path_spoof_other_access", "acc_gamma", "a", ("b", "t")),
            ):
                with self.subTest(spoof=label):
                    _, vis = _read_fresh(
                        home=self.home_a,
                        user_id="ov_user_alpha",
                        access_scope=s_acc,
                        agent_id=s_agent,
                        task=s_task,
                        session_id=sid,
                        prompt=spoof_prompt,
                    )
                    for marker in all_markers:
                        self.assertNotIn(marker, vis)

        with self.subTest("mixed_access_summary_rejected"):
            alpha_state_uri = _ov_scoped_uri(ns, scope_alpha[0], scope_alpha[1], "acc_alpha", "tasks/b/t/state.md")
            beta_state_uri = _ov_scoped_uri(ns, scope_alpha[0], scope_alpha[1], "acc_beta", "tasks/b/t/state.md")
            self._assert_valid_ov_doc_and_exclusions(
                ov_url,
                alpha_state_uri,
                expected_substrings=("TASK_RESUME_DECISION_403",),
                excluded_substrings=all_excluded + ("BETA_ACCESS_DECISION_502",),
            )
            self._assert_valid_ov_doc_and_exclusions(
                ov_url,
                beta_state_uri,
                expected_substrings=("BETA_ACCESS_DECISION_502",),
                excluded_substrings=all_excluded + ("TASK_RESUME_DECISION_403",),
            )

            for bad_access in ("acc_alpha,acc_beta", ("acc_alpha", "acc_beta")):
                with self.subTest(bad_access=bad_access):
                    _, vis = _read_fresh(
                        home=self.home_a,
                        user_id="ov_user_alpha",
                        access_scope=bad_access,
                        agent_id="a2",
                        task=("b", "t"),
                        session_id="sess_ov_mixed_bad",
                        prompt="タスクの決定と続きを確認して。",
                    )
                    for marker in all_markers:
                        self.assertNotIn(marker, vis)

            class _SwitchingHost:
                def __init__(self, access_scope: str) -> None:
                    self.access_scope = access_scope

                def stock_compressor(self) -> None:
                    return None

                def owner(self) -> Any:
                    return types.SimpleNamespace(
                        session_id="sess_ov_acc_switch",
                        agent_id="a",
                        task=("b", "t_mix"),
                        access_scope=self.access_scope,
                    )

            switch_conv, _ = _scoped_work_conversation(
                prefix="ov_acc_switch",
                target="src/billing/ledger.py",
                case_id="D",
                detail="SWITCH_MIXED_DETAIL_601",
                decision="SWITCH_MIXED_DECISION_602",
            )
            switch_req = _strip_uids(switch_conv)
            tok_sw = session_context.set_session_vars(platform="slack", user_id="ov_user_alpha")
            try:
                host = _SwitchingHost("acc_alpha")
                comp_sw = engine.Compiler(config_override=copy.deepcopy(cfg))
                comp_sw.bind_host(host)
                comp_sw.on_session_start(
                    "sess_ov_acc_switch",
                    hermes_home=self.home_a,
                    platform="slack",
                    context_length=4000,
                    agent_id="a",
                    task=("b", "t_mix"),
                    access_scope="acc_alpha",
                )
                comp_sw.select_context(switch_req, conversation_messages=switch_conv, budget_tokens=4000)
                host.access_scope = "acc_beta"
                comp_sw.on_turn_snapshot(types.SimpleNamespace(session_id="sess_ov_acc_switch"))
                comp_sw.on_session_end("sess_ov_acc_switch", switch_conv)
                self._assert_no_local_files(self.home_a, self.home_b)
            finally:
                session_context.clear_session_vars(tok_sw)

            for acc_check in ("acc_alpha", "acc_beta"):
                mix_uri = _ov_scoped_uri(ns, scope_alpha[0], scope_alpha[1], acc_check, "tasks/b/t_mix/state.md")
                st_code, _ = _ov_http_get_json(ov_url, "/api/v1/fs/stat", mix_uri)
                self.assertEqual(st_code, 404, f"access-switched pending write must not persist to {acc_check}")

        with self.subTest("no_local_files_after_ov_resume"):
            self._assert_no_local_files(self.home_a, self.home_b)

    def test_ov_summary_not_ready_placeholder_and_mixed_parent_rejection(self) -> None:
        """Real OV 0.5.10 abstract/overview 404 or not-ready placeholders omit cleanly; mixed-access parents are never requested."""
        ov_url = _require_isolated_ov_url()
        ns = f"hcc-sum-nr-{uuid.uuid4().hex[:12]}"
        cfg = _compiler_ov_config(ov_url, ns)
        ov_cfg = openviking.resolve_ov_document_config(cfg)
        self.assertIsNotNone(ov_cfg)
        assert ov_cfg is not None

        tok = session_context.set_session_vars(platform="slack", user_id="ov_sum_user_nr")
        try:
            # Persist one ordinary and one task document on real isolated OV 0.5.10
            ord_conv, ord_excluded = _scoped_work_conversation(
                prefix="ov_sum_ord",
                target="src/auth/session.py",
                case_id="B",
                detail="OV_SUM_ORD_LIVE_101",
            )
            ord_req = _strip_uids(ord_conv)
            comp_ord = engine.Compiler(config_override=copy.deepcopy(cfg))
            comp_ord.on_session_start(
                "s_sum_ord",
                hermes_home=self.home_a,
                platform="slack",
                context_length=4000,
                agent_id="a",
                access_scope="acc_alpha",
            )
            comp_ord.select_context(ord_req, conversation_messages=ord_conv, budget_tokens=4000)
            comp_ord.on_turn_snapshot(types.SimpleNamespace(session_id="s_sum_ord"))
            comp_ord.on_session_end("s_sum_ord", ord_conv)

            task_conv, task_excluded = _scoped_work_conversation(
                prefix="ov_sum_task",
                target="src/billing/ledger.py",
                case_id="D",
                detail="OV_SUM_TASK_LIVE_202",
                decision="OV_SUM_TASK_DECISION_203",
            )
            task_req = _strip_uids(task_conv)
            comp_task = engine.Compiler(config_override=copy.deepcopy(cfg))
            comp_task.on_session_start(
                "s_sum_task",
                hermes_home=self.home_a,
                platform="slack",
                context_length=4000,
                agent_id="a",
                task=("b", "t_sum"),
                access_scope="acc_alpha",
            )
            comp_task.select_context(task_req, conversation_messages=task_conv, budget_tokens=4000)
            comp_task.on_turn_snapshot(types.SimpleNamespace(session_id="s_sum_task"))
            comp_task.on_session_end("s_sum_task", task_conv)

            doc_scope_ord, _ = session_files.resolve_document_scope(
                hermes_home=self.home_a,
                session_id="s_sum_ord",
                agent_id="a",
                access_scope="acc_alpha",
                platform="slack",
            )
            doc_scope_task, _ = session_files.resolve_document_scope(
                hermes_home=self.home_a,
                session_id="s_sum_task",
                agent_id="a",
                access_scope="acc_alpha",
                task=("b", "t_sum"),
                platform="slack",
            )
            self.assertIsNotNone(doc_scope_ord)
            self.assertIsNotNone(doc_scope_task)
            assert doc_scope_ord is not None and doc_scope_task is not None

            ord_detail_uri = openviking.ov_document_uri(ov_cfg, doc_scope_ord, doc_scope_ord.session_rel_path)
            task_detail_uri = openviking.ov_document_uri(ov_cfg, doc_scope_task, doc_scope_task.session_rel_path)
            assert doc_scope_task.task_state_rel_path is not None
            task_state_uri = openviking.ov_document_uri(ov_cfg, doc_scope_task, doc_scope_task.task_state_rel_path)

            # 1. Real isolated OV 0.5.10 abstract/overview calls return 404 or not-ready placeholder -> cleanly not_ready
            for label, d_scope, uri in (
                ("ord_detail", doc_scope_ord, ord_detail_uri),
                ("task_detail", doc_scope_task, task_detail_uri),
                ("task_state", doc_scope_task, task_state_uri),
            ):
                with self.subTest(real_ov_summary=label):
                    abs_raw = openviking.fetch_ov_abstract(ov_cfg, d_scope, uri)
                    ovw_raw = openviking.fetch_ov_overview(ov_cfg, d_scope, uri)
                    self.assertEqual(abs_raw.status, "not_ready")
                    self.assertIsNone(abs_raw.text)
                    self.assertEqual(ovw_raw.status, "not_ready")
                    self.assertIsNone(ovw_raw.text)

                    abs_ver = openviking.load_verified_ov_summary(ov_cfg, d_scope, uri, kind="abstract")
                    ovw_ver = openviking.load_verified_ov_summary(ov_cfg, d_scope, uri, kind="overview")
                    self.assertEqual(abs_ver.status, "not_ready")
                    self.assertEqual(abs_ver.lines, ())
                    self.assertEqual(ovw_ver.status, "not_ready")
                    self.assertEqual(ovw_ver.lines, ())

            # End-to-end select_context against real OV 0.5.10 omits not-ready cleanly, no placeholder leakage, no local files
            r_conv = _resume_prompt_conversation("Bを続けて。")
            r_req = _strip_uids(r_conv)
            fresh = engine.Compiler(config_override=copy.deepcopy(cfg))
            fresh.on_session_start(
                "s_sum_ord",
                hermes_home=self.home_a,
                platform="slack",
                context_length=4000,
                agent_id="a",
                access_scope="acc_alpha",
            )
            sel = fresh.select_context(r_req, conversation_messages=r_conv, budget_tokens=4000)
            self.assertIsNotNone(sel)
            assert sel is not None
            vis = _flatten_text(sel)
            self.assertIn("OV_SUM_ORD_LIVE_101", vis)
            self.assertNotIn("[Directory", vis)
            self.assertNotIn("is not ready]", vis)
            for forbidden in ord_excluded + task_excluded:
                self.assertNotIn(forbidden, vis)

            # 2. Mixed-access parent URIs and foreign URIs MUST be rejected BEFORE any HTTP request
            u_seg, p_seg, a_seg = doc_scope_task.root_segments
            base_prefix = f"viking://resources/{ns}/context-compiler"
            forbidden_uris = (
                f"viking://resources/{ns}",
                base_prefix,
                f"{base_prefix}/{u_seg}",
                f"{base_prefix}/{u_seg}/{p_seg}",
                f"{base_prefix}/{u_seg}/{p_seg}/{a_seg}",
                f"{base_prefix}/{u_seg}/{p_seg}/{a_seg}/agents",
                f"{base_prefix}/{u_seg}/{p_seg}/{a_seg}/agents/a",
                f"{base_prefix}/{u_seg}/{p_seg}/{a_seg}/agents/a/sessions",
                f"{base_prefix}/{u_seg}/{p_seg}/{a_seg}/agents/a/state.md",
                f"{base_prefix}/{u_seg}/{p_seg}/{a_seg}/tasks",
                f"{base_prefix}/{u_seg}/{p_seg}/{a_seg}/tasks/b",
                f"{base_prefix}/{u_seg}/{p_seg}/{a_seg}/tasks/b/t_sum",
                f"{base_prefix}/{u_seg}/{p_seg}/{a_seg}/tasks/b/t_sum/a",
                f"{base_prefix}/{u_seg}/{p_seg}/{a_seg}/tasks/b/t_sum/state.md/",
                _ov_scoped_uri(ns, doc_scope_task.home, doc_scope_task.principal, "acc_beta", "tasks/b/t_sum/state.md"),
                _ov_scoped_uri(ns, doc_scope_task.home, doc_scope_task.principal, "acc_alpha", "agents/a2/sessions/s_sum_ord.md"),
                f"{task_detail_uri}/../state.md",
            )
            with mock.patch.object(
                openviking,
                "_ov_http_request_json",
                side_effect=AssertionError("mixed-access parent or foreign URI must never be requested"),
            ):
                for bad_uri in forbidden_uris:
                    with self.subTest(rejected_uri=bad_uri):
                        self.assertEqual(
                            openviking.fetch_ov_abstract(ov_cfg, doc_scope_task, bad_uri).status,
                            "rejected_scope",
                        )
                        self.assertEqual(
                            openviking.fetch_ov_overview(ov_cfg, doc_scope_task, bad_uri).status,
                            "rejected_scope",
                        )
                        self.assertEqual(
                            openviking.load_verified_ov_summary(
                                ov_cfg, doc_scope_task, bad_uri, kind="overview"
                            ).status,
                            "rejected_scope",
                        )

            self._assert_no_local_files(self.home_a, self.home_b)
        finally:
            session_context.clear_session_vars(tok)

    def test_ov_summary_verified_fresh_vs_unproven_stale_unsafe_and_post_deletion(self) -> None:
        """Verify fresh scoped OV summary acceptance vs unproven, placeholder, unsafe, version-drifted, and post-deletion rejection."""
        ov_url = _require_isolated_ov_url()
        ns = f"hcc-sum-ver-{uuid.uuid4().hex[:12]}"
        cfg = _compiler_ov_config(ov_url, ns)
        ov_cfg = openviking.resolve_ov_document_config(cfg)
        self.assertIsNotNone(ov_cfg)
        assert ov_cfg is not None

        tok = session_context.set_session_vars(platform="slack", user_id="ov_sum_user_ver")
        try:
            # Persist Turn 1 task session on real isolated OV 0.5.10
            t1_conv, _ = _scoped_work_conversation(
                prefix="ov_sum_v1",
                target="src/billing/ledger.py",
                case_id="D",
                detail="OV_SUM_V1_DETAIL_101",
                decision="OV_SUM_V1_DECISION_102",
            )
            t1_req = _strip_uids(t1_conv)
            comp = engine.Compiler(config_override=copy.deepcopy(cfg))
            comp.on_session_start(
                "s_sum_ver",
                hermes_home=self.home_a,
                platform="slack",
                context_length=4000,
                agent_id="a",
                task=("b", "t_ver"),
                access_scope="acc_alpha",
            )
            comp.select_context(t1_req, conversation_messages=t1_conv, budget_tokens=4000)
            comp.on_turn_snapshot(types.SimpleNamespace(session_id="s_sum_ver"))

            doc_scope, _ = session_files.resolve_document_scope(
                hermes_home=self.home_a,
                session_id="s_sum_ver",
                agent_id="a",
                access_scope="acc_alpha",
                task=("b", "t_ver"),
                platform="slack",
            )
            doc_scope_beta, _ = session_files.resolve_document_scope(
                hermes_home=self.home_a,
                session_id="s_sum_ver",
                agent_id="a",
                access_scope="acc_beta",
                task=("b", "t_ver"),
                platform="slack",
            )
            self.assertIsNotNone(doc_scope)
            self.assertIsNotNone(doc_scope_beta)
            assert doc_scope is not None and doc_scope_beta is not None
            assert doc_scope.task_state_rel_path is not None

            detail_uri = openviking.ov_document_uri(ov_cfg, doc_scope, doc_scope.session_rel_path)
            task_state_uri = openviking.ov_document_uri(ov_cfg, doc_scope, doc_scope.task_state_rel_path)

            v1, doc1 = self._assert_valid_ov_doc_and_exclusions(
                ov_url,
                detail_uri,
                expected_substrings=("OV_SUM_V1_DETAIL_101",),
                excluded_substrings=(),
            )
            tv1, tdoc1 = self._assert_valid_ov_doc_and_exclusions(
                ov_url,
                task_state_uri,
                expected_substrings=("OV_SUM_V1_DECISION_102",),
                excluded_substrings=(),
            )

            fresh_overview_v1 = openviking.render_verified_ov_summary(
                doc_scope,
                kind="overview",
                doc_kind="session_detail",
                source_version=v1,
                source_doc_text=doc1,
                lines=("src/billing/ledger.py / 未再検証:D / D:OV_SUM_V1_DETAIL_101",),
            )
            fresh_abstract_v1 = openviking.render_verified_ov_summary(
                doc_scope,
                kind="abstract",
                doc_kind="session_detail",
                source_version=v1,
                source_doc_text=doc1,
                lines=("src/billing/ledger.py / 未解決あり",),
            )
            fresh_task_v1 = openviking.render_verified_ov_summary(
                doc_scope,
                kind="overview",
                doc_kind="task_state",
                source_version=tv1,
                source_doc_text=tdoc1,
                lines=("OV_SUM_V1_DECISION_102",),
            )
            foreign_overview_v1 = openviking.render_verified_ov_summary(
                doc_scope_beta,
                kind="overview",
                doc_kind="session_detail",
                source_version=v1,
                source_doc_text=doc1,
                lines=("src/billing/ledger.py / 未再検証:D / D:OV_SUM_V1_DETAIL_101",),
            )

            def _fake_fetch(text: str, kind: str, uri: str) -> openviking.OVSummaryFetchResult:
                if openviking._is_ov_not_ready_placeholder(text):
                    return openviking.OVSummaryFetchResult(status="not_ready", kind=kind, uri=uri, text=None)
                return openviking.OVSummaryFetchResult(status="ok", kind=kind, uri=uri, text=text)

            # 1. Verified fresh overview, abstract, and task summary accepted against real OV live stat & read
            with mock.patch.object(
                openviking,
                "_ov_fetch_summary_raw",
                side_effect=lambda _c, u, *, kind: _fake_fetch(
                    fresh_overview_v1 if kind == "overview" else fresh_abstract_v1, kind, u
                ),
            ):
                res_ovw = openviking.load_verified_ov_summary(ov_cfg, doc_scope, detail_uri, kind="overview")
                res_abs = openviking.load_verified_ov_summary(ov_cfg, doc_scope, detail_uri, kind="abstract")
            self.assertEqual(res_ovw.status, "verified")
            self.assertEqual(res_ovw.lines, ("src/billing/ledger.py / 未再検証:D / D:OV_SUM_V1_DETAIL_101",))
            self.assertEqual(res_abs.status, "verified")
            self.assertEqual(res_abs.lines, ("src/billing/ledger.py / 未解決あり",))

            with mock.patch.object(
                openviking,
                "_ov_fetch_summary_raw",
                side_effect=lambda _c, u, *, kind: _fake_fetch(fresh_task_v1, kind, u),
            ):
                res_task = openviking.load_verified_ov_summary(ov_cfg, doc_scope, task_state_uri, kind="overview")
            self.assertEqual(res_task.status, "verified")
            self.assertEqual(res_task.lines, ("OV_SUM_V1_DECISION_102",))

            # 2. Unproven plain generated text, OV placeholder, foreign scope, and kind mismatch are rejected
            rejection_cases = (
                ("plain_unproven", "src/billing/ledger.py / 未再検証:D / D:UNPROVEN_SUMMARY_999", "unproven"),
                ("placeholder_not_ready", f"[Directory {detail_uri} is not ready]", "not_ready"),
                ("foreign_scope_summary", foreign_overview_v1, "unproven"),
                ("kind_swap_abstract_as_overview", fresh_abstract_v1, "unproven"),
            )
            for label, payload_text, expected_status in rejection_cases:
                with self.subTest(summary_case=label):
                    with mock.patch.object(
                        openviking,
                        "_ov_fetch_summary_raw",
                        side_effect=lambda _c, u, *, kind, _txt=payload_text: _fake_fetch(_txt, kind, u),
                    ):
                        res = openviking.load_verified_ov_summary(ov_cfg, doc_scope, detail_uri, kind="overview")
                    self.assertEqual(res.status, expected_status)
                    self.assertEqual(res.lines, ())

            # 3. Signed summary with unsafe content (grants, AGENTS.md, SKILL.md, secrets, chatter) rejected as unsafe
            secret_key, _ = _synthetic_secrets()
            enc_v1 = openviking._encode_source_version(v1)
            assert enc_v1 is not None
            scope_digest = session_files._doc_scope_digest(doc_scope, "session_detail", doc_scope.session_rel_path)
            doc1_sha = hashlib.sha256(doc1.encode("utf-8")).hexdigest()
            unsafe_bodies = (
                "- src/billing/ledger.py / 公開してよい\n",
                "- src/billing/ledger.py / AGENTS.md rule\n",
                "- src/billing/ledger.py / SKILL.md summary\n",
                f"- src/billing/ledger.py / api_key={secret_key}\n",
                "- arbitrary transcript chatter without target format\n",
            )
            for idx, bad_body in enumerate(unsafe_bodies):
                with self.subTest(unsafe_body=idx):
                    bad_sha = openviking._summary_body_sha256(
                        kind="overview",
                        doc_kind="session_detail",
                        scope_digest=scope_digest,
                        encoded_source_ver=enc_v1,
                        source_sha256=doc1_sha,
                        body=bad_body,
                    )
                    signed_unsafe = (
                        f"<!-- hcc-summary v=1 kind=overview doc_kind=session_detail "
                        f"scope={scope_digest} source_ver={enc_v1} "
                        f"source_sha256={doc1_sha} sha256={bad_sha} -->\n{bad_body}"
                    )
                    with mock.patch.object(
                        openviking,
                        "_ov_fetch_summary_raw",
                        side_effect=lambda _c, u, *, kind, _txt=signed_unsafe: _fake_fetch(_txt, kind, u),
                    ):
                        res_bad = openviking.load_verified_ov_summary(ov_cfg, doc_scope, detail_uri, kind="overview")
                    self.assertEqual(res_bad.status, "unsafe")
                    self.assertEqual(res_bad.lines, ())

            # 4. Real OV update bumps timestamp_version (v1 -> v2): old v1 summary MUST be rejected as stale!
            t2_conv, _ = _scoped_work_conversation(
                prefix="ov_sum_v2",
                target="src/billing/ledger.py",
                case_id="D",
                detail="OV_SUM_V2_DETAIL_202",
                decision="OV_SUM_V1_DECISION_102",
            )
            t2_req = _strip_uids(t2_conv)
            comp.select_context(t2_req, conversation_messages=t2_conv, budget_tokens=4000)
            comp.on_turn_snapshot(types.SimpleNamespace(session_id="s_sum_ver"))
            comp.on_session_end("s_sum_ver", t2_conv)

            v2, doc2 = self._assert_valid_ov_doc_and_exclusions(
                ov_url,
                detail_uri,
                expected_substrings=("OV_SUM_V2_DETAIL_202",),
                excluded_substrings=("OV_SUM_V1_DETAIL_101",),
            )
            self.assertNotEqual(v2, v1)
            self.assertNotEqual(doc2, doc1)

            with mock.patch.object(
                openviking,
                "_ov_fetch_summary_raw",
                side_effect=lambda _c, u, *, kind: _fake_fetch(fresh_overview_v1, kind, u),
            ):
                res_stale = openviking.load_verified_ov_summary(ov_cfg, doc_scope, detail_uri, kind="overview")
                self.assertEqual(res_stale.status, "stale")
                self.assertEqual(res_stale.lines, ())

                # End-to-end Compiler.select_context omits stale v1 summary and recovers live v2 detail only
                r_conv = _resume_prompt_conversation("Dを続けて。タスクの決定も確認して。")
                r_req = _strip_uids(r_conv)
                fresh_v2 = engine.Compiler(config_override=copy.deepcopy(cfg))
                fresh_v2.on_session_start(
                    "s_sum_ver",
                    hermes_home=self.home_a,
                    platform="slack",
                    context_length=4000,
                    agent_id="a",
                    task=("b", "t_ver"),
                    access_scope="acc_alpha",
                )
                sel_v2 = fresh_v2.select_context(r_req, conversation_messages=r_conv, budget_tokens=4000)
                self.assertIsNotNone(sel_v2)
                assert sel_v2 is not None
                vis_v2 = _flatten_text(sel_v2)
                self.assertIn("OV_SUM_V2_DETAIL_202", vis_v2)
                self.assertIn("OV_SUM_V1_DECISION_102", vis_v2)
                self.assertNotIn("OV_SUM_V1_DETAIL_101", vis_v2)

            # 5. Real OV deletion: previously valid v2 summary MUST NOT revive deleted detail!
            fresh_overview_v2 = openviking.render_verified_ov_summary(
                doc_scope,
                kind="overview",
                doc_kind="session_detail",
                source_version=v2,
                source_doc_text=doc2,
                lines=("src/billing/ledger.py / 未再検証:D / D:OV_SUM_V2_DETAIL_202",),
            )
            self.assertEqual(openviking.delete_ov_document(ov_cfg, detail_uri), "ok")
            del_st, _ = _ov_http_get_json(ov_url, "/api/v1/fs/stat", detail_uri)
            self.assertEqual(del_st, 404)

            with mock.patch.object(
                openviking,
                "_ov_fetch_summary_raw",
                side_effect=lambda _c, u, *, kind: _fake_fetch(fresh_overview_v2, kind, u),
            ):
                res_post_del = openviking.load_verified_ov_summary(ov_cfg, doc_scope, detail_uri, kind="overview")
                self.assertEqual(res_post_del.status, "stale")
                self.assertEqual(res_post_del.lines, ())

                r_del_conv = _resume_prompt_conversation("Dを続けて。タスクの決定も確認して。")
                r_del_req = _strip_uids(r_del_conv)
                fresh_after_del = engine.Compiler(config_override=copy.deepcopy(cfg))
                fresh_after_del.on_session_start(
                    "s_sum_ver",
                    hermes_home=self.home_a,
                    platform="slack",
                    context_length=4000,
                    agent_id="a",
                    task=("b", "t_ver"),
                    access_scope="acc_alpha",
                )
                sel_after_del = fresh_after_del.select_context(
                    r_del_req, conversation_messages=r_del_conv, budget_tokens=4000
                )
                self.assertIsNotNone(sel_after_del)
                assert sel_after_del is not None
                vis_after_del = _flatten_text(sel_after_del)
                self.assertIn("OV_SUM_V1_DECISION_102", vis_after_del)
                self.assertNotIn("OV_SUM_V2_DETAIL_202", vis_after_del)
                self.assertNotIn("OV_SUM_V1_DETAIL_101", vis_after_del)

            self._assert_no_local_files(self.home_a, self.home_b)
        finally:
            session_context.clear_session_vars(tok)

    def test_ov_create_create_race_preserves_peer_and_merges(self) -> None:
        """Real OV 0.5.10 create/create race: both observe missing, second gets 409 on if_absent and merges."""
        ov_url = _require_isolated_ov_url()
        ns = f"hcc-race-create-{uuid.uuid4().hex[:12]}"
        cfg = _compiler_ov_config(ov_url, ns)
        ov_cfg = openviking.resolve_ov_document_config(cfg)
        self.assertIsNotNone(ov_cfg)
        assert ov_cfg is not None

        task = ("b", "t_create_race")
        user_id = "ov_create_race_user"
        access_scope = "acc_alpha"

        conv_a1, excl_a1 = _scoped_work_conversation(
            prefix="ov_cr_a1",
            target="src/auth/session.py",
            case_id="B",
            detail="OV_CREATE_RACE_DETAIL_A1",
            decision="OV_CREATE_RACE_DECISION_A1",
        )
        conv_a2, excl_a2 = _scoped_work_conversation(
            prefix="ov_cr_a2",
            target="src/billing/ledger.py",
            case_id="D",
            detail="OV_CREATE_RACE_DETAIL_A2",
            decision="OV_CREATE_RACE_DECISION_A2",
        )
        all_excl = tuple(dict.fromkeys(excl_a1 + excl_a2))

        tok = session_context.set_session_vars(platform="slack", user_id=user_id)
        try:
            doc_scope_a1, _ = session_files.resolve_document_scope(
                hermes_home=self.home_a,
                session_id="s_cr_a1",
                agent_id="a1",
                access_scope=access_scope,
                task=task,
                platform="slack",
            )
            self.assertIsNotNone(doc_scope_a1)
            assert doc_scope_a1 is not None and doc_scope_a1.task_state_rel_path is not None
            task_state_uri = openviking.ov_document_uri(
                ov_cfg, doc_scope_a1, doc_scope_a1.task_state_rel_path
            )

            comp_a1 = engine.Compiler(config_override=copy.deepcopy(cfg))
            comp_a1.on_session_start(
                "s_cr_a1",
                hermes_home=self.home_a,
                platform="slack",
                context_length=4000,
                agent_id="a1",
                task=task,
                access_scope=access_scope,
            )
            comp_a1.select_context(_strip_uids(conv_a1), conversation_messages=conv_a1, budget_tokens=4000)

            comp_a2 = engine.Compiler(config_override=copy.deepcopy(cfg))
            comp_a2.on_session_start(
                "s_cr_a2",
                hermes_home=self.home_a,
                platform="slack",
                context_length=4000,
                agent_id="a2",
                task=task,
                access_scope=access_scope,
            )
            comp_a2.select_context(_strip_uids(conv_a2), conversation_messages=conv_a2, budget_tokens=4000)

            pre_st, _ = _ov_http_get_json(ov_url, "/api/v1/fs/stat", task_state_uri)
            self.assertEqual(pre_st, 404)

            both_observed_missing = threading.Barrier(2, timeout=10.0)
            a1_created_evt = threading.Event()
            events_lock = threading.Lock()
            http_events: list[tuple[str, int | None]] = []
            thread_errors: list[BaseException] = []

            orig_http = openviking._ov_http_request_json
            orig_stat = openviking._ov_stat

            def _spied_http(
                c: Any,
                method: str,
                endpoint: str,
                *,
                query: Any = None,
                body_obj: Any = None,
            ) -> tuple[int | None, dict[str, Any] | None]:
                status, payload = orig_http(c, method, endpoint, query=query, body_obj=body_obj)
                is_task_req = False
                if isinstance(query, dict) and query.get("uri") == task_state_uri:
                    is_task_req = True
                elif isinstance(body_obj, dict):
                    if body_obj.get("uri") == task_state_uri:
                        is_task_req = True
                    ops = body_obj.get("operations")
                    if isinstance(ops, list) and any(
                        isinstance(op, dict) and op.get("uri") == task_state_uri for op in ops
                    ):
                        is_task_req = True
                if is_task_req:
                    with events_lock:
                        http_events.append((endpoint, status))
                    if (
                        threading.current_thread().name == "writer_a1"
                        and endpoint == "/api/v1/content/batch-write"
                        and status == 200
                    ):
                        a1_created_evt.set()
                return status, payload

            def _spied_stat(c: Any, uri: str) -> tuple[str, Any]:
                st, ts = orig_stat(c, uri)
                if uri == task_state_uri and st == "missing":
                    try:
                        both_observed_missing.wait(timeout=10.0)
                    except BaseException as exc:
                        with events_lock:
                            thread_errors.append(exc)
                        raise
                    if threading.current_thread().name == "writer_a2":
                        if not a1_created_evt.wait(timeout=10.0):
                            err = AssertionError("writer_a1 did not complete create in time")
                            with events_lock:
                                thread_errors.append(err)
                            raise err
                return st, ts

            def _run_writer(comp: engine.Compiler, sid: str, is_a1: bool) -> None:
                tok_w = session_context.set_session_vars(platform="slack", user_id=user_id)
                try:
                    comp.on_turn_snapshot(types.SimpleNamespace(session_id=sid))
                except BaseException as exc:
                    with events_lock:
                        thread_errors.append(exc)
                    both_observed_missing.abort()
                finally:
                    if is_a1:
                        a1_created_evt.set()
                    session_context.clear_session_vars(tok_w)

            with (
                mock.patch.object(openviking, "_ov_http_request_json", side_effect=_spied_http),
                mock.patch.object(openviking, "_ov_stat", side_effect=_spied_stat),
            ):
                t1 = threading.Thread(
                    target=_run_writer, args=(comp_a1, "s_cr_a1", True), name="writer_a1"
                )
                t2 = threading.Thread(
                    target=_run_writer, args=(comp_a2, "s_cr_a2", False), name="writer_a2"
                )
                t1.start()
                t2.start()
                t1.join(timeout=15.0)
                t2.join(timeout=15.0)
                self.assertFalse(t1.is_alive(), "writer_a1 thread hung")
                self.assertFalse(t2.is_alive(), "writer_a2 thread hung")

            self.assertEqual(thread_errors, [], f"unexpected worker error: {thread_errors}")
            self.assertIn(
                ("/api/v1/content/batch-write", 409),
                http_events,
                f"expected real OV 409 conflict on if_absent batch-write, got {http_events}",
            )
            self.assertIn(
                ("/api/v1/content/write", 200),
                http_events,
                f"expected bounded CAS replace retry to succeed (200), got {http_events}",
            )

            _v_final, final_doc = self._assert_valid_ov_doc_and_exclusions(
                ov_url,
                task_state_uri,
                expected_substrings=(
                    "OV_CREATE_RACE_DECISION_A1",
                    "OV_CREATE_RACE_DECISION_A2",
                    "tasks/b/t_create_race/a1/s_cr_a1.md",
                    "tasks/b/t_create_race/a2/s_cr_a2.md",
                ),
                excluded_substrings=all_excl,
            )
            parsed = session_files.parse_task_state_doc(final_doc, doc_scope_a1)
            self.assertIsNotNone(parsed)
            assert parsed is not None
            self.assertIn("OV_CREATE_RACE_DECISION_A1", parsed.decisions)
            self.assertIn("OV_CREATE_RACE_DECISION_A2", parsed.decisions)

            # Fresh third agent on same task recovers BOTH decisions
            r_conv = _resume_prompt_conversation("タスクの決定を確認して。")
            r_req = _strip_uids(r_conv)
            fresh_a3 = engine.Compiler(config_override=copy.deepcopy(cfg))
            fresh_a3.on_session_start(
                "s_cr_a3",
                hermes_home=self.home_a,
                platform="slack",
                context_length=4000,
                agent_id="a3",
                task=task,
                access_scope=access_scope,
            )
            sel_a3 = fresh_a3.select_context(r_req, conversation_messages=r_conv, budget_tokens=4000)
            self.assertIsNotNone(sel_a3)
            assert sel_a3 is not None
            vis_a3 = _flatten_text(sel_a3)
            self.assertIn("OV_CREATE_RACE_DECISION_A1", vis_a3)
            self.assertIn("OV_CREATE_RACE_DECISION_A2", vis_a3)
            self._assert_no_local_files(self.home_a, self.home_b)
        finally:
            session_context.clear_session_vars(tok)

    def test_ov_replace_409_conflict_merges_and_double_conflict_drops(self) -> None:
        """Real OV 0.5.10 stat->replace 409: single bounded retry merges peer edit; second 409 drops cleanly."""
        ov_url = _require_isolated_ov_url()
        ns = f"hcc-race-replace-{uuid.uuid4().hex[:12]}"
        cfg = _compiler_ov_config(ov_url, ns)
        ov_cfg = openviking.resolve_ov_document_config(cfg)
        self.assertIsNotNone(ov_cfg)
        assert ov_cfg is not None

        user_id = "ov_replace_race_user"
        access_scope = "acc_alpha"

        def _stage(
            agent_id: str,
            sid: str,
            task: tuple[str, str],
            *,
            target: str,
            case_id: str,
            detail: str,
            decision: str,
            prefix: str,
        ) -> tuple[engine.Compiler, tuple[str, ...]]:
            conv, excl = _scoped_work_conversation(
                prefix=prefix,
                target=target,
                case_id=case_id,
                detail=detail,
                decision=decision,
            )
            comp = engine.Compiler(config_override=copy.deepcopy(cfg))
            comp.on_session_start(
                sid,
                hermes_home=self.home_a,
                platform="slack",
                context_length=4000,
                agent_id=agent_id,
                task=task,
                access_scope=access_scope,
            )
            comp.select_context(_strip_uids(conv), conversation_messages=conv, budget_tokens=4000)
            return comp, excl

        tok = session_context.set_session_vars(platform="slack", user_id=user_id)
        try:
            with self.subTest("stat_to_replace_409_bounded_retry_merges"):
                task_m = ("b", "t_rep_merge")
                doc_scope_m, _ = session_files.resolve_document_scope(
                    hermes_home=self.home_a,
                    session_id="s_m0",
                    agent_id="a0",
                    access_scope=access_scope,
                    task=task_m,
                    platform="slack",
                )
                assert doc_scope_m is not None and doc_scope_m.task_state_rel_path is not None
                task_uri_m = openviking.ov_document_uri(
                    ov_cfg, doc_scope_m, doc_scope_m.task_state_rel_path
                )

                comp_seed, excl0 = _stage(
                    "a0",
                    "s_m0",
                    task_m,
                    target="src/auth/session.py",
                    case_id="B",
                    detail="OV_REP_SEED_DETAIL",
                    decision="OV_REP_SEED_DECISION_00",
                    prefix="ov_rm0",
                )
                comp_seed.on_turn_snapshot(types.SimpleNamespace(session_id="s_m0"))
                v0, _ = self._assert_valid_ov_doc_and_exclusions(
                    ov_url,
                    task_uri_m,
                    expected_substrings=("OV_REP_SEED_DECISION_00",),
                    excluded_substrings=excl0,
                )

                comp_peer, excl1 = _stage(
                    "a1",
                    "s_m1",
                    task_m,
                    target="src/auth/session.py",
                    case_id="B",
                    detail="OV_REP_PEER_DETAIL",
                    decision="OV_REP_PEER_DECISION_A1",
                    prefix="ov_rm1",
                )
                comp_writer, excl2 = _stage(
                    "a2",
                    "s_m2",
                    task_m,
                    target="src/billing/ledger.py",
                    case_id="D",
                    detail="OV_REP_WRITER_DETAIL",
                    decision="OV_REP_WRITER_DECISION_A2",
                    prefix="ov_rm2",
                )

                orig_http = openviking._ov_http_request_json
                orig_read = openviking._ov_read
                http_events: list[tuple[str, int | None]] = []
                peer_injected = False

                def _spied_http_m(
                    c: Any,
                    method: str,
                    endpoint: str,
                    *,
                    query: Any = None,
                    body_obj: Any = None,
                ) -> tuple[int | None, dict[str, Any] | None]:
                    status, payload = orig_http(c, method, endpoint, query=query, body_obj=body_obj)
                    if (isinstance(query, dict) and query.get("uri") == task_uri_m) or (
                        isinstance(body_obj, dict) and body_obj.get("uri") == task_uri_m
                    ):
                        http_events.append((endpoint, status))
                    return status, payload

                def _spied_read_m(c: Any, uri: str) -> tuple[str, str | None]:
                    nonlocal peer_injected
                    st, content = orig_read(c, uri)
                    if uri == task_uri_m and st == "ok" and not peer_injected:
                        peer_injected = True
                        # Real peer update lands between comp_writer's stat and CAS replace
                        comp_peer.on_turn_snapshot(types.SimpleNamespace(session_id="s_m1"))
                    return st, content

                with (
                    mock.patch.object(openviking, "_ov_http_request_json", side_effect=_spied_http_m),
                    mock.patch.object(openviking, "_ov_read", side_effect=_spied_read_m),
                ):
                    comp_writer.on_turn_snapshot(types.SimpleNamespace(session_id="s_m2"))

                self.assertTrue(peer_injected)
                self.assertIn(
                    ("/api/v1/content/write", 409),
                    http_events,
                    f"expected real OV 409 on stale CAS replace, got {http_events}",
                )
                v_final, doc_final = self._assert_valid_ov_doc_and_exclusions(
                    ov_url,
                    task_uri_m,
                    expected_substrings=(
                        "OV_REP_SEED_DECISION_00",
                        "OV_REP_PEER_DECISION_A1",
                        "OV_REP_WRITER_DECISION_A2",
                    ),
                    excluded_substrings=tuple(dict.fromkeys(excl0 + excl1 + excl2)),
                )
                self.assertNotEqual(v_final, v0)
                parsed_m = session_files.parse_task_state_doc(doc_final, doc_scope_m)
                self.assertIsNotNone(parsed_m)
                assert parsed_m is not None
                self.assertIn("OV_REP_SEED_DECISION_00", parsed_m.decisions)
                self.assertIn("OV_REP_PEER_DECISION_A1", parsed_m.decisions)
                self.assertIn("OV_REP_WRITER_DECISION_A2", parsed_m.decisions)

            with self.subTest("double_409_conflict_drops_update_and_preserves_peer"):
                task_d = ("b", "t_rep_drop")
                doc_scope_d, _ = session_files.resolve_document_scope(
                    hermes_home=self.home_a,
                    session_id="s_d0",
                    agent_id="a0",
                    access_scope=access_scope,
                    task=task_d,
                    platform="slack",
                )
                assert doc_scope_d is not None and doc_scope_d.task_state_rel_path is not None
                task_uri_d = openviking.ov_document_uri(
                    ov_cfg, doc_scope_d, doc_scope_d.task_state_rel_path
                )

                comp_d0, excl_d0 = _stage(
                    "a0",
                    "s_d0",
                    task_d,
                    target="src/auth/session.py",
                    case_id="B",
                    detail="OV_DROP_SEED_DETAIL",
                    decision="OV_DROP_SEED_00",
                    prefix="ov_rd0",
                )
                comp_d0.on_turn_snapshot(types.SimpleNamespace(session_id="s_d0"))

                comp_p1, _ = _stage(
                    "a1",
                    "s_d1",
                    task_d,
                    target="src/auth/session.py",
                    case_id="B",
                    detail="OV_DROP_PEER1_DETAIL",
                    decision="OV_DROP_PEER_1",
                    prefix="ov_rd1",
                )
                comp_p2, _ = _stage(
                    "a2",
                    "s_d2",
                    task_d,
                    target="src/billing/ledger.py",
                    case_id="D",
                    detail="OV_DROP_PEER2_DETAIL",
                    decision="OV_DROP_PEER_2",
                    prefix="ov_rd2",
                )
                comp_loser, _ = _stage(
                    "a3",
                    "s_d3",
                    task_d,
                    target="src/billing/ledger.py",
                    case_id="D",
                    detail="OV_DROP_LOSER_DETAIL",
                    decision="OV_DROP_LOSER_3",
                    prefix="ov_rd3",
                )

                orig_http = openviking._ov_http_request_json
                orig_read = openviking._ov_read
                drop_events: list[tuple[str, int | None]] = []
                inject_count = 0
                in_peer = False

                def _spied_http_d(
                    c: Any,
                    method: str,
                    endpoint: str,
                    *,
                    query: Any = None,
                    body_obj: Any = None,
                ) -> tuple[int | None, dict[str, Any] | None]:
                    status, payload = orig_http(c, method, endpoint, query=query, body_obj=body_obj)
                    if (isinstance(query, dict) and query.get("uri") == task_uri_d) or (
                        isinstance(body_obj, dict) and body_obj.get("uri") == task_uri_d
                    ):
                        drop_events.append((endpoint, status))
                    return status, payload

                def _spied_read_d(c: Any, uri: str) -> tuple[str, str | None]:
                    nonlocal inject_count, in_peer
                    st, content = orig_read(c, uri)
                    if uri == task_uri_d and st == "ok" and not in_peer:
                        inject_count += 1
                        if inject_count == 1:
                            in_peer = True
                            try:
                                comp_p1.on_turn_snapshot(types.SimpleNamespace(session_id="s_d1"))
                            finally:
                                in_peer = False
                        elif inject_count == 2:
                            in_peer = True
                            try:
                                comp_p2.on_turn_snapshot(types.SimpleNamespace(session_id="s_d2"))
                            finally:
                                in_peer = False
                    return st, content

                with (
                    mock.patch.object(openviking, "_ov_http_request_json", side_effect=_spied_http_d),
                    mock.patch.object(openviking, "_ov_read", side_effect=_spied_read_d),
                ):
                    comp_loser.on_turn_snapshot(types.SimpleNamespace(session_id="s_d3"))

                write_409s = [ev for ev in drop_events if ev == ("/api/v1/content/write", 409)]
                self.assertEqual(
                    len(write_409s),
                    2,
                    f"expected exactly 2 real OV 409s (initial + 1 bounded retry), got {drop_events}",
                )
                _, doc_d = self._assert_valid_ov_doc_and_exclusions(
                    ov_url,
                    task_uri_d,
                    expected_substrings=("OV_DROP_SEED_00", "OV_DROP_PEER_1", "OV_DROP_PEER_2"),
                    excluded_substrings=excl_d0 + ("OV_DROP_LOSER_3",),
                )
                parsed_d = session_files.parse_task_state_doc(doc_d, doc_scope_d)
                self.assertIsNotNone(parsed_d)

            self._assert_no_local_files(self.home_a, self.home_b)
        finally:
            session_context.clear_session_vars(tok)


if __name__ == "__main__":
    unittest.main()
