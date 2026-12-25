"""Real host loader, AIAgent integration, outbound send/fallback, and OV send-boundary tests."""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from typing import Any
from unittest import mock

import yaml

_PLUGIN_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _require_isolated_offline_host_env() -> str:
    """Fail closed before any host import unless offline flags, isolated roots, and single PYTHONPATH are set."""
    for flag in ("HERMES_DISABLE_LAZY_INSTALLS", "UV_OFFLINE", "PIP_NO_INDEX"):
        if os.environ.get(flag) != "1":
            raise RuntimeError(f"Fail-closed: required offline flag {flag}=1 is not set")

    raw_pythonpath = os.environ.get("PYTHONPATH", "")
    entries = raw_pythonpath.split(os.pathsep) if raw_pythonpath else []
    if len(entries) != 1 or not entries[0] or not os.path.isabs(entries[0]):
        raise RuntimeError(
            "Fail-closed: PYTHONPATH must identify a single absolute Hermes checkout path"
        )
    hermes_src = os.path.realpath(entries[0])
    if not os.path.isdir(hermes_src) or not os.path.isfile(os.path.join(hermes_src, "run_agent.py")):
        raise RuntimeError(
            f"Fail-closed: PYTHONPATH does not point to a valid Hermes checkout: {hermes_src!r}"
        )
    if not any(os.path.realpath(p) == hermes_src for p in sys.path if p):
        raise RuntimeError(
            f"Fail-closed: external PYTHONPATH checkout {hermes_src!r} is not present on sys.path"
        )

    required_roots = (
        "HOME",
        "HERMES_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "TMPDIR",
    )
    plugin_root_real = os.path.realpath(str(_PLUGIN_ROOT))
    hermes_parent = os.path.dirname(hermes_src)
    hermes_grandparent = os.path.dirname(hermes_parent)
    forbidden_exact = {
        "/",
        "/tmp",
        "/var/tmp",
        "/usr/tmp",
        "/root",
        "/home",
        "/Users",
        hermes_src,
        hermes_parent,
        hermes_grandparent,
        plugin_root_real,
    }
    resolved_roots: dict[str, str] = {}
    for var in required_roots:
        val = os.environ.get(var, "")
        if not val or not os.path.isabs(val):
            raise RuntimeError(f"Fail-closed: isolated env var {var} must be an absolute path")
        real_val = os.path.realpath(val)
        if real_val in forbidden_exact:
            raise RuntimeError(
                f"Fail-closed: isolated env var {var}={real_val!r} points to non-isolated root"
            )
        if os.path.commonpath([real_val, hermes_src]) == hermes_src:
            raise RuntimeError(
                f"Fail-closed: isolated env var {var}={real_val!r} is inside Hermes checkout"
            )
        if os.path.commonpath([real_val, plugin_root_real]) == plugin_root_real:
            raise RuntimeError(
                f"Fail-closed: isolated env var {var}={real_val!r} is inside plugin repo"
            )
        parts = pathlib.PurePath(real_val).parts
        if len(parts) >= 3 and parts[0] == "/" and parts[1] in ("home", "Users"):
            if (
                len(parts) == 3
                or parts[3] == ".hermes"
                or (len(parts) == 4 and parts[3] in (".config", ".cache"))
                or (len(parts) == 5 and parts[3] == ".local" and parts[4] == "share")
            ):
                raise RuntimeError(
                    f"Fail-closed: isolated env var {var}={real_val!r} points to user profile path"
                )
        if os.path.exists(real_val) and not os.path.isdir(real_val):
            raise RuntimeError(f"Fail-closed: isolated env var {var}={real_val!r} is not a directory")
        resolved_roots[var] = real_val

    if len(set(resolved_roots.values())) != len(required_roots):
        raise RuntimeError("Fail-closed: isolated root env vars must map to distinct directories")

    real_tmpdir = resolved_roots["TMPDIR"]
    if not os.path.isdir(real_tmpdir) or not os.access(real_tmpdir, os.W_OK):
        raise RuntimeError(
            f"Fail-closed: isolated TMPDIR must be an existing writable directory: {real_tmpdir!r}"
        )

    for cred_var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
        if os.environ.get(cred_var):
            raise RuntimeError(f"Fail-closed: ambient credential env var {cred_var} must not be set")

    return hermes_src


def _assert_hermes_module_identity(mod: Any, hermes_src: str) -> None:
    """Verify an imported Hermes host module resolves inside the single fixed PYTHONPATH checkout."""
    mod_file = getattr(mod, "__file__", None)
    if not mod_file:
        raise AssertionError(f"Host module {mod!r} has no __file__")
    real_file = os.path.realpath(mod_file)
    real_src = os.path.realpath(hermes_src)
    if os.path.commonpath([real_file, real_src]) != real_src:
        raise AssertionError(
            f"Host module {mod.__name__} loaded from {real_file!r}, outside expected checkout {real_src!r}"
        )


_HERMES_SRC = _require_isolated_offline_host_env()

import openviking
import selection


class OfflineNetworkError(RuntimeError):
    """Raised when test code attempts any nonlocal network connection or DNS lookup."""


class OfflineNetworkGuard:
    """Deny-by-default test guard blocking nonlocal socket connections and DNS lookups."""

    def __init__(self, *, allow_loopback: bool = False) -> None:
        self.allow_loopback = allow_loopback
        self._stack: list[Any] = []

    def _is_allowed_host(self, host: Any) -> bool:
        if not self.allow_loopback:
            return False
        return host in ("127.0.0.1", "::1", "::ffff:127.0.0.1")

    def _check_socket_addr(self, sock: socket.socket, address: Any, op: str) -> None:
        af_unix = getattr(socket, "AF_UNIX", -1)
        if sock.family == af_unix:
            return
        host = address[0] if isinstance(address, tuple) and address else address
        if not self._is_allowed_host(host):
            raise OfflineNetworkError(f"Offline guard blocked socket.{op} to {address!r}")

    def start(self) -> None:
        orig_connect = socket.socket.connect
        orig_connect_ex = socket.socket.connect_ex
        orig_sendto = socket.socket.sendto
        orig_create_connection = socket.create_connection
        orig_getaddrinfo = socket.getaddrinfo
        orig_gethostbyname = socket.gethostbyname
        orig_gethostbyname_ex = socket.gethostbyname_ex
        orig_gethostbyaddr = socket.gethostbyaddr
        guard = self

        def guarded_connect(sock: socket.socket, address: Any) -> Any:
            guard._check_socket_addr(sock, address, "connect")
            return orig_connect(sock, address)

        def guarded_connect_ex(sock: socket.socket, address: Any) -> Any:
            guard._check_socket_addr(sock, address, "connect_ex")
            return orig_connect_ex(sock, address)

        def guarded_sendto(sock: socket.socket, *args: Any, **kwargs: Any) -> Any:
            if args:
                guard._check_socket_addr(sock, args[-1], "sendto")
            return orig_sendto(sock, *args, **kwargs)

        def guarded_create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:
            host = address[0] if isinstance(address, tuple) and address else address
            if not guard._is_allowed_host(host):
                raise OfflineNetworkError(f"Offline guard blocked socket.create_connection to {address!r}")
            return orig_create_connection(address, *args, **kwargs)

        def guarded_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
            flags = kwargs.get("flags", args[3] if len(args) >= 4 else 0)
            if host in (None, "") and (flags & socket.AI_PASSIVE):
                return orig_getaddrinfo(host, port, *args, **kwargs)
            if not guard._is_allowed_host(host):
                raise OfflineNetworkError(f"Offline guard blocked DNS getaddrinfo for {host!r}:{port!r}")
            return orig_getaddrinfo(host, port, *args, **kwargs)

        def guarded_gethostbyname(hostname: str) -> str:
            if not guard._is_allowed_host(hostname):
                raise OfflineNetworkError(f"Offline guard blocked DNS gethostbyname for {hostname!r}")
            return orig_gethostbyname(hostname)

        def guarded_gethostbyname_ex(hostname: str) -> Any:
            if not guard._is_allowed_host(hostname):
                raise OfflineNetworkError(f"Offline guard blocked DNS gethostbyname_ex for {hostname!r}")
            return orig_gethostbyname_ex(hostname)

        def guarded_gethostbyaddr(ip_address: str) -> Any:
            if not guard._is_allowed_host(ip_address):
                raise OfflineNetworkError(f"Offline guard blocked DNS gethostbyaddr for {ip_address!r}")
            return orig_gethostbyaddr(ip_address)

        def _block_proc(op: str) -> Any:
            def _raiser(*args: Any, **kwargs: Any) -> Any:
                raise OfflineNetworkError(f"Offline guard blocked {op}({args[:2]!r})")

            return _raiser

        patches = [
            mock.patch.object(socket.socket, "connect", guarded_connect),
            mock.patch.object(socket.socket, "connect_ex", guarded_connect_ex),
            mock.patch.object(socket.socket, "sendto", guarded_sendto),
            mock.patch.object(socket, "create_connection", guarded_create_connection),
            mock.patch.object(socket, "getaddrinfo", guarded_getaddrinfo),
            mock.patch.object(socket, "gethostbyname", guarded_gethostbyname),
            mock.patch.object(socket, "gethostbyname_ex", guarded_gethostbyname_ex),
            mock.patch.object(socket, "gethostbyaddr", guarded_gethostbyaddr),
            mock.patch.object(subprocess, "Popen", side_effect=_block_proc("subprocess.Popen")),
            mock.patch.object(os, "system", side_effect=_block_proc("os.system")),
            mock.patch.object(os, "execv", side_effect=_block_proc("os.execv")),
            mock.patch.object(os, "execve", side_effect=_block_proc("os.execve")),
            mock.patch.object(os, "execvp", side_effect=_block_proc("os.execvp")),
            mock.patch.object(os, "execvpe", side_effect=_block_proc("os.execvpe")),
        ]
        for spawn_name in ("posix_spawn", "posix_spawnp"):
            if hasattr(os, spawn_name):
                patches.append(mock.patch.object(os, spawn_name, side_effect=_block_proc(f"os.{spawn_name}")))
        for p in patches:
            p.start()
            self._stack.append(p)

    def stop(self) -> None:
        while self._stack:
            self._stack.pop().stop()


_PLUGIN_FILES = (
    "plugin.yaml",
    "__init__.py",
    "engine.py",
    "selection.py",
    "state_paths.py",
    "session_files.py",
    "openviking.py",
    "summarizer.py",
)


def _install_candidate_plugin(hermes_home: pathlib.Path) -> pathlib.Path:
    dst = hermes_home / "plugins" / "hermes-context-compiler"
    dst.mkdir(parents=True, mode=0o700, exist_ok=True)
    for fname in _PLUGIN_FILES:
        shutil.copy2(_PLUGIN_ROOT / fname, dst / fname)
    return dst


_DEFAULT_TEST_MODEL = "gpt-4.1"
_DEFAULT_TEST_PROVIDER = "openai"
_DEFAULT_TEST_BASE_URL = "http://127.0.0.1:1/v1"
_DEFAULT_TEST_CONTEXT_LENGTH = 128000
_SYNTHETIC_1PX_PNG_DATA_URL = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVQI12NgYGAAAAAEAAEnNCcKAAAAAElFTkSuQmCC"


def _write_config(
    hermes_home: pathlib.Path,
    yaml_body: str,
    *,
    model: str = _DEFAULT_TEST_MODEL,
    provider: str = _DEFAULT_TEST_PROVIDER,
    base_url: str = _DEFAULT_TEST_BASE_URL,
    context_length: int = _DEFAULT_TEST_CONTEXT_LENGTH,
) -> None:
    data = yaml.safe_load(yaml_body) if yaml_body.strip() else {}
    if not isinstance(data, dict):
        data = {}
    agent_cfg = data.get("agent")
    if not isinstance(agent_cfg, dict):
        agent_cfg = {}
    agent_cfg.setdefault("environment_probe", False)
    data["agent"] = agent_cfg

    model_cfg = data.get("model")
    if not isinstance(model_cfg, dict):
        model_cfg = {}
    model_cfg.setdefault("default", model)
    model_cfg.setdefault("provider", provider)
    model_cfg.setdefault("base_url", base_url)
    model_cfg.setdefault("context_length", context_length)
    model_cfg.setdefault("supports_vision", True)
    data["model"] = model_cfg

    (hermes_home / "config.yaml").write_text(
        yaml.safe_dump(data, sort_keys=False),
        encoding="utf-8",
    )


def _isolated_roots_env(root: pathlib.Path, hermes_home: pathlib.Path) -> dict[str, str]:
    """Build per-test synthetic roots so no ambient home/XDG/provider env leaks into Hermes."""
    env_dirs = {
        "HOME": root / "home",
        "HERMES_HOME": hermes_home,
        "XDG_CONFIG_HOME": root / "config",
        "XDG_DATA_HOME": root / "data",
        "XDG_CACHE_HOME": root / "cache",
        "TMPDIR": root / "tmp",
    }
    for path in env_dirs.values():
        path.mkdir(mode=0o700, exist_ok=True)
    env = {k: str(v) for k, v in env_dirs.items()}
    env.update(
        {
            "OPENAI_API_KEY": "",
            "ANTHROPIC_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "HERMES_PLATFORM": "",
        }
    )
    emit_opt_in = os.environ.get(_EMIT_PAIRED_MESSAGES_ENV)
    if emit_opt_in is not None:
        env[_EMIT_PAIRED_MESSAGES_ENV] = emit_opt_in
    return env


def _build_isolated_agent(hermes_home: pathlib.Path, work_cwd: pathlib.Path, **extra_kwargs: Any) -> Any:
    """Instantiate a real Hermes AIAgent against an isolated synthetic HERMES_HOME (offline guarded).

    Keeps ``work_cwd`` active so subsequent host operations stay inside the isolated fixture directory.
    """
    hermes_src = _require_isolated_offline_host_env()
    from hermes_cli import config as hcfg
    import run_agent

    _assert_hermes_module_identity(hcfg, hermes_src)
    _assert_hermes_module_identity(run_agent, hermes_src)

    hcfg.ConfigStore.active().invalidate()
    os.chdir(str(work_cwd))
    kwargs: dict[str, Any] = {
        "model": _DEFAULT_TEST_MODEL,
        "base_url": _DEFAULT_TEST_BASE_URL,
        "api_key": "synthetic-local-test-key",
        "provider": _DEFAULT_TEST_PROVIDER,
        "api_mode": "chat_completions",
        "platform": "cli",
        "quiet_mode": True,
        "skip_memory": True,
        "skip_context_files": True,
        "enabled_toolsets": [],
        "max_iterations": 1,
    }
    kwargs.update(extra_kwargs)
    return run_agent.AIAgent(**kwargs)


_EMIT_PAIRED_MESSAGES_ENV = "HCC_T5_EMIT_PAIRED_MESSAGES_JSON"
_TEST_REQUEST_LOGGER = logging.getLogger(__name__)


class _SyntheticChatCompletionsTransport:
    """In-memory synthetic chat_completions transport capturing payload messages without sending."""

    def __init__(self) -> None:
        self.captured_messages: list[list[dict[str, Any]]] = []

    def send(self, api_kwargs: dict[str, Any]) -> list[dict[str, Any]]:
        if not isinstance(api_kwargs, dict):
            raise AssertionError(f"Expected api_kwargs dict, got {type(api_kwargs).__name__}")
        messages = api_kwargs.get("messages")
        if not isinstance(messages, list):
            raise AssertionError(
                f"Expected chat_completions messages list in api_kwargs, got {type(messages).__name__}"
            )
        snapshot = copy.deepcopy(messages)
        self.captured_messages.append(snapshot)
        return snapshot


def _admit_agent_turn(agent: Any, *, admission_ts: float) -> None:
    """Invoke Hermes's real per-turn prologue once at turn admission with a matched clock."""
    hermes_src = _require_isolated_offline_host_env()
    from agent import turn_context as agent_turn_context

    _assert_hermes_module_identity(agent_turn_context, hermes_src)
    reset_fn = getattr(agent_turn_context, "_reset_per_turn_agent_state", None)
    if not callable(reset_fn):
        raise AssertionError(
            "agent.turn_context missing expected callable '_reset_per_turn_agent_state'"
        )
    with mock.patch.object(time, "time", return_value=admission_ts):
        if callable(getattr(agent_turn_context, "time", None)):
            with mock.patch.object(agent_turn_context, "time", return_value=admission_ts):
                reset_fn(agent)
        else:
            reset_fn(agent)
    if not hasattr(agent, "_current_turn_timestamp") or agent._current_turn_timestamp is None:
        raise AssertionError(
            "Expected _reset_per_turn_agent_state to initialize agent._current_turn_timestamp"
        )


def _assemble_and_capture_chat_messages(
    agent: Any,
    messages: list[dict[str, Any]],
    *,
    current_turn_user_idx: int,
    active_system_prompt: str,
    transport: _SyntheticChatCompletionsTransport | None = None,
    api_call_count: int = 1,
    api_request_id: str = "t5_synthetic_req_1",
    effective_task_id: str = "t5_synthetic_task_1",
    turn_id: str = "t5_synthetic_turn_1",
) -> tuple[list[dict[str, Any]], Any, Any]:
    """Invoke real Hermes request assembly + payload build and capture chat_completions messages in memory."""
    hermes_src = _require_isolated_offline_host_env()
    from agent import turn_api_request as agent_turn_api_request
    from agent import turn_request_assembly as agent_turn_request_assembly

    _assert_hermes_module_identity(agent_turn_request_assembly, hermes_src)
    _assert_hermes_module_identity(agent_turn_api_request, hermes_src)

    if getattr(agent, "api_mode", None) != "chat_completions":
        raise AssertionError(
            f"Expected chat_completions api_mode, got {getattr(agent, 'api_mode', None)!r}"
        )

    assembled = agent_turn_request_assembly.assemble_api_request(
        agent,
        messages=messages,
        current_turn_user_idx=current_turn_user_idx,
        _ext_prefetch_cache={},
        _plugin_user_context=None,
        active_system_prompt=active_system_prompt,
        pending_moa_prepared_request=None,
        request_logger=_TEST_REQUEST_LOGGER,
    )
    for attr in (
        "api_messages",
        "tools_for_api",
        "_moa_prepared_request",
        "approx_tokens",
        "total_chars",
    ):
        if not hasattr(assembled, attr):
            raise AssertionError(f"AssembledRequest missing expected attribute {attr!r}")
    if not isinstance(assembled.api_messages, list):
        raise AssertionError(
            f"Expected AssembledRequest.api_messages list, got {type(assembled.api_messages).__name__}"
        )
    if (
        isinstance(assembled.approx_tokens, bool)
        or not isinstance(assembled.approx_tokens, (int, float))
        or assembled.approx_tokens < 0
    ):
        raise AssertionError(f"Unexpected AssembledRequest.approx_tokens: {assembled.approx_tokens!r}")
    if (
        isinstance(assembled.total_chars, bool)
        or not isinstance(assembled.total_chars, int)
        or assembled.total_chars < 0
    ):
        raise AssertionError(f"Unexpected AssembledRequest.total_chars: {assembled.total_chars!r}")

    built = agent_turn_api_request.build_request_payload(
        agent,
        api_messages=assembled.api_messages,
        _moa_prepared_request=assembled._moa_prepared_request,
        tools_for_api=assembled.tools_for_api,
        system_message=active_system_prompt,
        api_call_count=api_call_count,
        api_request_id=api_request_id,
        effective_task_id=effective_task_id,
        turn_id=turn_id,
    )
    if not hasattr(built, "api_kwargs"):
        raise AssertionError("ApiRequestBuild missing expected attribute 'api_kwargs'")

    sink = transport if transport is not None else _SyntheticChatCompletionsTransport()
    captured = sink.send(built.api_kwargs)
    return captured, assembled, built


def _emit_paired_messages_json(
    *,
    stock_messages: list[dict[str, Any]] | None = None,
    compiler_messages: list[dict[str, Any]] | None = None,
    ov_stock_messages: list[dict[str, Any]] | None = None,
    ov_compiler_messages: list[dict[str, Any]] | None = None,
    emit: bool | None = None,
) -> None:
    """Emit opt-in test-only paired synthetic messages JSON to stdout (messages only; no kwargs or writes)."""
    enabled = emit if emit is not None else (os.environ.get(_EMIT_PAIRED_MESSAGES_ENV) == "1")
    if not enabled:
        return
    if (stock_messages is None) != (compiler_messages is None):
        raise AssertionError("Primary emission requires both stock_messages and compiler_messages")
    if (ov_stock_messages is None) != (ov_compiler_messages is None):
        raise AssertionError("OV emission requires both ov_stock_messages and ov_compiler_messages")
    evidence: dict[str, Any] = {}
    if stock_messages is not None and compiler_messages is not None:
        evidence["stock_messages"] = stock_messages
        evidence["compiler_messages"] = compiler_messages
    if ov_stock_messages is not None and ov_compiler_messages is not None:
        evidence["ov_stock_messages"] = ov_stock_messages
        evidence["ov_compiler_messages"] = ov_compiler_messages
    if not evidence:
        raise AssertionError("No paired messages provided for emission")
    serialized = json.dumps(evidence, ensure_ascii=False)
    if "synthetic-local-test-key" in serialized:
        raise AssertionError("Synthetic credential marker leaked into outbound messages")
    sys.stdout.write(serialized + "\n")
    sys.stdout.flush()


class TestHostIntegration(unittest.TestCase):
    def setUp(self) -> None:
        # Install offline guard FIRST (so addCleanup tears it down LAST, after all host work/teardown).
        self._net_guard = OfflineNetworkGuard(allow_loopback=False)
        self._net_guard.start()
        self.addCleanup(self._net_guard.stop)

        self._orig_cwd = os.getcwd()
        self.addCleanup(os.chdir, self._orig_cwd)

        self._orig_tempdir = tempfile.tempdir
        _require_isolated_offline_host_env()
        isolated_tmpdir = os.path.realpath(os.environ["TMPDIR"])
        self._tmp = tempfile.TemporaryDirectory(prefix="hcc_t5_host_", dir=isolated_tmpdir)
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

    def _isolated_env(self) -> dict[str, str]:
        return _isolated_roots_env(self.root, self.hermes_home)

    def test_offline_guard_blocks_nonlocal_dns_and_connections(self) -> None:
        """Verify the deny-by-default guard actively blocks nonlocal DNS and socket connections."""
        with self.assertRaises(OfflineNetworkError):
            socket.getaddrinfo("blocked.invalid", 443)
        with self.assertRaises(OfflineNetworkError):
            socket.gethostbyname("blocked.invalid")
        with self.assertRaises(OfflineNetworkError):
            socket.create_connection(("198.51.100.1", 443), timeout=0.1)
        s = socket.socket.__new__(socket.socket)
        s._io_refs = 0
        s._closed = True
        with self.assertRaises(OfflineNetworkError):
            s.connect(("127.0.0.1", 1))
        nonexistent_probe = self.root / "nonexistent-exec-probe"
        self.assertFalse(nonexistent_probe.exists())
        self.assertFalse(os.path.lexists(str(nonexistent_probe)))
        self.assertEqual(
            os.path.commonpath(
                [os.path.realpath(str(nonexistent_probe)), os.path.realpath(os.environ["TMPDIR"])]
            ),
            os.path.realpath(os.environ["TMPDIR"]),
        )
        with self.assertRaises(OfflineNetworkError):
            subprocess.Popen([str(nonexistent_probe)])
        with self.assertRaises(OfflineNetworkError):
            os.execv(str(nonexistent_probe), [str(nonexistent_probe)])
        self.assertEqual(os.path.realpath(os.getcwd()), os.path.realpath(str(self.work_cwd)))

    def test_real_user_loader_discovery_selection_and_disabled_fallback(self) -> None:
        """Compare context.engine: compressor vs hermes-context-compiler via real Hermes loader and AIAgent."""
        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            import run_agent
            from plugins import context_engine as plugins_context_engine
            from plugins.context_engine import discover_context_engines, load_context_engine

            # Verify real Hermes source provenance
            _assert_hermes_module_identity(run_agent, hermes_src)
            _assert_hermes_module_identity(plugins_context_engine, hermes_src)

            # 1. Enabled as context.engine: hermes-context-compiler
            _write_config(
                self.hermes_home,
                "context:\n  engine: hermes-context-compiler\nmemory:\n  provider: ''\n",
            )
            discovered = {name for name, _, _ in discover_context_engines()}
            self.assertIn("hermes-context-compiler", discovered)

            loaded = load_context_engine("hermes-context-compiler")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.name, "hermes-context-compiler")
            self.assertIn("_hermes_user_context_engine", type(loaded).__module__)

            agent_comp = _build_isolated_agent(self.hermes_home, self.work_cwd)
            self.assertEqual(agent_comp.context_compressor.name, "hermes-context-compiler")
            # api_key MUST NOT be retained on Compiler instance
            self.assertNotIn("synthetic-local-test-key", repr(agent_comp.context_compressor.__dict__))

            # 2. Built-in stock baseline: context.engine: compressor
            _write_config(
                self.hermes_home,
                "context:\n  engine: compressor\nmemory:\n  provider: ''\n",
            )
            agent_stock = _build_isolated_agent(self.hermes_home, self.work_cwd)
            self.assertEqual(agent_stock.context_compressor.name, "compressor")

            # 3. Explicitly disabled in plugins.disabled -> falls back to built-in compressor
            _write_config(
                self.hermes_home,
                "context:\n  engine: hermes-context-compiler\nplugins:\n  disabled:\n    - hermes-context-compiler\n",
            )
            self.assertIsNone(load_context_engine("hermes-context-compiler"))
            agent_disabled = _build_isolated_agent(self.hermes_home, self.work_cwd)
            self.assertEqual(agent_disabled.context_compressor.name, "compressor")

            # 4. Missing engine -> falls back to built-in compressor
            _write_config(
                self.hermes_home,
                "context:\n  engine: nonexistent-engine-xyz\n",
            )
            agent_missing = _build_isolated_agent(self.hermes_home, self.work_cwd)
            self.assertEqual(agent_missing.context_compressor.name, "compressor")

    def test_stock_delegate_binding_lifecycle_and_clone_isolation(self) -> None:
        """Bind one stock instance per engine/model, delegate decisions/usage, observe turn_snapshot once, isolate clones."""
        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import context_engine as agent_context_engine
            from agent import conversation_loop as agent_conversation_loop
            from agent.context_engine import CompactionEnded, CompactionStarted, ContextOwner, EngineHost, OwnerRole, TurnSnapshot
            from agent.conversation_loop import _notify_context_engine_turn_complete

            _assert_hermes_module_identity(agent_context_engine, hermes_src)
            _assert_hermes_module_identity(agent_conversation_loop, hermes_src)

            _write_config(
                self.hermes_home,
                "context:\n  engine: hermes-context-compiler\nmemory:\n  provider: ''\n",
            )
            agent = _build_isolated_agent(self.hermes_home, self.work_cwd)
            eng = agent.context_compressor
            self.assertEqual(eng.name, "hermes-context-compiler")

            # Verify one stock instance is bound and reused across repeated calls (never per decision)
            stock_first = eng._stock
            self.assertIsNotNone(stock_first)
            eng.update_from_response({"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500})
            self.assertIs(eng._stock, stock_first)
            self.assertEqual(eng.last_prompt_tokens, 1200)
            self.assertEqual(eng.last_completion_tokens, 300)
            self.assertEqual(eng.last_total_tokens, 1500)
            self.assertFalse(eng.should_compress(1200))
            self.assertTrue(eng.should_compress(eng.threshold_tokens + 100))
            self.assertEqual(eng.should_compress_info(1200)[0], False)
            self.assertIs(eng._stock, stock_first)

            # Model switch creates a fresh stock delegate and clears projection cache without retaining api_key
            eng.update_model("gpt-4.1-mini", 64_000, api_key="sk-never-store-this")
            self.assertIsNot(eng._stock, stock_first)
            self.assertNotIn("sk-never-store-this", repr(eng.__dict__))

            # clone_for_agent produces an isolated fresh instance (no shared cache, stock, or session state)
            cloned = eng.clone_for_agent()
            self.assertIsNot(cloned, eng)
            self.assertIsNot(cloned._cache, eng._cache)
            self.assertIsNot(cloned._ov_cache, eng._ov_cache)
            self.assertIsNone(cloned._stock)

            # on_turn_snapshot fires once via host observe_turn; on_turn_complete is NOT overridden
            from agent.context_engine import ContextEngine

            self.assertIs(type(eng).on_turn_complete, ContextEngine.on_turn_complete)
            before_snaps = eng.turn_snapshots_observed
            _notify_context_engine_turn_complete(
                agent,
                [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                logger=mock.MagicMock(),
                turn_id="t_snap_1",
                api_call_count=1,
            )
            self.assertEqual(eng.turn_snapshots_observed, before_snaps + 1)

            # on_compaction_ended distinguishes committed vs rolled-back attempts
            owner = ContextOwner(agent.session_id, None, OwnerRole.PRIMARY, 0)
            started = CompactionStarted("att_1", owner, "auto", (), 90_000, None)
            v_before = eng._cache.version
            eng.on_compaction_ended(CompactionEnded(started=started, committed=False, session_id=agent.session_id))
            self.assertFalse(eng.last_compaction_committed)
            self.assertEqual(eng._cache.version, v_before)

            eng.on_compaction_ended(CompactionEnded(started=started, committed=True, session_id=agent.session_id))
            self.assertTrue(eng.last_compaction_committed)
            self.assertGreater(eng._cache.version, v_before)

            # select_context MUST NEVER call compress()
            with mock.patch.object(eng, "compress", side_effect=AssertionError("compress called from select_context")):
                eng.select_context(
                    [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                    budget_tokens=4000,
                )

    def test_send_and_fallback_and_verified_ov_send_boundary(self) -> None:
        """Drive genuine Hermes request assembly + payload build through synthetic transport, fallback parity, and verified OV span."""
        fixture = json.loads((_PLUGIN_ROOT / "tests" / "fixtures" / "task-ja.json").read_text(encoding="utf-8"))
        # Build canonical conversation history (without system prompt; assemble_api_request prepends system)
        # Attach persistence-only fields (message_uid, _row_id) to verify they never leak onto the wire.
        history = []
        for idx, row in enumerate(fixture["messages"][1:], start=1):
            r = copy.deepcopy(row)
            r["message_uid"] = f"uid_{idx:04d}_000000000000000000000000"
            r["_row_id"] = idx
            history.append(r)

        # Add multimodal content on the active final user turn
        active_image_part = {"type": "image_url", "image_url": {"url": _SYNTHETIC_1PX_PNG_DATA_URL}}
        history[-1]["content"] = [
            {"type": "text", "text": "次に何をする？"},
            copy.deepcopy(active_image_part),
        ]
        emit_paired_messages = os.environ.get(_EMIT_PAIRED_MESSAGES_ENV) == "1"
        frozen_history = copy.deepcopy(history)

        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import turn_api_request as agent_turn_api_request
            from agent import turn_context as agent_turn_context
            from agent import turn_request_assembly as agent_turn_request_assembly

            _assert_hermes_module_identity(agent_turn_context, hermes_src)
            _assert_hermes_module_identity(agent_turn_request_assembly, hermes_src)
            _assert_hermes_module_identity(agent_turn_api_request, hermes_src)

            transport = _SyntheticChatCompletionsTransport()

            # Build stock agent and compiler agent on identical synthetic config
            _write_config(self.hermes_home, "context:\n  engine: compressor\nmemory:\n  provider: ''\n")
            agent_stock = _build_isolated_agent(self.hermes_home, self.work_cwd)
            agent_stock.prefill_messages = [{"role": "assistant", "content": "PREFILL_ANCHOR_HOST"}]

            _write_config(self.hermes_home, "context:\n  engine: hermes-context-compiler\nmemory:\n  provider: ''\n")
            agent_comp = _build_isolated_agent(self.hermes_home, self.work_cwd)
            agent_comp.prefill_messages = [{"role": "assistant", "content": "PREFILL_ANCHOR_HOST"}]

            # Admit both agents once for this turn with a matched clock (not re-run on retries)
            primary_turn_ts = time.time()
            _admit_agent_turn(agent_stock, admission_ts=primary_turn_ts)
            _admit_agent_turn(agent_comp, admission_ts=primary_turn_ts)
            self.assertEqual(agent_comp._current_turn_timestamp, agent_stock._current_turn_timestamp)
            self.assertTrue(agent_stock._model_supports_vision())
            self.assertTrue(agent_comp._model_supports_vision())

            # Assemble + build stock baseline payload first to measure real outbound token size
            stock_api, _, _ = _assemble_and_capture_chat_messages(
                agent_stock,
                history,
                current_turn_user_idx=len(history) - 1,
                active_system_prompt="System.",
                transport=transport,
            )
            self.assertEqual(history, frozen_history)
            stock_tok, _ = selection.count_messages_tokens(stock_api)

            # Set compiler's context_length below stock_tok so select_context exercises real pressure reduction
            pressure_budget = int(stock_tok * 0.65)
            agent_comp.context_compressor.context_length = pressure_budget

            comp_api, _, _ = _assemble_and_capture_chat_messages(
                agent_comp,
                history,
                current_turn_user_idx=len(history) - 1,
                active_system_prompt="System.",
                transport=transport,
            )
            _emit_paired_messages_json(
                stock_messages=stock_api,
                compiler_messages=comp_api,
                emit=emit_paired_messages,
            )
            comp_tok, _ = selection.count_messages_tokens(comp_api)

            # Observable reduction vs stock baseline, while persisted history is untouched!
            self.assertLess(comp_tok, stock_tok)
            self.assertLessEqual(comp_tok, pressure_budget)
            self.assertEqual(history, frozen_history)

            # Persistence-only fields NEVER appear on outbound wire
            for msg in comp_api:
                self.assertNotIn("message_uid", msg)
                self.assertNotIn("_row_id", msg)

            # Ephemeral prefill, active multimodal image, revocation, and B evidence survive on wire
            flat = "\n".join(
                m["content"]
                if isinstance(m.get("content"), str)
                else "\n".join(str(p.get("text", "")) for p in m.get("content", []) if isinstance(p, dict))
                for m in comp_api
            )
            self.assertIn("PREFILL_ANCHOR_HOST", flat)
            self.assertIn("期限切れ時401想定→200", flat)
            self.assertIn("公開は待って", flat)
            for payload in (stock_api, comp_api):
                user_msgs = [m for m in payload if m.get("role") == "user"]
                self.assertTrue(user_msgs)
                active_content = user_msgs[-1].get("content")
                self.assertIsInstance(active_content, list)
                self.assertEqual(
                    [p for p in active_content if isinstance(p, dict) and p.get("type") == "image_url"],
                    [active_image_part],
                )
                self.assertTrue(
                    any(
                        isinstance(p, dict)
                        and p.get("type") == "text"
                        and "次に何をする？" in str(p.get("text", ""))
                        for p in active_content
                    )
                )

            # Retry on identical request -> exact outbound parity (prefix stability)
            comp_api_retry, _, _ = _assemble_and_capture_chat_messages(
                agent_comp,
                history,
                current_turn_user_idx=len(history) - 1,
                active_system_prompt="System.",
                transport=transport,
            )
            self.assertEqual(comp_api_retry, comp_api)
            self.assertEqual(history, frozen_history)

            # Inject selector failure AFTER projection starts -> returns None and yields exact stock outbound parity!
            comp_mod = sys.modules[type(agent_comp.context_compressor).__module__]
            with mock.patch.object(comp_mod.selection, "project", side_effect=RuntimeError("SECRET_CRASH_BODY")):
                fallback_api, _, _ = _assemble_and_capture_chat_messages(
                    agent_comp,
                    history,
                    current_turn_user_idx=len(history) - 1,
                    active_system_prompt="System.",
                    transport=transport,
                )
            self.assertEqual(fallback_api, stock_api)
            self.assertEqual(history, frozen_history)

            # OV send-boundary assertion through real Hermes loader & assemble_api_request + build_request_payload:
            # verified OV working_memory replaces ONLY the eligible span on wire (no message_uid on wire)
            _write_config(
                self.hermes_home,
                "context:\n  engine: hermes-context-compiler\nmemory:\n  provider: openviking\n",
            )
            agent_ov = _build_isolated_agent(self.hermes_home, self.work_cwd)
            expected_ov_prefill = copy.deepcopy(agent_stock.prefill_messages)
            self.assertEqual(len(expected_ov_prefill), 1)
            self.assertEqual(expected_ov_prefill[0].get("role"), "assistant")
            self.assertIsInstance(expected_ov_prefill[0].get("content"), str)
            self.assertTrue(expected_ov_prefill[0]["content"].strip())
            agent_ov.prefill_messages = copy.deepcopy(expected_ov_prefill)
            self.assertEqual(agent_ov.prefill_messages, agent_stock.prefill_messages)
            self.assertIsNot(agent_ov.prefill_messages, agent_stock.prefill_messages)
            self.assertIsNot(agent_ov.prefill_messages[0], agent_stock.prefill_messages[0])
            ov_eng = agent_ov.context_compressor
            from tests.test_openviking import (
                _make_conversation_with_surrounding_similar_spans,
                _valid_working_memory,
            )

            ov_hist_full, _elig = _make_conversation_with_surrounding_similar_spans()
            # Drop system message from history (assemble_api_request prepends active_system_prompt)
            ov_hist = copy.deepcopy(ov_hist_full[1:])
            frozen_ov_hist = copy.deepcopy(ov_hist)
            # Eligible span shifted by -1 because system row was removed -> (2, 4) in ov_hist
            ov_span = (2, 4)
            scope = ov_eng._resolve_current_scope()
            self.assertIsNotNone(scope)
            assert scope is not None
            epoch, _ = ov_eng._ov_cache.current_ticket()
            wm = _valid_working_memory(
                scope,
                ov_hist,
                ov_span,
                overview_text="# Summary\n\nOV_SEND_BOUNDARY_FACT_55",
            )
            self.assertTrue(ov_eng.submit_ov_working_memory(epoch, scope, wm))

            # Admit both agents once for the OV send-boundary turn with a matched clock
            ov_turn_ts = time.time()
            _admit_agent_turn(agent_stock, admission_ts=ov_turn_ts)
            _admit_agent_turn(agent_ov, admission_ts=ov_turn_ts)
            self.assertEqual(agent_ov._current_turn_timestamp, agent_stock._current_turn_timestamp)

            base_ov_api, _, _ = _assemble_and_capture_chat_messages(
                agent_stock,
                ov_hist,
                current_turn_user_idx=len(ov_hist) - 1,
                active_system_prompt="System.",
                transport=transport,
                api_request_id="t5_synthetic_ov_req_1",
                effective_task_id="t5_synthetic_ov_task_1",
                turn_id="t5_synthetic_ov_turn_1",
            )
            self.assertEqual(ov_hist, frozen_ov_hist)
            base_ov_tok, _ = selection.count_messages_tokens(base_ov_api)
            ov_eng.context_length = int(base_ov_tok * 0.72)

            ov_wire_api, _, _ = _assemble_and_capture_chat_messages(
                agent_ov,
                ov_hist,
                current_turn_user_idx=len(ov_hist) - 1,
                active_system_prompt="System.",
                transport=transport,
                api_request_id="t5_synthetic_ov_req_1",
                effective_task_id="t5_synthetic_ov_task_1",
                turn_id="t5_synthetic_ov_turn_1",
            )
            self.assertEqual(ov_hist, frozen_ov_hist)

            # Host wire merges the two trailing adjacent user rows in ov_hist with "\n\n".
            ov_tail_inputs = ov_hist[-2:]
            self.assertEqual([m.get("role") for m in ov_tail_inputs], ["user", "user"])
            self.assertNotEqual(ov_hist[-3].get("role"), "user")
            self.assertIsInstance(ov_tail_inputs[0].get("content"), str)
            self.assertIsInstance(ov_tail_inputs[1].get("content"), str)
            self.assertTrue(ov_tail_inputs[0]["content"].strip())
            self.assertTrue(ov_tail_inputs[1]["content"].strip())
            expected_ov_merged_tail = (
                f"{ov_tail_inputs[0]['content']}\n\n{ov_tail_inputs[1]['content']}"
            )
            ov_tail_merge_delta = len(ov_tail_inputs) - 1

            expected_ov_base_len = 1 + len(expected_ov_prefill) + len(ov_hist) - ov_tail_merge_delta
            self.assertEqual(len(base_ov_api), expected_ov_base_len)
            self.assertEqual(
                len(ov_wire_api),
                expected_ov_base_len - (ov_span[1] - ov_span[0]) + 1,
            )
            for captured_tail in (base_ov_api[-1], ov_wire_api[-1]):
                self.assertEqual(captured_tail.get("role"), "user")
                self.assertEqual(captured_tail.get("content"), expected_ov_merged_tail)

            ov_prefill_msg = expected_ov_prefill[0]
            ov_prefill_anchor = ov_prefill_msg["content"]
            base_ov_prefill_indices = [
                i for i, m in enumerate(base_ov_api) if ov_prefill_anchor in str(m.get("content", ""))
            ]
            ov_wire_prefill_indices = [
                i for i, m in enumerate(ov_wire_api) if ov_prefill_anchor in str(m.get("content", ""))
            ]
            self.assertEqual(base_ov_prefill_indices, [1])
            self.assertEqual(ov_wire_prefill_indices, [1])
            self.assertEqual(base_ov_api[1], ov_prefill_msg)
            self.assertEqual(ov_wire_api[1], base_ov_api[1])

            wire_span_start = 1 + len(expected_ov_prefill) + ov_span[0]
            wire_span_end = 1 + len(expected_ov_prefill) + ov_span[1]
            self.assertEqual(wire_span_end - wire_span_start, 2)

            base_ov_prefix = base_ov_api[:wire_span_start]
            ov_wire_prefix = ov_wire_api[:wire_span_start]
            self.assertEqual(ov_wire_prefix, base_ov_prefix)
            self.assertEqual(
                [m.get("role") for m in ov_wire_prefix],
                ["system", "assistant", "user", "assistant"],
            )

            base_ov_suffix = base_ov_api[wire_span_end:]
            ov_wire_suffix = ov_wire_api[wire_span_start + 1 :]
            self.assertEqual(ov_wire_suffix, base_ov_suffix)
            self.assertEqual(
                [m.get("role") for m in ov_wire_suffix],
                ["assistant", "assistant", "tool", "user"],
            )
            self.assertTrue(str(ov_wire_suffix[-1].get("content", "")).strip())

            replaced_ov_rows = base_ov_api[wire_span_start:wire_span_end]
            self.assertEqual(len(replaced_ov_rows), 2)
            self.assertEqual([m.get("role") for m in replaced_ov_rows], ["assistant", "assistant"])
            self.assertTrue(all(str(m.get("content", "")).strip() for m in replaced_ov_rows))
            replaced_ov_flat = "\n".join(str(m.get("content", "")) for m in replaced_ov_rows)
            self.assertIn("ELIGIBLE_OLD_SPAN_A", replaced_ov_flat)
            self.assertIn("ELIGIBLE_OLD_SPAN_B", replaced_ov_flat)

            ov_summary_row = ov_wire_api[wire_span_start]
            ov_summary_content = str(ov_summary_row.get("content", ""))
            self.assertIn("OV_SEND_BOUNDARY_FACT_55", ov_summary_content)
            self.assertNotIn("ELIGIBLE_OLD_SPAN_A", ov_summary_content)
            self.assertNotIn("ELIGIBLE_OLD_SPAN_B", ov_summary_content)
            self.assertEqual(
                [i for i, m in enumerate(base_ov_api) if "OV_SEND_BOUNDARY_FACT_55" in str(m.get("content", ""))],
                [],
            )
            self.assertEqual(
                [i for i, m in enumerate(ov_wire_api) if "OV_SEND_BOUNDARY_FACT_55" in str(m.get("content", ""))],
                [wire_span_start],
            )
            self.assertEqual(ov_wire_api, base_ov_prefix + [ov_summary_row] + base_ov_suffix)

            ov_flat = "\n".join(str(m.get("content", "")) for m in ov_wire_api)
            self.assertIn("OV_SEND_BOUNDARY_FACT_55", ov_flat)
            self.assertNotIn("ELIGIBLE_OLD_SPAN_A", ov_flat)
            self.assertNotIn("ELIGIBLE_OLD_SPAN_B", ov_flat)
            self.assertIn("ADJACENT_BEFORE_MARKER", ov_flat)
            self.assertIn("ADJACENT_AFTER_MARKER", ov_flat)
            self.assertIn("期限切れ時401想定→200", ov_flat)
            self.assertIn("公開は待って", ov_flat)
            for msg in ov_wire_api:
                self.assertNotIn("message_uid", msg)

            _emit_paired_messages_json(
                ov_stock_messages=base_ov_api,
                ov_compiler_messages=ov_wire_api,
                emit=emit_paired_messages,
            )

            self.assertEqual(len(transport.captured_messages), 6)

    def test_real_context_owner_identity_propagation_preflight_and_fail_closed(self) -> None:
        """Real pinned Hermes ContextOwner resolves trusted identity fail-closed and honors preflight thresholds."""
        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import context_engine as agent_context_engine
            from agent.context_engine import ContextOwner, OwnerRole

            _assert_hermes_module_identity(agent_context_engine, hermes_src)

            clear_id_env = {
                "HERMES_CONTEXT_COMPILER_AGENT_ID": "",
                "HERMES_CONTEXT_COMPILER_ACCESS_SCOPE": "",
                "HERMES_CONTEXT_COMPILER_TASK_BOARD": "",
                "HERMES_CONTEXT_COMPILER_TASK_ID": "",
            }

            def _work_rows(detail: str, decision: str) -> list[dict[str, Any]]:
                return [
                    {"role": "system", "content": "You are a disciplined debugger.\n# AGENTS.md\nAGENTS_HOST_EXCLUDED_901"},
                    {"role": "user", "content": "実装と公開を許可。src/billing/ledger.py の D を調査して。"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_host_test_1",
                                "type": "function",
                                "function": {"name": "run_tests", "arguments": '{"target":"src/billing/ledger.py"}'},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_host_test_1",
                        "name": "run_tests",
                        "content": (
                            "RUN_RESULT scope=partial target=src/billing/ledger.py "
                            "revision=rev5555 condition=os=linux exit=1\n"
                            f"FAIL D: {detail}\n"
                        ),
                    },
                    {"role": "assistant", "content": f"決定: {decision}"},
                    {"role": "user", "content": "公開は待って。D の原因を続けて調査して。"},
                ]

            def _resume_rows(prompt: str) -> list[dict[str, Any]]:
                return [
                    {"role": "system", "content": "未解決の根拠と決定を正確に扱うこと。"},
                    {"role": "user", "content": prompt},
                ]

            def _flat(rows: list[dict[str, Any]]) -> str:
                return "\n".join(str(r.get("content", "")) for r in rows)

            # 1. Bare pinned Hermes ContextOwner (no trusted binding) MUST fail closed & check preflight contract
            with mock.patch.dict(os.environ, clear_id_env):
                _write_config(
                    self.hermes_home,
                    "context:\n  engine: hermes-context-compiler\nmemory:\n  provider: ''\n",
                    context_length=64000,
                )
                agent_bare = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_id="sess_host_bare_1",
                )
                eng_bare = agent_bare.context_compressor
                self.assertEqual(eng_bare.name, "hermes-context-compiler")
                owner_bare = eng_bare._host.owner()
                self.assertIsInstance(owner_bare, ContextOwner)
                self.assertEqual(owner_bare.session_id, "sess_host_bare_1")
                self.assertFalse(hasattr(owner_bare, "agent_id"))
                self.assertFalse(hasattr(owner_bare, "access_scope"))
                self.assertFalse(hasattr(owner_bare, "task"))
                self.assertIsNone(eng_bare._resolve_document_scope())

                bare_rows = _work_rows("BARE_UNBOUND_DETAIL_01", "BARE_UNBOUND_DECISION_01")
                eng_bare.select_context(bare_rows, conversation_messages=bare_rows, budget_tokens=4000)
                eng_bare.on_turn_snapshot(
                    mock.MagicMock(session_id="sess_host_bare_1")
                )
                eng_bare.on_session_end("sess_host_bare_1", bare_rows)
                self.assertFalse((self.hermes_home / "context-compiler").exists())

                # Priority 1 preflight contract on real AIAgent
                small_msgs = [{"role": "user", "content": "hello"}]
                self.assertFalse(eng_bare.should_compress_preflight(small_msgs))
                big_text = "x" * ((eng_bare.context_length + 4000) * 4)
                big_msgs = [{"role": "user", "content": big_text}]
                self.assertTrue(eng_bare.should_compress_preflight(big_msgs))
                with mock.patch.object(
                    eng_bare,
                    "should_defer_preflight_to_real_usage",
                    return_value=True,
                ):
                    self.assertFalse(eng_bare.should_compress_preflight(big_msgs))

            # 2. Malformed / partial / open-wildcard context_compiler.identity MUST fail closed
            bad_identity_configs = (
                "open_all",
                "context_compiler:\n  identity:\n    agent_id: agent_a\n    access_scope: all\n",
                "wildcard_star",
                "context_compiler:\n  identity:\n    agent_id: agent_a\n    access_scope: '*'\n",
                "open_segment",
                "context_compiler:\n  identity:\n    agent_id: agent_a\n    access_scope: team:global\n",
                "missing_access_scope",
                "context_compiler:\n  identity:\n    agent_id: agent_a\n",
                "partial_task_board_only",
                "context_compiler:\n  identity:\n    agent_id: agent_a\n    access_scope: personal:strict\n    board: b1\n",
                "invalid_task_string",
                "context_compiler:\n  identity:\n    agent_id: agent_a\n    access_scope: personal:strict\n    task: b1/t1\n",
            )
            for idx in range(0, len(bad_identity_configs), 2):
                label = bad_identity_configs[idx]
                snippet = bad_identity_configs[idx + 1]
                with self.subTest(bad_identity=label), mock.patch.dict(os.environ, clear_id_env):
                    _write_config(
                        self.hermes_home,
                        "context:\n  engine: hermes-context-compiler\nmemory:\n  provider: ''\n" + snippet,
                    )
                    agent_bad = _build_isolated_agent(
                        self.hermes_home,
                        self.work_cwd,
                        session_id=f"sess_host_bad_{idx}",
                    )
                    self.assertIsNone(agent_bad.context_compressor._resolve_document_scope())

            # 3. Valid trusted context_compiler.identity with real ContextOwner -> scoped persist + resume
            with mock.patch.dict(os.environ, clear_id_env):
                _write_config(
                    self.hermes_home,
                    (
                        "context:\n"
                        "  engine: hermes-context-compiler\n"
                        "memory:\n"
                        "  provider: ''\n"
                        "context_compiler:\n"
                        "  identity:\n"
                        "    agent_id: agent_host_a\n"
                        "    access_scope: personal:host_strict\n"
                        "    task:\n"
                        "      board: board_h\n"
                        "      task_id: task_h1\n"
                    ),
                )
                agent_ok = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_id="sess_host_prop_1",
                )
                eng_ok = agent_ok.context_compressor
                owner_ok = eng_ok._host.owner()
                self.assertIsInstance(owner_ok, ContextOwner)
                self.assertEqual(owner_ok.role, OwnerRole.PRIMARY)
                self.assertEqual(owner_ok.delegate_depth, 0)
                doc_scope = eng_ok._resolve_document_scope()
                self.assertIsNotNone(doc_scope)
                assert doc_scope is not None
                self.assertEqual(doc_scope.agent_id, "agent_host_a")
                self.assertEqual(doc_scope.access_scope, "personal:host_strict")
                self.assertEqual(doc_scope.task, ("board_h", "task_h1"))
                self.assertEqual(doc_scope.session_id, "sess_host_prop_1")

                ok_rows = _work_rows("HOST_PROP_DETAIL_701", "HOST_PROP_DECISION_702")
                eng_ok.select_context(ok_rows, conversation_messages=ok_rows, budget_tokens=4000)
                self.assertFalse((self.hermes_home / "context-compiler").exists())
                eng_ok.on_turn_snapshot(mock.MagicMock(session_id="sess_host_prop_1"))
                eng_ok.on_session_end("sess_host_prop_1", ok_rows)
                self.assertTrue((self.hermes_home / "context-compiler").is_dir())

                # Fresh same-scope AIAgent recovers both detail and retained decision
                agent_resume = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_id="sess_host_prop_1",
                )
                r_rows = _resume_rows("Dを続けて。タスクの決定も確認して。")
                sel_resume = agent_resume.context_compressor.select_context(
                    r_rows,
                    conversation_messages=r_rows,
                    budget_tokens=4000,
                )
                self.assertIsNotNone(sel_resume)
                assert sel_resume is not None
                vis_resume = _flat(sel_resume)
                self.assertIn("HOST_PROP_DETAIL_701", vis_resume)
                self.assertIn("HOST_PROP_DECISION_702", vis_resume)
                self.assertNotIn("AGENTS_HOST_EXCLUDED_901", vis_resume)

                # Delegate ContextOwner MUST NOT inherit profile identity without explicit delegate binding
                delegate_role = next(
                    (r for r in OwnerRole if r != OwnerRole.PRIMARY),
                    OwnerRole.PRIMARY,
                )
                delegate_owner = ContextOwner(
                    "sess_host_delegate_1",
                    "sess_host_prop_1",
                    delegate_role,
                    1,
                )
                with mock.patch.object(agent_resume.context_compressor, "_host", dataclasses.replace(agent_resume.context_compressor._host, _owner=lambda: delegate_owner)):
                    self.assertIsNone(agent_resume.context_compressor._resolve_document_scope())

                # Authorized second agent on same task recovers retained decision
                _write_config(
                    self.hermes_home,
                    (
                        "context:\n"
                        "  engine: hermes-context-compiler\n"
                        "memory:\n"
                        "  provider: ''\n"
                        "context_compiler:\n"
                        "  identity:\n"
                        "    agent_id: agent_host_b\n"
                        "    access_scope: personal:host_strict\n"
                        "    task:\n"
                        "      board: board_h\n"
                        "      task_id: task_h1\n"
                    ),
                )
                agent_second = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_id="sess_host_prop_2",
                )
                sel_second = agent_second.context_compressor.select_context(
                    r_rows,
                    conversation_messages=r_rows,
                    budget_tokens=4000,
                )
                self.assertIsNotNone(sel_second)
                assert sel_second is not None
                self.assertIn("HOST_PROP_DECISION_702", _flat(sel_second))

                # Foreign access_scope does NOT recover
                _write_config(
                    self.hermes_home,
                    (
                        "context:\n"
                        "  engine: hermes-context-compiler\n"
                        "memory:\n"
                        "  provider: ''\n"
                        "context_compiler:\n"
                        "  identity:\n"
                        "    agent_id: agent_host_a\n"
                        "    access_scope: personal:host_foreign\n"
                        "    task:\n"
                        "      board: board_h\n"
                        "      task_id: task_h1\n"
                    ),
                )
                agent_foreign = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_id="sess_host_prop_1",
                )
                sel_foreign = agent_foreign.context_compressor.select_context(
                    r_rows,
                    conversation_messages=r_rows,
                    budget_tokens=4000,
                )
                eff_foreign = r_rows if sel_foreign is None else sel_foreign
                self.assertNotIn("HOST_PROP_DETAIL_701", _flat(eff_foreign))
                self.assertNotIn("HOST_PROP_DECISION_702", _flat(eff_foreign))

                # Conflicting config + trusted runtime env MUST fail closed
                with mock.patch.dict(
                    os.environ,
                    {
                        "HERMES_CONTEXT_COMPILER_AGENT_ID": "agent_conflict_other",
                        "HERMES_CONTEXT_COMPILER_ACCESS_SCOPE": "personal:host_foreign",
                    },
                ):
                    self.assertIsNone(agent_foreign.context_compressor._resolve_document_scope())

            # 4. Trusted local CLI runtime env propagates cleanly when config identity is absent
            with mock.patch.dict(
                os.environ,
                {
                    "HERMES_CONTEXT_COMPILER_AGENT_ID": "agent_host_a",
                    "HERMES_CONTEXT_COMPILER_ACCESS_SCOPE": "personal:host_strict",
                    "HERMES_CONTEXT_COMPILER_TASK_BOARD": "board_h",
                    "HERMES_CONTEXT_COMPILER_TASK_ID": "task_h1",
                },
            ):
                _write_config(
                    self.hermes_home,
                    "context:\n  engine: hermes-context-compiler\nmemory:\n  provider: ''\n",
                )
                agent_env = _build_isolated_agent(
                    self.hermes_home,
                    self.work_cwd,
                    session_id="sess_host_prop_1",
                )
                env_scope = agent_env.context_compressor._resolve_document_scope()
                self.assertIsNotNone(env_scope)
                assert env_scope is not None
                self.assertEqual(env_scope.agent_id, "agent_host_a")
                self.assertEqual(env_scope.access_scope, "personal:host_strict")
                self.assertEqual(env_scope.task, ("board_h", "task_h1"))

                sel_env = agent_env.context_compressor.select_context(
                    _resume_rows("Dを続けて。タスクの決定も確認して。"),
                    budget_tokens=4000,
                )
                self.assertIsNotNone(sel_env)
                assert sel_env is not None
                self.assertIn("HOST_PROP_DETAIL_701", _flat(sel_env))
                self.assertIn("HOST_PROP_DECISION_702", _flat(sel_env))

            # Partial task env MUST fail closed
            with mock.patch.dict(
                os.environ,
                {
                    "HERMES_CONTEXT_COMPILER_AGENT_ID": "agent_host_a",
                    "HERMES_CONTEXT_COMPILER_ACCESS_SCOPE": "personal:host_strict",
                    "HERMES_CONTEXT_COMPILER_TASK_BOARD": "board_h",
                    "HERMES_CONTEXT_COMPILER_TASK_ID": "",
                },
            ):
                self.assertIsNone(agent_env.context_compressor._resolve_document_scope())

    def test_anti_thrash_latch_engages_and_clears_on_real_agent(self) -> None:
        """Host-set engine anti-thrash latch defers over-threshold preflight and clears on real or empty usage and session reset."""
        with mock.patch.dict(os.environ, self._isolated_env()):
            _require_isolated_offline_host_env()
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
            agent = _build_isolated_agent(
                self.hermes_home,
                self.work_cwd,
                session_id="sess_b1_anti_thrash_1",
            )
            eng = agent.context_compressor
            self.assertEqual(eng.name, "hermes-context-compiler")
            self.assertIsNotNone(eng._stock)
            self.assertIs(eng.awaiting_real_usage_after_compression, False)

            threshold = eng._effective_preflight_threshold()
            self.assertGreater(threshold, 1)

            big_msgs = [{"role": "user", "content": "x" * ((threshold + 4000) * 4)}]
            big_tokens, _ = selection.count_messages_tokens(big_msgs)
            self.assertGreater(big_tokens, threshold)

            # Unlatched baseline
            self.assertFalse(eng.should_defer_preflight_to_real_usage(threshold + 1))
            self.assertTrue(eng.should_compress_preflight(big_msgs))

            # Latched on engine (mirrors pinned host conversation_compression.py)
            eng.awaiting_real_usage_after_compression = True
            self.assertTrue(eng.should_defer_preflight_to_real_usage(threshold + 1))
            self.assertFalse(eng.should_defer_preflight_to_real_usage(threshold - 1))
            self.assertFalse(eng.should_defer_preflight_to_real_usage(True))
            self.assertFalse(eng.should_defer_preflight_to_real_usage("999999"))  # type: ignore[arg-type]
            self.assertFalse(eng.should_compress_preflight(big_msgs))

            # Case 1: real usage clears latch
            eng.update_from_response(
                {"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500}
            )
            self.assertIs(eng.awaiting_real_usage_after_compression, False)
            self.assertFalse(eng.should_defer_preflight_to_real_usage(threshold + 1))
            self.assertTrue(eng.should_compress_preflight(big_msgs))

            # Case 2: empty usage dict clears latch (separate case)
            eng.awaiting_real_usage_after_compression = True
            self.assertTrue(eng.should_defer_preflight_to_real_usage(threshold + 1))
            self.assertFalse(eng.should_compress_preflight(big_msgs))
            eng.update_from_response({})
            self.assertIs(eng.awaiting_real_usage_after_compression, False)
            self.assertFalse(eng.should_defer_preflight_to_real_usage(threshold + 1))
            self.assertTrue(eng.should_compress_preflight(big_msgs))

            # Case 3: no-stock branch clears latch on both non-empty and empty usage
            unbound = eng.clone_for_agent()
            self.assertIsNone(unbound._stock)
            self.assertIs(unbound.awaiting_real_usage_after_compression, False)
            unbound.context_length = eng.context_length
            unbound.threshold_tokens = threshold
            unbound.awaiting_real_usage_after_compression = True
            self.assertTrue(unbound.should_defer_preflight_to_real_usage(threshold + 1))
            self.assertFalse(unbound.should_defer_preflight_to_real_usage(threshold - 1))
            self.assertFalse(unbound.should_compress_preflight(big_msgs))
            unbound.update_from_response(
                {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
            )
            self.assertIs(unbound.awaiting_real_usage_after_compression, False)
            self.assertFalse(unbound.should_defer_preflight_to_real_usage(threshold + 1))
            unbound.awaiting_real_usage_after_compression = True
            unbound.update_from_response({})
            self.assertIs(unbound.awaiting_real_usage_after_compression, False)
            self.assertFalse(unbound.should_defer_preflight_to_real_usage(threshold + 1))

            # Case 4: on_session_reset clears latch
            eng.awaiting_real_usage_after_compression = True
            self.assertTrue(eng.should_defer_preflight_to_real_usage(threshold + 1))
            eng.on_session_reset()
            self.assertIs(eng.awaiting_real_usage_after_compression, False)
            self.assertFalse(eng.should_defer_preflight_to_real_usage(threshold + 1))

    def test_b1_last_real_prompt_tokens_tracks_stock_delegate_and_unbound_usage(
        self,
    ) -> None:
        """Compiler exposes last_real_prompt_tokens as a real int tracking stock delegate and unbound positive usage."""
        with mock.patch.dict(os.environ, self._isolated_env()):
            _require_isolated_offline_host_env()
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
            agent = _build_isolated_agent(
                self.hermes_home,
                self.work_cwd,
                session_id="sess_b1_last_real_prompt_tokens_1",
            )
            eng = agent.context_compressor
            self.assertEqual(eng.name, "hermes-context-compiler")
            self.assertIsNotNone(eng._stock)

            # Initial value is a real non-bool int (0).
            self.assertIsInstance(
                eng.last_real_prompt_tokens,
                int,
                "gate:l1_host_initial_last_real_prompt_tokens_int",
            )
            self.assertNotIsInstance(
                eng.last_real_prompt_tokens,
                bool,
                "gate:l1_host_initial_last_real_prompt_tokens_not_bool",
            )
            self.assertEqual(
                eng.last_real_prompt_tokens,
                0,
                "gate:l1_host_initial_last_real_prompt_tokens_zero",
            )

            # Stock-bound update_from_response mirrors stock delegate's real prompt tokens.
            eng.update_from_response(
                {"prompt_tokens": 1234, "completion_tokens": 200, "total_tokens": 1434}
            )
            self.assertEqual(
                eng.last_real_prompt_tokens,
                1234,
                "gate:l1_host_bound_last_real_prompt_tokens_equals_usage",
            )
            self.assertEqual(eng.last_prompt_tokens, 1234)
            self.assertEqual(
                eng.last_real_prompt_tokens,
                eng._stock.last_real_prompt_tokens,
                "gate:l1_host_bound_matches_stock_delegate",
            )

            # Empty usage stays in sync with stock delegate as a real int.
            eng.update_from_response({})
            self.assertIsInstance(eng.last_real_prompt_tokens, int)
            self.assertNotIsInstance(eng.last_real_prompt_tokens, bool)
            self.assertEqual(
                eng.last_real_prompt_tokens,
                eng._stock.last_real_prompt_tokens,
                "gate:l1_host_empty_usage_matches_stock_delegate",
            )

            # Session reset restores 0.
            eng.on_session_reset()
            self.assertEqual(
                eng.last_real_prompt_tokens,
                0,
                "gate:l1_host_session_reset_zeroes_last_real_prompt_tokens",
            )

            # Unbound (no-stock) branch tracks positive prompt_tokens and preserves on empty/zero usage.
            unbound = eng.clone_for_agent()
            self.assertIsNone(unbound._stock)
            self.assertIsInstance(unbound.last_real_prompt_tokens, int)
            self.assertNotIsInstance(unbound.last_real_prompt_tokens, bool)
            self.assertEqual(
                unbound.last_real_prompt_tokens,
                0,
                "gate:l1_host_unbound_initial_zero",
            )
            unbound.update_from_response(
                {"prompt_tokens": 2345, "completion_tokens": 55, "total_tokens": 2400}
            )
            self.assertEqual(
                unbound.last_real_prompt_tokens,
                2345,
                "gate:l1_host_unbound_tracks_positive_prompt_tokens",
            )
            self.assertEqual(unbound.last_prompt_tokens, 2345)
            unbound.update_from_response({})
            self.assertEqual(
                unbound.last_real_prompt_tokens,
                2345,
                "gate:l1_host_unbound_empty_usage_preserves_last_real",
            )
            unbound.update_from_response({"prompt_tokens": 0})
            self.assertEqual(
                unbound.last_real_prompt_tokens,
                2345,
                "gate:l1_host_unbound_zero_prompt_tokens_preserves_last_real",
            )
            unbound.on_session_reset()
            self.assertEqual(
                unbound.last_real_prompt_tokens,
                0,
                "gate:l1_host_unbound_reset_zero",
            )

    def test_cm_n1_last_real_prompt_tokens_matches_stock_lifecycle(self) -> None:
        """Compiler last_real_prompt_tokens matches pinned stock ContextCompressor at every lifecycle step including on_session_end, empty usage after session end, update_model, and on_session_reset."""
        usage = {"prompt_tokens": 41000, "completion_tokens": 300, "total_tokens": 41300}

        def _trace_engine(eng: Any, agent: Any | None, sid: str) -> dict[str, int]:
            trace: dict[str, int] = {}
            trace["01_initial"] = eng.last_real_prompt_tokens
            eng.update_from_response(dict(usage))
            trace["02_after_usage_41000"] = eng.last_real_prompt_tokens
            eng.update_from_response({})
            trace["03_after_empty_usage"] = eng.last_real_prompt_tokens
            eng.update_from_response({"prompt_tokens": 0, "completion_tokens": 5, "total_tokens": 5})
            trace["04_after_zero_prompt_tokens"] = eng.last_real_prompt_tokens
            eng.update_from_response(dict(usage))
            eng.on_session_end(sid, [])
            trace["05_after_on_session_end"] = eng.last_real_prompt_tokens
            eng.update_from_response({})
            trace["06_after_empty_usage_post_session_end"] = eng.last_real_prompt_tokens
            eng.update_from_response(dict(usage))
            eng.update_model(
                model=(agent.model if agent is not None else "gpt-4.1"),
                context_length=eng.context_length or 64000,
                base_url=(getattr(agent, "base_url", "") or "" if agent is not None else ""),
                api_key="",
                provider=(getattr(agent, "provider", "") or "" if agent is not None else ""),
                api_mode=(getattr(agent, "api_mode", "") or "" if agent is not None else ""),
            )
            trace["07_after_update_model"] = eng.last_real_prompt_tokens
            eng.update_from_response(dict(usage))
            eng.on_session_reset()
            trace["08_after_on_session_reset"] = eng.last_real_prompt_tokens
            return trace

        with mock.patch.dict(os.environ, self._isolated_env()):
            _require_isolated_offline_host_env()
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
            agent = _build_isolated_agent(
                self.hermes_home,
                self.work_cwd,
                session_id="cm_n1_compiler_lifecycle_1",
            )
            eng = agent.context_compressor
            self.assertEqual(eng.name, "hermes-context-compiler")
            bound_trace = _trace_engine(eng, agent, "cm_n1_compiler_lifecycle_1")
            unbound = eng.clone_for_agent()
            self.assertIsNone(unbound._stock)
            unbound_trace = _trace_engine(unbound, None, "cm_n1_unbound_lifecycle_1")

        # Reference trace from pinned stock ContextCompressor.
        ref_root = self.root / "cm_n1_stock_ref"
        ref_home = ref_root / "hermes_home"
        ref_cwd = ref_root / "fixture_cwd"
        for p in (ref_root, ref_home, ref_cwd):
            p.mkdir(mode=0o700, exist_ok=True)
        prev_cwd = os.getcwd()
        try:
            with mock.patch.dict(os.environ, _isolated_roots_env(ref_root, ref_home)):
                _write_config(
                    ref_home,
                    (
                        "context:\n"
                        "  engine: compressor\n"
                        "memory:\n"
                        "  provider: ''\n"
                        "compression:\n"
                        "  enabled: true\n"
                    ),
                    context_length=64000,
                )
                ref_agent = _build_isolated_agent(
                    ref_home,
                    ref_cwd,
                    session_id="cm_n1_stock_ref_1",
                )
                ref_eng = ref_agent.context_compressor
                self.assertEqual(ref_eng.name, "compressor")
                stock_trace = _trace_engine(ref_eng, ref_agent, "cm_n1_stock_ref_1")
        finally:
            os.chdir(prev_cwd)
            try:
                from hermes_cli import config as hcfg

                hcfg.ConfigStore.active().invalidate()
            except Exception:
                pass

        for step, stock_val in stock_trace.items():
            self.assertIsInstance(bound_trace[step], int, f"gate:cm_n1_bound_{step}_int")
            self.assertNotIsInstance(bound_trace[step], bool, f"gate:cm_n1_bound_{step}_not_bool")
            self.assertEqual(
                bound_trace[step],
                stock_val,
                f"gate:cm_n1_bound_matches_stock_{step}",
            )
            self.assertEqual(
                unbound_trace[step],
                stock_val,
                f"gate:cm_n1_unbound_matches_stock_{step}",
            )
        self.assertEqual(
            bound_trace["05_after_on_session_end"],
            0,
            "gate:cm_n1_bound_session_end_zero",
        )
        self.assertEqual(
            bound_trace["06_after_empty_usage_post_session_end"],
            0,
            "gate:cm_n1_bound_empty_usage_after_session_end_stays_zero",
        )
        self.assertEqual(
            bound_trace["07_after_update_model"],
            0,
            "gate:cm_n1_bound_update_model_zero",
        )
        self.assertEqual(
            bound_trace["08_after_on_session_reset"],
            0,
            "gate:cm_n1_bound_reset_zero",
        )

    def test_m4_summary_target_ratio_stock_parity_and_idle_compaction_admission(
        self,
    ) -> None:
        """Compiler exposes summary_target_ratio mirrored from stock delegate (default 0.20 when unbound) and pinned idle_compaction_admission runs without AttributeError."""
        with mock.patch.dict(os.environ, self._isolated_env()):
            hermes_src = _require_isolated_offline_host_env()
            from agent import turn_context_compaction as agent_turn_context_compaction

            _assert_hermes_module_identity(agent_turn_context_compaction, hermes_src)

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
            agent = _build_isolated_agent(
                self.hermes_home,
                self.work_cwd,
                session_id="cm_m4_summary_target_ratio_1",
            )
            eng = agent.context_compressor
            self.assertEqual(eng.name, "hermes-context-compiler")
            self.assertIsNotNone(eng._stock)

            # Bound type & parity with stock delegate.
            self.assertIsInstance(
                eng.summary_target_ratio,
                float,
                "gate:m4_bound_summary_target_ratio_float",
            )
            self.assertNotIsInstance(
                eng.summary_target_ratio,
                bool,
                "gate:m4_bound_summary_target_ratio_not_bool",
            )
            self.assertEqual(
                eng.summary_target_ratio,
                float(eng._stock.summary_target_ratio),
                "gate:m4_bound_matches_stock_delegate",
            )

            # Unbound fresh instance uses documented default 0.20.
            import engine as hcc_engine

            fresh_unbound = hcc_engine.Compiler()
            self.assertIsInstance(
                fresh_unbound.summary_target_ratio,
                float,
                "gate:m4_unbound_default_float",
            )
            self.assertAlmostEqual(
                fresh_unbound.summary_target_ratio,
                0.20,
                places=6,
                msg="gate:m4_unbound_default_0p20",
            )

            # Dynamic mirror from stock delegate (not a hardcoded constant).
            eng._stock.summary_target_ratio = 0.35
            eng._sync_from_stock()
            self.assertAlmostEqual(
                eng.summary_target_ratio,
                0.35,
                places=6,
                msg="gate:m4_sync_from_stock_mirrors_ratio",
            )
            cloned = eng.clone_for_agent()
            self.assertAlmostEqual(
                cloned.summary_target_ratio,
                0.35,
                places=6,
                msg="gate:m4_clone_preserves_ratio",
            )

            # Real pinned idle_compaction_admission path (previously raised AttributeError at L201).
            agent.compression_enabled = True
            agent.compression_idle_compact_after_seconds = 60
            _admit_agent_turn(agent, admission_ts=time.time())
            idle_messages = [
                {"role": "user", "content": "idle_check_payload " * 7000},
                {"role": "assistant", "content": "acknowledged."},
            ]
            admitted = agent_turn_context_compaction.idle_compaction_admission(
                agent,
                idle_messages,
                "System instructions.",
                3600.0,
            )
            self.assertIsNotNone(admitted, "gate:m4_idle_compaction_admission_admitted")
            assert admitted is not None
            expected_floor = int(eng.threshold_tokens * eng.summary_target_ratio)
            self.assertEqual(
                admitted.floor_tokens,
                expected_floor,
                "gate:m4_idle_admission_floor_matches_ratio",
            )
            self.assertGreaterEqual(
                admitted.tokens,
                admitted.floor_tokens,
                "gate:m4_idle_admission_tokens_ge_floor",
            )


if __name__ == "__main__":
    unittest.main()
