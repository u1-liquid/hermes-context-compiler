"""Explicit isolation preflight unittest for hermes_cli.venv_sync.prepare_launch.

This module is intentionally named outside default unittest discovery (test*.py)
and must be invoked explicitly under an isolated environment with external strace
syscall injection. It verifies the host-integration safety prerequisite only and is NOT proof
of full bootstrap behavior.
"""

from __future__ import annotations

import errno
import hashlib
import importlib
import os
from pathlib import Path
import socket
import sys
import unittest

REQUIRED_OFFLINE_FLAGS = {
    "HERMES_DISABLE_LAZY_INSTALLS": "1",
    "UV_OFFLINE": "1",
    "PIP_NO_INDEX": "1",
}

REQUIRED_ISOLATED_PATH_VARS = (
    "HOME",
    "HERMES_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
    "TMPDIR",
)

EXECVE_PROBE_NAME = "isolation-preflight-nonexistent-execve-probe"


def _format_errno(err: int | None) -> str:
    if err is None:
        return "NONE"
    name = errno.errorcode.get(err, "UNKNOWN")
    return f"{name}({err})"


def _is_relative_to(path: Path, other: Path) -> bool:
    try:
        path.relative_to(other)
        return True
    except ValueError:
        return False


def _checkpoint(stage: str, **fields: object) -> None:
    formatted = " ".join(f"{key}={value}" for key, value in fields.items())
    print(f"[isolation_preflight] stage={stage} {formatted}", flush=True)


class IsolationPreflightTest(unittest.TestCase):
    """Ordered preflight verifying offline isolation, strace controls, and venv_sync no-op."""

    def test_preflight_controls_and_venv_sync_prepare_launch_noop(self) -> None:
        # 1. Require offline flags and isolated directory environment variables.
        for key, expected in REQUIRED_OFFLINE_FLAGS.items():
            actual = os.environ.get(key)
            self.assertEqual(
                actual,
                expected,
                f"Required offline flag {key} must be {expected!r}",
            )

        isolated_paths: dict[str, Path] = {}
        for key in REQUIRED_ISOLATED_PATH_VARS:
            raw_value = os.environ.get(key)
            self.assertTrue(
                bool(raw_value),
                f"Required isolated environment variable {key} must be set",
            )
            path_value = Path(raw_value)
            self.assertTrue(
                path_value.is_absolute(),
                f"Required isolated environment variable {key} must be an absolute path",
            )
            isolated_paths[key] = path_value

        hermes_home = isolated_paths["HERMES_HOME"]
        home_dir = isolated_paths["HOME"]
        tmpdir = isolated_paths["TMPDIR"]

        self.assertTrue(
            hermes_home.exists() and hermes_home.is_dir(),
            "HERMES_HOME must exist as an isolated directory",
        )
        hermes_home_resolved = hermes_home.resolve()
        cwd_resolved = Path.cwd().resolve()
        home_resolved = home_dir.resolve()
        tmpdir_resolved = tmpdir.resolve()

        self.assertNotEqual(
            hermes_home_resolved,
            cwd_resolved,
            "HERMES_HOME must be distinct from the working directory",
        )
        self.assertFalse(
            _is_relative_to(cwd_resolved, hermes_home_resolved),
            "HERMES_HOME must not be an ancestor of the working directory",
        )
        self.assertNotEqual(
            hermes_home_resolved,
            home_resolved,
            "HERMES_HOME must be distinct from HOME",
        )
        self.assertNotEqual(
            hermes_home_resolved,
            (home_resolved / ".hermes").resolve(),
            "HERMES_HOME must be isolated from HOME/.hermes",
        )
        self.assertNotEqual(
            hermes_home_resolved,
            tmpdir_resolved,
            "HERMES_HOME must be distinct from TMPDIR",
        )

        entries_before = list(hermes_home.iterdir())
        self.assertEqual(
            len(entries_before),
            0,
            "HERMES_HOME must be empty before negative controls and import",
        )

        if tmpdir.exists():
            self.assertTrue(tmpdir.is_dir(), "TMPDIR must be a directory when present")

        # 2. Negative controls under external strace injection.
        # Stop immediately on any discrepancy before importing hermes_cli.venv_sync.

        # 2a. Socket creation (no connection).
        sock: socket.socket | None = None
        socket_errno: int | None = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        except OSError as exc:
            socket_errno = exc.errno
        finally:
            if sock is not None:
                sock.close()
        _checkpoint("control_socket", errno=_format_errno(socket_errno))
        self.assertEqual(
            socket_errno,
            errno.EPERM,
            f"Socket creation control must fail with EPERM, got {_format_errno(socket_errno)}",
        )

        # 2b. execve of a nonexistent absolute path inside TMPDIR.
        execve_probe = tmpdir / EXECVE_PROBE_NAME
        self.assertTrue(
            execve_probe.is_absolute(),
            "execve control probe path must be absolute",
        )
        self.assertFalse(
            execve_probe.exists() or execve_probe.is_symlink(),
            "execve control probe path must not exist",
        )
        execve_errno: int | None = None
        try:
            os.execve(os.fspath(execve_probe), [execve_probe.name], {})
        except OSError as exc:
            execve_errno = exc.errno
        _checkpoint("control_execve", errno=_format_errno(execve_errno))
        self.assertEqual(
            execve_errno,
            errno.EPERM,
            f"execve control must fail with EPERM, got {_format_errno(execve_errno)}",
        )

        # 2c. fork (if unexpectedly succeeds, child exits immediately; parent reaps and fails).
        fork_errno: int | None = None
        fork_pid: int | None = None
        try:
            fork_pid = os.fork()
        except OSError as exc:
            fork_errno = exc.errno

        if fork_pid == 0:
            os._exit(0)

        fork_reaped = False
        if fork_pid is not None and fork_pid > 0:
            try:
                os.waitpid(fork_pid, 0)
            except ChildProcessError:
                pass
            fork_reaped = True

        _checkpoint(
            "control_fork",
            errno=_format_errno(fork_errno),
            unexpected_child_reaped=fork_reaped,
        )
        if fork_reaped:
            self.fail(
                "fork control unexpectedly succeeded; child called os._exit and was reaped"
            )
        self.assertEqual(
            fork_errno,
            errno.EPERM,
            f"fork control must fail with EPERM, got {_format_errno(fork_errno)}",
        )

        self.assertNotIn(
            "hermes_cli.venv_sync",
            sys.modules,
            "hermes_cli.venv_sync must not be pre-imported before controls pass",
        )

        _checkpoint(
            "before_import",
            offline_flags_verified=True,
            hermes_home_empty=True,
            hermes_home_entry_count=len(entries_before),
            socket_errno=_format_errno(socket_errno),
            execve_errno=_format_errno(execve_errno),
            fork_errno=_format_errno(fork_errno),
        )

        # 3. Import ONLY real hermes_cli.venv_sync and call prepare_launch once.
        pid_before = os.getpid()
        executable_before = sys.executable
        executable_resolved_before = Path(sys.executable).resolve()

        venv_sync = importlib.import_module("hermes_cli.venv_sync")
        venv_sync_file_raw = getattr(venv_sync, "__file__", None)
        self.assertIsNotNone(
            venv_sync_file_raw,
            "Imported hermes_cli.venv_sync must have a real __file__ path",
        )
        venv_sync_file = Path(venv_sync_file_raw).resolve()
        self.assertTrue(
            venv_sync_file.is_file()
            and venv_sync_file.name == "venv_sync.py"
            and venv_sync_file.parent.name == "hermes_cli",
            "Imported module must be the real hermes_cli/venv_sync.py file",
        )

        self.assertTrue(
            bool(os.environ.get("PYTHONPATH")),
            "Required environment variable PYTHONPATH must be set",
        )
        self.assertTrue(
            bool(os.environ.get("EXPECTED_SYNC_SHA256")),
            "Required environment variable EXPECTED_SYNC_SHA256 must be set",
        )
        expected_venv_sync_file = (
            Path(os.environ["PYTHONPATH"]).resolve() / "hermes_cli" / "venv_sync.py"
        )
        expected_sync_sha256 = os.environ["EXPECTED_SYNC_SHA256"]
        actual_sync_sha256 = hashlib.sha256(venv_sync_file.read_bytes()).hexdigest()
        source_match = venv_sync_file == expected_venv_sync_file
        _checkpoint(
            "source_identity",
            source_match=source_match,
            sha256_match=(actual_sync_sha256 == expected_sync_sha256),
            sha256=actual_sync_sha256,
        )
        self.assertEqual(
            venv_sync_file,
            expected_venv_sync_file,
            "Imported venv_sync_file must match PYTHONPATH/hermes_cli/venv_sync.py",
        )
        self.assertEqual(
            actual_sync_sha256,
            expected_sync_sha256,
            "Imported venv_sync.py SHA256 must match EXPECTED_SYNC_SHA256",
        )

        install_root = venv_sync_file.parents[1]
        has_git = (install_root / ".git").exists()
        has_pyproject = (install_root / "pyproject.toml").is_file()
        self.assertTrue(
            has_git,
            "Resolved hermes_cli parent root must contain actual .git metadata",
        )
        self.assertTrue(
            has_pyproject,
            "Resolved hermes_cli parent root must contain actual pyproject.toml",
        )
        self.assertFalse(
            _is_relative_to(hermes_home_resolved, install_root),
            "HERMES_HOME must remain outside the resolved install root",
        )

        # Expected early return None for HERMES_DISABLE_LAZY_INSTALLS=1
        # (pinned commit a6a705983d77be85fa50121eb5f7768f4f6c321d, venv_sync.py:686).
        launch_result = venv_sync.prepare_launch(install_root, ["chat"])

        pid_after = os.getpid()
        executable_after = sys.executable
        executable_resolved_after = Path(sys.executable).resolve()
        entries_after = list(hermes_home.iterdir()) if hermes_home.is_dir() else None

        same_pid = pid_after == pid_before
        same_interpreter = (
            executable_after == executable_before
            and executable_resolved_after == executable_resolved_before
        )
        hermes_home_empty_after = entries_after == []

        _checkpoint(
            "after_prepare_launch",
            module="hermes_cli.venv_sync",
            has_git=has_git,
            has_pyproject_toml=has_pyproject,
            prepare_launch_returned_none=(launch_result is None),
            same_pid=same_pid,
            same_interpreter=same_interpreter,
            hermes_home_empty=hermes_home_empty_after,
            hermes_home_entry_count=(
                len(entries_after) if entries_after is not None else "MISSING"
            ),
            scope="t5_safety_preflight_only_not_proof_of_full_bootstrap",
        )

        self.assertIsNone(
            launch_result,
            "prepare_launch must return None when HERMES_DISABLE_LAZY_INSTALLS=1",
        )
        self.assertTrue(same_pid, "Process PID must remain unchanged")
        self.assertTrue(same_interpreter, "Python interpreter must remain unchanged")
        self.assertTrue(
            hermes_home.exists() and hermes_home.is_dir(),
            "HERMES_HOME directory must still exist after prepare_launch",
        )
        self.assertTrue(
            hermes_home_empty_after,
            "HERMES_HOME must remain empty after prepare_launch",
        )


if __name__ == "__main__":
    unittest.main()
