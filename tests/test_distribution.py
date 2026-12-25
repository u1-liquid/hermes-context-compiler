"""Offline distribution, packaging, confidentiality, and license-hygiene checks."""

from __future__ import annotations

import ast
import pathlib
import re
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# Build patterns dynamically so this test file never embeds literal local-path or secret strings.
_LOCAL_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unix_home_path", re.compile(r"/" + r"home/[A-Za-z0-9._-]+")),
    ("macos_users_path", re.compile(r"/" + r"Users/[A-Za-z0-9._-]+")),
    ("workspace_path", re.compile(r"/" + r"workspace/[A-Za-z0-9._-]+")),
    ("windows_users_path", re.compile(r"[A-Za-z]:\\" + r"Users\\[A-Za-z0-9._-]+")),
)

_SECRET_CANARY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_like_key", re.compile(r"\bsk" + r"-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b")),
    ("github_pat", re.compile(r"\bghp" + r"_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA" + r"[0-9A-Z]{16}\b")),
    ("pem_private_key", re.compile(r"-----BEGIN " + r"(?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{24,}\b")),
)

_FORBIDDEN_PATH_PARTS = frozenset(
    {
        "evidence",
        "research",
        "raw_captures",
        "raw-captures",
        ".hermes",
        "transcript.jsonl",
        "transcript_full.jsonl",
        "design.md",
        "credentials.json",
        ".env",
        ".env.local",
    }
)

_FORBIDDEN_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx", ".sqlite", ".db"})
_IGNORED_DIRS = frozenset({".git", "__pycache__", ".pytest_cache"})
_BINARY_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".pyc", ".whl"})


def scan_candidate_tree(
    root: pathlib.Path,
    *,
    files: list[pathlib.Path] | None = None,
) -> list[str]:
    """Scan candidate files for local paths, secret canaries, and private/research artifacts."""
    violations: list[str] = []
    targets: list[pathlib.Path]
    if files is not None:
        targets = list(files)
    else:
        targets = []
        for path in sorted(root.rglob("*")):
            rel_parts = path.relative_to(root).parts
            if any(part in _IGNORED_DIRS for part in rel_parts):
                continue
            if path.is_file():
                targets.append(path)

    for path in targets:
        rel = path.relative_to(root)
        rel_str = rel.as_posix()

        for part in rel.parts:
            if part in _FORBIDDEN_PATH_PARTS:
                violations.append(f"forbidden_artifact:{rel_str}")
                break
        if path.suffix.lower() in _FORBIDDEN_SUFFIXES:
            violations.append(f"forbidden_suffix:{rel_str}")
            continue
        if path.suffix.lower() in _BINARY_SUFFIXES:
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            violations.append(f"unreadable_text:{rel_str}")
            continue

        for label, pat in _LOCAL_PATH_PATTERNS:
            if pat.search(text):
                violations.append(f"{label}:{rel_str}")
        for label, pat in _SECRET_CANARY_PATTERNS:
            if pat.search(text):
                violations.append(f"{label}:{rel_str}")

    return violations


def _extract_fenced_blocks(markdown_text: str, lang: str) -> list[str]:
    pattern = re.compile(rf"```{re.escape(lang)}\s*\n(.*?)```", re.DOTALL)
    return [m.group(1) for m in pattern.finditer(markdown_text)]


class TestDistributionReadiness(unittest.TestCase):
    def test_plugin_manifest_and_entrypoint_contract_offline(self) -> None:
        """Verify plugin.yaml and __init__.py satisfy Hermes discovery rules offline without host imports."""
        manifest_path = REPO_ROOT / "plugin.yaml"
        init_path = REPO_ROOT / "__init__.py"
        self.assertTrue(manifest_path.is_file(), "Missing plugin.yaml")
        self.assertTrue(init_path.is_file(), "Missing __init__.py")

        manifest_text = manifest_path.read_text(encoding="utf-8")
        self.assertRegex(manifest_text, r"(?m)^name:\s*hermes-context-compiler\s*$")
        self.assertRegex(manifest_text, r"(?m)^version:\s*[\"']?[0-9]+\.[0-9]+\.[0-9]+[\"']?\s*$")
        self.assertRegex(manifest_text, r"(?m)^description:\s*.+$")

        init_text = init_path.read_text(encoding="utf-8")
        # Hermes scans the first 8192 characters for context engine discovery markers.
        head = init_text[:8192]
        self.assertIn("register_context_engine", head)
        self.assertIn("ContextEngine", head)
        self.assertIn("from .engine import Compiler", init_text)

        tree = ast.parse(init_text, filename=str(init_path))
        func_names = {
            node.name for node in tree.body if isinstance(node, ast.FunctionDef)
        }
        self.assertIn("register", func_names)

    def test_readme_documents_installation_config_rollback_and_honest_limits(self) -> None:
        """Verify portable English README covers install, config, rollback, OV, files, limits, and repro commands."""
        readme_path = REPO_ROOT / "README.md"
        self.assertTrue(readme_path.is_file(), "Missing README.md")
        text = readme_path.read_text(encoding="utf-8")

        # Portable install path using $HERMES_HOME (never hardcoded machine paths)
        self.assertIn("$HERMES_HOME/plugins/hermes-context-compiler", text)

        # YAML config snippets must document both activation and rollback to stock compressor
        yaml_blocks = _extract_fenced_blocks(text, "yaml")
        self.assertGreaterEqual(len(yaml_blocks), 2, "README.md must include activation and rollback YAML examples")
        joined_yaml = "\n".join(yaml_blocks)
        self.assertRegex(joined_yaml, r"context:\s*\n\s+engine:\s*hermes-context-compiler\b")
        self.assertRegex(joined_yaml, r"context:\s*\n\s+engine:\s*compressor\b")
        self.assertIn("plugins:", joined_yaml)
        self.assertIn("disabled:", joined_yaml)

        # Required behavioral and operational disclosures
        required_topics = [
            "OpenViking",
            "memory.provider",
            "$HERMES_HOME/context-compiler/sessions/<session_id>",
            "0700",
            "0600",
            "None",
            "stock_compressor",
            "codex_responses_native",
            "git clone https://github.com/u1-liquid/hermes-context-compiler",
            "tests.test_cleanup.TestOVCleanup",
            "a6a705983d77be85fa50121eb5f7768f4f6c321d",
        ]
        for topic in required_topics:
            self.assertIn(topic, text, f"README.md missing required topic: {topic}")

        # Honest gate & non-guarantee statements
        lower = text.lower()
        self.assertIn("non-guarantees", lower)
        self.assertIn("outage", lower)
        self.assertIn("scripted", lower)
        self.assertIn("open", lower)

        # Must not reference private parent docs or internal evidence paths
        self.assertNotIn("../evidence", text)
        self.assertNotIn("../design.md", text)
        self.assertNotIn("docs/superpowers", text)

    def test_ci_workflow_and_dependabot_config(self) -> None:
        """Verify .github/workflows/tests.yml and .github/dependabot.yml meet pinned, least-privilege CI expectations."""
        workflow_path = REPO_ROOT / ".github" / "workflows" / "tests.yml"
        self.assertTrue(workflow_path.is_file(), "Missing .github/workflows/tests.yml")
        text = workflow_path.read_text(encoding="utf-8")

        self.assertIn("a6a705983d77be85fa50121eb5f7768f4f6c321d", text)
        self.assertIn("persist-credentials: false", text)
        self.assertRegex(text, r"(?m)^permissions:\s*\n\s+contents:\s*read\s*$")
        self.assertIn("plugins validate", text)
        self.assertIn("tests.test_cleanup.TestCleanupLocal", text)

        dependabot_path = REPO_ROOT / ".github" / "dependabot.yml"
        self.assertTrue(dependabot_path.is_file(), "Missing .github/dependabot.yml")

    def test_inventory_scanner_catches_local_paths_secrets_and_private_artifacts(self) -> None:
        """Prove the candidate inventory scanner rejects every forbidden leakage class."""
        with tempfile.TemporaryDirectory(prefix="hcc_dist_scan_") as tmp:
            root = pathlib.Path(tmp)
            (root / "clean.py").write_text("VALUE = 'synthetic_only'\n", encoding="utf-8")
            self.assertEqual(scan_candidate_tree(root), [])

            # 1. Local paths
            (root / "leak_home.py").write_text(
                'P = "' + "/" + "home/alice/.hermes/config.yaml" + '"\n',
                encoding="utf-8",
            )
            (root / "leak_ws.py").write_text(
                'W = "' + "/" + "workspace/alice/project" + '"\n',
                encoding="utf-8",
            )
            # 2. Secret canaries
            (root / "leak_key.txt").write_text(
                "token=" + "sk" + "-live-AbCdEfGhIjKlMnOpQrStUvWxYz\n",
                encoding="utf-8",
            )
            (root / "leak_pem.txt").write_text(
                "-----BEGIN " + "PRIVATE KEY-----\nMIIB\n",
                encoding="utf-8",
            )
            # 3. Private evidence / research / raw captures
            (root / "evidence").mkdir()
            (root / "evidence" / "receipt.json").write_text("{}\n", encoding="utf-8")
            (root / "research").mkdir()
            (root / "research" / "notes.md").write_text("# notes\n", encoding="utf-8")
            (root / "raw_captures").mkdir()
            (root / "raw_captures" / "turn.json").write_text("{}\n", encoding="utf-8")

            found = scan_candidate_tree(root)
            joined = "\n".join(found)
            self.assertIn("unix_home_path:leak_home.py", joined)
            self.assertIn("workspace_path:leak_ws.py", joined)
            self.assertIn("openai_like_key:leak_key.txt", joined)
            self.assertIn("pem_private_key:leak_pem.txt", joined)
            self.assertIn("forbidden_artifact:evidence/receipt.json", joined)
            self.assertIn("forbidden_artifact:research/notes.md", joined)
            self.assertIn("forbidden_artifact:raw_captures/turn.json", joined)

    def test_shipped_packaging_and_offline_deliverables_are_clean(self) -> None:
        """Verify runtime modules, fixtures, README, CI, and distribution tests contain zero leaks."""
        shipped_relpaths = [
            "plugin.yaml",
            "__init__.py",
            "engine.py",
            "selection.py",
            "session_files.py",
            "openviking.py",
            "LICENSE",
            "README.md",
            "requirements-dev.txt",
            ".github/dependabot.yml",
            ".github/workflows/tests.yml",
            "tests/fixtures/task-ja.json",
            "tests/fixtures/reasoning_model_conversation.json",
            "tests/test_selection.py",
            "tests/test_preservation.py",
            "tests/test_distribution.py",
        ]
        target_files = [REPO_ROOT / rel for rel in shipped_relpaths]
        for path in target_files:
            self.assertTrue(path.is_file(), f"Missing expected candidate file: {path.relative_to(REPO_ROOT)}")
        violations = scan_candidate_tree(REPO_ROOT, files=target_files)
        self.assertEqual(violations, [], f"Leakage found in shipped files: {violations}")

    def test_full_candidate_inventory_rejects_local_paths_secrets_and_private_artifacts(self) -> None:
        """Scan the entire candidate tree with zero exemptions so any local path or private leak fails release readiness."""
        violations = scan_candidate_tree(REPO_ROOT)
        self.assertEqual(
            violations,
            [],
            f"Candidate inventory contains distribution blockers: {violations}",
        )

    def test_license_is_mit_and_notices_present(self) -> None:
        """Verify MIT LICENSE and README dependency/integration notices are present."""
        license_path = REPO_ROOT / "LICENSE"
        self.assertTrue(license_path.is_file(), "Missing LICENSE")
        license_text = license_path.read_text(encoding="utf-8")
        self.assertTrue(
            license_text.startswith("MIT License"),
            "LICENSE must start with 'MIT License'",
        )
        self.assertIn("Copyright (c) 2026 u1-liquid", license_text)

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        # Must include dependency / integration notices
        self.assertIn("Python standard library", readme)
        self.assertIn("Hermes", readme)
        self.assertIn("OpenViking", readme)


if __name__ == "__main__":
    unittest.main()
