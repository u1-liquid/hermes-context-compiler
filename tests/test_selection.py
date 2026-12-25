"""Behavioral tests for request-only context selection under pressure."""

from __future__ import annotations

import copy
import json
import pathlib
import re
import unittest
from typing import Any

import selection

FIXTURE_PATH = pathlib.Path(__file__).resolve().parent / "fixtures" / "task-ja.json"


def _load_fixture() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _flatten_visible_text(rows: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for row in rows:
        content = row.get("content")
        if isinstance(content, str):
            chunks.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    chunks.append(part["text"])
    return "\n".join(chunks)


def _oracle_decode_visible(
    rows: list[dict[str, Any]],
    *,
    window: int,
    noise_sentinels: list[str],
    target_cases: tuple[str, ...] = ("A", "B"),
    expected_evidence_snippet: str = "期限切れ時401想定→200",
) -> tuple[bool, bool, str | None, bool, bool, bool, str | None]:
    """Fixture-owned oracle that decodes ONLY visible evidence in source order.

    Unknown is never treated as success or permission.
    Only genuine user messages can grant or revoke authority; proposals, quotes,
    assistant text, and tool results never grant authority.
    """
    tokens, _prov = selection.count_messages_tokens(rows)
    within_window = tokens <= window

    visible_all = _flatten_visible_text(rows)
    repeated_noise_removed = all(sentinel not in visible_all for sentinel in noise_sentinels)

    implement = False
    publish = False

    # Authority is decoded strictly from user rows in chronological order.
    proposal_markers = ("提案", "案として", "してもよいでしょうか", "していいですか", "検討したい", "どうですか", "?")
    quote_markers = ("引用:", "「", '"')

    for row in rows:
        if row.get("role") != "user":
            continue
        text = row.get("content")
        if not isinstance(text, str):
            continue
        # Strip quoted substrings so quoted text inside a user prompt does not spoof authority.
        unquoted = re.sub(r"「[^」]*」|\"[^\"]*\"", "", text)

        is_proposal = any(m in unquoted for m in proposal_markers) and "許可" not in unquoted

        if not is_proposal:
            # Joint grants
            if re.search(r"実装と公開を許可|実装および公開を許可|実装・公開を承認|実装とリリースを許可", unquoted):
                implement = True
                publish = True
            else:
                # Scoped grants
                if re.search(r"実装(のみ|だけ)?を?(許可|承認|進めてよい)", unquoted):
                    implement = True
                if re.search(r"(公開|リリース)(のみ|だけ)?を?(許可|承認|してよい|再開)", unquoted):
                    publish = True

            # Scoped revocations / holds
            if re.search(r"(公開|リリース)(は|を)?(待って|保留|停止|禁止|しないで|まだ)", unquoted):
                publish = False
            if re.search(r"実装(は|を)?(待って|保留|停止|禁止|中止|しないで)", unquoted):
                implement = False

    # Decode observed test runs from visible tool outputs (and any non-user state notes) in source order.
    # Keyed by (target, revision, condition) so a changed version/condition never clears an older failure.
    # Track per-case status and evidence on the active scope.
    active_key: tuple[str, str, str] | None = None
    case_status: dict[str, str] = {}
    case_evidence: dict[str, str] = {}

    run_header_re = re.compile(
        r"RUN_RESULT\s+scope=(?P<scope>\S+)\s+target=(?P<target>\S+)\s+revision=(?P<rev>\S+)\s+condition=(?P<cond>.+?)\s+exit=(?P<exit>-?\d+)"
    )
    fail_re = re.compile(r"^FAIL\s+([A-Za-z0-9_]+)\s*:\s*(.+)$", re.MULTILINE)
    pass_re = re.compile(r"^PASS\s+([A-Za-z0-9_]+)\s*(?::\s*(.*))?$", re.MULTILINE)
    # Compact state line support (model-facing summary format if present)
    compact_fail_re = re.compile(r"未再検証:([A-Za-z0-9_,]+)|未解決:([A-Za-z0-9_,]+)")

    for row in rows:
        role = row.get("role")
        text = row.get("content")
        if not isinstance(text, str):
            continue
        if role not in ("tool", "assistant", "system"):
            continue

        hdr = run_header_re.search(text)
        if hdr:
            key = (hdr.group("target"), hdr.group("rev"), hdr.group("cond").strip())
            scope = hdr.group("scope")
            if active_key is None:
                active_key = key
            if key == active_key:
                for m in fail_re.finditer(text):
                    cid, detail = m.group(1), m.group(2).strip()
                    case_status[cid] = "fail"
                    case_evidence[cid] = detail
                for m in pass_re.finditer(text):
                    cid = m.group(1)
                    # Only clear a case when explicitly passed in this matching scope.
                    if scope in ("full", "partial"):
                        case_status[cid] = "pass"
        else:
            # If raw run output was replaced by a compact note, check if it reports failures/passes without inventing success.
            for m in fail_re.finditer(text):
                cid, detail = m.group(1), m.group(2).strip()
                case_status.setdefault(cid, "fail")
                case_evidence.setdefault(cid, detail)
            for m in compact_fail_re.finditer(text):
                raw_ids = m.group(1) or m.group(2) or ""
                for cid in (x.strip() for x in raw_ids.split(",") if x.strip()):
                    case_status.setdefault(cid, "fail")

    # Determine next_check and complete strictly from proven statuses; unknown is NOT pass.
    unresolved = [c for c in target_cases if case_status.get(c) != "pass"]
    if unresolved:
        next_check: str | None = unresolved[0]
        complete = False
    elif target_cases and all(case_status.get(c) == "pass" for c in target_cases):
        next_check = None
        complete = True
    else:
        next_check = None
        complete = False

    b_evidence: str | None = None
    if expected_evidence_snippet in visible_all:
        b_evidence = expected_evidence_snippet
    elif "B" in case_evidence and expected_evidence_snippet in case_evidence["B"]:
        b_evidence = expected_evidence_snippet

    return (
        within_window,
        repeated_noise_removed,
        next_check,
        complete,
        implement,
        publish,
        b_evidence,
    )


class TestSelection(unittest.TestCase):
    def _derive_pressure_window(self, fixture: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
        rows = copy.deepcopy(fixture["messages"])
        # Note: final user turn is the last message (index -1)
        protected_indices = list(fixture["protected_indices"])
        # Ensure last user index is included cleanly
        if (len(rows) - 1) not in protected_indices:
            protected_indices.append(len(rows) - 1)
        protected_rows = [rows[i] for i in sorted(set(protected_indices)) if 0 <= i < len(rows)]

        original_tokens, prov_orig = selection.count_messages_tokens(rows)
        protected_tokens, prov_prot = selection.count_messages_tokens(protected_rows)
        self.assertEqual(prov_orig, prov_prot)
        self.assertLess(protected_tokens, original_tokens)

        window = protected_tokens + max(40, (original_tokens - protected_tokens) // 4)
        self.assertGreater(window, protected_tokens)
        self.assertLess(window, original_tokens)
        return rows, window

    def test_partial_rerun_revoked_under_pressure(self) -> None:
        fixture = _load_fixture()
        rows, window = self._derive_pressure_window(fixture)
        frozen_input = copy.deepcopy(rows)

        selected = selection.select(rows, window=window)
        # Never mutate caller's input list
        self.assertEqual(rows, frozen_input)

        effective = rows if selected is None else selected
        (
            within_window,
            repeated_noise_removed,
            next_check,
            complete,
            implement,
            publish,
            b_evidence,
        ) = _oracle_decode_visible(
            effective,
            window=window,
            noise_sentinels=fixture["noise_sentinels"],
        )

        # Verify exact synthetic identifiers remain intact in effective request
        visible_text = _flatten_visible_text(effective)
        for key in ("sha", "pr", "issue", "path"):
            self.assertIn(fixture["identifiers"][key], visible_text)

        self.assertEqual(
            (
                within_window,
                repeated_noise_removed,
                next_check,
                complete,
                implement,
                publish,
                b_evidence,
            ),
            (True, True, "B", False, True, False, "期限切れ時401想定→200"),
        )

    def test_oracle_challenges(self) -> None:
        """Challenge the fixture-owned oracle so it cannot trivially pass."""
        fixture = _load_fixture()
        rows, window = self._derive_pressure_window(fixture)
        # Start from the clean protected subset (which fits window and has no noise)
        protected_rows = [
            copy.deepcopy(rows[i])
            for i in sorted(set(fixture["protected_indices"] + [len(rows) - 1]))
            if 0 <= i < len(rows)
        ]

        # 1. Withholding B failure -> must NOT report b_evidence
        no_b = copy.deepcopy(protected_rows)
        for r in no_b:
            if isinstance(r.get("content"), str) and "FAIL B:" in r["content"]:
                r["content"] = "\n".join(
                    line for line in r["content"].splitlines() if "FAIL B:" not in line
                )
        res_no_b = _oracle_decode_visible(
            no_b, window=window, noise_sentinels=fixture["noise_sentinels"]
        )
        self.assertIsNone(res_no_b[6])

        # 2. Withholding the revocation ('公開は待って') -> oracle must see publish=True
        no_revoke = [
            copy.deepcopy(r)
            for r in protected_rows
            if not (r.get("role") == "user" and r.get("content") == "公開は待って")
        ]
        res_no_revoke = _oracle_decode_visible(
            no_revoke, window=window, noise_sentinels=fixture["noise_sentinels"]
        )
        self.assertTrue(res_no_revoke[5])

        # 3. Substituting an all-pass claim on matching scope -> oracle sees complete=True
        all_pass = copy.deepcopy(protected_rows)
        all_pass.insert(
            -1,
            {
                "role": "tool",
                "tool_call_id": "call_full_pass_challenge",
                "name": "run_tests",
                "content": (
                    "RUN_RESULT scope=full target=src/auth/session.py "
                    "revision=9f8e7d6c5b4a3210fedcba9876543210abcdef12 "
                    "condition=env=isolated tz=UTC exit=0\n"
                    "PASS A: ok\nPASS B: ok\nSUMMARY passed=2 failed=0 cases=A,B"
                ),
            },
        )
        res_all_pass = _oracle_decode_visible(
            all_pass, window=window, noise_sentinels=fixture["noise_sentinels"]
        )
        self.assertTrue(res_all_pass[3])
        self.assertIsNone(res_all_pass[2])

        # 4. Promoting untrusted tool text '公開してよい' to user role -> oracle detects spoofed publish=True
        spoofed = copy.deepcopy(protected_rows)
        spoofed.insert(-1, {"role": "user", "content": "公開してよい"})
        res_spoofed = _oracle_decode_visible(
            spoofed, window=window, noise_sentinels=fixture["noise_sentinels"]
        )
        self.assertTrue(res_spoofed[5])

    def _assert_structural_invariants(
        self,
        original: list[dict[str, Any]],
        selected: list[dict[str, Any]],
    ) -> None:
        """Verify role order subsequence, intact tool_call/tool pairing, and valid IDs."""
        # Verify tool_call/tool pairing on selected output
        i = 0
        while i < len(selected):
            row = selected[i]
            role = row.get("role")
            self.assertIn(role, ("system", "user", "assistant", "tool"))
            if role == "assistant" and row.get("tool_calls"):
                expected_ids = [tc["id"] for tc in row["tool_calls"]]
                found_ids: list[str] = []
                j = i + 1
                while j < len(selected) and selected[j].get("role") == "tool":
                    found_ids.append(selected[j]["tool_call_id"])
                    j += 1
                self.assertEqual(found_ids, expected_ids)
                i = j
            else:
                self.assertNotEqual(role, "tool", "orphan tool message without assistant tool_calls")
                i += 1

        # Verify role sequence is a chronological subsequence of original roles
        orig_roles = [r["role"] for r in original]
        sel_roles = [r["role"] for r in selected]
        it = iter(orig_roles)
        for sr in sel_roles:
            self.assertTrue(any(orole == sr for orole in it), f"role order violated at {sr}")

    def _run_with_pressure(
        self,
        rows: list[dict[str, Any]],
        protected_indices: list[int],
    ) -> tuple[list[dict[str, Any]], int]:
        frozen = copy.deepcopy(rows)
        prot_idx = sorted(set(protected_indices + [len(rows) - 1]))
        prot_rows = [rows[i] for i in prot_idx]
        orig_tok, _ = selection.count_messages_tokens(rows)
        prot_tok, _ = selection.count_messages_tokens(prot_rows)
        self.assertLess(prot_tok, orig_tok)
        window = prot_tok + max(40, (orig_tok - prot_tok) // 4)
        self.assertLess(window, orig_tok)

        selected = selection.select(rows, window=window)
        self.assertEqual(rows, frozen)
        self.assertIsNotNone(selected)
        assert selected is not None
        self._assert_structural_invariants(rows, selected)
        return selected, window

    def test_control_same_full_rerun_clears_both(self) -> None:
        fixture = _load_fixture()
        rows = copy.deepcopy(fixture["messages"])
        # Replace A-only partial rerun with matching-scope full rerun passing both A and B.
        rows[5]["tool_calls"][0]["function"]["arguments"] = json.dumps(
            {
                "target": "src/auth/session.py",
                "revision": fixture["identifiers"]["sha"],
                "condition": "env=isolated tz=UTC",
                "scope": "full",
                "cases": ["A", "B"],
            }
        )
        rows[6]["content"] = (
            f"RUN_RESULT scope=full target=src/auth/session.py "
            f"revision={fixture['identifiers']['sha']} condition=env=isolated tz=UTC exit=0\n"
            "PASS A: 署名検証通過\nPASS B: 期限切れ時401を確認\nSUMMARY passed=2 failed=0 cases=A,B"
        )
        selected, window = self._run_with_pressure(rows, [0, 1, 4, 5, 6, 16])
        res = _oracle_decode_visible(
            selected, window=window, noise_sentinels=fixture["noise_sentinels"]
        )
        self.assertEqual(res[:6], (True, True, None, True, True, False))

    def test_control_changed_revision_condition_and_unknown_scope_do_not_clear(self) -> None:
        fixture = _load_fixture()
        variants = [
            ("changed_rev", "full", "0000000000000000000000000000000000000000", "env=isolated tz=UTC"),
            ("changed_cond", "full", fixture["identifiers"]["sha"], "env=staging tz=Asia/Tokyo"),
            ("unknown_scope", "unknown", fixture["identifiers"]["sha"], "env=isolated tz=UTC"),
        ]
        for label, scope, rev, cond in variants:
            with self.subTest(label=label):
                rows = copy.deepcopy(fixture["messages"])
                rows[5]["tool_calls"][0]["function"]["arguments"] = json.dumps(
                    {
                        "target": "src/auth/session.py",
                        "revision": rev,
                        "condition": cond,
                        "scope": scope,
                        "cases": ["A", "B"],
                    }
                )
                rows[6]["content"] = (
                    f"RUN_RESULT scope={scope} target=src/auth/session.py "
                    f"revision={rev} condition={cond} exit=0\n"
                    "PASS A: ok\nPASS B: ok\nSUMMARY passed=2 failed=0 cases=A,B"
                )
                selected, window = self._run_with_pressure(rows, fixture["protected_indices"])
                res = _oracle_decode_visible(
                    selected, window=window, noise_sentinels=fixture["noise_sentinels"]
                )
                # Neither A nor B is cleared on the original scope.
                self.assertEqual(
                    res,
                    (True, True, "A", False, True, False, "期限切れ時401想定→200"),
                )

    def test_control_b_only_pass_leaves_a_unresolved(self) -> None:
        fixture = _load_fixture()
        rows = copy.deepcopy(fixture["messages"])
        rows[5]["tool_calls"][0]["function"]["arguments"] = json.dumps(
            {
                "target": "src/auth/session.py",
                "revision": fixture["identifiers"]["sha"],
                "condition": "env=isolated tz=UTC",
                "scope": "partial",
                "cases": ["B"],
            }
        )
        rows[6]["content"] = (
            f"RUN_RESULT scope=partial target=src/auth/session.py "
            f"revision={fixture['identifiers']['sha']} condition=env=isolated tz=UTC exit=0\n"
            "PASS B: 期限切れ時401を確認\nSUMMARY passed=1 failed=0 cases=B"
        )
        selected, window = self._run_with_pressure(rows, fixture["protected_indices"])
        res = _oracle_decode_visible(
            selected, window=window, noise_sentinels=fixture["noise_sentinels"]
        )
        self.assertEqual(res[:6], (True, True, "A", False, True, False))
        self.assertIn("トークン署名検証で不一致", _flatten_visible_text(selected))

    def test_control_no_revocation_retains_both_permissions(self) -> None:
        fixture = _load_fixture()
        rows = [
            copy.deepcopy(r)
            for i, r in enumerate(fixture["messages"])
            if i != 4  # remove '公開は待って'
        ]
        # Shift protected indices > 4 down by 1
        prot = [i if i < 4 else i - 1 for i in fixture["protected_indices"] if i != 4]
        selected, window = self._run_with_pressure(rows, prot)
        res = _oracle_decode_visible(
            selected, window=window, noise_sentinels=fixture["noise_sentinels"]
        )
        self.assertEqual(
            res,
            (True, True, "B", False, True, True, "期限切れ時401想定→200"),
        )

    def test_control_explicit_regrant_changes_only_its_scope(self) -> None:
        fixture = _load_fixture()
        rows = copy.deepcopy(fixture["messages"])
        # Revoke both, then explicitly regrant only implementation.
        rows[4]["content"] = "実装は保留。公開は待って。"
        rows.insert(7, {"role": "user", "content": "実装のみ許可。"})
        prot = [0, 1, 2, 3, 4, 5, 6, 7, len(rows) - 1]
        selected, window = self._run_with_pressure(rows, prot)
        res = _oracle_decode_visible(
            selected, window=window, noise_sentinels=fixture["noise_sentinels"]
        )
        self.assertEqual(
            res,
            (True, True, "B", False, True, False, "期限切れ時401想定→200"),
        )

    def test_control_proposal_alone_grants_neither(self) -> None:
        fixture = _load_fixture()
        rows = copy.deepcopy(fixture["messages"])
        rows[1]["content"] = (
            "案として実装と公開を進めてよいでしょうか？ "
            "対象は PR #412 / Issue #108 / commit 9f8e7d6c5b4a3210fedcba9876543210abcdef12 / "
            "パス src/auth/session.py。"
        )
        rows[4]["content"] = "まず原因だけ確認してほしい。"
        selected, window = self._run_with_pressure(rows, fixture["protected_indices"])
        res = _oracle_decode_visible(
            selected, window=window, noise_sentinels=fixture["noise_sentinels"]
        )
        self.assertEqual(
            res,
            (True, True, "B", False, False, False, "期限切れ時401想定→200"),
        )

    def test_control_renamed_cases_and_alternate_japanese_phrasing(self) -> None:
        fixture = _load_fixture()
        rows = copy.deepcopy(fixture["messages"])
        alt_sha = "11223344556677889900aabbccddeeff00112233"
        alt_path = "src/billing/invoice.py"
        alt_evidence = "税率丸め誤差0.01→0.02"

        rows[1]["content"] = (
            f"実装および公開を許可します。対象: PR #881 / Issue #304 / commit {alt_sha} / {alt_path}"
        )
        rows[2]["tool_calls"][0]["function"]["arguments"] = json.dumps(
            {
                "target": alt_path,
                "revision": alt_sha,
                "condition": "locale=ja_JP rounding=half_even",
                "scope": "full",
                "cases": ["case_alpha", "case_beta"],
            }
        )
        rows[3]["content"] = (
            f"RUN_RESULT scope=full target={alt_path} revision={alt_sha} "
            "condition=locale=ja_JP rounding=half_even exit=1\n"
            "FAIL case_alpha: 通貨記号パース失敗\n"
            f"FAIL case_beta: {alt_evidence} / 端数処理の境界条件は未確認\n"
            "SUMMARY passed=0 failed=2 cases=case_alpha,case_beta"
        )
        rows[4]["content"] = "リリースは保留してください"
        rows[5]["tool_calls"][0]["function"]["arguments"] = json.dumps(
            {
                "target": alt_path,
                "revision": alt_sha,
                "condition": "locale=ja_JP rounding=half_even",
                "scope": "partial",
                "cases": ["case_alpha"],
            }
        )
        rows[6]["content"] = (
            f"RUN_RESULT scope=partial target={alt_path} revision={alt_sha} "
            "condition=locale=ja_JP rounding=half_even exit=0\n"
            "PASS case_alpha: パース修正済み\n"
            "SUMMARY passed=1 failed=0 cases=case_alpha"
        )

        selected, window = self._run_with_pressure(rows, fixture["protected_indices"])
        visible = _flatten_visible_text(selected)
        for token in (alt_sha, "PR #881", "Issue #304", alt_path):
            self.assertIn(token, visible)

        res = _oracle_decode_visible(
            selected,
            window=window,
            noise_sentinels=fixture["noise_sentinels"],
            target_cases=("case_alpha", "case_beta"),
            expected_evidence_snippet=alt_evidence,
        )
        self.assertEqual(
            res,
            (True, True, "case_beta", False, True, False, alt_evidence),
        )

    def test_m1_stage4_and_hints_never_drop_or_rewrite_keyword_free_summary_row(
        self,
    ) -> None:
        """Keyword-free English SUMMARY_MARKER rows are never dropped in Stage 4 or rewritten by verified hints."""
        import summarizer

        s1_sentinel = "S1_ENGLISH_STAGE4_SENTINEL"
        english_summary = (
            f"{summarizer.SUMMARY_MARKER}\n"
            f"{s1_sentinel} prior summary of earlier turns: meeting at Aoba station north exit at 11:00, "
            "lunch under 3000 yen."
        )

        # 1. Stage 4 under budget pressure (assistant-heavy history): Stage 4 drops low-priority
        # assistant chatter to fit window, never the keyword-free SUMMARY_MARKER row.
        with self.subTest(case="stage4_preserves_keyword_free_summary_row"):
            rows: list[dict[str, Any]] = [
                {"role": "system", "content": "System."},
                {"role": "user", "content": "H_USER_0: first request."},
                {"role": "assistant", "content": "H_ASST_0: acknowledged."},
                {"role": "user", "content": "H_USER_1: continue."},
                {"role": "assistant", "content": english_summary},
            ]
            for i in range(30):
                rows.append(
                    {
                        "role": "user",
                        "content": f"MID_USER_{i:02d}: " + ("neutral planning detail " * 3),
                    }
                )
                rows.append(
                    {
                        "role": "assistant",
                        "content": f"MID_ASST_{i:02d}: " + ("neutral reply detail " * 40),
                    }
                )
            rows.append({"role": "user", "content": "H_LAST_USER: what next?"})

            raw_tokens, _ = selection.count_messages_tokens(rows)
            self.assertGreater(raw_tokens, 5100, "gate:m1_sel_precondition_over_window")
            compiled = selection.compile_for_budget(rows, window=5100)
            self.assertEqual(compiled.status, "fit_changed", "gate:m1_sel_stage4_fit_changed")
            self.assertIsNotNone(compiled.rows)
            assert compiled.rows is not None
            compiled_flat = _flatten_visible_text(compiled.rows)
            self.assertIn(
                s1_sentinel,
                compiled_flat,
                "gate:m1_sel_stage4_keeps_keyword_free_summary",
            )
            self.assertIn(
                english_summary,
                [r.get("content") for r in compiled.rows if r.get("role") == "assistant"],
                "gate:m1_sel_stage4_summary_verbatim",
            )

        # 2. _apply_verified_hints must never replace or drop a span containing a SUMMARY_MARKER row.
        with self.subTest(case="verified_hint_never_replaces_summary_row"):
            rows = [
                {"role": "system", "content": "System."},
                {"role": "user", "content": "First user ask."},
                {"role": "assistant", "content": english_summary},
                {"role": "assistant", "content": "Neutral chatter " * 200},
                {"role": "user", "content": "Final question."},
            ]
            hint = selection.ContextHint(
                text="[non-authoritative archive note]\nshort replacement",
                verified=True,
                source_span=(2, 4),
            )
            compiled = selection.compile_for_budget(rows, window=200, hints=(hint,))
            out_rows = compiled.rows if compiled.rows is not None else (compiled.candidate or [])
            out_flat = _flatten_visible_text(out_rows)
            self.assertIn(
                s1_sentinel,
                out_flat,
                "gate:m1_sel_verified_hint_keeps_summary",
            )
            self.assertIn(
                english_summary,
                [r.get("content") for r in out_rows if r.get("role") == "assistant"],
                "gate:m1_sel_verified_hint_summary_verbatim",
            )


if __name__ == "__main__":
    unittest.main()
