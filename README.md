# Hermes Context Compiler

`hermes-context-compiler` is a standalone context engine plugin for Hermes Agent (`v1.0.8`, pinned host revision `a6a705983d77be85fa50121eb5f7768f4f6c321d`). It projects outbound request messages in `select_context` so the model retains the instructions, authority boundaries, active diffs, and unresolved failure evidence needed for the next correct action while trimming redundant payloads before and under context-window pressure.

Stored conversation history, message roles, tool-call/result pairing, and host-owned compaction remain under Hermes's control.

## Compatibility and Prerequisites

- **Python:** `>=3.11,<3.15` (runtime uses the Python standard library only; no third-party runtime dependencies).
- **Host:** Hermes Agent `v1.0.8` public context engine API (`a6a705983d77be85fa50121eb5f7768f4f6c321d`).
- **Optional OpenViking (OV) integration:** Designed to read Hermes's existing `openviking` memory provider when configured (`memory.provider: openviking` and not listed in `plugins.disabled`). OpenViking itself is an external optional integration (`volcengine/OpenViking`) managed separately; this plugin does not install it, add a second capture stream, or run its own database, embedding pipeline, or standalone summarizer credentials/client (compaction summarization uses Hermes's configured `auxiliary.compression` client via `agent.auxiliary_client.call_llm(task="compression")`). **No functioning OpenViking producer is included, verified, or claimed by this repository**; live same-session archive generation and replacement remain an open gate.

## Installation

Clone the repository into your Hermes profile plugins directory:

```bash
git clone https://github.com/u1-liquid/hermes-context-compiler "$HERMES_HOME/plugins/hermes-context-compiler"
```

Required files in that directory: `plugin.yaml`, `__init__.py`, `engine.py`, `selection.py`, `summarizer.py`, `session_files.py`, `state_paths.py`, `openviking.py`, and `cleanup.py`.

## Configuration

Enable the engine in `$HERMES_HOME/config.yaml`:

```yaml
context:
  engine: hermes-context-compiler
```

Optional compaction summarizer selection (`context_compiler.summarizer` accepts `aux` or `jev`, defaulting to `aux`):

```yaml
context_compiler:
  summarizer: aux
```

- `aux` (default) uses Hermes's own `auxiliary.compression` client via `agent.auxiliary_client.call_llm(task="compression")`, with no provider or credentials of its own.
- `jev` is not implemented in this version and raises a configuration error.
- Any other value is a configuration error.

### Rollback

Return to Hermes's built-in compressor at any time in `$HERMES_HOME/config.yaml`:

```yaml
context:
  engine: compressor
```

You can also veto plugin loading explicitly:

```yaml
plugins:
  disabled:
    - hermes-context-compiler
```

## Observable Behavior

### Request-Only Projection and Preservation

- **No history mutation:** `select_context` projects a copy of the assembled outbound request and never mutates stored conversation transcripts or caller-owned lists.
- **Scoped verification tracking:** Test runs are tracked by `(target, revision, condition)` and proven scope (`full` or `partial`). A passing partial rerun clears only the covered case(s); changed revisions, changed conditions, or unknown scopes never clear earlier failures.
- **Authority boundaries:** Short user instructions and scoped revocations are preserved verbatim in chronological order. Proposals, quoted snippets, assistant summaries, and tool outputs are never promoted to user/system instructions and never grant authority.
- **Mechanical noise trimming:** Duplicate identical file reads, verbose pure-success command logs, completed write bodies, old search results, and spent images are trimmed without extra LLM calls. Both sides of an active file comparison and error/diff neighborhoods (even on exit code `0`) are retained.
- **Progressive model-facing detail:** Lower-priority secondary topics degrade lazily by relevance and budget (`L2` active investigation, `L1` related progress, `L0` relevance-only, or omitted when unrelated) before active evidence is touched. Unneeded detail levels are not generated.
- **Auxiliary-model compaction (never Hermes stock compaction):** Hermes owns compaction triggers, turn-start dispatch, and transcript persistence; `host.stock_compressor()` is bound only for usage, threshold, context-length, and `summary_target_ratio` bookkeeping (`summary_target_ratio` mirrors the bound stock delegate, defaults to `0.20` when unbound, and is preserved by `clone_for_agent` for host opt-in idle compaction admission) and is **never** called to compact messages. Native Codex Responses compaction settings (`compression.codex_responses_native` and `codex_responses_compact_threshold`) and genuine native compaction checkpoints (`type == "compaction"`) are preserved without modification. **Tool call/result pairs are never sent to the auxiliary summarizer** (no `role=tool` output and no `tool_calls` arguments on any leg, including automatic, overflow recovery, manual, and tier-2 in-turn compaction). Non-protected tool pairs are reduced by **rules only**: (1) existing mechanical trimming (duplicate reads, verbose pure-success logs, old search results, completed write bodies, spent images, superseded test runs, and non-active reads, keeping error/diff neighborhoods), (2) a deterministic one-line stub replacing the output (tool name, key arguments such as path/command/query, status/exit code, and error line(s) when present, retaining already-shorter string or non-image list outputs verbatim and optionally compacting oversized call arguments to valid JSON holding only key arguments), and (3) whole-pair drop oldest-first, never splitting a pair. On automatic and provider-overflow recovery legs, escalation stops at the first stage that meets the leg's predicates (including host-visible progress on provider-overflow recovery); on manual `/compress`, deterministic stubbing finishes across all eligible non-protected tool outputs even if an incidental trim already reduced tokens, and whole pairs drop oldest-first only when needed to fit or achieve actual shrink. The auxiliary model (`auxiliary.compression`) summarizes **only** non-protected user/assistant prose (including assistant text beside tool calls, without call arguments) and prior `[HCC COMPACTED SUMMARY]` rows, and is **not called** when there is no non-protected prose. When assistant text beside `tool_calls` is emptied after a summary commits, any emptied Codex assistant `type == "message"` items in `codex_message_items` are removed rather than emitting blank `output_text` parts, while preserving non-message items and `tool_calls` ids and names. For the in-flight turn, compaction uses two tiers: when compacting rows outside the current turn suffices to meet the leg's target and no in-turn row is edited, the entire current turn (including its signed/encrypted reasoning chain) stays byte-identical; when the in-flight turn itself prevents meeting the target, hard protection inside that turn narrows to the turn's starting user request, the latest assistant step with its tool calls and their tool results (plus any genuine `type == "compaction"` checkpoint), older in-turn steps become reducible by rules as whole tool-call/result pairs (never splitting a pair, with any assistant text beside tool calls summarized as prose only), and all opaque reasoning metadata (`thinking`/`redacted_thinking`/signatures, `reasoning_details`, `codex_reasoning_items`, `encrypted_content`, `anthropic_content_blocks`, `reasoning`, `reasoning_content`) is removed from all remaining rows of that turn without demoting, re-signing, or forwarding it to the auxiliary summarizer. Mechanical trimming of an in-turn row (for example an in-turn duplicate identical read) also counts as compaction of the turn, so the turn is not byte-identical and all of its reasoning is removed (preserving any genuine `type == "compaction"` item byte-identically while stripping other reasoning on the same row). Opaque reasoning metadata on older rows outside the current turn is dropped or summarized whole-row with its row and is never edited, re-signed, or forwarded to the auxiliary summarizer.
  - **Automatic compaction:** In-window automatic calls (`force=False`, `bypass_cooldown=False`, request within `context_length` and compiled output fitting `effective_budget`, where `effective_budget` is `min(threshold_tokens, context_length)` and any matching remembered request budget) defer compaction and project on send without rewriting stored history. On an automatic over-window request (`current_tokens > context_length`, `force=False`, `bypass_cooldown=False`), the `fit_*` leg aims for the full request to land strictly below `effective_budget` (message target `effective_budget - overhead - 1` when `effective_budget > overhead + 1`, or `context_length - overhead` when overhead alone reaches `effective_budget - 1` or higher), whereas the automatic `overflow` leg uses message target `overflow_budget = min(effective_budget, max(0, context_length - overhead))` (i.e. `min(effective_budget, context_length - overhead)` clamped at `0`, or `effective_budget` when `overhead == 0`): if compiled rows (`fit_changed`) are strictly shorter than input, fit within `context_length` including system/request overhead (`compiled + overhead <= context_length`), already meet that sub-threshold message target (or fit within `context_length` when overhead alone meets or exceeds `effective_budget - 1`), and no live host todo list snapshot is active, the engine commits them directly without an `auxiliary.compression` call or summary row. When compiled rows fit within `context_length` (including overhead) and are strictly shorter than input, but land between `effective_budget` and `context_length`, the engine tries compaction first to land strictly below `threshold_tokens`. If no candidate meets its leg target (below `threshold_tokens` on the `fit_*` leg, or `overflow_budget` on the `overflow` leg), on **automatic over-window calls only** (`not bypass_cooldown and not force and ctx_len is not None and req_tokens is not None and req_tokens > ctx_len`)—covering both the over-window `fit_*` leg (including large system/request overhead) and the guarded `overflow` leg—the engine accepts the smallest window-fitting candidate (compacted summary / rule-reduced rows, or strictly shorter compiled rows on the `fit_changed` leg) that is strictly shorter than the input and fits within `context_length` (`tokens + overhead <= context_length`), never exceeding the window and adding no new mechanical-drop path (host `blocked` semantics and the anti-thrash latch remain unchanged, and the turn proceeds to the provider call). **Provider-proven overflow recovery (`bypass_cooldown=True`), manual (`force=True`), and in-window overflow (`current_tokens <= context_length`) do not use this window fallback and remain strictly on their `effective_budget` / `overflow_budget` targets.** On host-proven provider overflow (`bypass_cooldown=True`), **every** committed result—both a direct compiled commit (`fit_changed`, allowed only when no live host todo list snapshot exists, rows fit within `context_length` including overhead, and tokens strictly decrease) and any commit from the compaction pass (summary + rule-based tool reduction, prose-free rule-based tool reduction, or no-summary fallback)—must make host-visible progress against the input: fewer rows than the input, or at least a 10% host-rough-token cut measured via Hermes's `agent.model_metadata.estimate_messages_tokens_rough` (`host_out * 100 <= host_in * 90`, falling back to engine tokens when the host estimator is unavailable, raises, or returns a non-positive or non-int value) to clear Hermes's >5% host-rough-token recovery progress floor with margin; otherwise the engine keeps escalating (deterministic stubs → oldest-first whole-pair drop → summary-safe mechanical drop, and tier-2 narrowing when older in-turn steps exist) without weakening protections and returns the input unchanged only if no protected-safe candidate can clear the progress floor (this 10% host-rough margin is not applied to manual `/compress`). While a host todo list snapshot is live (as formatted by the host's todo store for post-compaction injection), direct compiled commits are skipped and the engine takes the compaction pass instead so host todo folding cannot erase a compiled token cut. Otherwise—when compiled output is unchanged (`fit_unchanged`), overflows `effective_budget`, exceeds the target or `context_length` with overhead, fails provider-overflow host-visible progress, or a live todo list is active—the engine summarizes **only** non-protected user/assistant prose (including assistant text beside tool calls, without call arguments) and prior `[HCC COMPACTED SUMMARY]` rows via Hermes's configured `auxiliary.compression` model (`agent.auxiliary_client.call_llm(task="compression")` and `extract_content_or_reasoning`) with opaque reasoning fields stripped from the summarizer input (making zero auxiliary calls when there is no non-protected prose), reduces non-protected tool call/result pairs by rules only (existing trimming → deterministic one-line stub → oldest-first whole-pair drop, keeping surviving tool units in original relative order), and commits `[HCC COMPACTED SUMMARY]` (when prose was summarized) + reduced tool pairs + protected rows (`protect_first_n`, skipping `[HCC COMPACTED SUMMARY]` units so summaries are never pinned by `protect_first_n`; `protect_last_n` with neutral soft-tail relaxation only if needed to fit—a summary still inside the `protect_last_n` tail is kept for that pass and re-summarized later; genuine `type == "compaction"` checkpoints; the current turn's user and assistant/tool chain byte-identically when compacting outside the turn suffices without editing any in-turn row, or narrowed to the turn's starting user request and latest assistant/tool step with older in-turn steps reduced as whole call/result pairs and all reasoning removed from remaining rows of that turn when the turn alone blocks fitting (and with all in-turn reasoning likewise removed whenever mechanical trimming edits an in-turn row); active/unresolved evidence; authority grants/revocations; intact tool-call/result pairs; and verbatim original-only guidance). Persistence identity (`message_uid`, `_db_persisted`, `_row_id`) is retained only on rows byte-identical to their original input row, and preflight checks retain the host-set `awaiting_real_usage_after_compression` anti-thrash latch (cleared on the next `update_from_response`, `update_model`, or non-compression session start/reset/end) while maintaining an engine-owned `last_real_prompt_tokens` ledger (updated from positive `prompt_tokens` in `update_from_response` and zeroed on `on_session_end`, `on_session_reset`, and `update_model`, matching pinned stock lifecycle).
  - **Manual `/compress [focus]` and `/compress here N`:** Manual compaction (`force=True`) makes the context strictly smaller whenever any reducible non-protected material exists, even when within the context window (and even when `compression.enabled: false`, which disables automatic compaction only), without applying the provider-overflow 10% host-rough progress margin. Tool call/result pairs are never sent to `auxiliary.compression` and are reduced by rules only: manual compaction completes deterministic one-line stubbing across all eligible non-protected tool outputs even if an incidental mechanical trim already reduced tokens (retaining already-shorter string and non-image list outputs verbatim, error/diff context, and hard-protected units, without growing any output), and drops whole pairs oldest-first only as needed to fit the budget or achieve actual token reduction (never splitting a pair and with no arbitrary drop quota); when no non-protected prose exists, `auxiliary.compression` is not called at all. If `auxiliary.compression` returns a summary that fails acceptance (for example, not strictly shorter than the input) or is unavailable, fails, returns empty text, or is configured as `jev`, the engine finishes rule-based stubbing of eligible non-protected tool outputs (or commits strictly shorter compiled rows when no eligible non-protected tool outputs remain to stub) and otherwise mechanically drops lowest-priority non-protected non-summary units in compiler priority order (older history before older in-turn steps) so manual `/compress` shrinks whenever any reducible non-protected material exists (returning the input unchanged—so Hermes prints `"No changes from compression"`—only when no reducible non-protected material exists even after tier-2 in-turn narrowing). When `focus_topic` is provided, it is passed into the `auxiliary.compression` prompt as the topic to prioritize. For `/compress here N`, Hermes splits the transcript into `head` + verbatim `tail` (last `N` turns) before calling `engine.compress(head, ..., force=True)` and re-joins/persists the verbatim tail itself; the engine compacts only `head`. Across every compaction leg (automatic over-window, provider-overflow recovery, and manual `/compress`), opaque reasoning metadata (`encrypted_content`, non-compaction `codex_reasoning_items`, `reasoning_details`, Anthropic `thinking` + `signature`, and `redacted_thinking`) on rows outside the current turn never hard-protects those rows: when an old row is summarized, reduced, or dropped, its opaque reasoning is removed and never forwarded to the auxiliary summarizer, while genuine native compaction checkpoints (`type == "compaction"` at row level, in `codex_reasoning_items`/`reasoning_details`, or in `content` parts), system rows, original-only guidance reads, active/unresolved evidence, authority grants/revocations, intact tool-call/result pairs, `protect_first_n`, and the current turn remain hard-protected under two-tier rules: the entire current turn (with its signed/encrypted reasoning) stays byte-identical whenever compaction outside the turn meets the target without editing any in-turn row, whereas when the in-flight turn itself blocks compaction on any leg, hard protection inside the turn narrows to the turn's starting user request, the latest assistant step with its tool calls and tool results, and any genuine `type == "compaction"` checkpoint—allowing older in-turn steps to be reduced by rules as whole tool-call/result pairs (with assistant text beside tool calls summarized as prose only) while removing all reasoning from every remaining row of that turn (and clearing persistence identity on stripped rows); mechanical trimming of an in-turn row (for example an in-turn duplicate identical read) similarly counts as compaction of the turn and removes all reasoning from that turn's rows. In manual mode, the inherited `protect_last_n` tail is treated as soft and relaxed oldest-first (keeping user/assistant exchanges paired) until there is headroom for a result strictly shorter than the input and within budget, keeping at least the current turn's protected boundary. Existing `[HCC COMPACTED SUMMARY]` rows are preserved through compile stages (never Stage-4 dropped or replaced by verified hints), never pinned by `protect_first_n`, and remain summarizer input (a later successful compaction sends non-protected prior summaries to `auxiliary.compression` with other non-protected prose rows and replaces them with one new summary; a summary still inside the `protect_last_n` tail is kept for that pass and re-summarized later); they are protected from mechanical drop and disappear only by being re-summarized. Manual compaction also logs a content-free `INFO` partition summary (unit and token counts, budget, and strict-reduction threshold).
  - **Summarizer backend (`context_compiler.summarizer`):** Optional config key accepting `aux` (default; uses Hermes's `auxiliary.compression`) or `jev`. Setting `context_compiler.summarizer: jev` is currently a **not-implemented** configuration error: the engine logs a warning, records `last_compaction_error`, invokes neither `auxiliary.compression` nor stock compaction, and falls through to the failure path below.
  - **Failure behavior (truthful rejection logging, rule-based tool reduction and summary-safe mechanical drop, then explicit stop/no-op):** If `auxiliary.compression` returns a summary that fails acceptance (and is not accepted under the guarded automatic over-window fallback above), the engine logs a content-free `WARNING` and sets `last_compaction_error` naming the exact failing predicate(s) (`fits_budget`, `fits_strict`, `shorter_than_candidate`, `host_progress`), what actually happened next (`compiled rows committed`, `falling back to rule-based tool trimming`, `falling back to rule-based tool stubbing`, `falling back to rule-based tool pair drop`, `falling back to mechanical drop`, or `mechanical drop could not fit; returning input unchanged`), and `sum_tokens`, `target_budget`, `require_strict_reduction_below`, `cand_tokens`, `protected_tokens`, `non_protected_tokens`, and protected/non-protected unit counts. If `auxiliary.compression` is unconfigured, raises, times out, returns empty/whitespace text, returns a rejected summary, or `jev` is configured, the engine never calls Hermes stock compaction: it commits compiled rows if they already meet the leg's predicates (unless manual mode still has eligible non-protected tool outputs to stub, or under the guarded automatic over-window `fit_changed` fallback within `context_length`), and otherwise applies rule-based tool trimming (not used as an early exit in manual mode) and deterministic one-line stubbing across non-protected tool pairs without dropping units, and then mechanically drops lowest-priority non-protected **non-summary** atomic units in compiler priority order—older history before older in-turn steps, keeping stubbed forms on surviving tool units and whole tool pairs intact oldest-first within eligible history while protecting the current turn's user request and latest step—until the target budget, strict-reduction, and (on provider-overflow recovery) host-visible progress predicates are met (units containing a `[HCC COMPACTED SUMMARY]` row are never dropped by compile Stage 4, verified-hint replacement, or mechanical drop on any leg—summary rows are re-summarized only). If no reducible non-summary units can meet the target (including when protected rows alone exceed budget or only summary rows remain non-protected), the engine logs a warning, records `last_compaction_error`, and returns the input unchanged without data loss: manual `/compress` produces Hermes's `"No changes from compression"` no-op outcome, while automatic over-window compaction takes Hermes's existing fail-closed path (blocked outcome / `PreflightCompressionTimedOut`).

### OpenViking vs. Disabled-Mode Session Files

Mode selection reads Hermes's merged read-only configuration (`memory.provider` and `plugins.disabled`) rather than probing service reachability:

- **OpenViking enabled (`memory.provider: openviking`, not disabled; or direct compiler OV document store via `context_compiler.openviking`):**
  - Uses already-available `working_memory` asynchronously and never awaits summary generation inside `select_context`.
  - Replaces an older span **only** when profile home, verified principal, session ID, non-empty `archive_revision`, and exact contiguous `(message_uid, content_sha256)` membership are verified without splitting tool-call/result pairs or touching pinned/active turns.
  - Epoch-gated async delivery drops late responses after reset, session end, or session switch (even when a session ID label is reused).
  - When `context_compiler.openviking.enabled: true` is configured, scoped compiler work-state documents are read, written with atomic create (`POST /api/v1/content/batch-write` with `root_uri` and `if_absent: true`, creating missing scoped parent directories via `POST /api/v1/fs/mkdir` on `404`) and CAS replace (`POST /api/v1/content/write` with `mode: "replace"` and `expected_timestamp_version`), and deleted via single-URI non-recursive `DELETE /api/v1/fs?uri=...&recursive=false&wait=false` under `viking://resources/<namespace>/context-compiler/u_<hash>/p_<hash>/a_<hash>/...`. On a `409` create or replace conflict, the writer performs one bounded re-stat, re-read, scope/integrity check, merge, and CAS replace retry; if that retry also conflicts, this writer's update is dropped (peer work wins) with a non-sensitive debug log entry.
  - Bounded non-blocking summary endpoints (`GET /api/v1/content/abstract` and `GET /api/v1/content/overview`) are permitted **only** for exact same-scope leaf URIs (mixed-access parent directory URIs are never requested or consumed). HTTP 404, empty payloads, and `[Directory ... is not ready]` placeholders are omitted cleanly without local fallback, and derived summaries are accepted **only** when they carry verified same-scope provenance, match the live document's `timestamp_version` and SHA-256 digest, and pass strict sanitization (unproven, stale, post-deletion, or unsafe summaries are skipped cleanly).
  - Scoped document persistence and reads require host-supplied trusted `agent_id` and `access_scope` (plus optional `(board, task_id)`), resolved fail-closed from trusted bindings only (`host.owner()` attributes, explicit `on_session_start` kwargs, validated `context_compiler.identity` config, or trusted bound/local CLI `HERMES_CONTEXT_COMPILER_*` runtime env). The pinned Hermes `ContextOwner` does not supply `agent_id` or `access_scope`, so without explicit trusted config/env binding (or for delegate subagents without explicit binding, conflicting config/env, ambient messaging-surface env, or open/wildcard `access_scope` values), identity resolution fails closed (`None`) and refuses persistence or cross-scope reads.
  - During an OpenViking outage, delay, mismatch, or ambiguous configuration, the plugin **never** falls back to reading or writing local session files or `context-compiler/` paths; it continues safely from current request input.
  - **Scope limit:** No functioning live VLM OpenViking summary-generation producer is claimed or qualified here; isolated API-only OV `0.5.10` tests verify HTTP document CRUD, conflict handling, `not_ready`/placeholder omission, mixed-access parent rejection, and provenance/freshness verification contracts only, not summaries generated by a live VLM producer.
- **OpenViking disabled / unconfigured:**
  - When host-supplied trusted `agent_id` and `access_scope` are provided (via trusted host/config/env binding; the pinned Hermes `ContextOwner` does not supply them on its own), persists scoped Markdown work-state documents (`state_paths.py`) under `$HERMES_HOME/context-compiler/u_<hash>/p_<hash>/a_<hash>/`:
    - `agents/<agent>/sessions/<session>.md` (ordinary session detail)
    - `agents/<agent>/state.md` (agent reference index)
    - `tasks/<board>/<task>/<agent>/<session>.md` (task session detail)
    - `tasks/<board>/<task>/state.md` (independent task state summary)
  - Existing legacy level files under `$HERMES_HOME/context-compiler/sessions/<session_id>/{l0,l1,l2}` are no longer read or written by the engine (legacy helper functions remain in `session_files.py` only, and existing legacy files are left untouched and never migrated or deleted by retention cleanup).
  - Directories are created with `0700` permissions and files with `0600` permissions using directory-relative `O_NOFOLLOW` operations and atomic replacement under parent directory `flock`.
  - Each UTF-8 text file carries a scope digest and SHA-256 integrity header so torn, mixed, truncated, foreign, or symlinked entries are rejected cleanly.
  - No fourth durable marker, raw transcript, raw tool output, secret, raw principal identifier, or persisted permission grant is written to session files or diagnostic logs.

### Retention and Safe Cleanup (`cleanup.py`)

- **Manual dry-run and apply (caller-supplied records):** Cleanup does not discover documents or derive last-use, task-completion, or pin state; callers must supply `RecordMetadata` entries via `cleanup.preview(...)` / `cleanup.apply(...)` or a JSON array via the CLI:

```bash
python -B cleanup.py \
  --home "$HERMES_HOME" \
  --principal "<verified-principal>" \
  --access-scope "<access-scope>" \
  --records-json /path/to/records.json \
  --dry-run
```

Dry-run is the default and inspects candidates without mutating files, mtimes, or OpenViking state. Pass `--apply` to execute deletions (note that the CLI's `--apply` live metadata check re-reads the same `--records-json` file; callers that need live checks against an evolving task store should call `cleanup.apply(..., metadata_provider=...)` directly).
- **Default retention cutoffs (configurable):**
  - `ordinary_session`: `30` days (elapsed since positive `last_used_at`)
  - `task_session_detail`: `14` days (elapsed since positive authoritative `task_completed_at` for completed tasks; preserves `tasks/<board>/<task>/state.md`)
  - `task_state`: `90` days (elapsed since positive authoritative `task_completed_at` for completed tasks)
- **Opt-in periodic invocation (no built-in scheduler):** `DEFAULT_SCHEDULE_ENABLED` is `False`. `context_compiler.cleanup.schedule_enabled` is parsed and validated by `resolve_cleanup_config(...)`, but no built-in scheduler consumes it; periodic invocation is an operator-managed external job invoking the CLI or API. Limits and the parsed opt-in flag can be configured under `$HERMES_HOME/config.yaml`:

```yaml
context_compiler:
  cleanup:
    schedule_enabled: false
    limits:
      ordinary_session: 30
      task_session_detail: 14
      task_state: 90
```

- **Safety checks before deletion (and OV delete limit):** Immediately before deleting each single target, `apply()` re-verifies the `hcc-doc` scope/integrity digest, confirms the target fingerprint is unchanged (`mtime_ns:size:sha256` under parent `flock` with `O_NOFOLLOW` locally; `timestamp_version:sha256` via re-stat and re-read on OV), and repeats the live `metadata_provider` check as the final step before the delete call. Reopened, active, paused, waiting, pinned, missing or non-positive (`<= 0`) timestamp, concurrently modified, symlink, legacy, and `agents/<agent>/state.md` targets are skipped, and recursive deletion is never performed. **OpenViking limit:** OV `0.5.10` `DELETE /api/v1/fs` has no conditional delete parameter, so OV deletion is check-then-delete; an update landing between the final check and the `DELETE` request can still be deleted.

### Prompt Cache and Fallback Limits

- **Prefix stability:** An in-memory, content-addressed, scope-versioned projection cache preserves sent prefixes across retries and unchanged continuations. Every row is keyed by canonical content digest (never message UID alone), so rewritten or branched rows reusing a UID always miss. Cache entries invalidate on refocus onto degraded topics, hint changes, model switch, reset, or committed compaction. Unknown server-side cache expiry is not assumed cold.
- **Fail-open fallback:** If request shapes are invalid, tool-call/result pairs are malformed, `budget_tokens <= 0`, the budget is too small to retain protected constraints/evidence, or an internal exception occurs, `select_context` returns `None` so Hermes sends the unmodified request.

## Non-Guarantees

- Does **not** guarantee reconstruction of text already discarded upstream by prior compaction or provider-native compaction.
- Does **not** provide restoration tools, full-text search indexes, a custom SQLite/vector database, embeddings, or standalone summarizer LLM credentials/clients (compaction summarization uses Hermes's existing `auxiliary.compression` client via `agent.auxiliary_client.call_llm`).
- Does **not** promise a fixed token-reduction percentage across arbitrary workloads.
- **No functioning OpenViking producer claimed:** This repository does **not** ship, run, or claim a functioning OpenViking producer; covered-span replacement with real same-session generated OpenViking archives is unverified.
- **Auxiliary compaction summary accuracy:** A compaction summary is produced by the auxiliary model and may retain superseded assistant proposals alongside the later decision.
- **Private Hermes core imports warning:** `plugins validate` reports a warning about private Hermes core imports (`gateway.session_context`, `agent.model_metadata`, `agent.auxiliary_client`). These are pinned to the tested host revision (`a6a705983d77be85fa50121eb5f7768f4f6c321d`) and may need updates on newer Hermes releases.

## Testing

GitHub Actions (`.github/workflows/tests.yml`) runs on `push` and `pull_request` against `NousResearch/hermes-agent` pinned at revision `a6a705983d77be85fa50121eb5f7768f4f6c321d`. It runs the offline `unittest` suite against the bundled fixtures—which are scripted synthetic conversations—and then validates the plugin manifest with `python -m hermes_cli.main plugins validate . --json`. Dependabot (`.github/dependabot.yml`) is configured for GitHub Actions and pip dependencies.

To run the offline suite locally in an isolated environment with a checkout of the pinned Hermes host on `PYTHONPATH`:

```bash
TMP_ROOT="$(mktemp -d)"
mkdir -p "$TMP_ROOT/home" "$TMP_ROOT/hermes" "$TMP_ROOT/xdg-config" "$TMP_ROOT/xdg-cache" "$TMP_ROOT/xdg-data" "$TMP_ROOT/tmp"
HOME="$TMP_ROOT/home" \
HERMES_HOME="$TMP_ROOT/hermes" \
XDG_CONFIG_HOME="$TMP_ROOT/xdg-config" \
XDG_CACHE_HOME="$TMP_ROOT/xdg-cache" \
XDG_DATA_HOME="$TMP_ROOT/xdg-data" \
TMPDIR="$TMP_ROOT/tmp" \
HERMES_DISABLE_LAZY_INSTALLS=1 \
UV_OFFLINE=1 \
PIP_NO_INDEX=1 \
PYTHONPATH="<path-to-pinned-hermes-agent>" \
  python -B -m unittest -v <modules from .github/workflows/tests.yml>
```

The offline test suite does not run the OpenViking HTTP cleanup test class (`tests.test_cleanup.TestOVCleanup`). That class requires a disposable loopback OpenViking server whose URL is supplied via an environment variable, and it fails rather than skips when no server is configured.

## License and Notices

- **License:** MIT (see [`LICENSE`](LICENSE)).
- **Dependencies and third-party notices:**
  - Runtime depends exclusively on the Python standard library.
  - Interoperates via public plugin interfaces with **Hermes Agent** (`v1.0.8`, revision `a6a705983d77be85fa50121eb5f7768f4f6c321d`) and optionally with **OpenViking** (`volcengine/OpenViking`). All respective third-party components remain subject to their own licenses.
