# Original token comparison cases

Use a fresh isolated session and empty `/work` per engine and case. Copy the contents of that case's `work/` into `/work` if present. Do not edit these inputs in place. Build the worker with `go build -o marker-child main.go` in the plugin root before testing marker. The original comparison used Hermes d8778557d325ba4ad5c7da02ec9717c7e7b72e66, hy4-flash via opencode-go, and web search for research. Supply credentials outside the repository.

Send each `turns.json` string in order, including the literal `/compress` command. The original CLI run used a new process per turn, resuming the same session ID within a case. Keep command results separate from model replies. Record actual compression or refusal, API calls, input including cache, cache reads and output, with auxiliary usage separate. Do not count cache reads twice.

- Conversation (14 turns): the final answer should retain 青葉駅北口, 11:00 rather than 09:00, Mika's shrimp allergy, lunch up to ¥3,000 per person and departure around 17:00.
- Research (5 turns): check `/work/report.md` for cited Japanese recommendations for both offline machines. Python 3.10 lacks tomllib; 3.12 can read TOML with it. Do not require extra packages or claim tomllib writes TOML.
- Code (6 turns): start from the original buggy game. Check UFO scoring (100 vs 10), yellow falling items, double shots after pickup, updated HTML controls and `node --check /work/game.js`.

## Long runs

Start from the same clean work files, using `long.json` **instead of** `turns.json`. Keep automatic compression enabled at the same threshold across engines. Do not force it. Record each trigger and actual size change; if fewer than two compressions occur, report repeated compression as untested. Compare engines on identical scripts, not short versus long totals: the tasks also change.

- Conversation (100): check the private note separately from the final invitation. The invitation must omit the booking name, retain the north exit clock at 11:00, 和み庵 at 11:30, allergy precautions, separate ¥3,000/¥1,500 limits, ten-minute café cutoff, park south side or museum at 15:00, and 17:00 departure. Hypothetical changes are not corrections.
- Research (20): apply the original fleet checks. Reject conditional dependency proposals as actual solutions and require version-specific evidence.
- Code (30): apply the original scoring checks. Only ordinary enemies drop items at the revised 20%. Check double shots, +50 only on repeat pickup, loss of power but not pickup count on a miss, pause on blur, explicit resume, reset on new game and matching controls.

These are scenario inputs and acceptance checks, not recorded model outputs. CI validates fixture structure and buildability, not live model behavior.
