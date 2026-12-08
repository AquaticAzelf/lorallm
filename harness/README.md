# Kokomi companion host (Pi)

Stock Pi, configured as a companion host. Identity is **not** in the system prompt;
it is baked into the LoRA weights. The host enforces all tool permissions.

## Run

```powershell
./harness/run.ps1
```

Extra arguments are forwarded to `pi`. The launcher creates the gitignored state
directories and copies `models.template.json` / `settings.template.json` into the
agent dir only when absent.

## Installed globally (only two engines)

```powershell
npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.7.0
# llama.cpp: pinned llama-server binary on PATH, serving the Q4 GGUF at
# http://127.0.0.1:8080/v1  -- not installed yet in this workspace
```

Node 26.13.0 / npm 11.20.0 and `uv`/`uvx` are already present.

## Pinned local runtime packages

Installed under gitignored `.superpowers/kokomi-pi/packages/`:

- `pi-web-search` — git commit `7162f4db48001284f348cfce0f90338130f763d9`
  (npm deps installed locally)
- `pi-web-fetch` — npm `1.1.0`, loaded from
  `packages/pi-web-fetch/node_modules/pi-web-fetch/index.ts`

Pins live in `harness/packages.json`. Do not install either into global Pi settings.

## State (never committed)

- `.superpowers/kokomi-pi/agent/` — settings, models, sessions, `tools.log`
- `.superpowers/kokomi-pi/packages/` — pinned packages + Chromium cache
- `.superpowers/kokomi-pi/memory/` — private memory store
- `.superpowers/kokomi-pi/models/` — GGUF files

## Tools and gates

| Tool | Source | Gate |
|---|---|---|
| `search_web` | pi-web-search | allowed; locally rate-limited |
| `read_url_content` | pi-web-search | domain allowlist |
| `find_text_in_url_content` | pi-web-search | domain allowlist |
| `summarize_url_content` | pi-web-search | confirm; uses local model |
| `web_fetch` | pi-web-fetch | domain allowlist + confirm |
| `notes_read` / `notes_write` | ours | path allowlist; write confirms |
| `memory_recall` / `memory_remember` | ours | read-only / confirm |
| `current_time` | ours | none |

Built-in `read`, `bash`, `edit`, `write` are disabled. Every `tool_call` is checked
by `harness/extensions/permissions.ts` and appended to `tools.log`; the gate fails
closed. Tool arguments, paths, and domains are required, not optional: the default
domain allowlist is `duckduckgo.com`, and loopback/private/link-local hosts are
always blocked even with `COMPANION_ALLOWED_DOMAINS=*`. Set `COMPANION_NOTES_ROOT`,
`COMPANION_MEMORY_ROOT`, and `COMPANION_ALLOWED_DOMAINS` to change the boundaries.

Search is **DuckDuckGo HTML only** (`pi-web-search` posts to
`html.duckduckgo.com/html`). There is no Brave key or SearXNG instance in this
phase. A blocked or rate-limited search returns a bounded error instead of
hanging; `web_fetch` renders JS-heavy pages with headless Chrome + trafilatura.

`harness/extensions/state.ts` appends both the editable persona card and a
`## Current state` block to the system prompt on every run. It writes
`.superpowers/kokomi-pi/agent/current-state.json` on session start (project from
the working directory, memory pointers from the memory store) when that file is
absent; edit it to override. Pi's own compaction summary is left untouched, so
conversation continuity is preserved and the state block is re-injected after
compaction.

## Memory orchestration (training-free)

`harness/extensions/memory.ts` runs on Pi's `before_agent_start` event. It reads the
user's raw prompt, routes it to a memory operation, compiles a bounded evidence
block, and appends `## Relevant memory` to the system prompt before the model runs.
No model call and no new tool happen on the default path.

- `harness/lib/memory-router.mjs` — `route(prompt, opts)`; rules-first, tags:
  `profile`, `targeted`, `temporal`, `conflict`, `summary`, `constraint`, `state`,
  `none`. An optional `classify` callback is used only when no rule matches.
- `harness/lib/memory-compiler.mjs` — `compileMemory(...)`; three tiers (stable
  profile, targeted recall, deterministic preprocessing for temporal/conflict/
  constraint/summary/state). Evidence is quoted as `- ` lines with source labels,
  never as instructions.
- `harness/lib/memory-validator.mjs` — `validate(...)`; deterministic checks,
  reserved for a later stage. `MAX_ESCALATIONS = 1`.

Config: `COMPANION_MEMORY_ROOT`, `COMPANION_MEMORY_BUDGET` (default 1200 chars/4
tokens), `COMPANION_MEMORY_TOP_K` (default 6). `COMPANION_MEMORY_MODEL_FALLBACK`
is reserved for v2 and has no effect yet.

Memory store: `profile.json` is created automatically on session start with an empty
`pinned` array; add stable facts there (e.g. "Azelf likes jasmine tea"). The existing
`facts.jsonl` from `memory_remember` is unchanged. `episodes.jsonl` is optional and
holds timestamped events (`topic=...` lines) for temporal/conflict queries. Identity
facts stay in the LoRA weights — memory never injects them. Routing decisions are
appended to `agentDir/tools.log` as `memory_route` entries.

## Verification

```powershell
node --test harness/tests/*.test.mjs          # all stages' unit + Stage 0 tests
node --test harness/tests/stage0.test.mjs     # mock endpoint + native tool call
```

- **Stage 0 — done.** Mock llama-server: Pi starts with the harness flags,
  executes a native `current_time` call, logs `allow`, and returns the final answer.
- **Stage 1 — pending.** Once a base Q4 GGUF exists, run llama-server and check
  whether the trained model emits native tool calls and keeps persona without a
  system prompt.
- **Stage 2 — pending.** Final FP16-master-derived Q4 GGUF: persona consistency,
  tool reliability, memory recall, compaction continuity.

## Tool-call decision

Stage 0 proves **native provider tool calls work in Pi**. The training data still
teaches a raw JSON envelope (`{"tool": ..., "arguments": ...}`) in assistant text;
`harness/lib/envelope.mjs` can detect and parse it. At Stage 1, check whether the
trained model emits native calls when Pi supplies tool schemas:

- If yes: native only; a text envelope is repaired by asking the model to retry.
- If no: add a small `harness/envelope-proxy/` that rewrites envelope text into
  native `tool_calls`, with Pi pointed at the proxy. Keep it out of this phase.

Do not change the Kaggle data or the queued preflight for this.
