# Pi harness design (companion host)

Status: **design approved; implementation of items marked "planned" is deferred until
after the trained model is benchmarked.** The existing harness under `harness/` has
Stage 0 passing (50/50 tests). Do not implement the planned MCP/context changes during
the Kaggle wait.

## Decision

Use stock [Pi](https://github.com/earendil-works/pi) 1.7.0 (MIT) as the whole harness.
Do not fork it, do not build a Rust app, and do not build a custom frontend.
Customization is configuration + small local extensions in this repo.

Pi is installed **globally** (user-approved exception to the usual no-global-install
rule):

```powershell
npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.7.0
```

Node 26.13.0 / npm 11.20.0 and `uv`/`uvx` are already present locally.

**Only hard rule: no paid services without explicit approval.** Everything else in
this document is a preference, not a hidden rule. If a capability is unavailable, say
so out loud and explain why instead of quietly dropping it.

## Global vs local

Rule: **engines are global and version-pinned; project source is local and tracked;
personal state is local and gitignored.**

| Thing | Where | Why |
|---|---|---|
| Pi CLI (the engine) | Global, pinned `1.7.0` | One `pi` on PATH; `--agent-dir` isolates state per project |
| Node / npm / `uv`/`uvx` | Global (already present) | Pi and MCP runtime |
| `llama.cpp` / `llama-server` | Global tool directory on PATH — **version and path still unverified** | Shared inference engine; no per-project copies |
| Extensions, system prompt, skills, persona card, launcher, tests | Repo, tracked | Project source; must version with the project |
| Kaggle configs, notebooks, scripts, docs | Repo, tracked | Already the case |
| Pi agent dir (`models.json`, `mcp.json`, sessions, `tools.log`) | Gitignored, per project | Credentials and conversation history |
| `pi-web-search`, `pi-web-fetch` | Gitignored under `.superpowers/kokomi-pi/packages/`; pins in tracked `harness/packages.json` | Runtime dependencies, not our source |
| `reach-mcp` (pinned `0.7.7`) | Launched by `uvx` as a child process; **no global install, no account, no keys** | Free core works keyless; X is off |
| Headless Chromium for JS pages | Local runtime cache in the package dir | Large binary, not a global install |
| Memory store | Gitignored, per project | Private data |
| GGUF weights | Shared user-level model cache, gitignored | Large; reuse rather than duplicate |

Keep the Python training stack in `.superpowers/*-venv`: torch/CUDA, Unsloth, and
TRL have conflicting dependencies and are only used here.

## Layout

Tracked in this repo:

```
harness/
  README.md                  # operator runbook
  system-prompt.md           # short tool/safety rules ONLY, no identity claims
  run.ps1                    # launcher with all flags
  packages.json              # pinned third-party Pi package versions/commits
  settings.template.json     # DDG-only search config, no keys
  mcp.template.json          # PLANNED: single read-only reach server entry
  persona-card.md            # editable surface traits (tone, hobbies)
  extensions/
    permissions.ts           # tool allowlist, path/domain gates, audit log
    companion-tools.ts       # only the tools we still write ourselves
    state.ts                 # current-state injection on every run
  lib/
    paths.mjs                # path containment (testable, no Pi dependency)
    gate.mjs                 # tool-call decision (testable, no Pi dependency)
    tools.mjs                # notes/memory/time logic (testable, injectable I/O)
    state.mjs                # current-state block (testable)
    envelope.mjs             # JSON-envelope parse/detect
  skills/
    persona-card/SKILL.md     # documentation; launcher does not pass --skill
  tests/                     # node --test unit tests + mock endpoint
```

Gitignored personal state and pinned runtime data:

```
.superpowers/kokomi-pi/agent/   # models.json, mcp.json, sessions, tools.log
.superpowers/kokomi-pi/memory/  # memory store (private data, never committed)
.superpowers/kokomi-pi/models/  # GGUF files
.superpowers/kokomi-pi/packages/# pinned Pi packages + Chromium cache
```

## Launch shape (current vs planned)

**Current implemented launcher** (`harness/run.ps1`): `--agent-dir`, `-ne`, `--no-mcp`,
`--system-prompt`, three explicit `-e` extensions, two explicit `-e` web packages,
`--no-builtin-tools`, a 10-name `--tools` allowlist, `--model kokomi-local/kokomi-q4`,
`--api-key local`.

**Planned after benchmarking** — enable only `reach-mcp`, read-only, no paid services:

```powershell
# one-time, inside the isolated agent dir
pi --agent-dir <agent-dir> mcp add reach --exposure direct -- uvx reach-mcp --transport stdio

# launcher flags
pi --agent-dir <agent-dir> -ne -na `
  -e builtin:mcp `
  -e <our extensions and pinned web packages> `
  --no-builtin-tools `
  -t 'mcp__reach__*,search_web,read_url_content,find_text_in_url_content,summarize_url_content,web_fetch,notes_read,notes_write,memory_recall,memory_remember,current_time' `
  --model kokomi-local/kokomi-q4 --api-key local
```

Verified facts (read-only audit of installed Pi 1.7.0):

- `pi mcp add` writes to **`<agent-dir>/mcp.json`** when `--agent-dir` is used — not
  to `~/.pi/agent`. `-l` writes to `<cwd>/.pi/mcp.json` and requires project trust;
  prefer the agent-dir file and pass `-na` to ignore project config.
- `-ne` removes built-in extensions too, so `-e builtin:mcp` is required. Do **not**
  pass `--no-mcp`. `-t 'mcp__reach__*'` is a pattern that filters MCP tools.
- MCP tool names are `mcp__<server>__<tool>`: `mcp__reach__list_sources`,
  `mcp__reach__search`, `mcp__reach__fetch_content`, `mcp__reach__read_url`,
  `mcp__reach__synthesize`. Verify live with `pi mcp list --json`.
- Pi has **no server-level read-only flag**. `readOnlyHint` is a hint, not enforcement.
  The permission gate is the boundary; also block `list_mcp_resources`,
  `list_mcp_resource_templates`, `read_mcp_resource`.
- Windows: `uvx` is at `C:\Users\Azelf\.local\bin\uvx.exe`; ensure that path is on
  PATH, or use an absolute `command` in `mcp.json`. Always pass `--transport stdio`.
  If `mcp` 2.x breaks uvx, pin `mcp<2` via `UV_CONSTRAINT`.

`models.json` points at llama-server. **Planned change:** `contextWindow: 32768`
(then measure `65536`), with a matching llama-server `-c` value. Training used
`max_seq_length=2048` — that is training length, not inference context.

## What makes it Kokomi instead of a coder

1. **Identity stays in the weights.** `system-prompt.md` contains no name, gender,
   spouse, or persona claims. It only states tool rules, honesty, and the fiction
   boundary.
2. **Default coding tools are gone.** No shell, no unrestricted file write/edit.
3. **All tools are host-enforced**, including MCP tools. Confirmations and logging
   live in `permissions.ts`, never in the model's judgment.
4. **`persona-card.md`** holds only editable surface traits. `state.ts` appends the
   card and a current-state block to the system prompt on every run. Pi's own
   compaction summary is never overridden.
5. **Search-first behavior** for new or specific facts (e.g. Qwen3.8 questions) is
   a host instruction to verify before denying — not memorized facts.

## Tool set

| Tool | Source | Purpose | Gate |
|---|---|---|---|
| `search_web` | pi-web-search | DuckDuckGo HTML discovery | no confirm; logged; rate-limited |
| `read_url_content` | pi-web-search | Static HTTP read → bounded Markdown | domain allowlist; no confirm |
| `find_text_in_url_content` | pi-web-search | Literal search in a snapshot | domain allowlist |
| `summarize_url_content` | pi-web-search | Focused answer from one page via local model | confirm |
| `web_fetch` | pi-web-fetch | Headless Chrome + trafilatura for JS pages | domain allowlist; confirm |
| `notes_read` / `notes_write` | ours | Notes under the notes root | path allowlist; write confirms |
| `memory_recall` / `memory_remember` | ours | Private memory store | recall read-only; remember confirms |
| `current_time` | ours | Local date/time | none |
| `mcp__reach__list_sources`, `__search`, `__fetch_content`, `__read_url`, `__synthesize` | reach-mcp (planned) | Fresh Reddit/YouTube/HN/GitHub/etc. sources and page reads | exact allowlist; domain/private-host checks; read-only only |

**Known defect (fix in harness phase):** `gate.mjs` puts `memory_recall` in
`PATH_TOOLS` and requires `args.name`, but the registered tool takes `args.query`.
Every legitimate recall call is currently blocked. Do not claim memory recall works
until this is fixed and tested.

**Source decision:** Reddit and YouTube are the priority (both keyless in reach-mcp
free core). Other sources are bonus. **X is dropped entirely** — no cookies, no login,
no alternate account. Agent Reach is backup only; no paid services without approval.
Keep `pi-web-search` (DDG HTML discovery) and `pi-web-fetch` (JS pages).

Explicitly out of scope: shell execution, arbitrary file access, email, calendar,
autonomous actions, image generation, and Rust/GUI work.

## Known risks and assumptions (do not treat as settled)

- **Tool-call format + invented tools.** Training data teaches a raw JSON envelope
  and 12 invented tool names (`get_weather`, `add_reminder`, etc.). The host exposes
  different names. Decide alias/remap or native-tool repair only after the benchmark.
- **llama.cpp pin.** Design says "pinned" but no version, path, or install command is
  verified yet. Record it before Stage 1.
- **32K/64K context is unmeasured** on this RTX 3050 6 GB / 16 GB RAM. The user's 4B
  Q4 128K result is a report, not a measurement of this model/runtime. Measure with
  KV-cache quantization off first; keep retrieval/compaction regardless.
- **Windows path containment** is case-sensitive and does not resolve junctions,
  symlinks, 8.3 short names, or alternate data streams. Audit before trusting it as
  a hard boundary.
- **Agent dir caching.** Three extensions cache `PI_CODING_AGENT_DIR` at module load;
  Pi's own source warns against this. Prefer setting the env var before launch.
- **Print/JSON mode has no UI**, so confirm tools fail closed there. Interactive
  launcher is the supported path.
- Web research claims (Reddit API terms, Nitter, etc.) came from DuckDuckGo search
  results and are not independently verified in this repo.

## Verification stages

- **Stage 0 — done.** Mock endpoint proved flags, tool allowlist, blocked-call
  logging, confirmations, and state injection. 50/50 tests pass.
- **Stage 1 — after base GGUF exists.** Real llama-server, no adapter. Probe native
  tool calls, 8K/16K/32K/64K context with KV-cache quantization off, memory ceiling.
- **Stage 2 — after final Q4 GGUF.** Benchmark everything: web research (Reddit,
  YouTube, live pages), file generation, general assistant capability, tool calling,
  persona/voice, "new thing doesn't exist" false denial, compaction continuity.
  Fresh-info pass rule: a current correct answer grounded in real sources (Reddit,
  YouTube, other sites), sources mentioned preferably but not mandatorily, plus her
  own reasoning — do not over-trust reasoning from a 2B model; reward agreement across
  real sources and honest uncertainty when they conflict. Compare base vs adapter vs
  merged vs quantized. No distillation before this.
- **Stage 3 — planned harness upgrades.** Fix `memory_recall` gate bug, enable
  read-only reach-mcp, expand MCP allowlist, set context target, document llama.cpp
  pin. Only after user approval.

## Acceptance criteria (for Stage 3)

- `harness/run.ps1` starts a chat with selective read-only MCP; `--no-mcp` gone.
- No paid service, no X source, no login cookie anywhere in config.
- `system-prompt.md` contains no identity statements.
- Blocked calls are logged and have no side effect; `memory_recall({query})` works.
- `search_web` uses DDG HTML; `web_fetch` renders JS pages; `mcp__reach__search`
  returns fresh Reddit/YouTube results with no keys.
- Compaction preserves current-state; persona card edits are visible without retraining.
- No personal state, sessions, memory, models, or credentials are committed.

## Non-goals for this phase

Rust, GUI/desktop window, images/vision, second model sizes, retraining, distillation,
paid services, X access, and any change to the queued Kaggle preflight or full-run
gating.
