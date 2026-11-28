# Pi harness design (companion host)

Status: **draft for approval**. Nothing installed or implemented yet.

## Decision

Use stock [Pi](https://github.com/earendil-works/pi) (MIT) as the whole harness.
Do not fork it, do not build a Rust app, and do not build a custom frontend yet.
Customization is configuration + small local extensions in this repo.

Pi is installed **globally** (user-approved exception to the usual no-global-install
rule):

```powershell
npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.7.0
```

Pin that exact version. Node 26.13.0 / npm 11.20.0 are already present locally.

## Global vs local

Rule: **engines are global and version-pinned; project source is local and tracked;
personal state is local and gitignored.**

| Thing | Where | Why |
|---|---|---|
| Pi CLI (the engine) | Global, pinned `1.7.0` | One `pi` on PATH; `--agent-dir` isolates state per project |
| Node / npm | Global (already present) | Pi runtime |
| `llama.cpp` / `llama-server` | Global tool directory on PATH, pinned | Shared inference engine; no per-project copies |
| Extensions, system prompt, skills, persona card, launcher, tests | Repo, tracked | Project source; must version with the project |
| Kaggle configs, notebooks, scripts, docs | Repo, tracked | Already the case |
| Pi agent dir (sessions, auth, `models.json`, logs) | Gitignored, per project | Credentials and conversation history |
| Memory store | Gitignored, per project | Private data |
| GGUF weights | Shared user-level model cache, gitignored | Large; reuse rather than duplicate |

Keep the Python training stack in `.superpowers/*-venv`: torch/CUDA, Unsloth, and
TRL have conflicting dependencies and are only used here. Globalize stable
standalone engines, not fragile dependency graphs.

## Layout

Tracked in this repo:

```
harness/
  README.md                  # operator runbook
  system-prompt.md           # short tool/safety rules ONLY, no identity claims
  run.ps1                    # launcher with all flags
  persona-card.md            # editable surface traits (tone, hobbies)
  extensions/
    permissions.ts           # tool allowlist, path gates, confirmations, audit log
    companion-tools.ts       # narrow tools
    state.ts                 # current-state injection on compaction
  lib/
    paths.mjs                # path containment (testable, no Pi dependency)
    gate.mjs                 # tool-call decision (testable, no Pi dependency)
    tools.mjs                # tool logic (testable, injectable I/O)
    state.mjs                # current-state block (testable)
    envelope.mjs             # JSON-envelope parse/detect
  skills/
    persona-card/SKILL.md     # makes the editable card available on demand
  tests/                     # node --test unit tests + mock endpoint
```

Gitignored personal state and pinned runtime data:

```
.superpowers/kokomi-pi/agent/   # Pi --agent-dir: models.json, auth.json, sessions,
                                # tools.log
.superpowers/kokomi-pi/memory/  # memory store (private data, never committed)
.superpowers/kokomi-pi/models/  # GGUF files
```

`--agent-dir .superpowers/kokomi-pi/agent` keeps Pi's state out of the user's normal
`~/.pi/agent`. Nothing in the repo depends on that directory existing; `run.ps1`
creates it.

## Launch shape

`harness/run.ps1` invokes roughly:

```
pi `
  --agent-dir <repo>/.superpowers/kokomi-pi/agent `
  -ne --no-mcp `
  --system-prompt <repo>/harness/system-prompt.md `
  -e <repo>/harness/extensions/permissions.ts `
  -e <repo>/harness/extensions/companion-tools.ts `
  -e <repo>/harness/extensions/state.ts `
  --no-builtin-tools `
  --tools web_search,web_fetch,notes_read,notes_write,memory_recall,memory_remember,current_time `
  --model kokomi-local/kokomi-q4
```

`-ne` disables discovered/configured/built-in extensions, so only ours load.
`--no-builtin-tools` removes `read`, `bash`, `edit`, `write`; `--tools` then declares
only our tools. The permissions extension re-checks the allowlist on every
`tool_call` as defense in depth.

`models.json` in the agent dir points at llama-server:

```json
{
  "providers": {
    "kokomi-local": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [{
        "id": "kokomi-q4",
        "api": "openai-completions",
        "reasoning": false,
        "input": ["text"],
        "contextWindow": 8192,
        "maxTokens": 1024
      }]
    }
  }
}
```

A ready-made `pi-llama-server` / `pi-llama-cpp` extension can replace this manual
entry if it proves easier — to be decided during the spike, not assumed.

## What makes it Kokomi instead of a coder

1. **Identity stays in the weights.** `system-prompt.md` contains no name, gender,
   spouse, or persona claims. It only states tool rules, honesty, and the fiction
   boundary. The LoRA is what makes her Kokomi.
2. **Default coding tools are gone.** No shell, no unrestricted file write/edit.
3. **Our tools are narrow** and host-enforced. Confirmations and logging live in
   `permissions.ts`, never in the model's judgment.
4. **`persona-card.md`** holds only editable surface traits. `state.ts` injects a
   short current-state block during compaction so long chats keep operational
   continuity (memory pointers, active project) without restating identity.

## Initial tool set

| Tool | Purpose | Gate |
|---|---|---|
| `web_search` | DuckDuckGo HTML endpoint (`html.duckduckgo.com/html/?q=`) → titles, URLs, snippets | confirm; log query |
| `web_fetch` | Fetch an allowlisted URL → truncated readable text | domain allowlist; confirm; log |
| `notes_read` | Read a text note under the notes directory | resolved-path allowlist |
| `notes_write` | Create/update a note under the notes directory | resolved-path allowlist + confirm |
| `memory_recall` | Search the private memory store for relevant facts | read-only |
| `memory_remember` | Append a fact to memory | confirm; timestamped entry |
| `current_time` | Local date/time/timezone | none |

Explicitly out of scope: shell execution, arbitrary file access, email, calendar,
code execution, autonomous actions, MCP servers, image generation.

## Main technical risk: tool-call format

Our SFT data teaches a **raw JSON envelope in the assistant text**
(`{"tool": ..., "arguments": ...}`). Pi's agent loop expects **native provider
tool calls**. This must be resolved before the harness can act.

Spike (first implementation task):

1. With a mock OpenAI-compatible endpoint, verify Pi's launcher, gates, logging,
   and compaction injection using native tool calls.
2. With the base Qwen3.5 GGUF behind llama-server, check whether the model emits
   native `tool_calls` when Pi supplies tool schemas.
3. If native calls work: no bridge; add a guard that asks the model to retry when
   it emits a text envelope.
4. If native calls do not work: add a small local proxy that rewrites envelope
   text into native `tool_calls`, with Pi pointed at the proxy. Keep the proxy in
   `harness/envelope-proxy/` with its own tests. Do not hack Pi's streaming hooks
   unless the proxy proves impractical.

Record the outcome in `harness/README.md`. Do not change the Kaggle training data
or the queued preflight for this.

## Verification stages

- **Stage 0 — mock endpoint.** Scripted responses. Prove flags, tool allowlist,
  blocked-call logging, confirmations, and current-state compaction work.
- **Stage 1 — base GGUF.** Real llama-server, no adapter. Prove conversation and
  the tool-call decision from the spike.
- **Stage 2 — final Q4 GGUF.** Persona consistency without a system prompt,
  tool-call reliability, memory recall, and compaction continuity.

## Acceptance criteria

- `harness/run.ps1` starts a chat against a local endpoint with one command.
- `system-prompt.md` contains no identity statements.
- Built-in `read`/`bash`/`edit`/`write` are absent; only the seven tools above are
  declared.
- A blocked call produces a log entry and no side effect.
- `web_search` uses the DuckDuckGo HTML endpoint, not a direct guessed URL.
- Compaction preserves a current-state section.
- No personal state, sessions, memory, or models are committed.

## Non-goals for this phase

Rust, GUI/desktop window, second model sizes, retraining, and any change to the
Kaggle preflight or full-run gating.
