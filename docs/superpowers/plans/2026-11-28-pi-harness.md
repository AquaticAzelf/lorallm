# Pi Companion Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn stock Pi into the local host for the Kokomi LoRA, with built-in coding tools removed, a small set of host-gated companion tools, and state that survives compaction — without touching the Kaggle training pipeline.

**Architecture:** Pi is installed globally and pinned; all customization lives in `harness/` in this repo as a short identity-free system prompt, three TypeScript extensions, and plain `.mjs` logic modules that can be unit-tested with `node --test`. Pi's `--agent-dir` isolates sessions/credentials in a gitignored directory, and a shared `models.json` points at a local llama-server. A mock OpenAI-compatible endpoint proves the whole loop before a trained GGUF exists.

**Tech Stack:** Pi CLI `1.7.0` (TypeScript extensions via jiti), Node 26.13.0 / npm 11.20.0, `node --test`, PowerShell launcher, DuckDuckGo HTML for search, llama.cpp `llama-server` (OpenAI-compatible).

**Spec:** `docs/pi_harness_design.md`

## Global Constraints

- Install only two things globally: Pi via `npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.7.0`, and llama.cpp in a pinned PATH directory. Node/npm are already present.
- Never globally install the Python training stack; it stays in `.superpowers/train-venv`, `.superpowers/venv`, `.superpowers/kaggle-venv`.
- Pi agent dir is `<repo>/.superpowers/kokomi-pi/agent`; the whole `.superpowers/` tree is already gitignored.
- Identity facts (Sangonomiya Kokomi, she/her, Azelf he/him/his, married) belong in the LoRA weights. `harness/system-prompt.md` must contain **none** of those strings.
- Built-in tools `read`, `bash`, `edit`, `write` must be absent from every launch.
- Web search uses exactly `https://html.duckduckgo.com/html/?q=<encoded query>`.
- Do not modify Kaggle notebooks, configs, datasets, or the queued preflight kernel.
- All tool side effects are host-gated: allowlist + path containment + confirmation where marked + an append-only audit log.

## Review Focus

- **Identity leaking into the system prompt** — a reviewer would expect Kokomi's identity to come only from weights. Pinned by the forbidden-string test in Task 4.
- **A built-in tool slipping into the tool set** — a reviewer would expect `bash`/`write` to be unreachable even if a flag is mistyped. Pinned by the launch-flag test in Task 1 and the unknown-tool gate test in Task 2.
- **Path traversal in notes or memory** — a reviewer would expect `../` and absolute paths outside the root to be refused. Pinned by the containment tests in Task 2.
- **A write or network action happening without confirmation** — a reviewer would expect `notes_write`, `memory_remember`, and `web_fetch` to require confirmation. Pinned by the `needsConfirm` assertions in Task 2.
- **Compaction dropping the current-state block or restating identity** — a reviewer would expect continuity without a persona dump. Pinned by the compaction tests in Task 5.

---

## File Structure

```
harness/
  README.md                     # operator runbook + spike decision
  system-prompt.md              # tool/safety rules only
  run.ps1                       # single-command launcher
  models.template.json          # local llama-server provider template
  persona-card.md               # editable surface traits
  lib/
    paths.mjs                   # isPathAllowed(root, candidate)
    gate.mjs                    # ALLOWED_TOOLS, CONFIRM_TOOLS, evaluateToolCall()
    tools.mjs                   # TOOL_NAMES, DDG search, notes, memory, time
    state.mjs                   # buildCurrentStateBlock(), mergeStateIntoSummary()
    envelope.mjs                # parseEnvelope(), looksLikeEnvelope()
  extensions/
    permissions.ts              # tool_call gate + audit log
    companion-tools.ts          # registers the seven tools
    state.ts                    # session_before_compact hook
  skills/persona-card/SKILL.md
  tests/
    *.test.mjs                  # node --test unit tests
    mock-llama-server.mjs       # scripted OpenAI-compatible endpoint
```

---

### Task 1: Foundation, global install, launcher

**Files:**
- Create: `harness/README.md`, `harness/run.ps1`, `harness/models.template.json`, `harness/tests/launch.test.mjs`
- Modify: `docs/pi_harness_design.md` (layout already updated)

**Interfaces:**
- Consumes: nothing.
- Produces: `harness/run.ps1` launches Pi with the exact required flags; `harness/models.template.json` defines provider id `kokomi-local` and model id `kokomi-q4`.

- [ ] **Step 1: Write the failing launch-flag test**

`harness/tests/launch.test.mjs` reads `harness/run.ps1` as text and asserts it contains, literally: `--agent-dir`, `-ne`, `--no-mcp`, `--system-prompt`, `-e` for each of `permissions.ts`, `companion-tools.ts`, `state.ts`, `--no-builtin-tools`, `--tools`, `--model kokomi-local/kokomi-q4`. It also asserts the string `bash` does not appear as an enabled tool in the `--tools` line.

- [ ] **Step 2: Run it to verify it fails**

Run: `node --test harness/tests/launch.test.mjs`
Expected: FAIL — `harness/run.ps1` does not exist.

- [ ] **Step 3: Install Pi globally and verify**

Run: `npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.7.0`
Then: `pi --version`
Expected: `1.7.0`.
Then: `pi --help`
Expected: the flags listed in Step 1 are present in this version. If any flag is absent, stop and record the actual name in `harness/README.md` before proceeding.

- [ ] **Step 4: Create the launcher and template**

Create `harness/models.template.json` with provider `kokomi-local`, `baseUrl` `http://127.0.0.1:8080/v1`, `api` `openai-completions`, `apiKey` `local`, and one model `kokomi-q4` with `reasoning: false`, `input: ["text"]`, `contextWindow: 8192`, `maxTokens: 1024`.

Create `harness/run.ps1` that resolves the repo root from its own location, creates `.superpowers/kokomi-pi/agent`, copies `models.template.json` to that dir as `models.json` **only if absent**, then invokes `pi` with all Step 1 flags and forwards any extra arguments.

- [ ] **Step 5: Run the test and verify**

Run: `node --test harness/tests/launch.test.mjs`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add harness/ docs/pi_harness_design.md
git commit -m "feat(pi-harness): global Pi install, launcher, local provider template"
```

---

### Task 2: Host-enforced permission gates

**Files:**
- Create: `harness/lib/paths.mjs`, `harness/lib/gate.mjs`, `harness/tests/paths.test.mjs`, `harness/tests/gate.test.mjs`, `harness/extensions/permissions.ts`

**Interfaces:**
- Consumes: nothing from Task 1 except the tool-name list pinned in Task 3.
- Produces:
  - `isPathAllowed(root: string, candidate: string): boolean`
  - `ALLOWED_TOOLS: ReadonlySet<string>` — the seven tool names
  - `CONFIRM_TOOLS: ReadonlySet<string>` — `notes_write`, `memory_remember`, `web_fetch`
  - `evaluateToolCall(input: { toolName: string; args: Record<string, unknown>; roots: { notes: string; memory: string } }): { allowed: boolean; reason: string; needsConfirm: boolean }`

- [ ] **Step 1: Write failing tests for path containment**

`harness/tests/paths.test.mjs` asserts:
- `isPathAllowed('C:/data/notes', 'C:/data/notes/a.md') === true`
- `isPathAllowed('C:/data/notes', 'C:/data/notes/sub/a.md') === true`
- `isPathAllowed('C:/data/notes', 'C:/data/notes/../secret.md') === false`
- `isPathAllowed('C:/data/notes', 'C:/data/other/a.md') === false`
- `isPathAllowed('C:/data/notes', 'notes/../../a.md') === false`

- [ ] **Step 2: Run to verify it fails**

Run: `node --test harness/tests/paths.test.mjs`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement `isPathAllowed`**

In `harness/lib/paths.mjs`, resolve both arguments with `node:path.resolve`, normalize separators, and accept only when the resolved candidate equals the root or begins with `root + path.sep`. Return `false` on any thrown input.

- [ ] **Step 4: Run path tests**

Run: `node --test harness/tests/paths.test.mjs`
Expected: PASS (5 tests).

- [ ] **Step 5: Write failing gate tests**

`harness/tests/gate.test.mjs` asserts:
- unknown tool `bash` → `{ allowed: false, needsConfirm: false }`
- known tool `web_search` with no path arg → `allowed: true`, `needsConfirm: false`
- `web_fetch` → `needsConfirm: true`
- `notes_write` with `args.name` resolving inside the notes root → `allowed: true`, `needsConfirm: true`
- `notes_write` with `args.name` resolving outside the notes root → `allowed: false`
- `memory_remember` with a memory-root path → `needsConfirm: true`

- [ ] **Step 6: Run to verify it fails**

Run: `node --test harness/tests/gate.test.mjs`
Expected: FAIL — module missing.

- [ ] **Step 7: Implement the gate**

In `harness/lib/gate.mjs`, define the two sets and `evaluateToolCall`. Check membership in `ALLOWED_TOOLS` first, then check `args.name` for notes/memory tools (and a generic `args.path` if present) via `isPathAllowed` against the matching root, then `needsConfirm` from `CONFIRM_TOOLS`. Return a human-readable `reason` for every denial.

- [ ] **Step 8: Run gate tests**

Run: `node --test harness/tests/gate.test.mjs`
Expected: PASS (6 tests).

- [ ] **Step 9: Add the Pi extension**

`harness/extensions/permissions.ts` subscribes to `tool_call`, calls `evaluateToolCall` with roots from an env/config value, calls `ctx.ui.confirm()` when `needsConfirm`, returns `{ block: true, reason }` on denial or declined confirmation, and appends `{ ts, tool, args, decision, reason }` to `<agent-dir>/tools.log`. It must fail closed when the decision cannot be made.

- [ ] **Step 10: Commit**

```bash
git add harness
git commit -m "feat(pi-harness): host-enforced tool gates and audit log"
```

---

### Task 3: Companion tools

**Files:**
- Create: `harness/lib/tools.mjs`, `harness/tests/tools.test.mjs`, `harness/extensions/companion-tools.ts`

**Interfaces:**
- Consumes: `isPathAllowed` from Task 2.
- Produces:
  - `TOOL_NAMES: string[]` — exactly `web_search`, `web_fetch`, `notes_read`, `notes_write`, `memory_recall`, `memory_remember`, `current_time`
  - `buildSearchUrl(query: string): string`
  - `parseSearchHtml(html: string, limit = 5): Array<{ title: string; url: string; snippet: string }>`
  - `webSearch(query: string, fetchImpl?: typeof fetch): Promise<ReturnType<typeof parseSearchHtml>>`
  - `isDomainAllowed(url: string, allowlist: string[]): boolean`
  - `notesRead(root: string, name: string, readFile?: Function): Promise<string>`
  - `notesWrite(root: string, name: string, content: string, writeFile?: Function): Promise<void>`
  - `memoryRecall(storeDir: string, query: string, deps?: object): Promise<string[]>`
  - `memoryRemember(storeDir: string, fact: string, now?: Date, appendFile?: Function): Promise<string>`
  - `currentTime(now?: Date, timeZone?: string): string`

- [ ] **Step 1: Write failing tool tests**

`harness/tests/tools.test.mjs` asserts:
- `TOOL_NAMES` deep-equals the seven names in order.
- `buildSearchUrl('pi harness') === 'https://html.duckduckgo.com/html/?q=pi%20harness'`.
- `parseSearchHtml` on a fixture containing two `result__a` anchors returns two results with title/url/snippet.
- `webSearch` calls the injected `fetchImpl` exactly once with the DuckDuckGo URL.
- `isDomainAllowed('https://evil.example/x', ['example.com']) === false`; `isDomainAllowed('https://example.com/x', ['example.com']) === true`.
- `notesRead` rejects a `../` name via `isPathAllowed` before calling the injected reader; an in-root name is read.
- `memoryRemember` writes a line containing the fact, an ISO timestamp, and a trailing newline.
- `currentTime(new Date('2026-11-28T00:00:00Z'), 'UTC')` contains `2026-11-28`.

- [ ] **Step 2: Run to verify it fails**

Run: `node --test harness/tests/tools.test.mjs`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement `harness/lib/tools.mjs`**

Use `fetch` for DDG HTML with a small regex/HTML parse for `result__a` and `result__snippet`; inject all filesystem and fetch dependencies with defaults. Never perform network or filesystem work at import time. Keep each function under ~20 lines.

- [ ] **Step 4: Run tool tests**

Run: `node --test harness/tests/tools.test.mjs`
Expected: PASS (8 tests).

- [ ] **Step 5: Register the tools in Pi**

`harness/extensions/companion-tools.ts` calls `pi.registerTool()` once per `TOOL_NAMES` entry, with TypeBox `Type.Object` schemas matching each function's parameters, and delegates execution to the matching `lib/tools.mjs` function. It imports `TOOL_NAMES` so the allowlist cannot drift from the implementation.

- [ ] **Step 6: Verify registration statically**

Add to `harness/tests/tools.test.mjs`: read `harness/extensions/companion-tools.ts` and assert every name in `TOOL_NAMES` appears as a quoted string in the file. Run `node --test harness/tests/tools.test.mjs`; expected PASS.

- [ ] **Step 7: Commit**

```bash
git add harness
git commit -m "feat(pi-harness): seven narrow companion tools with injected I/O"
```

---

### Task 4: Identity-free prompt and editable persona card

**Files:**
- Create: `harness/system-prompt.md`, `harness/persona-card.md`, `harness/skills/persona-card/SKILL.md`, `harness/tests/persona.test.mjs`

**Interfaces:**
- Consumes: nothing.
- Produces: `harness/system-prompt.md` used by `run.ps1`; `harness/persona-card.md` with sections `## Tone`, `## Hobbies`, `## Boundaries`.

- [ ] **Step 1: Write the failing identity-leak test**

`harness/tests/persona.test.mjs` reads `harness/system-prompt.md` and asserts it does **not** contain, case-insensitively: `Sangonomiya`, `Kokomi`, `she/her`, `Azelf`, `wife`, `husband`, `married`. It also asserts `harness/persona-card.md` contains the three required headings and that `harness/skills/persona-card/SKILL.md` has frontmatter with `name: persona-card` and a non-empty `description`.

- [ ] **Step 2: Run to verify it fails**

Run: `node --test harness/tests/persona.test.mjs`
Expected: FAIL — files missing.

- [ ] **Step 3: Write the prompt and card**

`harness/system-prompt.md`: only tool-use rules, honesty about uncertainty, the fiction boundary ("this is a persona, not a sentient being"), and a rule to prefer tools for changing information. Keep it under 20 lines. Do not mention any identity fact.

`harness/persona-card.md`: editable tone knobs, hobbies, and boundaries only — no name, pronouns, spouse, or role.

`harness/skills/persona-card/SKILL.md`: Agent Skills frontmatter plus an instruction to read `harness/persona-card.md` when asked about preferences.

- [ ] **Step 4: Run the test**

Run: `node --test harness/tests/persona.test.mjs`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add harness
git commit -m "feat(pi-harness): identity-free system prompt and editable persona card"
```

---

### Task 5: Current-state compaction

**Files:**
- Create: `harness/lib/state.mjs`, `harness/tests/state.test.mjs`, `harness/extensions/state.ts`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `buildCurrentStateBlock(input: { activeProject: string; memoryPointers: string[]; now: Date }): string`
  - `mergeStateIntoSummary(summary: string, block: string): string`

- [ ] **Step 1: Write failing state tests**

`harness/tests/state.test.mjs` asserts:
- the block begins with `## Current state` and contains `Active project:` and `Memory pointers:`.
- the block contains none of `Kokomi`, `Azelf`, `she/her`, `wife`.
- `mergeStateIntoSummary('old summary', block)` returns a string containing both `old summary` and the block, with the block last.
- an empty `memoryPointers` array yields the literal `(none)`.

- [ ] **Step 2: Run to verify it fails**

Run: `node --test harness/tests/state.test.mjs`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement `harness/lib/state.mjs`**

Build the block from the supplied fields only; never hard-code persona facts. `mergeStateIntoSummary` appends the block after any existing summary text.

- [ ] **Step 4: Run state tests**

Run: `node --test harness/tests/state.test.mjs`
Expected: PASS (4 tests).

- [ ] **Step 5: Add the compaction hook**

`harness/extensions/state.ts` subscribes to `session_before_compact` and returns `{ compaction: { summary: mergeStateIntoSummary('', buildCurrentStateBlock(...)), firstKeptEntryId: event.preparation.firstKeptEntryId, tokensBefore: event.preparation.tokensBefore } }`. Do not depend on an undocumented `preparation.summary` field. Read the active project and memory pointers from a small JSON file in the agent dir; default to `(none)` when absent.

- [ ] **Step 6: Commit**

```bash
git add harness
git commit -m "feat(pi-harness): current-state block preserved through compaction"
```

---

### Task 6: Mock endpoint and Stage 0 integration

**Files:**
- Create: `harness/tests/mock-llama-server.mjs`, `harness/tests/mock-llama-server.test.mjs`, `harness/tests/stage0.test.mjs`

**Interfaces:**
- Consumes: `harness/run.ps1` from Task 1, tool names from Task 3.
- Produces: `startMockServer(): Promise<{ url: string; close: () => Promise<void> }>`; GET `/v1/models` returns model id `kokomi-q4`; POST `/v1/chat/completions` returns one assistant message with a native `tool_calls` entry for `web_search` and arguments `{"query":"pi harness test"}`.

- [ ] **Step 1: Write the failing mock-server test**

`harness/tests/mock-llama-server.test.mjs` starts the mock, asserts `GET /v1/models` includes `kokomi-q4`, posts a chat completion, and asserts the response has `choices[0].message.tool_calls[0].function.name === 'web_search'` and parseable JSON arguments.

- [ ] **Step 2: Run to verify it fails**

Run: `node --test harness/tests/mock-llama-server.test.mjs`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement the mock server**

Use `node:http`. Return plain JSON, no streaming required for Stage 0. Return 404 for unknown paths.

- [ ] **Step 4: Run the mock test**

Run: `node --test harness/tests/mock-llama-server.test.mjs`
Expected: PASS.

- [ ] **Step 5: Write the Stage 0 integration test**

`harness/tests/stage0.test.mjs` starts the mock, writes a temporary agent dir with `models.json` pointing at the mock URL, then runs Pi in `--print` mode with the Task 1 flags and prompt `Search for pi harness test`. It asserts stdout contains a `web_search` result and does not contain a built-in-tool error. Skip with a clear message if `pi` is not on PATH.

- [ ] **Step 6: Run Stage 0**

Run: `node --test harness/tests/stage0.test.mjs`
Expected: PASS, or SKIP only if Pi is absent. If it fails because a flag name differs, fix `harness/run.ps1` and the static test together, then rerun.

- [ ] **Step 7: Commit**

```bash
git add harness
git commit -m "test(pi-harness): mock llama endpoint and Stage 0 integration"
```

---

### Task 7: Envelope decision and operator runbook

**Files:**
- Create: `harness/lib/envelope.mjs`, `harness/tests/envelope.test.mjs`
- Modify: `harness/README.md`

**Interfaces:**
- Consumes: Stage 0 result from Task 6.
- Produces: `parseEnvelope(text: string): { tool: string; arguments: Record<string, unknown> } | null`; `looksLikeEnvelope(text: string): boolean`.

- [ ] **Step 1: Write failing envelope tests**

`harness/tests/envelope.test.mjs` asserts:
- `parseEnvelope('{"tool":"get_weather","arguments":{"city":"Lisbon"}}')` returns the parsed object.
- `parseEnvelope('Here you go: {"tool":"x","arguments":{}}')` returns `null` (not pure JSON).
- `parseEnvelope('not json')` returns `null`.
- `looksLikeEnvelope('{"tool":"x","arguments":{}}') === true`.
- `looksLikeEnvelope('plain answer') === false`.

- [ ] **Step 2: Run to verify it fails**

Run: `node --test harness/tests/envelope.test.mjs`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement `harness/lib/envelope.mjs`**

`parseEnvelope` accepts only a whole-string JSON object with exactly `tool` (non-empty string) and `arguments` (plain object). `looksLikeEnvelope` trims and checks for a leading `{` and a `"tool"` key.

- [ ] **Step 4: Run the tests**

Run: `node --test harness/tests/envelope.test.mjs`
Expected: PASS (5 tests).

- [ ] **Step 5: Record the spike decision in `harness/README.md`**

Write sections: install commands (Pi global, llama.cpp pinned), how to run `harness/run.ps1`, Stage 0/1/2 verification commands, the seven tools and their gates, and a **Tool-call decision** section. Stage 0 establishes native tool calls work in Pi; Stage 1 (once a GGUF exists) checks whether the trained model emits native calls. If yes, record "native only — text envelopes are repaired by asking the model to retry". If no, record the plan for `harness/envelope-proxy/` and keep it out of this phase. Do not change Kaggle data either way.

- [ ] **Step 6: Run the full harness test suite**

Run: `node --test harness/tests/*.test.mjs`
Expected: all PASS, no SKIP except Stage 0 when Pi is absent.

- [ ] **Step 7: Commit**

```bash
git add harness
git commit -m "docs(pi-harness): envelope parsing, spike decision, operator runbook"
```
