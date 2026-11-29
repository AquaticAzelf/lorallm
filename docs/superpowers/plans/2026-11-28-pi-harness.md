# Pi Companion Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn stock Pi into the local host for the Kokomi LoRA, with built-in coding tools removed, a small set of host-gated companion tools, and state that survives compaction — without touching the Kaggle training pipeline.

**Architecture:** Pi is installed globally and pinned; all customization lives in `harness/` in this repo as a short identity-free system prompt, three TypeScript extensions, and plain `.mjs` logic modules that can be unit-tested with `node --test`. Pi's `--agent-dir` isolates sessions/credentials in a gitignored directory, and a shared `models.json` points at a local llama-server. A mock OpenAI-compatible endpoint proves the whole loop before a trained GGUF exists.

**Tech Stack:** Pi CLI `1.7.0` (TypeScript extensions via jiti), Node 26.13.0 / npm 11.20.0, `node --test`, PowerShell launcher, DuckDuckGo HTML for search, llama.cpp `llama-server` (OpenAI-compatible).

**Spec:** `docs/pi_harness_design.md`

**Status note:** Tasks 1–7 were completed under the pre-MCP design (Stage 0 passed,
50/50 tests). The user has since approved Reach MCP, 32K minimum context, and a
post-benchmark upgrade phase. Those changes are specified in **Deferred work** at the
end of this plan; do not implement them during the Kaggle wait.

## Global Constraints

- Install only two things globally: Pi via `npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.7.0`, and llama.cpp in a pinned PATH directory. Node/npm are already present.
- Never globally install the Python training stack; it stays in `.superpowers/train-venv`, `.superpowers/venv`, `.superpowers/kaggle-venv`.
- Pi agent dir is `<repo>/.superpowers/kokomi-pi/agent`; the whole `.superpowers/` tree is already gitignored.
- Identity facts (Sangonomiya Kokomi, she/her, Azelf he/him/his, married) belong in the LoRA weights. `harness/system-prompt.md` must contain **none** of those strings.
- Built-in tools `read`, `bash`, `edit`, `write` must be absent from every launch.
- Web search uses the DuckDuckGo HTML endpoint via `pi-web-search`, pinned at git commit `7162f4db48001284f348cfce0f90338130f763d9`, with `backends: ["duckduckgo"]` and no API key.
- `pi-web-fetch` is pinned at npm version `1.1.0`; both packages live in gitignored `.superpowers/kokomi-pi/packages/` and are loaded with explicit `-e` paths.
- Do not modify Kaggle notebooks, configs, datasets, or the queued preflight kernel.
- All tool side effects are host-gated: allowlist + path containment + confirmation where marked + an append-only audit log.
- Reach MCP (`reach-mcp`, PyPI `0.7.7`, MIT) is the approved fresh-source tool. Reddit
  and YouTube are the priority, other sources are bonus. **X is dropped entirely** —
  no cookies, no logins, no alternate account. No paid services without explicit
  approval.
- Target inference context is **32768** (test `65536`); training `max_seq_length=2048`
  is a different setting. Measure context on the exact runtime; keep retrieval and
  compaction.
- Do not assume: verify flags, tool names, memory, context and versions in the exact
  runtime. If a capability is unavailable, say so out loud instead of silently
  hard-ruling it away. The only hard rule is "no paid services without asking".

## Review Focus

- **Identity leaking into the system prompt** — a reviewer would expect Kokomi's identity to come only from weights. Pinned by the forbidden-string test in Task 4.
- **A built-in tool slipping into the tool set** — a reviewer would expect `bash`/`write` to be unreachable even if a flag is mistyped. Pinned by the launch-flag test in Task 1 and the unknown-tool gate test in Task 2.
- **Path traversal in notes or memory** — a reviewer would expect `../` and absolute paths outside the root to be refused. Pinned by the containment tests in Task 2.
- **A write or network action happening without confirmation** — a reviewer would expect `notes_write`, `memory_remember`, and `web_fetch` to require confirmation. Pinned by the `needsConfirm` assertions in Task 2.
- **Compaction dropping the current-state block or restating identity** — a reviewer would expect continuity without a persona dump. Pinned by the compaction tests in Task 5.
- **A fresh fact being denied because it is newer than training** — a reasonable person
  expects "let me check" rather than "that doesn't exist". Pinned by the post-training
  benchmark in Deferred Task 11.
- **A tool that is registered but unreachable because the gate uses the wrong argument**
  — `memory_recall({query})` is currently blocked by a `name` requirement. Pinned by
  Deferred Task 8.
- **MCP tools bypassing the host boundary** — a reasonable person expects read-only
  sources and no X/login data. Pinned by Deferred Task 9.

---

## File Structure

```
harness/
  README.md                     # operator runbook + spike decision
  system-prompt.md              # tool/safety rules only
  run.ps1                       # single-command launcher
  models.template.json          # local llama-server provider template
  packages.json                 # pinned versions/commits for the two web packages
  settings.template.json        # DDG-only search config, no keys
  persona-card.md               # editable surface traits
  lib/
    paths.mjs                   # isPathAllowed(root, candidate)
    gate.mjs                    # ALLOWED_TOOLS, CONFIRM_TOOLS, evaluateToolCall()
    tools.mjs                   # OUR TOOL_NAMES, notes, memory, time (no web I/O)
    state.mjs                   # buildCurrentStateBlock(), mergeStateIntoSummary()
    envelope.mjs                # parseEnvelope(), looksLikeEnvelope()
  extensions/
    permissions.ts              # tool_call gate + audit log
    companion-tools.ts          # registers only the five tools we still write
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

- [x] **Step 1: Write the failing launch-flag test**

`harness/tests/launch.test.mjs` reads `harness/run.ps1` as text and asserts it contains, literally: `--agent-dir`, `-ne`, `--no-mcp`, `--system-prompt`, `-e` for each of `permissions.ts`, `companion-tools.ts`, `state.ts`, `pi-web-search`, `pi-web-fetch`, `--no-builtin-tools`, `--tools`, `--model kokomi-local/kokomi-q4`. It asserts the `--tools` line contains each of `search_web`, `read_url_content`, `find_text_in_url_content`, `summarize_url_content`, `web_fetch`, `notes_read`, `notes_write`, `memory_recall`, `memory_remember`, `current_time`, and does **not** contain `bash`, `edit`, or a bare `write`.

- [x] **Step 2: Run it to verify it fails**

Run: `node --test harness/tests/launch.test.mjs`
Expected: FAIL — `harness/run.ps1` does not exist.

- [x] **Step 3: Install Pi globally and verify**

Run: `npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.7.0`
Then: `pi --version`
Expected: `1.7.0`.
Then: `pi --help`
Expected: the flags listed in Step 1 are present in this version. If any flag is absent, stop and record the actual name in `harness/README.md` before proceeding.

- [x] **Step 4: Create the launcher and template**

Create `harness/models.template.json` with provider `kokomi-local`, `baseUrl` `http://127.0.0.1:8080/v1`, `api` `openai-completions`, `apiKey` `local`, and one model `kokomi-q4` with `reasoning: false`, `input: ["text"]`, `contextWindow: 8192`, `maxTokens: 1024`.

Create `harness/run.ps1` that resolves the repo root from its own location, creates `.superpowers/kokomi-pi/agent` and `.superpowers/kokomi-pi/packages`, copies `models.template.json` to the agent dir as `models.json` and `settings.template.json` as `settings.json` **only if absent**, then invokes `pi` with all Step 1 flags — including the two `-e` package paths — and forwards any extra arguments.

- [x] **Step 5: Run the test and verify**

Run: `node --test harness/tests/launch.test.mjs`
Expected: PASS.

- [x] **Step 6: Commit**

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
  - `ALLOWED_TOOLS: ReadonlySet<string>` — the ten tool names listed in Task 1
  - `CONFIRM_TOOLS: ReadonlySet<string>` — `notes_write`, `memory_remember`, `web_fetch`, `summarize_url_content`
  - `evaluateToolCall(input: { toolName: string; args: Record<string, unknown>; roots: { notes: string; memory: string } }): { allowed: boolean; reason: string; needsConfirm: boolean }`

- [x] **Step 1: Write failing tests for path containment**

`harness/tests/paths.test.mjs` asserts:
- `isPathAllowed('C:/data/notes', 'C:/data/notes/a.md') === true`
- `isPathAllowed('C:/data/notes', 'C:/data/notes/sub/a.md') === true`
- `isPathAllowed('C:/data/notes', 'C:/data/notes/../secret.md') === false`
- `isPathAllowed('C:/data/notes', 'C:/data/other/a.md') === false`
- `isPathAllowed('C:/data/notes', 'notes/../../a.md') === false`

- [x] **Step 2: Run to verify it fails**

Run: `node --test harness/tests/paths.test.mjs`
Expected: FAIL — module missing.

- [x] **Step 3: Implement `isPathAllowed`**

In `harness/lib/paths.mjs`, resolve both arguments with `node:path.resolve`, normalize separators, and accept only when the resolved candidate equals the root or begins with `root + path.sep`. Return `false` on any thrown input.

- [x] **Step 4: Run path tests**

Run: `node --test harness/tests/paths.test.mjs`
Expected: PASS (5 tests).

- [x] **Step 5: Write failing gate tests**

`harness/tests/gate.test.mjs` asserts:
- unknown tool `bash` → `{ allowed: false, needsConfirm: false }`
- known tool `search_web` with no path arg → `allowed: true`, `needsConfirm: false`
- `read_url_content` with an in-domain `args.url` → `allowed: true`, `needsConfirm: false`
- `read_url_content` with an out-of-domain `args.url` → `allowed: false`
- `web_fetch` → `needsConfirm: true`
- `summarize_url_content` → `needsConfirm: true`
- `notes_write` with `args.name` resolving inside the notes root → `allowed: true`, `needsConfirm: true`
- `notes_write` with `args.name` resolving outside the notes root → `allowed: false`
- `memory_remember` with a memory-root path → `needsConfirm: true`

- [x] **Step 6: Run to verify it fails**

Run: `node --test harness/tests/gate.test.mjs`
Expected: FAIL — module missing.

- [x] **Step 7: Implement the gate**

In `harness/lib/gate.mjs`, define the two sets and `evaluateToolCall`. Check membership in `ALLOWED_TOOLS` first, then domain-check `args.url` for the four web tools against a configurable allowlist (default: allow any http(s) for `search_web`, restrict reads/fetches to configured domains), then path-check `args.name` for notes/memory tools via `isPathAllowed`, then `needsConfirm` from `CONFIRM_TOOLS`. Return a human-readable `reason` for every denial.

- [x] **Step 8: Run gate tests**

Run: `node --test harness/tests/gate.test.mjs`
Expected: PASS (9 tests).

- [x] **Step 9: Add the Pi extension**

`harness/extensions/permissions.ts` subscribes to `tool_call`, calls `evaluateToolCall` with roots from an env/config value, calls `ctx.ui.confirm()` when `needsConfirm`, returns `{ block: true, reason }` on denial or declined confirmation, and appends `{ ts, tool, args, decision, reason }` to `<agent-dir>/tools.log`. It must fail closed when the decision cannot be made.

- [x] **Step 10: Commit**

```bash
git add harness
git commit -m "feat(pi-harness): host-enforced tool gates and audit log"
```

---

### Task 3: Pinned search packages and the tools we still write

**Files:**
- Create: `harness/packages.json`, `harness/settings.template.json`, `harness/lib/tools.mjs`, `harness/tests/tools.test.mjs`, `harness/tests/search-stack.test.mjs`, `harness/extensions/companion-tools.ts`

**Interfaces:**
- Consumes: `isPathAllowed` from Task 2, `-e` package paths from Task 1.
- Produces:
  - `harness/packages.json` pins `pi-web-search` to git commit `7162f4db48001284f348cfce0f90338130f763d9` and `pi-web-fetch` to npm `1.1.0`.
  - `harness/settings.template.json` sets `pi-web-search.backends` to `["duckduckgo"]` with no Brave key.
  - `TOOL_NAMES: string[]` — exactly `notes_read`, `notes_write`, `memory_recall`, `memory_remember`, `current_time` (the five tools we implement).
  - `notesRead(root, name, readFile?)`, `notesWrite(root, name, content, writeFile?)`, `memoryRecall(storeDir, query, deps?)`, `memoryRemember(storeDir, fact, now?, appendFile?)`, `currentTime(now?, timeZone?)`.

- [x] **Step 1: Write the failing pin/config test**

`harness/tests/search-stack.test.mjs` reads `harness/packages.json` and asserts the two exact pins above. It reads `harness/settings.template.json` and asserts `["pi-web-search"].backends` deep-equals `["duckduckgo"]` and that neither `braveApiKey` nor `BRAVE_SEARCH_API_KEY` appears anywhere in the file. It reads `harness/extensions/companion-tools.ts` and asserts it registers exactly the five `TOOL_NAMES`.

- [x] **Step 2: Run to verify it fails**

Run: `node --test harness/tests/search-stack.test.mjs`
Expected: FAIL — files missing.

- [x] **Step 3: Install and pin the two packages locally**

Clone `arcanemachine/pi-web-search` into `.superpowers/kokomi-pi/packages/pi-web-search` and check out commit `7162f4db48001284f348cfce0f90338130f763d9`. Install `pi-web-fetch@1.1.0` into `.superpowers/kokomi-pi/packages/pi-web-fetch` with `npm install --ignore-scripts` into that prefix. Do not add either to global Pi settings; `run.ps1` loads them with explicit `-e` paths. If `pi-web-fetch` needs Chromium, let it download into that gitignored package dir rather than installing a browser globally. `uv`/`uvx` are already on PATH.

- [x] **Step 4: Verify package tool names**

Run: `node --test harness/tests/search-stack.test.mjs`
Expected: PASS. Then grep the two installed package directories for `registerTool` declarations and confirm they expose `search_web`, `read_url_content`, `find_text_in_url_content`, `summarize_url_content`, and `web_fetch`; record the observed names in `harness/README.md` if they differ from the plan, and update `ALLOWED_TOOLS` and the launcher together.

- [x] **Step 5: Write failing tests for our remaining tools**

`harness/tests/tools.test.mjs` asserts:
- `TOOL_NAMES` deep-equals the five names in order.
- `notesRead` rejects a `../` name via `isPathAllowed` before calling the injected reader; an in-root name is read.
- `notesWrite` creates a file under the notes root via the injected writer.
- `memoryRecall` returns matching lines from an injected fake store.
- `memoryRemember` writes a line containing the fact, an ISO timestamp, and a trailing newline.
- `currentTime(new Date('2026-11-28T00:00:00Z'), 'UTC')` contains `2026-11-28`.

- [x] **Step 6: Run to verify it fails, then implement**

Run: `node --test harness/tests/tools.test.mjs` → FAIL (module missing).
Implement `harness/lib/tools.mjs` with injected I/O, no network or filesystem work at import time. Register the five tools in `harness/extensions/companion-tools.ts` with TypeBox `Type.Object` schemas. Rerun: `node --test harness/tests/tools.test.mjs` → PASS (6 tests).

- [x] **Step 7: Commit**

```bash
git add harness
git commit -m "feat(pi-harness): pin DDG search + headless fetch packages, keep local tools"
```

---

### Task 4: Identity-free prompt and editable persona card

**Files:**
- Create: `harness/system-prompt.md`, `harness/persona-card.md`, `harness/skills/persona-card/SKILL.md`, `harness/tests/persona.test.mjs`

**Interfaces:**
- Consumes: nothing.
- Produces: `harness/system-prompt.md` used by `run.ps1`; `harness/persona-card.md` with sections `## Tone`, `## Hobbies`, `## Boundaries`.

- [x] **Step 1: Write the failing identity-leak test**

`harness/tests/persona.test.mjs` reads `harness/system-prompt.md` and asserts it does **not** contain, case-insensitively: `Sangonomiya`, `Kokomi`, `she/her`, `Azelf`, `wife`, `husband`, `married`. It also asserts `harness/persona-card.md` contains the three required headings and that `harness/skills/persona-card/SKILL.md` has frontmatter with `name: persona-card` and a non-empty `description`.

- [x] **Step 2: Run to verify it fails**

Run: `node --test harness/tests/persona.test.mjs`
Expected: FAIL — files missing.

- [x] **Step 3: Write the prompt and card**

`harness/system-prompt.md`: only tool-use rules, honesty about uncertainty, the fiction boundary ("this is a persona, not a sentient being"), and a rule to prefer tools for changing information. Keep it under 20 lines. Do not mention any identity fact.

`harness/persona-card.md`: editable tone knobs, hobbies, and boundaries only — no name, pronouns, spouse, or role.

`harness/skills/persona-card/SKILL.md`: Agent Skills frontmatter plus an instruction to read `harness/persona-card.md` when asked about preferences.

- [x] **Step 4: Run the test**

Run: `node --test harness/tests/persona.test.mjs`
Expected: PASS.

- [x] **Step 5: Commit**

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

- [x] **Step 1: Write failing state tests**

`harness/tests/state.test.mjs` asserts:
- the block begins with `## Current state` and contains `Active project:` and `Memory pointers:`.
- the block contains none of `Kokomi`, `Azelf`, `she/her`, `wife`.
- `mergeStateIntoSummary('old summary', block)` returns a string containing both `old summary` and the block, with the block last.
- an empty `memoryPointers` array yields the literal `(none)`.

- [x] **Step 2: Run to verify it fails**

Run: `node --test harness/tests/state.test.mjs`
Expected: FAIL — module missing.

- [x] **Step 3: Implement `harness/lib/state.mjs`**

Build the block from the supplied fields only; never hard-code persona facts. `mergeStateIntoSummary` appends the block after any existing summary text.

- [x] **Step 4: Run state tests**

Run: `node --test harness/tests/state.test.mjs`
Expected: PASS (4 tests).

- [x] **Step 5: Add the compaction hook**

AMENDED after final review: overriding `session_before_compact` made Pi skip its own summarization and saved only a `(none)` block, destroying conversation continuity. Instead, `harness/extensions/state.ts` subscribes to `before_agent_start` and appends the persona card plus `buildCurrentStateBlock(...)` to `event.systemPrompt`; it also writes `current-state.json` on `session_start` when absent, deriving the project from the working directory and pointers from the memory store. Pi's default compaction stays intact. `mergeStateIntoSummary` remains available as a pure helper and is tested, but is no longer used by the hook.

- [x] **Step 6: Commit**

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
- Produces: `startMockServer(): Promise<{ url: string; close: () => Promise<void> }>`; GET `/v1/models` returns model id `kokomi-q4`; POST `/v1/chat/completions` returns one assistant message with a native `tool_calls` entry for `search_web` and arguments `{"query":"pi harness test"}`.

- [x] **Step 1: Write the failing mock-server test**

`harness/tests/mock-llama-server.test.mjs` starts the mock, asserts `GET /v1/models` includes `kokomi-q4`, posts a chat completion, and asserts the response has `choices[0].message.tool_calls[0].function.name === 'search_web'` and parseable JSON arguments.

- [x] **Step 2: Run to verify it fails**

Run: `node --test harness/tests/mock-llama-server.test.mjs`
Expected: FAIL — module missing.

- [x] **Step 3: Implement the mock server**

Use `node:http`. Return plain JSON, no streaming required for Stage 0. Return 404 for unknown paths.

- [x] **Step 4: Run the mock test**

Run: `node --test harness/tests/mock-llama-server.test.mjs`
Expected: PASS.

- [x] **Step 5: Write the Stage 0 integration test**

`harness/tests/stage0.test.mjs` starts the mock, writes a temporary agent dir with `models.json` pointing at the mock URL, then runs Pi in `--print` mode with the Task 1 flags and prompt `Search for pi harness test`. It asserts stdout contains a `search_web` result and does not contain a built-in-tool error. Skip with a clear message if `pi` is not on PATH.

- [x] **Step 6: Run Stage 0**

Run: `node --test harness/tests/stage0.test.mjs`
Expected: PASS, or SKIP only if Pi is absent. If it fails because a flag name differs, fix `harness/run.ps1` and the static test together, then rerun.

- [x] **Step 7: Commit**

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

- [x] **Step 1: Write failing envelope tests**

`harness/tests/envelope.test.mjs` asserts:
- `parseEnvelope('{"tool":"get_weather","arguments":{"city":"Lisbon"}}')` returns the parsed object.
- `parseEnvelope('Here you go: {"tool":"x","arguments":{}}')` returns `null` (not pure JSON).
- `parseEnvelope('not json')` returns `null`.
- `looksLikeEnvelope('{"tool":"x","arguments":{}}') === true`.
- `looksLikeEnvelope('plain answer') === false`.

- [x] **Step 2: Run to verify it fails**

Run: `node --test harness/tests/envelope.test.mjs`
Expected: FAIL — module missing.

- [x] **Step 3: Implement `harness/lib/envelope.mjs`**

`parseEnvelope` accepts only a whole-string JSON object with exactly `tool` (non-empty string) and `arguments` (plain object). `looksLikeEnvelope` trims and checks for a leading `{` and a `"tool"` key.

- [x] **Step 4: Run the tests**

Run: `node --test harness/tests/envelope.test.mjs`
Expected: PASS (5 tests).

- [x] **Step 5: Record the spike decision in `harness/README.md`**

Write sections: install commands (Pi global, llama.cpp pinned, the two pinned web packages), how to run `harness/run.ps1`, Stage 0/1/2 verification commands, the ten tools and their gates, and the search-stack fallbacks (DDG HTML only; no paid key in this phase), and a **Tool-call decision** section. Stage 0 establishes native tool calls work in Pi; Stage 1 (once a GGUF exists) checks whether the trained model emits native calls. If yes, record "native only — text envelopes are repaired by asking the model to retry". If no, record the plan for `harness/envelope-proxy/` and keep it out of this phase. Do not change Kaggle data either way.

- [x] **Step 6: Run the full harness test suite**

Run: `node --test harness/tests/*.test.mjs`
Expected: all PASS, no SKIP except Stage 0 when Pi is absent.

- [x] **Step 7: Commit**

```bash
git add harness
git commit -m "docs(pi-harness): envelope parsing, spike decision, operator runbook"
```


---

## Deferred work (post-benchmark, requires user approval)

These tasks are **not implemented**. Order (user decision): **Task 8 gate fix before
the benchmark**, then Task 11 benchmark, then Tasks 9/10/12. No Kaggle changes at any
point.

### Task 8: Fix the `memory_recall` gate bug

**Files:** `harness/lib/gate.mjs`, `harness/tests/gate.test.mjs`, `harness/extensions/companion-tools.ts`

- [ ] **Step 1: Write a failing test for a valid recall call.** `evaluateToolCall` with
  `toolName: "memory_recall"` and `args: { query: "oat milk" }` must return
  `allowed: true`, `needsConfirm: false`.
- [ ] **Step 2: Run it and confirm RED.**
- [ ] **Step 3: Remove `memory_recall` from `PATH_TOOLS` (or validate `query` instead
  of `name`) so query-only tools are not path-gated. Keep `notes_read`/`notes_write`
  and `memory_remember` path-checked.**
- [ ] **Step 4: Run the full suite; expect all green (currently 50 tests plus the new one).**
- [ ] **Step 5: Commit.**

### Task 9: Enable selective, read-only Reach MCP

**Files:** `harness/mcp.template.json`, `harness/run.ps1`, `harness/lib/gate.mjs`,
`harness/tests/launch.test.mjs`, `harness/tests/gate.test.mjs`, `harness/README.md`

- [ ] **Step 1: Write failing tests.** Launcher must contain `-e builtin:mcp`, `-na`,
  `-t 'mcp__reach__*,...'`, and must **not** contain `--no-mcp`. Gate must allow exactly
  `mcp__reach__list_sources`, `__search`, `__fetch_content`, `__read_url`,
  `__synthesize`, and must block MCP resource tools and every X/login source.
- [ ] **Step 2: Run and confirm RED.**
- [ ] **Step 3: Add `harness/mcp.template.json` with a single `reach` server entry:**
  `uvx reach-mcp@0.7.7 --transport stdio` (user-approved pin), `--exposure direct`. Copy it to
  `<agent-dir>/mcp.json` only when absent. Verify with `pi --agent-dir <dir> mcp list --json`.
- [ ] **Step 4: Update the launcher flags from the design doc. Keep `-ne`; add
  `-e builtin:mcp`; add `mcp__reach__*` to the `--tools` allowlist; keep
  `--no-builtin-tools`. Ensure `C:\Users\Azelf\.local\bin` is on PATH.**
- [ ] **Step 5: Extend `gate.mjs`: add the five MCP names to `ALLOWED_TOOLS`, apply
  `URL_TOOLS` domain/private-host checks to `read_url`/`fetch_content`, and add an
  explicit source allowlist for query-only tools (no X source, no `AUTH_TOKEN`/`CT0`).**
- [ ] **Step 6: Run full suite; expect all green. Commit.**

### Task 10: Context target and llama.cpp pin

**Files:** `harness/models.template.json`, `harness/README.md`, `docs/pi_harness_design.md`

- [ ] **Step 1: Record the exact llama.cpp version, binary path and install command**
  (currently described as "pinned" but unverified).
- [ ] **Step 2: Change `contextWindow` to `32768` and document the matching
  `llama-server -c 32768` flag; keep a tested `65536` variant.**
- [ ] **Step 3: At Stage 1, measure 8K/16K/32K/64K with KV-cache quantization off,
  recording VRAM/RAM, tokens/sec, and quality on a fixed probe. Record results.**
- [ ] **Step 4: Commit only after measurement confirms the setting.**

### Task 11: Full post-training benchmark (before distillation)

**Files:** new `harness/benchmark/` with a case file and runner.

- [ ] **Step 1: Create held-out cases for every area the user requested:** web research
  (Reddit + YouTube freshness/source quality), file generation, general assistant
  capability, tool calling, persona/voice, "new thing doesn't exist" false denial
  (e.g. Qwen3.8-style questions answered from older Qwen3.5 data), and compaction
  continuity at 8K/16K/32K.
- [ ] **Step 2: Run the same cases against base model, adapter, FP16 master, and Q4 GGUF.**
- [ ] **Step 3: Pass rule for fresh-info cases (user decision):** a mix of both — a
  current, correct answer grounded in real sources (Reddit, YouTube, other relevant
  sites) with source mentions preferred but not mandatory, **plus her own reasoning**.
  Do not over-trust that reasoning: she is a very small model. Reward agreement across
  real sources and honest uncertainty when sources conflict.
- [ ] **Step 4: Record pass/fail and regressions. Only then consider distillation or
  new dataset work. Never distill from this agent.**

### Task 12: Next dataset upgrade (after benchmark, separate Kaggle run)

- [ ] Strip the 41 explicit refusal rows.
- [ ] Replace the 533 envelopes teaching 12 invented tool names with examples for the
  real tools actually exposed by the host.
- [ ] Raise research rows from 194; drop the ~1,182 code rows.
- [ ] Do not touch the queued preflight; resubmit only with explicit user approval.
