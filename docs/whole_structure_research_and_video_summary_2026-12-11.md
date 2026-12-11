# Folder Structure identification + trainability (folder-as-architecture research)

**Date:** 2026-12-11 · **Type:** research spike (no training/GPU/video generation)
**Inputs:** operator dictation, round-4 brief + urgent correction.

> **TERM CORRECTION (operator, authoritative): the term is "FOLDER STRUCTURE",
> not "Whole Structure".** Earlier dictation garbled several words ("whole
> structure", "written by a manager", "a piece she used on very large companies
> like OpenAI and Broad", "kind of freezing"). This document treats **folder
> structure** as the central term and the garbled phrases as triangulation clues
> to reinterpret, not phrases to request clarification on. Filename kept as
> briefed (`whole_structure_...`) to avoid breaking references.

---

## Job 1 — Identification: what "folder structure" means here

### Ranked candidates

| Rank | Candidate | Confidence | Evidence for | Evidence against / gaps |
|---|---|---|---|---|
| 1 | **The folder-as-architecture movement (2026): ICM paper + "Folder Is the Agent" essays/frameworks** — numbered folders as pipeline stages, `CLAUDE.md`/`AGENTS.md` routing maps, markdown context files; a lead/manager agent writes subtask files into folders, workers operate inside them | **~65%** the operator encountered this ecosystem (likely via video/essay summaries) | Literal phrase everywhere: ICM titled *"Folder Structure as Agent Architecture"* (arXiv:2603.16021, 2026-03-18); Every.to *"The Folder Is the Agent"* (dispatch layer: lead breaks task into files, daemon spawns workers "in the right folders"); ThinkWork docs *"Folder Is the Agent"* ("The folder tree is the architecture"); viral video *"Stop Building AI Agents. Use This Folder System Instead"* (2026-03-10, 23 min). Manager clue fits: lead/manager writes structure + subtask files, workers inherit folder context. Claim shape fits: "folder structure might be the next future of AI computing" is the movement's own thesis (folders *instead of* agent frameworks) | No primary link found to a woman exec at OpenAI/Broadcom pushing it; "she/OpenAI/Broad" clues remain unexplained residue (likely garble — see below) |
| 2 | **Filesystem-memory management agent** (academic variant of #1) | ~15% as the direct source; same family | *"Filesystem-Based Memory for LLM Agents"* (arXiv:2607.26637, 2026-07-29): a **management agent** integrates content into a folder tree and keeps it organized (5 taxonomy principles), search agent reads it, execution agent works from it. "Written by a manager" is almost literal here | Academic paper, unlikely viral surface for operator; no company/woman link |
| 3 | **Manager-work-order folder systems** (Praxis Triangle Mode; AgentTeams/AgentScope; munder-difflin Hive) | ~10% | Praxis: Manager agent "audits, plans, reviews, creates work orders" into per-agent folders (`work-orders/wo_implementer/…`); AgentTeams worker workspaces are folder trees with `spec.md` written by coordinator. Manager-writes-structure again central | Niche GitHub projects vs movement essays; no OpenAI/Broadcom/woman link found |
| 4 | **Karpathy's LLM Wiki folder schema** | ~5% | Schema file (`CLAUDE.md`/`AGENTS.md`) "sets the folder structure, how files are named", model maintains/reorganizes wiki folders (widely summarized Nov 2026) | Karpathy is male; wiki-keeping ≠ agent computing thesis; no company clues |
| 5 | **Holonic/holacratic orgs; OpenAI×Broadcom whole-system (round-4 first guess)** | <5% combined | Whole-system was superseded by the operator's own correction. Holacracy has no agent-era primary source tying it to these clues | No evidence found; kept only to show they were tested |

**Reinterpreting the residual clues.** "A piece she used on very large companies
like OpenAI and Broad" has no clean primary-source match in the folder-structure
ecosystem: no woman OpenAI/Broadcom exec was found publishing folder-structure
theses (Sarah Friar's OpenAI talks/pieces — Goldman Mar 2025 "agentic
organizations", Aug 2026 "full stack" piece naming Broadcom — were tested in
round 4's first pass and do not mention folder structures). Most plausible: the
noisy mic merged fragments from more than one thing the operator heard (a
folder-system video + general big-company agent talk), and "she" attaches to a
presenter the dictation didn't capture. The identification above rests on the
three clues that *do* triangulate cleanly: literal term, manager-writes-structure,
and "agents + folder structure = future" thesis. **What the operator probably
saw/heard:** a YouTube/creator video or essay in the folder-system genre
("Stop Building AI Agents. Use This Folder System Instead." and imitators were
the viral surface in 2026), possibly via ICM/"Folder Is the Agent" summaries.

### Top candidate properly: what it claims

**Core claim (ICM + Folder-Is-the-Agent lineage):** replace multi-agent
frameworks (message passing, orchestrator code) with a **folder tree + markdown
files**. Numbered folders = pipeline stages; a root routing file (Layer 0/1:
identity + "what task goes where, read which files, skip which") loads per
stage; reference material (stable rules/skills) sits in separate folders from
per-run working artifacts; handoffs are files in `output/` folders a human can
edit between stages. One capable agent reading the right file at the right
moment does work that otherwise needs a framework. ThinkWork productizes it
(specialist = folder with `CONTEXT.md`, routing table in root file); Qontext
applies it to company context repositories (one home per entity, link-don't-copy).

**Hype audit (short):**
- *Real:* context scoping (loading only stage-relevant files) attacks a measured
  failure — models degrade with irrelevant long context; inspectability and
  portability are genuine (same `AGENTS.md` folder works across Claude/Codex/
  Gemini in creator demos; plain text anyone can edit); zero-framework setup
  cost is real for sequential human-reviewed workflows.
- *Inflated:* universality. ICM's own limits section concedes real-time
  collaboration, high concurrency, and automated branching don't fit. Success
  rates in talks/videos (e.g. "95% task success" Backlog.md talk) are
  single-team anecdotes, not controlled comparisons. The filesystem-memory
  paper's whole point is that agents' self-built taxonomies violate the
  organization principles as stores grow — maintenance is the hard part, and
  folder structure does not solve it, it relocates it.
- *Verdict:* real practice and real niche (sequential, inspectable, single-user
  agent work), inflated as "the future of AI computing" generally. The durable
  kernel underneath the hype is a *skill*: designing, navigating, and
  maintaining folder/file structures — which is independently measured as a
  weak point of coding agents (Job 1b).

---

## Job 1b — Can we train on that? (our constraints: one 4B, model-only llama.cpp, no runtime manager)

Two layers must be separated. **Folder structure as runtime infrastructure**
(files a harness loads for the model) bends the model-only rule — at deployment
nobody loads folders for our GGUF. **Folder structure as a skill in the weights**
(planning a tree, routing tasks to folders, placing files, maintaining
structure) is fully trainable and squarely inside our rules. We train the skill.

### Design: "FolderPlan" data sector (structure-first repo work)

All rows: pinned ChatML template, masked loss (`scripts/masked_dataset.py`),
`enable_thinking=false` primary format. Every row's structure claims are
machine-verified *before* training; verifiers are never loosened.

- **F1 Scaffold-from-spec (~40%):** user gives a short product spec → assistant
  emits (a) a folder-tree manifest (dependency-layered, ≤25 paths), then
  (b) small file contents in dependency order (each file ≤~60 lines, template
  families with randomized names/functions). *Verifier:* tree matches the
  generated ground-truth tree exactly (paths + file roles); files compile/import
  in a temp dir; spec tests (generated alongside) pass by execution.
- **F2 Structure-maintenance edits (~30%):** given an existing tree and request
  ("move X under Y", "add feature Z in the right place") → assistant emits a
  tree-diff manifest + edited files with imports/paths updated. *Verifier:*
  structural oracle — no upward/circular imports, one responsibility per folder,
  updated paths resolve; generated tests pass; untouched files byte-identical
  outside the diff scope.
- **F3 Folder-routing tasks (~20%, ICM-in-one-head):** prompt contains a folder
  map + routing table (task → folder → read-these-files) and a task → assistant
  routes correctly, cites only files that exist in the map (grounding check),
  and writes its output artifact to the correct folder section. *Verifier:*
  path correctness vs routing table; invented-path count = 0 required.
- **F4 Manager-artifact rows (~10%):** multi-step goal → short plan manifest
  (subtasks with done-criteria + target folders) → execute subtask 1 → verify
  against criteria → status-log line. Trains manager behavior as *output
  discipline* (plan/verify/log tokens in weights), not runtime delegation.

**Why this is worth training (external evidence):** repo-from-scratch agency is
measured-weak even for frontier systems — NL2Repo-Bench (PMLR 2026): strongest
agents ~40% test pass, failures = premature termination, lost coherence, fragile
cross-file dependencies; RPG/ZeroRepo (ICLR 2026) gains +27–36 pts by forcing an
explicit folder/file-structure plan before code; CLI-Tool-Bench (2026): agents
default to monolithic 1–3-file structures vs human modular trees; Needle-in-the-
Repo (2026): dependency control passes 4.3%, responsibility decomposition 15.2%.
Structure planning is the bottleneck those papers measure — and it is exactly
what F1–F4 train with execution verifiers. It also serves our known AA gaps
(repo-edit/Q&A, terminal sector) without new infrastructure.

**What it will NOT give us:** persistent folder memory across sessions (needs a
runtime filesystem — out of scope under model-only deployment; the in-context
version is F3/F4 traces over our 32K window), true multi-agent parallelism or
independent-context verification (self-review shares context; correlated-error
lesson from our rejected voting experiment applies), or ICM pipeline benefits
(stage gating by folder numbering is a harness property, not a weight property).

### Cheapest staged experiment (CPU-only pilot first; launches stay parked)

1. **CPU pilot (no GPU, do first):** programmatic generator (~400 rows F1/F2,
   combinatorial spec trees × template file families), execute imports/tests in
   temp dirs, structural oracles, then existing `validate_v8.py` +
   `audit_contamination.py` patterns (0 overlap with held-out sets required).
   **Pilot kill criteria (pre-registered):** <70% of generated rows fully
   verified after two generator fix rounds, OR >10% of specs structurally
   ambiguous (verifier cannot decide), OR any held-out contamination → stop,
   redesign generator (sector does not enter training).
2. **Parked training slot (after Tier-5 decision, as one small tier candidate,
   ~400–800 rows <3% of train like other sectors):** held-out structure slice
   from fresh generator seeds + custom-eval non-regression gate. **Kill if:**
   structure slice gain <+10 pts vs control-1750 baseline on same slice, or
   custom eval drops >2 pts. Never stacked with untested changes.

---

> OPERATOR CORRECTION (2026-12-11): a plain summary was requested, not a video. The round-4 video-summary section was mic-garble fallout and has been REMOVED from this doc. No video was generated (AI video tool rejected: empty balance; local build aborted before rendering; downloaded packages cleaned from scratch). Plain full project summary: docs/project_summary_2026-12-11.md (folder-structure findings above stand as written).

---

## Sources (web research 2026-12-11)

Folder-structure identification/training:
- ICM paper, arXiv:2603.16021 (2026-03-17/18) — folder structure as agent architecture; §5.2 limits.
- *Filesystem-Based Memory for LLM Agents*, arXiv:2607.26637 (2026-07-29) — management/search/execution agents over a folder store; taxonomy principles P1–P5.
- Every.to, *The Folder Is the Agent* (2026-09-09) — dispatch layer, lead writes subtask files, workers spawn in folders.
- ThinkWork docs, *Folder Is the Agent* — folder tree as architecture, routing tables, specialist folders.
- Qontext docs, *Organize your context repository* — one home per entity, link-don't-copy.
- Praxis (GitHub) Triangle Mode — Manager Agent creates work orders in per-agent folders.
- Jake Van Clief, *"Stop Building AI Agents. Use This Folder System Instead."* (YouTube, 2026-03-10) — three-layer routing, floor-plan metaphor.
- Karpathy LLM Wiki summaries (Nov 2026) — schema layer sets folder structure.
- NL2Repo-Bench (PMLR 2026); RPG/ZeroRepo (ICLR 2026, Microsoft); CLI-Tool-Bench (arXiv:2604.06742); Needle in the Repo (arXiv:2603.27745); Zero2Repo (arXiv:2609.38269); NL2Repo-Pro (arXiv:2611.38050) — repo-structure capability measurements.

Runner-up context (round-4 first-pass, retained for traceability):
- Sarah Friar (OpenAI CFO), Goldman Sachs talk (2025-03-05): five steps ending "agentic organizations"; Aug 2026 piece *"The full stack behind abundant intelligence"* (Broadcom in portfolio, Jalapeño results).
- OpenAI×Broadcom announcement (2025-10-13) + OpenAI Podcast Ep. 8 (Altman: "whole custom system… you need the whole thing"); Jalapeño unveiling (2026-06-24).
- OpenAI DevDay 2026, *"What Comes After Loops?"* (2026-11-10/11) — agent teams, thread manager, 10,000-agent Navier-Stokes run; OrgAgent (arXiv:2604.01020) and OneManCompany (arXiv:2604.22446) hierarchy results; agent-company survey (2026-10-18) — hierarchy alone ≠ better on coding, verification/isolation is what works.
