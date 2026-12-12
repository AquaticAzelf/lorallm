# Colab + Kaggle runbook — our two cloud platforms (2026-12-11)

**Operator decision (2026-12-11):** from now on this project officially uses
**two** cloud platforms — **Kaggle (primary)** and **Google Colab
(secondary)**. Kaggle keeps the Dec-12 queue and all serious training;
Colab is for short tests, quick checks, and overflow experiments. This doc
is the single reference for both. Companion: `docs/handoff_2026-12-10.md`
(Kaggle state + launch queue), `notebooks/colab_smoke.ipynb` (Colab trial).

## Platforms at a glance

| | Kaggle (primary) | Google Colab free (secondary) |
|---|---|---|
| Graphics card | NVIDIA T4, 16GB (fixed machine shape) | NVIDIA T4, 16GB *usually* — Google does not guarantee the type or availability |
| Time limits | 30 GPU-hours/week quota (weekly reset; observed reset 2026-12-12T00:00Z) | Session max ~12 hours; idle sessions disconnect sooner (exact idle time unpublished); Google can cut GPU access under load, sometimes for ≥24h (user reports) |
| Runs unattended | Yes — kernels run to completion without a browser open | No — browser session must stay alive; for the MCP bridge the notebook tab must stay open |
| Files/data | Private datasets staged by us (filelists verifiable); outputs downloadable; nothing lost on disconnect | Ephemeral runtime disk; **cannot read our private Kaggle datasets** (never put a Kaggle token in a notebook). Use public HF files, GitHub repo files, or files the operator uploads into their own session |
| Login | Kaggle API token (`.kaggle/access_token`, gitignored) | Operator's own Google account, interactive only |
| Best for here | Frontier rerun, r64 ranking, Tier-5 training, all multi-hour benchmarks/training | Smoke tests (GPU/install/config checks), short screens with results downloaded immediately, trying ideas cheaply |
| Never for here | — | The *only* copy of a checkpoint; multi-hour training the plan depends on; anything unattended/server-like |

**Hard rules (both platforms):** one account per service, used normally and
interactively; no limit evasion (no extra accounts, SSH/remote-desktop,
keep-alive tricks, crypto mining, file hosting — Colab terms prohibitions
researched 2026-12-11); no secrets in notebooks (no Kaggle/HF tokens in
cells or outputs or git); download artifacts immediately — assume a Colab
session can vanish mid-run; a Colab result only counts once its output files
are downloaded and verified locally, same standard as Kaggle outputs.

## Colab bridge (MCP) — verified setup 2026-12-11

How it works, in simple words: a small local program (the MCP server
`colab-mcp`, from Google's official `googlecolab/colab-mcp` repo) bridges
the local OpenCode agent to a Colab notebook open in the operator's browser.
The operator's Google login never leaves their browser. The agent can then
read cells, add cells, and run cells in that notebook, and read outputs.

Verified state on this machine (2026-12-11 evening; bridge later disabled
by operator direction on 2026-12-13 — see note below):

- Global OpenCode config (`~/.config/opencode/opencode.json`, i.e.
  `C:\Users\Azelf\.config\opencode\opencode.json` on this PC) has server
  `colab-mcp`: type local, command `uvx git+https://github.com/googlecolab/colab-mcp`,
  `protocol: legacy`, timeouts startup 180000ms / catalog 120000ms
  (raised because the first `uvx` start downloads the bridge from GitHub).
- `opencode mcp list` → `✓ colab-mcp connected` (alongside github + rea;
  blender/playwright remain disabled).
- `open_colab_browser_connection()` → `true`; notebook tools unlocked:
  `get_cells`, `add_code_cell`, `add_text_cell`, `update_cell`,
  `delete_cell`, `move_cell`, `run_code_cell`.
- Fresh notebook seen via `get_cells`: one empty code cell (cell IDs are
  per-session random strings — never hardcode them).
- **Runtime probe executed and PASS:** `GPU 0: Tesla T4`,
  `torch 2.14.1+cu130`, `cuda available: True`, `bf16: True`
  (operator picked T4 GPU in Runtime settings first).
- **Full smoke run via MCP PASS (2026-12-11):** GPU cell (T4, VRAM total
  14.6GB), install cell (`transformers 5.2.0`, `unsloth import OK` —
  warnings only: import unsloth before transformers; xformers unavailable
  on torch 2.14.1+cu130 so PyTorch attention fallback; PEFT warns
  Transformers <5.6 deprecated in a future v1), config cell
  (`Qwen3_5Config`, hidden 2560, 32 layers, intermediate 9216), tokenizer
  cell (vocab 248077, eos `<|im_end|>`, chat template present). Final:
  `COLAB SMOKE PASS: gpu=Tesla T4 bf16_flag=True env=True config=True tokenizer=True lora=SKIPPED (flag off)`.
- **Deep LoRA smoke via MCP PASS (2026-12-11, optional cell):** full model
  load + 10 training steps ran — trainable 21,233,664 (exact Kaggle G2
  count), loss 1.836→0.312 in 48.9s, peak VRAM 9.79GB. Caveat: Unsloth on
  this T4 session detected no BF16 support and fell back to float32
  training (xformers/flash-linear-attention unavailable → torch fallback),
  so this is a mechanics rehearsal only; Kaggle remains the exact-BF16 home.
- **Colab inference smoke FAILED via hand-rolled loaders (2026-12-11,
  3 attempts):** Transformers `AutoModelForCausalLM` path produced garbage
  generation (some weights offloaded to CPU/meta in the Colab runtime);
  Unsloth processor path needs typed content parts and full processor
  inputs (e.g. `mm_token_type_ids`) — hand-rolled `generate` calls errored
  or generated garbage. The Kaggle `frontier_lite.py` loader/generation
  path is the proven one; if Colab eval is ever needed, port that code
  path verbatim instead of hand-rolling generation. **FIXED later the same
  night:** root cause was the earlier training model (+ trainer reference)
  still holding GPU memory in the same kernel, forcing CPU offload on
  reload. Freeing all of them first (13.19GB free), loading once, and
  copying `frontier_lite.generate_texts` exactly (unwrap `tok.tokenizer`,
  `add_special_tokens=False`, left padding, EOS-id list, `no_grad`) gave
  sane generation (loaded 9.04GB; math correct; base-stock tool-call form).
  Lesson: always free previous models/trainers and check free VRAM before
  any reload in a Colab kernel.

To set up on a fresh machine: install `uv` (`pip install uv`), run
`opencode mcp add colab-mcp --global -- uvx git+https://github.com/googlecolab/colab-mcp`,
then in the global config entry add `"protocol": "legacy"` and the timeouts
above. OpenCode watches config and reloads live — no restart needed.
Check with `opencode mcp list`. To switch the bridge off: set
`"disabled": true` on the entry (or delete it) — nothing in this repo breaks.
**Operator direction 2026-12-13:** bridge disabled in the global config
(`"disabled": true`) for now so unused MCP errors do not appear; re-enable
only when Colab work is actually scheduled.

Security note: `uvx git+...` fetches the bridge code from GitHub when the
server starts (official `googlecolab` repo, per the README the operator
supplied). While connected, the agent can execute code inside the open
Colab session — only connect notebooks you intend the agent to run cells in.

### Using the bridge (step by step)

1. Operator: open Colab in your browser, sign in with your own account,
   open/create a notebook, **Runtime → Change runtime type → T4 GPU → Save**.
2. Agent: in Code Mode, `search("colab")`, call
   `tools["colab-mcp"].open_colab_browser_connection()`.
3. Agent: `get_cells({})` to see the notebook; add/run cells with
   `add_code_cell` + `run_code_cell`; read results from outputs.
4. Keep the browser tab open during work. Closing it (or Colab disconnecting)
   ends the bridge session; reconnect by repeating step 2.
5. Download any important outputs/artifacts immediately (session disk is
   ephemeral).

Manual fallback (no bridge): open `notebooks/colab_smoke.ipynb` from GitHub
(`AquaticAzelf/kokomi-ai-companion`, branch master) or **File → Upload** the
local file, pick T4 GPU, **Runtime → Run all**, copy back the final
`COLAB SMOKE ...` line. The optional deep-test cell (tiny LoRA smoke,
~9GB download) stays **off** (`False`) unless the operator says otherwise.

### Troubleshooting (simple fixes first)

- `colab-mcp pending` in `opencode mcp list`: first start is downloading;
  wait a minute and check again; confirm `uvx` exists (`uvx --version`).
- Tools missing in agent: call `open_colab_browser_connection()` again;
  check `/mcps` in OpenCode shows colab-mcp connected.
- Cell reports no GPU / CPU only: runtime type was not saved as T4 —
  redo Runtime → Change runtime type → T4 GPU → Save, then re-run.
- "No GPU available": normal free-tier happened — close, wait, retry later.
- Session disconnected mid-run: outputs/files in that runtime are gone;
  that is why experiments here stay short and results get downloaded at once.

## What runs where (current plan)

- **Kaggle (primary, queue order unchanged):** (1) frontier rerun on
  control-1750 with patched loader + `--thinking` subset (kernel
  `uxie2000/lorallm-v9-4b-frontier-control2`, dataset
  `lorallm-v9-4b-control1750-inputs` — contents hash-verified 2026-12-11);
  (2) r64 ranking; (3) Tier-5 vs LR-arm decision/launch; then dual-regime
  gates, sequential tier arms, G7 deployment. Quota math before every push
  per `docs/final_brainstorm_monitoring_2026-12-11.md`.
- **Colab (secondary):** smoke notebook verification (install + config/
  tokenizer load cells); any future short screen (e.g. spectral-grafting
  Phase-0 dose-response *if* it stays short and outputs download at once)
  only after the Tier-5 decision — Colab is overflow capacity, never a
  single point of failure for the queue.
- **Local PC:** inference/smoke only (RTX 3050 6GB), deployment proof,
  GGUF gates. Training stays off the local card (model-only, 6GB limit).

Verified 2026-12-11 (end-to-end smoke PASS, see above) · Next review:
after the first deep-test (optional LoRA cell) or short-screen run on
Colab, if ever scheduled — record result here.
