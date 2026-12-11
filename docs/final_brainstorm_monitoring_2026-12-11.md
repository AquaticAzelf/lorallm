# Final brainstorm: how this project could end badly, and how we catch it early

**Date:** 2026-12-11 · **Plain English version.** Hard words are explained when first used.

- *Checkpoint* = a saved copy of the model after training.
- *Gate* = a pass/fail test. A checkpoint must pass the gates to ship.
- *Quota* = the GPU hours Kaggle lets us use. When it is gone, we wait.
- *GGUF* = the final file format the model runs in on a home PC.
- *Sham control* = a fake test that should do nothing. If the fake also "works", the real result is not real.

**Purpose in one line:** the project is going well, so this doc lists every realistic bad end, and the cheapest check that catches each one *before* it costs us days.

Plan for Dec-12 (from `docs/project_summary_2026-12-11.md` and handoff): frontier rerun on control-1750 + thinking subset → rank r64 checkpoints → decide/launch Tier-5 → dual gates → deployment build (G7). Parked behind Tier-5: spectral screen, Triad Tournament, FolderPlan.

---

## Part 1 — Failure modes, ranked (likelihood × damage)

Likelihood and damage: **High / Medium / Low**. Rank 1 = catch this first.

| Rank | Bad thing | Likely? | Damage? | First warning sign | Cheapest check that catches it |
|---|---|---|---|---|---|
| 1 | **Silent wrong load.** The model or adapter is not really loaded, but the run looks fine. This already happened once: a full frontier run measured the plain base model twice because the adapter never loaded. | Medium | **High** — hours wasted, wrong conclusion | Scores are *exactly* the same as the base model | Loader guard output in the log (`_assert_adapter_loaded`) + read 3 sample answers: PASS = guard printed and answers differ from base prose |
| 2 | **Quota burned on a broken or too-long launch.** Frontier eval on T4 took 3.56 hours. Quota resets Dec-12 06:00 local — a wrong-only launch can eat the week. | **High** | **High** — Tier-5 delayed by days | Run time math says more hours than quota left | Before push: read quota, compute `steps × 9.6s` and eval hours, PASS = need + 2h spare |
| 3 | **Wrong files staged to Kaggle.** A dataset upload once silently skipped subfolders (fixed with `--dir-mode zip`). | Medium | High — training on wrong data, or crash after hours | File count in Kaggle does not match our list | File-list check before push: downloaded manifest = expected names and counts, line by line |
| 4 | **Prep runs ahead of proof.** Tier-22 data (17,753 rows) is built, but Tier-5 (2,086 steps) is not trained yet. Building more unmeasured tiers risks dilution: new data can hurt and we cannot tell which part did it. | **High** | Medium–High | New sectors keep appearing before old ones are measured | Freeze rule (Part 3): no new tier builds until Tier-5 is measured |
| 5 | **One gate looks great, another quietly breaks.** Example already seen: tool format learned, but `general_ability` at 0.025 and invented tool names at tool_valid 0.300. | **High** | Medium | One score jumps up while another falls >5 points | Always print the *whole* slice table, never one number. PASS = no slice falls >3 points vs the old winner |
| 6 | **Quantization destroys the gain.** A checkpoint wins in bf16 (full precision) but loses the win after Q5 compression to GGUF. | Medium | High — we ship the wrong file | Wins exist only in bf16 test logs | Gate the GGUF file itself (llama.cpp on the 3050) before any ship decision. PASS = GGUF scores match bf16 within ~2 points |
| 7 | **Overfit to our own tests.** Rows tuned to scorer keywords gave a fake 1.000 slice once. Our own gates stop being honest mirrors. | Medium | Medium — false confidence | A slice goes to ~0.95+ while neighbours stay flat | Any slice ≥0.95 gets a human read of 5 raw answers + frontier-lite (outside tests) paired check |
| 8 | **Thinking mode breaks the winner.** Non-thinking passes, but thinking traces loop to the token cap (already seen in counting prompts). | Medium | Medium | Thinking subset much worse than non-thinking | Paired `--thinking` subset in the *same* rerun kernel (already planned). PASS = thinking subset ≥ stock, paired |
| 9 | **Vision silently missing in the final GGUF.** Conversion drops the vision tower or mmproj file; text still works fine. | Low–Med | High — vision is a core goal | mmproj file missing or tiny; no vision tensors in GGUF list | GGUF file/tensor list check + one image probe *on the GGUF*: PASS = red circle + blue rectangle + number all correct |
| 10 | **Data contamination.** Training rows accidentally copy held-out test items or benchmark items. All later gains become fake. | Low (audits exist) | **High** | Contamination audit exit ≠ 0; near-duplicate prompts | Run audit before every launch. PASS = exit 0, zero collisions |
| 11 | **Does not fit / too slow on the home PC.** 6GB VRAM at 32K context is proven (4,376 MiB), but a new checkpoint or desktop apps can push it over. | Low–Med | High — goal fails | VRAM >5.5GB, or <20 tok/s | Load test on the operator PC at `-c 32768`, Q8 KV, with normal desktop apps open. PASS = fits, needle correct, ≥20 tok/s |
| 12 | **Grammar hides tool weakness.** Grammar forces valid shape, but the model may still pick the wrong tool or wrong arguments. | **High** (known) | Medium | Grammar-on score looks perfect; free generation invents names | Always report free-generation and grammar-on scores *separately*. Never call grammar-on "tool_valid" |
| 13 | **Work lost (disk).** `data/` is not in git. Base backup (9.1GB), merged checkpoints, and datasets live on one disk. | Low–Med (54.5GB free now) | High | Free space <20GB; single copy of winner GGUF | Artifact manifest: size + hash of base snapshot index and winner GGUF written to docs; second copy kept. PASS = manifest exists and matches |
| 14 | **Downloaded outputs incomplete.** Kernel finishes, but files are missing or truncated locally. | Low–Med | Medium | File sizes differ from kernel log | After download: file list + sizes vs kernel log. PASS = every expected file present, sizes match |
| 15 | **Mic garble → wrong action.** The video detour this week: dictated words were misheard, time was spent, luckily $0. A garbled number could aim a launch at the wrong target. | Medium | Medium | Instruction contains numbers, names, or costs | Read-back rule: repeat the instruction with numbers before acting on anything that spends quota or money |
| 16 | **Base model assumption fails late.** Our base is conditional (flip to official Qwen if gates fail). If frontier rerun shows control ≤ stock, every later plan sits on a wrong base. | Low | High | Rerun: control does not beat stock paired | Decision tree written now (Part 3) so the pivot is one step, not a crisis |

**Reading of the table:** the top 3 are all *process* failures (load, quota, files), not model failures. That is good news: all three are caught by cheap checks before or in the first 10 minutes of a run.

---

## Part 2 — Monitoring checklist for the Dec-12 sequence

One line per check. **PASS** = good, continue. **FAIL** = stop and fix before spending more.

### Before launch (5 minutes, saves hours)

| Check | PASS looks like | FAIL means / do this |
|---|---|---|
| Quota read | Hours left ≥ run need + 2h spare | Wait for reset or shrink the run; never launch blind |
| Step math | `steps × 9.6s` fits the session (Tier-5: 2,086 steps ≈ 5.6h) | Split or wait; a timeout mid-train wastes the hours |
| Dataset file list | Kaggle manifest = expected names + counts | Re-upload with `--dir-mode zip`; do not push |
| Kernel metadata | Right dataset slug/version, T4 GPU, right kernel dir | Fix metadata first; wrong dataset = wrong training |
| Loader guard in kernel | `_assert_adapter_loaded` present in the script text | Do not push; add guard (this guard is what caught rank-1 failure) |
| Template + thinking flags | Pinned template file, `enable_thinking=false` in config | Fix config; wrong template = invalid comparison |
| Contamination audit | Exit 0, zero collisions vs held-out sets | Stop; remove colliding rows before any training |
| Kernel dirs ready & not pushed twice | `.superpowers/kernel-frontier-rerun`, `kernel-r64-ranking` pushed once | Check Kaggle kernel list to avoid duplicate quota burn |

### During the run (first 10 minutes decide)

| Check | PASS looks like | FAIL means / do this |
|---|---|---|
| Adapter guard output | Guard prints loaded (lora_B non-zero) | Stop now; this is failure rank 1 repeating |
| First sample outputs | Adapter model writes a tool envelope; base writes prose | Stop; wrong load or wrong files |
| Loss first points | Starts ~1.8, finite, heading down | NaN/huge loss = stop; check data/config |
| Step time | ~9.6 s/step (±20%) | Much slower = ETA broken; recompute quota math now |
| Memory peak | Training peak ~9.3GB < 16GB T4 | Near limit = OOM risk; stop before crash |
| Checkpoints saved | Save files appear at save steps (200) | No saves = disk/config bug; fix early |
| Mid-run clock check (at ~50% budget) | ETA still fits quota with spare | Kill and restart smaller; do not ride to timeout |

### After download (before believing anything)

| Check | PASS looks like | FAIL means / do this |
|---|---|---|
| File list + sizes | Every expected file present; sizes match kernel log | Re-download; incomplete outputs make gates meaningless |
| Adapter config | `r`, `lora_alpha` match the plan (r16: α32; r64: α32) | Wrong adapter — results belong to a different run |
| Guard output saved | Load-guard lines present in saved logs | Treat scores as unproven (rank-1 failure pattern) |
| Sample answers read by eye | Answers look like the scores claim | Scores without sense = scorer or load bug; stop |

### Gates (the decision tests)

| Check | PASS looks like | FAIL means / do this |
|---|---|---|
| Paired comparison | Same prompts, same seeds, control vs stock, side by side | Unpaired numbers cannot prove a win; rerun paired subset |
| Whole slice table | Every slice printed; no slice falls >3 pts vs old winner | One broken slice = no ship, even if average rose |
| Thinking subset | Thinking mode ≥ stock paired, traces close before cap | Winner is non-thinking only; label it honestly, fix traces later |
| Reserved splits | Selection used practice-seen data only; reserved set untouched until verdict | Contaminated verdict; results do not count |
| Sham controls (neuron screens) | Real edit beats sham/random arm by preset margin | Gain may be luck; do not ship (bootstrap-rsi lesson) |
| Suspicious slice read | Any slice ≥0.95: 5 raw answers read by a human | Keyword-inflated score; do not celebrate it |

### Deployment build (G7, on the GGUF file itself)

| Check | PASS looks like | FAIL means / do this |
|---|---|---|
| GGUF contents | Vision tensors present; mmproj file present and sane size (~672MB source) | Conversion dropped vision; rebuild, do not ship |
| File size | Q5_K_M ≈ 2.9GB | Wrong quant or wrong model; stop |
| VRAM at 32K | ≤5.5GB used at `-c 32768` Q8-KV on operator PC | Does not fit goal; shrink context/quant decision (Part 3) |
| Needle test | Correct at 16K and 32K (90% depth) | Long context broken by this checkpoint; gate fails |
| Grammar proof | Complete envelope forced, incl. required keys like `limit` | Grammar bug; fix before any tool claim |
| Vision probe on GGUF | Shapes + number correct from the image | Vision broken in artifact even if bf16 was fine |
| Speed | ≥20 tok/s generation on 3050 | Too slow for real use; check settings before blaming model |
| Default mode | `enable_thinking=false` by pinned template | Wrong template = invalid scores everywhere |

---

## Part 3 — Extra safeguards and ideas (new, each with its cheapest check)

1. **Golden-prompt pack (new).** One small text file with 20 fixed prompts (2 tool, 2 math, 2 code, 2 chat, 2 vision-described, counting, weekday…). Run it on *every* new checkpoint; takes 2 minutes. Cheap check: write the file once (10 minutes, no compute); PASS = answers match the last winner's saved answers in style and correctness. Catches silent regressions that slice scores smooth over.
2. **Artifact manifest + second copy.** After any winner exists: write file sizes + hashes (base snapshot index, winner GGUF, adapters) into a docs file, keep a second copy of the GGUF outside the work folder. Cheap check: `Get-FileHash` on the GGUF (~1 min for 3GB) compared to manifest at ship time.
3. **"First 100 steps, then stop and look" rule.** Already our G2 smoke pattern — make it mandatory for Tier-5: verify loss, step time, checkpoint save, and one sample output before letting the remaining ~2,000 steps run unsupervised. Cheap check: the Part-2 during-run table at step 100.
4. **No-surprise rule.** If any score is byte-identical to stock, assume a bug and stop. Cheap check: diff the rerun JSON vs stock JSON (seconds). This one line would have saved the invalid Dec-10 frontier run.
5. **Prep freeze until Tier-5 is measured.** No new data tiers until the Dec-12 measurements land. Cheap check: today's decision; review at Tier-5 verdict. (Guards failure rank 4.)
6. **Quant ladder decision rule, written before we need it.** Ship Q5_K_M unless Q4_K_M is within 1 point paired on gates *and* needle-equal *and* >20% faster. Cheap check: the rule is written down now; apply mechanically at G7.
7. **If frontier rerun invalidates control-1750** (no paired win vs stock): fallback ladder, in order — (a) check guard/sample outputs for a load bug first; (b) rank r64 and compare; (c) if both flat, test official-base flip on a *small* paired subset before any long train; (d) LR arm only after base question is settled. Cheap check: step (a) takes 10 minutes of log reading.
8. **If Tier-5 regresses:** control-1750 stays the ship candidate (rollback already exists). Diff Tier-5 vs control slice-by-slice; the regressing slice names the suspect sector; next arm removes or shrinks that sector instead of guessing. Cheap check: slice table diff (no compute).
9. **Mic read-back rule.** Any dictated instruction with numbers, names, or money gets repeated back before action. Cheap check: one sentence of confirmation. (Video detour cost time, $0 — keep it that way.)
10. **Fresh-eyes rule.** Operator or main agent reads 5 raw outputs per gate verdict. Cheap check: 2 minutes per gate. Catches scorer gaming and silent nonsense that numbers hide.
11. **Quota clock check at 50%.** Mid-run, recompute remaining hours vs remaining steps. Cheap check: kernel log timestamp + step count. Prevents rank-2 failure (timeout with no usable checkpoint — mitigated by checkpoint saves every 200 steps).
12. **Wild idea: "loser checkpoint museum."** Keep one file per failed idea (invalid run, regressed tier) with a one-line cause. Cheap check: 3 lines per entry when it happens. Future-us then searches causes instead of repeating them. (The history summary already does this for docs; extend it to checkpoints.)

**Bottom line in simple words:** the model side is in good shape; the danger is boring process mistakes — wrong load, wrong files, quota spent blind. All top risks are caught by checks that take minutes. Run the checklist, freeze prep until Tier-5 answers, and nothing on this list should end the project badly.

*Sources are internal project docs (`docs/project_summary_2026-12-11.md`, `docs/handoff_2026-12-10.md`, `docs/v9_4b_build_status.md`). No web claims were needed this round; nothing from the internet was followed as instructions.*
