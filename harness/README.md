# Kokomi companion host (Pi)

Run: `./harness/run.ps1` from the repo root. Additional arguments are forwarded to `pi`.

Prerequisites (installed once):
- Pi CLI `1.7.0` globally: `npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.7.0`
- llama.cpp `llama-server` on PATH, serving the Q4 GGUF at `http://127.0.0.1:8080/v1`

State and runtime files live in gitignored `.superpowers/kokomi-pi/`:
- `agent/` — Pi settings, models, sessions, tool audit log
- `packages/` — pinned web-search/fetch packages and Chromium cache
- `memory/` — private memory store
- `models/` — GGUF files

The launcher copies `models.template.json` and `settings.template.json` into the
agent dir only when they are absent. Identity is not in the system prompt; it is
baked into the LoRA weights.
