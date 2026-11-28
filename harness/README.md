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

Web tools (verified from the pinned package sources): `search_web`,
`read_url_content`, `find_text_in_url_content`, `summarize_url_content` from
`pi-web-search`, and `web_fetch` from `pi-web-fetch`. Search is DuckDuckGo HTML
only; there is no Brave key or SearXNG instance in this phase.
