#!/usr/bin/env python3
"""Run messy_check prompts through a local GGUF via llama-server.

Usage: python scripts/run_messy_local.py <merged.gguf> <out.jsonl>
Starts llama-server (-c 16384 --jinja, thinking off via chat template
kwargs), posts each prompt to /v1/chat/completions, writes answers.
"""
import json, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / ".superpowers" / "tools" / "llama-b13145" / "llama-server.exe"
PORT = 18083

def wait_health(timeout_s=180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(2)
    return False

def main():
    model = sys.argv[1]
    out_path = Path(sys.argv[2])
    prompts = [json.loads(l) for l in open(ROOT/"data/messy_check_prompts.jsonl", encoding="utf-8") if l.strip()]
    proc = subprocess.Popen([str(SERVER), "-m", model, "--jinja", "-ngl", "99", "-fa", "on",
                             "-ctk", "q8_0", "-ctv", "q8_0", "-c", "16384", "-np", "1",
                             "--host", "127.0.0.1", "--port", str(PORT), "--alias", "messy"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not wait_health():
            raise RuntimeError("server did not become healthy")
        results = []
        for i, t in enumerate(prompts):
            body = json.dumps({
                "messages": [{"role": "user", "content": t["prompt"]}],
                "max_tokens": 512, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                         data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                resp = json.load(r)
            out = resp["choices"][0]["message"]["content"].strip()
            results.append({"id": t["id"], "output": out})
            print(f"[{i+1}/{len(prompts)}] {t['id']}: {out[:100]!r}", flush=True)
        out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8")
        print("wrote", out_path)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()

if __name__ == "__main__":
    main()
