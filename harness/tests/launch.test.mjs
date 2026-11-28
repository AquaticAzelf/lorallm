import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const launcher = () => readFileSync(resolve(ROOT, "harness/run.ps1"), "utf8");

const REQUIRED_FLAGS = [
  "--agent-dir",
  "-ne",
  "--no-mcp",
  "--system-prompt",
  "permissions.ts",
  "companion-tools.ts",
  "state.ts",
  "pi-web-search",
  "pi-web-fetch",
  "--no-builtin-tools",
  "--tools",
  "--model kokomi-local/kokomi-q4",
];

const REQUIRED_TOOLS = [
  "search_web",
  "read_url_content",
  "find_text_in_url_content",
  "summarize_url_content",
  "web_fetch",
  "notes_read",
  "notes_write",
  "memory_recall",
  "memory_remember",
  "current_time",
];

test("launcher contains every required flag and extension path", () => {
  const text = launcher();
  for (const flag of REQUIRED_FLAGS) {
    assert.ok(text.includes(flag), `missing flag or path: ${flag}`);
  }
});

test("launcher declares exactly the allowed tools and no coding tools", () => {
  const text = launcher();
  const line = text.split(/\r?\n/).find((l) => l.includes("--tools"));
  assert.ok(line, "no --tools line");
  const value = line.split("--tools")[1].replace(/[`'\"]/g, "").trim();
  const declared = value.split(",").map((t) => t.trim()).filter(Boolean);
  assert.deepEqual([...declared].sort(), [...REQUIRED_TOOLS].sort());
});
