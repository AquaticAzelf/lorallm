import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const memoryRoot = mkdtempSync(join(tmpdir(), "kokomi-mem-"));
writeFileSync(
  join(memoryRoot, "profile.json"),
  JSON.stringify({ pinned: ["Azelf likes jasmine tea"] }),
  "utf8",
);
process.env.COMPANION_MEMORY_ROOT = memoryRoot;

const { default: extension } = await import("../extensions/memory.ts");

function fakePi() {
  const handlers = {};
  return {
    handlers,
    on(name, fn) { handlers[name] = fn; return () => {}; },
    registerTool() { throw new Error("v1 must not register tools"); },
  };
}

test("identity question does not change the prompt", async () => {
  const pi = fakePi();
  extension(pi);
  const event = {
    type: "before_agent_start", messageType: "user",
    prompt: "Who are you?", systemPrompt: "base",
  };
  const result = await pi.handlers.before_agent_start(event);
  assert.equal(result?.systemPrompt, undefined);
});

test("preference question injects a memory block", async () => {
  const pi = fakePi();
  extension(pi);
  const event = {
    type: "before_agent_start", messageType: "user",
    prompt: "What do I like in tea?", systemPrompt: "base",
  };
  const result = await pi.handlers.before_agent_start(event);
  assert.ok(result.systemPrompt.includes("## Relevant memory"));
  assert.ok(result.systemPrompt.includes("Azelf likes jasmine tea"));
});
