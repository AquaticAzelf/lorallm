import { test } from "node:test";
import assert from "node:assert/strict";
import {
  TOOL_NAMES,
  notesRead,
  notesWrite,
  memoryRecall,
  memoryRemember,
  currentTime,
} from "../lib/tools.mjs";

const ROOT = "C:/data/notes";
const STORE = "C:/data/memory";

test("we own exactly five tools", () => {
  assert.deepEqual(TOOL_NAMES, [
    "notes_read",
    "notes_write",
    "memory_recall",
    "memory_remember",
    "current_time",
  ]);
});

test("notesRead rejects traversal before calling the reader", async () => {
  let called = false;
  await assert.rejects(
    notesRead(ROOT, "../secret.md", async () => {
      called = true;
      return "leaked";
    }),
    /path_not_allowed/,
  );
  assert.equal(called, false);
});

test("notesRead reads a file inside the notes root", async () => {
  let seen;
  const text = await notesRead(ROOT, "a.md", async (p) => {
    seen = p;
    return "hello";
  });
  assert.equal(text, "hello");
  assert.match(seen, /a\.md$/);
});

test("notesWrite writes only inside the notes root", async () => {
  let write;
  await notesWrite(ROOT, "sub/a.md", "content", async (p, c) => {
    write = { p, c };
  });
  assert.match(write.p, /sub[\\/]a\.md$/);
  assert.equal(write.c, "content");
});

test("memoryRecall returns matching lines from the store", async () => {
  const deps = {
    readDir: async () => ["facts.md"],
    readFile: async () => ["oat milk in tea", "black coffee"],
  };
  assert.deepEqual(await memoryRecall(STORE, "oat", deps), ["oat milk in tea"]);
});

test("memoryRemember appends a timestamped line", async () => {
  let line;
  await memoryRemember(STORE, "oat milk", new Date("2026-11-28T00:00:00Z"), async (_p, content) => {
    line = content;
  });
  assert.match(line, /oat milk/);
  assert.match(line, /2026-11-28T00:00:00\.000Z/);
  assert.ok(line.endsWith("\n"));
});

test("currentTime formats a UTC instant", () => {
  assert.match(currentTime(new Date("2026-11-28T00:00:00Z"), "UTC"), /2026-11-28/);
});
