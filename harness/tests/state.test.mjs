import { test } from "node:test";
import assert from "node:assert/strict";
import {
  buildCurrentStateBlock,
  mergeStateIntoSummary,
  appendStateToPrompt,
  defaultState,
} from "../lib/state.mjs";

const input = {
  activeProject: "pi harness",
  memoryPointers: ["facts.jsonl"],
  now: new Date("2026-11-28T00:00:00Z"),
};

test("block has the required headings and fields", () => {
  const block = buildCurrentStateBlock(input);
  assert.ok(block.startsWith("## Current state"));
  assert.ok(block.includes("Active project: pi harness"));
  assert.ok(block.includes("Memory pointers: facts.jsonl"));
});

test("block contains no identity facts", () => {
  const block = buildCurrentStateBlock(input).toLowerCase();
  for (const word of ["kokomi", "azelf", "she/her", "wife"]) {
    assert.ok(!block.includes(word), `identity leaked: ${word}`);
  }
});

test("empty memory pointers render as (none)", () => {
  assert.ok(buildCurrentStateBlock({ ...input, memoryPointers: [] }).includes("(none)"));
});

test("merge appends the block after the existing summary", () => {
  const block = buildCurrentStateBlock(input);
  const merged = mergeStateIntoSummary("old summary", block);
  assert.ok(merged.includes("old summary"));
  assert.ok(merged.includes(block));
  assert.ok(merged.indexOf("old summary") < merged.indexOf(block));
});

test("state block is appended to the system prompt", () => {
  const block = buildCurrentStateBlock(input);
  const prompt = appendStateToPrompt("base rules", block);
  assert.ok(prompt.startsWith("base rules"));
  assert.ok(prompt.includes(block));
});

test("default state derives the project from the working directory", () => {
  assert.deepEqual(defaultState("C:/work/pi-harness", ["facts.jsonl"]), {
    activeProject: "pi-harness",
    memoryPointers: ["facts.jsonl"],
  });
});
