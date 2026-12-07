import { test } from "node:test";
import assert from "node:assert/strict";
import { route, MEMORY_TAGS } from "../lib/memory-router.mjs";

test("tag list is the pinned set", () => {
  assert.deepEqual([...MEMORY_TAGS], [
    "profile", "targeted", "temporal", "conflict",
    "summary", "constraint", "state", "none",
  ]);
});

test("profile rule wins for preference questions", async () => {
  const r = await route("What do I like in tea?");
  assert.equal(r.tag, "profile");
});

test("temporal rule sorts before targeted", async () => {
  const r = await route("When did we decide that?");
  assert.equal(r.tag, "temporal");
});

test("unknown is none without a classifier", async () => {
  const r = await route("flibbertigibbet wobble");
  assert.equal(r.tag, "none");
});

test("classifier is used only when rules miss", async () => {
  let calls = 0;
  const r = await route("flibbertigibbet wobble", {
    classify: async () => { calls++; return "state"; },
  });
  assert.equal(r.tag, "state");
  assert.equal(calls, 1);
});
