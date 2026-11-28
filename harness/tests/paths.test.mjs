import { test } from "node:test";
import assert from "node:assert/strict";
import { isPathAllowed } from "../lib/paths.mjs";

test("accepts a file directly inside the root", () => {
  assert.equal(isPathAllowed("C:/data/notes", "C:/data/notes/a.md"), true);
});

test("accepts a nested file inside the root", () => {
  assert.equal(isPathAllowed("C:/data/notes", "C:/data/notes/sub/a.md"), true);
});

test("rejects parent traversal that escapes the root", () => {
  assert.equal(isPathAllowed("C:/data/notes", "C:/data/notes/../secret.md"), false);
});

test("rejects an absolute path outside the root", () => {
  assert.equal(isPathAllowed("C:/data/notes", "C:/data/other/a.md"), false);
});

test("rejects a relative path that escapes the root", () => {
  assert.equal(isPathAllowed("C:/data/notes", "notes/../../a.md"), false);
});
