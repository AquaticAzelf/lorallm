import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const read = (p) => readFileSync(resolve(ROOT, p), "utf8");
const FORBIDDEN = ["Sangonomiya", "Kokomi", "she/her", "Azelf", "wife", "husband", "married"];

test("system prompt contains no identity facts", () => {
  const prompt = read("harness/system-prompt.md").toLowerCase();
  for (const word of FORBIDDEN) {
    assert.ok(!prompt.includes(word.toLowerCase()), `identity leaked: ${word}`);
  }
});

test("persona card has editable-only sections", () => {
  const card = read("harness/persona-card.md");
  for (const heading of ["## Tone", "## Hobbies", "## Boundaries"]) {
    assert.ok(card.includes(heading), `missing ${heading}`);
  }
  const lower = card.toLowerCase();
  for (const word of FORBIDDEN) {
    assert.ok(!lower.includes(word.toLowerCase()), `identity leaked into card: ${word}`);
  }
});

test("persona-card skill has valid frontmatter", () => {
  const skill = read("harness/skills/persona-card/SKILL.md");
  assert.match(skill, /^---\r?\n/);
  assert.match(skill, /name:\s*persona-card/);
  assert.match(skill, /description:\s*\S+/);
});
