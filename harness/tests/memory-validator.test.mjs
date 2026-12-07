import { test } from "node:test";
import assert from "node:assert/strict";
import { validate, MAX_ESCALATIONS } from "../lib/memory-validator.mjs";

test("empty answer with evidence escalates once", () => {
  const r = validate({ answer: "", evidence: "- Azelf likes tea", tag: "profile" });
  assert.equal(r.ok, false);
  assert.equal(r.escalate, true);
  assert.equal(MAX_ESCALATIONS, 1);
});

test("grounded short answer passes", () => {
  const r = validate({ answer: "Jasmine tea.", evidence: "- Azelf likes jasmine tea", tag: "profile" });
  assert.equal(r.ok, true);
  assert.equal(r.escalate, false);
});

test("explicit uncertainty with evidence fails", () => {
  const r = validate({ answer: "I don't know.", evidence: "- Azelf likes tea", tag: "targeted" });
  assert.equal(r.ok, false);
  assert.equal(r.escalate, true);
});
