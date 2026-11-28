import { test } from "node:test";
import assert from "node:assert/strict";
import { parseEnvelope, looksLikeEnvelope } from "../lib/envelope.mjs";

test("parses a whole-string envelope", () => {
  assert.deepEqual(parseEnvelope('{"tool":"get_weather","arguments":{"city":"Lisbon"}}'), {
    tool: "get_weather",
    arguments: { city: "Lisbon" },
  });
});

test("rejects prose before the envelope", () => {
  assert.equal(parseEnvelope('Here you go: {"tool":"x","arguments":{}}'), null);
});

test("rejects non-json text", () => {
  assert.equal(parseEnvelope("not json"), null);
});

test("looksLikeEnvelope detects an envelope", () => {
  assert.equal(looksLikeEnvelope('{"tool":"x","arguments":{}}'), true);
});

test("looksLikeEnvelope rejects a plain answer", () => {
  assert.equal(looksLikeEnvelope("plain answer"), false);
});
