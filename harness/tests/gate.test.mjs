import { test } from "node:test";
import assert from "node:assert/strict";
import { ALLOWED_TOOLS, CONFIRM_TOOLS, evaluateToolCall } from "../lib/gate.mjs";

const roots = { notes: "C:/data/notes", memory: "C:/data/memory" };
const domains = ["example.com"];

const call = (toolName, args = {}) =>
  evaluateToolCall({ toolName, args, roots, domains });

test("allowlist contains exactly the ten declared tools", () => {
  assert.equal(ALLOWED_TOOLS.size, 10);
  for (const name of ["search_web", "read_url_content", "find_text_in_url_content", "summarize_url_content", "web_fetch", "notes_read", "notes_write", "memory_recall", "memory_remember", "current_time"]) {
    assert.ok(ALLOWED_TOOLS.has(name), `missing ${name}`);
  }
});

test("unknown tool bash is blocked without confirmation", () => {
  assert.deepEqual(call("bash", { command: "dir" }), {
    allowed: false,
    reason: "tool_not_allowed",
    needsConfirm: false,
  });
});

test("search_web with a query is allowed without confirmation", () => {
  const r = call("search_web", { query: "pi harness" });
  assert.equal(r.allowed, true);
  assert.equal(r.needsConfirm, false);
});

test("read_url_content in an allowed domain is allowed", () => {
  const r = call("read_url_content", { url: "https://example.com/docs" });
  assert.equal(r.allowed, true);
  assert.equal(r.needsConfirm, false);
});

test("read_url_content outside allowed domains is blocked", () => {
  const r = call("read_url_content", { url: "https://evil.test/x" });
  assert.equal(r.allowed, false);
  assert.match(r.reason, /domain/i);
});

test("web_fetch requires confirmation", () => {
  const r = call("web_fetch", { url: "https://example.com/app" });
  assert.equal(r.allowed, true);
  assert.equal(r.needsConfirm, true);
  assert.ok(CONFIRM_TOOLS.has("web_fetch"));
});

test("summarize_url_content requires confirmation", () => {
  const r = call("summarize_url_content", { url: "https://example.com/docs" });
  assert.equal(r.allowed, true);
  assert.equal(r.needsConfirm, true);
});

test("notes_write inside the notes root is allowed with confirmation", () => {
  const r = call("notes_write", { name: "a.md" });
  assert.equal(r.allowed, true);
  assert.equal(r.needsConfirm, true);
});

test("notes_write outside the notes root is blocked", () => {
  const r = call("notes_write", { name: "../secret.md" });
  assert.equal(r.allowed, false);
});

test("memory_remember inside the memory root requires confirmation", () => {
  const r = call("memory_remember", { name: "facts.md", fact: "oat milk" });
  assert.equal(r.allowed, true);
  assert.equal(r.needsConfirm, true);
});

test("default configuration blocks unknown domains", () => {
  const r = evaluateToolCall({
    toolName: "read_url_content",
    args: { url: "https://evil.test/x" },
    roots,
  });
  assert.equal(r.allowed, false);
  assert.match(r.reason, /domain/i);
});

test("default configuration allows the DuckDuckGo HTML endpoint", () => {
  const r = evaluateToolCall({
    toolName: "read_url_content",
    args: { url: "https://html.duckduckgo.com/html/?q=test" },
    roots,
  });
  assert.equal(r.allowed, true);
});

test("loopback and link-local addresses are always blocked", () => {
  for (const url of ["http://127.0.0.1/secret", "http://169.254.169.254/latest", "http://localhost/admin"]) {
    const r = evaluateToolCall({ toolName: "web_fetch", args: { url }, roots, domains: ["*"] });
    assert.equal(r.allowed, false, url);
    assert.match(r.reason, /private|domain/i);
  }
});

test("notes tools require a non-empty name", () => {
  const r = call("notes_read", {});
  assert.equal(r.allowed, false);
  assert.match(r.reason, /path/i);
});
