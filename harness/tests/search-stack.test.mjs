import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import { TOOL_NAMES } from "../lib/tools.mjs";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const read = (p) => readFileSync(resolve(ROOT, p), "utf8");

test("third-party search packages are pinned to exact versions", () => {
  const pins = JSON.parse(read("harness/packages.json"));
  assert.equal(pins["pi-web-search"].git, "github.com/arcanemachine/pi-web-search");
  assert.equal(pins["pi-web-search"].commit, "7162f4db48001284f348cfce0f90338130f763d9");
  assert.equal(pins["pi-web-fetch"].npm, "pi-web-fetch");
  assert.equal(pins["pi-web-fetch"].version, "1.1.0");
});

test("search config is DuckDuckGo only with no API key", () => {
  const settings = read("harness/settings.template.json");
  const parsed = JSON.parse(settings);
  assert.deepEqual(parsed["pi-web-search"].backends, ["duckduckgo"]);
  assert.ok(!settings.includes("braveApiKey"));
  assert.ok(!settings.includes("BRAVE_SEARCH_API_KEY"));
});

test("companion-tools registers exactly the five tools we own", () => {
  const source = read("harness/extensions/companion-tools.ts");
  const names = [...source.matchAll(/name:\s*"([a-z_]+)"/g)].map((m) => m[1]);
  assert.deepEqual([...new Set(names)].sort(), [...TOOL_NAMES].sort());
});
