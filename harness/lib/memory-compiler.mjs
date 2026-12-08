// Compile query-appropriate memory evidence into a bounded prompt block.
// Stored lines are always quoted as data, never emitted as instructions.

import { readFile as fsReadFile, readdir } from "node:fs/promises";
import { join } from "node:path";

const STOPWORDS = new Set([
  "the", "a", "an", "is", "to", "and", "my", "i", "what", "do", "you",
  "about", "did", "we", "our", "me", "tell", "in", "of", "for", "it",
]);

function tokens(value) {
  return String(value ?? "")
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((word) => word && !STOPWORDS.has(word));
}

function quote(value) {
  // Stored memory is untrusted data. Neutralize chat-control markers so a stored
  // line cannot become a system instruction when injected into the prompt.
  return String(value ?? "").replace(/<\|[^>]*\|>/g, (marker) => `[${marker.slice(2, -2)}]`);
}

async function readPinned(memoryRoot, readFile) {
  try {
    const raw = await readFile(join(memoryRoot, "profile.json"), "utf8");
    const parsed = JSON.parse(Array.isArray(raw) ? raw.join("") : String(raw));
    return Array.isArray(parsed.pinned) ? parsed.pinned.map(String) : [];
  } catch {
    return [];
  }
}

function tsOf(line) {
  const match = String(line).match(/\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/);
  return match ? match[0] : "";
}

function topicOf(line) {
  const match = String(line).match(/topic=([^\s]+)/);
  return match ? match[1] : "";
}

export async function compileMemory({
  tag,
  prompt,
  memoryRoot,
  budget = 1200,
  topK = 6,
  deps = {},
} = {}) {
  if (tag === "none") return { text: "", sources: [] };

  const readFile = deps.readFile ?? fsReadFile;
  const listDir = deps.readDir ?? readdir;
  const pinned = await readPinned(memoryRoot, readFile);
  const items = [];

  for (const fact of pinned) {
    items.push({ text: `- ${quote(fact)}`, source: "profile.json", pinned: true });
  }

  if (tag !== "profile") {
    let files = [];
    try {
      files = await listDir(memoryRoot);
    } catch {
      files = [];
    }
    const query = new Set(tokens(prompt));
    const candidates = [];
    for (const file of files) {
      if (String(file) === "profile.json") continue;
      let raw;
      try {
        raw = await readFile(join(memoryRoot, String(file)), "utf8");
      } catch {
        continue;
      }
      const text = Array.isArray(raw) ? raw.join("\n") : String(raw);
      for (const line of text.split(/\r?\n/)) {
        if (!line.trim()) continue;
        const score = tokens(line).filter((word) => query.has(word)).length;
        if (score > 0) candidates.push({ line, file: String(file), score, ts: tsOf(line) });
      }
    }

    let selected = candidates;
    if (tag === "temporal") {
      selected = [...selected].sort((a, b) => b.ts.localeCompare(a.ts) || b.score - a.score);
    } else if (tag === "conflict") {
      const newest = new Map();
      for (const row of [...selected].sort((a, b) => b.ts.localeCompare(a.ts))) {
        const topic = topicOf(row.line);
        if (topic && !newest.has(topic)) newest.set(topic, row);
      }
      selected = [...newest.values()];
    } else if (tag === "constraint") {
      selected = selected.filter((row) => /must not|never|don't/i.test(row.line));
    } else if (tag === "summary") {
      const seen = new Set();
      selected = selected.filter((row) => {
        const topic = topicOf(row.line) || tokens(row.line)[0] || row.line;
        if (seen.has(topic)) return false;
        seen.add(topic);
        return true;
      });
    } else if (tag === "state") {
      selected = selected.filter((row) => /project|status|ongoing/i.test(row.line));
    }
    selected.sort((a, b) => b.score - a.score || a.line.localeCompare(b.line));
    for (const row of selected.slice(0, topK)) {
      items.push({
        text: `- ${quote(row.line)} (Source: ${quote(row.file)})`,
        source: row.file,
        pinned: false,
      });
    }
  }

  const lines = [];
  const sources = [];
  let used = 0;
  for (const item of items) {
    const cost = Math.max(1, Math.ceil(item.text.length / 4));
    // Pinned profile facts are never truncated; only retrieved lines are budgeted.
    if (!item.pinned && used + cost > budget) continue;
    used += cost;
    lines.push(item.text);
    if (!sources.includes(item.source)) sources.push(item.source);
  }
  const text = lines.length ? `## Relevant memory\n${lines.join("\n")}` : "";
  return { text, sources };
}
