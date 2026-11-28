import { readFile as fsReadFile, writeFile as fsWriteFile, readdir, appendFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { isPathAllowed } from "./paths.mjs";

export const TOOL_NAMES = Object.freeze([
  "notes_read",
  "notes_write",
  "memory_recall",
  "memory_remember",
  "current_time",
]);

function guarded(root, name) {
  if (!isPathAllowed(root, String(name))) throw new Error("path_not_allowed");
  return resolve(root, String(name));
}

export async function notesRead(root, name, readFile = fsReadFile) {
  return readFile(guarded(root, name), "utf8");
}

export async function notesWrite(root, name, content, writeFile = fsWriteFile) {
  return writeFile(guarded(root, name), content, "utf8");
}

export async function memoryRecall(storeDir, query, deps = {}) {
  const list = deps.readDir ?? readdir;
  const read = deps.readFile ?? fsReadFile;
  const needle = String(query).toLowerCase();
  const files = await list(storeDir);
  const found = [];
  for (const file of files) {
    const raw = await read(join(storeDir, file), "utf8");
    const text = Array.isArray(raw) ? raw.join("\n") : String(raw);
    for (const line of text.split(/\r?\n/)) {
      if (line.toLowerCase().includes(needle)) found.push(line);
    }
  }
  return found;
}

export async function memoryRemember(storeDir, fact, now = new Date(), append = appendFile) {
  const file = join(storeDir, "facts.jsonl");
  const line = JSON.stringify({ ts: now.toISOString(), fact }) + "\n";
  await append(file, line, "utf8");
  return line;
}

export function currentTime(now = new Date(), timeZone) {
  const options = {
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  };
  if (timeZone) options.timeZone = timeZone;
  return new Intl.DateTimeFormat("en-CA", options).format(now);
}
