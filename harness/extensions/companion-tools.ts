import { resolve } from "node:path";
import { mkdir } from "node:fs/promises";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import {
  TOOL_NAMES,
  notesRead,
  notesWrite,
  memoryRecall,
  memoryRemember,
  currentTime,
} from "../lib/tools.mjs";

const agentDir =
  process.env.PI_CODING_AGENT_DIR ??
  resolve(process.env.USERPROFILE ?? ".", ".pi/agent");
const stateDir = resolve(agentDir, "..");
const notesRoot = process.env.COMPANION_NOTES_ROOT ?? resolve(stateDir, "notes");
const memoryRoot = process.env.COMPANION_MEMORY_ROOT ?? resolve(stateDir, "memory");

const text = (value: string) => ({
  content: [{ type: "text" as const, text: value }],
  details: {},
});

export default function (pi: ExtensionAPI) {
  pi.registerTool({
    name: "notes_read",
    label: "Read note",
    description: "Read a text note from the notes directory.",
    parameters: Type.Object({ name: Type.String({ description: "Note file name" }) }),
    async execute(_id, params) {
      return text(await notesRead(notesRoot, params.name));
    },
  });

  pi.registerTool({
    name: "notes_write",
    label: "Write note",
    description: "Create or update a note in the notes directory.",
    parameters: Type.Object({
      name: Type.String({ description: "Note file name" }),
      content: Type.String({ description: "Text to write" }),
    }),
    async execute(_id, params) {
      await mkdir(notesRoot, { recursive: true });
      await notesWrite(notesRoot, params.name, params.content);
      return text(`Saved note ${params.name}`);
    },
  });

  pi.registerTool({
    name: "memory_recall",
    label: "Recall memory",
    description: "Find remembered personal facts in the private memory store.",
    parameters: Type.Object({ query: Type.String({ description: "What to look for" }) }),
    async execute(_id, params) {
      await mkdir(memoryRoot, { recursive: true });
      const lines = await memoryRecall(memoryRoot, params.query);
      return text(lines.length ? lines.join("\n") : "Nothing remembered about that yet.");
    },
  });

  pi.registerTool({
    name: "memory_remember",
    label: "Remember fact",
    description: "Append a fact to the private memory store.",
    parameters: Type.Object({ fact: Type.String({ description: "Fact to remember" }) }),
    async execute(_id, params) {
      await mkdir(memoryRoot, { recursive: true });
      await memoryRemember(memoryRoot, params.fact);
      return text("Noted.");
    },
  });

  pi.registerTool({
    name: "current_time",
    label: "Current time",
    description: "Get the local date and time.",
    parameters: Type.Object({}),
    async execute() {
      return text(currentTime());
    },
  });

  if (TOOL_NAMES.length !== 5) throw new Error("tool name drift");
}
