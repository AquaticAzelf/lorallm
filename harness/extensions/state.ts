import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import {
  buildCurrentStateBlock,
  appendStateToPrompt,
  defaultState,
} from "../lib/state.mjs";
import { appendPersonaCard } from "../lib/persona.mjs";

const agentDir =
  process.env.PI_CODING_AGENT_DIR ??
  resolve(process.env.USERPROFILE ?? ".", ".pi/agent");
const stateDir = resolve(agentDir, "..");
const memoryDir = resolve(stateDir, "memory");
const stateFile = join(agentDir, "current-state.json");
const repoRoot = resolve(agentDir, "../../..");
const personaCardFile = join(repoRoot, "harness/persona-card.md");

function loadState() {
  try {
    const parsed = JSON.parse(readFileSync(stateFile, "utf8"));
    return {
      activeProject: String(parsed.activeProject ?? "(none)"),
      memoryPointers: Array.isArray(parsed.memoryPointers)
        ? parsed.memoryPointers.map(String)
        : [],
    };
  } catch {
    let files = [];
    try {
      files = readdirSync(memoryDir).filter((f) => f.endsWith(".jsonl") || f.endsWith(".md"));
    } catch {
      files = [];
    }
    return defaultState(process.cwd(), files);
  }
}

function loadPersonaCard() {
  try {
    return readFileSync(personaCardFile, "utf8");
  } catch {
    return "";
  }
}

export default function (pi: ExtensionAPI) {
  pi.on("session_start", async () => {
    if (existsSync(stateFile)) return;
    mkdirSync(agentDir, { recursive: true });
    writeFileSync(stateFile, JSON.stringify(loadState(), null, 2) + "\n", "utf8");
  });

  pi.on("before_agent_start", async (event) => {
    const block = buildCurrentStateBlock({ ...loadState(), now: new Date() });
    return {
      systemPrompt: appendPersonaCard(
        appendStateToPrompt(event.systemPrompt, block),
        loadPersonaCard(),
      ),
    };
  });
}
