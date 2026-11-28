import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { buildCurrentStateBlock, mergeStateIntoSummary } from "../lib/state.mjs";

const agentDir =
  process.env.PI_CODING_AGENT_DIR ??
  resolve(process.env.USERPROFILE ?? ".", ".pi/agent");
const stateFile = join(agentDir, "current-state.json");

function loadState() {
  try {
    const parsed = JSON.parse(readFileSync(stateFile, "utf8"));
    return {
      activeProject: String(parsed.activeProject ?? ""),
      memoryPointers: Array.isArray(parsed.memoryPointers)
        ? parsed.memoryPointers.map(String)
        : [],
    };
  } catch {
    return { activeProject: "", memoryPointers: [] };
  }
}

export default function (pi: ExtensionAPI) {
  pi.on("session_before_compact", async (event) => {
    const block = buildCurrentStateBlock({ ...loadState(), now: new Date() });
    return {
      compaction: {
        summary: mergeStateIntoSummary("", block),
        firstKeptEntryId: event.preparation.firstKeptEntryId,
        tokensBefore: event.preparation.tokensBefore,
      },
    };
  });
}
