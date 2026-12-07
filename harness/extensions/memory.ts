// Injects query-appropriate memory evidence before the model sees the prompt.
// No model calls and no new tools in v1.

import { resolve } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { route } from "../lib/memory-router.mjs";
import { compileMemory } from "../lib/memory-compiler.mjs";
import { validate } from "../lib/memory-validator.mjs";

const agentDir =
  process.env.PI_CODING_AGENT_DIR ??
  resolve(process.env.USERPROFILE ?? ".", ".pi/agent");
const memoryRoot = process.env.COMPANION_MEMORY_ROOT ?? resolve(agentDir, "../memory");

function numberEnv(name: string, fallback: number): number {
  const parsed = Number(process.env[name]);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

const budget = numberEnv("COMPANION_MEMORY_BUDGET", 1200);
const topK = numberEnv("COMPANION_MEMORY_TOP_K", 6);

// Reserved for v2: COMPANION_MEMORY_MODEL_FALLBACK. validate() is reserved for v3.
export const validator = validate;

export default function (pi: ExtensionAPI) {
  pi.on("before_agent_start", async (event) => {
    if (event.messageType !== "user") return {};
    const decision = await route(event.prompt);
    if (decision.tag === "none") return {};
    const { text } = await compileMemory({
      tag: decision.tag,
      prompt: event.prompt,
      memoryRoot,
      budget,
      topK,
    });
    if (!text) return {};
    return { systemPrompt: `${event.systemPrompt}\n\n${text}` };
  });
}
