// Injects query-appropriate memory evidence before the model sees the prompt.
// No model calls and no new tools in v1.

import { appendFileSync, existsSync, mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { route } from "../lib/memory-router.mjs";
import { compileMemory } from "../lib/memory-compiler.mjs";
import { validate } from "../lib/memory-validator.mjs";

const agentDir =
  process.env.PI_CODING_AGENT_DIR ??
  resolve(process.env.USERPROFILE ?? ".", ".pi/agent");

function getMemoryRoot(): string {
  return process.env.COMPANION_MEMORY_ROOT ?? resolve(agentDir, "../memory");
}

function numberEnv(name: string, fallback: number): number {
  const parsed = Number(process.env[name]);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

const budget = numberEnv("COMPANION_MEMORY_BUDGET", 1200);
const topK = numberEnv("COMPANION_MEMORY_TOP_K", 6);

function logRoute(entry: Record<string, unknown>) {
  try {
    appendFileSync(
      join(agentDir, "tools.log"),
      JSON.stringify({ type: "memory_route", ts: new Date().toISOString(), ...entry }) + "\n",
      "utf8",
    );
  } catch {
    // Audit logging must never break prompt injection.
  }
}

// Reserved for v2: COMPANION_MEMORY_MODEL_FALLBACK. validate() is reserved for v3.
export const validator = validate;

export default function (pi: ExtensionAPI) {
  pi.on("session_start", async () => {
    try {
      const root = getMemoryRoot();
      mkdirSync(root, { recursive: true });
      const profile = join(root, "profile.json");
      if (!existsSync(profile)) {
        writeFileSync(profile, JSON.stringify({ pinned: [] }) + "\n", "utf8");
      }
    } catch {
      // A missing store must not prevent the session from starting.
    }
  });

  pi.on("before_agent_start", async (event) => {
    if (event.messageType !== "user") return {};
    const decision = await route(event.prompt);
    const { text } = decision.tag === "none"
      ? { text: "" }
      : await compileMemory({
          tag: decision.tag,
          prompt: event.prompt,
          memoryRoot: getMemoryRoot(),
          budget,
          topK,
        });
    logRoute({
      tag: decision.tag,
      reason: decision.reason,
      confidence: decision.confidence,
      empty: !text,
    });
    if (decision.tag === "none" || !text) return {};
    return { systemPrompt: `${event.systemPrompt ?? ""}\n\n${text}` };
  });
}
