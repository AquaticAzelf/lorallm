import { appendFileSync } from "node:fs";
import { join, resolve } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { evaluateToolCall } from "../lib/gate.mjs";

const agentDir =
  process.env.PI_CODING_AGENT_DIR ??
  resolve(process.env.USERPROFILE ?? ".", ".pi/agent");
const stateDir = resolve(agentDir, "..");

const roots = {
  notes: process.env.COMPANION_NOTES_ROOT ?? resolve(stateDir, "notes"),
  memory: process.env.COMPANION_MEMORY_ROOT ?? resolve(stateDir, "memory"),
};
const domains = (process.env.COMPANION_ALLOWED_DOMAINS ?? "duckduckgo.com")
  .split(",")
  .map((d) => d.trim())
  .filter(Boolean);

export default function (pi: ExtensionAPI) {
  pi.on("tool_call", async (event, ctx) => {
    const toolName = event.toolName;
    const args = (event.input ?? {}) as Record<string, unknown>;

    let decision;
    try {
      decision = evaluateToolCall({ toolName, args, roots, domains });
    } catch (err) {
      decision = {
        allowed: false,
        reason: `gate_error: ${String(err)}`,
        needsConfirm: false,
      };
    }

    let finalReason = decision.reason;
    let allowed = decision.allowed;

    if (allowed && decision.needsConfirm) {
      const ok = ctx.hasUI
        ? await ctx.ui.confirm("Allow action?", `${toolName}: ${JSON.stringify(args)}`)
        : false;
      if (!ok) {
        allowed = false;
        finalReason = "user_declined";
      }
    }

    try {
      appendFileSync(
        join(agentDir, "tools.log"),
        JSON.stringify({
          ts: new Date().toISOString(),
          tool: toolName,
          args,
          decision: allowed ? "allow" : "block",
          reason: finalReason,
        }) + "\n",
      );
    } catch {
      // Audit failure must not turn an allowed call into an unaudited one.
      return { block: true, reason: "audit_log_failed" };
    }

    if (!allowed) return { block: true, reason: finalReason };
    return undefined;
  });
}
