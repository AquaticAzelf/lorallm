export function buildCurrentStateBlock({ activeProject, memoryPointers = [], now = new Date() }) {
  const pointers = memoryPointers.length ? memoryPointers.join(", ") : "(none)";
  return [
    "## Current state",
    `Active project: ${activeProject || "(none)"}`,
    `Memory pointers: ${pointers}`,
    `Updated: ${now.toISOString()}`,
  ].join("\n");
}

export function mergeStateIntoSummary(summary, block) {
  const head = String(summary ?? "").trim();
  return head ? `${head}\n\n${block}` : block;
}

export function appendStateToPrompt(prompt, block) {
  return mergeStateIntoSummary(prompt, block);
}

export function defaultState(cwd, memoryFiles = []) {
  const parts = String(cwd ?? "").split(/[\\/]/).filter(Boolean);
  return {
    activeProject: parts.at(-1) ?? "(none)",
    memoryPointers: memoryFiles.map(String),
  };
}
