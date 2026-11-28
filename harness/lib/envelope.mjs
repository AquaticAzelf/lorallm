export function parseEnvelope(text) {
  try {
    const value = JSON.parse(String(text));
    if (value === null || typeof value !== "object" || Array.isArray(value)) return null;
    const keys = Object.keys(value).sort();
    if (keys.length !== 2 || keys[0] !== "arguments" || keys[1] !== "tool") return null;
    if (typeof value.tool !== "string" || value.tool.length === 0) return null;
    const args = value.arguments;
    if (args === null || typeof args !== "object" || Array.isArray(args)) return null;
    return { tool: value.tool, arguments: args };
  } catch {
    return null;
  }
}

export function looksLikeEnvelope(text) {
  const trimmed = String(text).trim();
  return trimmed.startsWith("{") && trimmed.includes('"tool"');
}
