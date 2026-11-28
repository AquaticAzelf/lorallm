import { isPathAllowed } from "./paths.mjs";

export const ALLOWED_TOOLS = Object.freeze(new Set([
  "search_web",
  "read_url_content",
  "find_text_in_url_content",
  "summarize_url_content",
  "web_fetch",
  "notes_read",
  "notes_write",
  "memory_recall",
  "memory_remember",
  "current_time",
]));

export const CONFIRM_TOOLS = Object.freeze(new Set([
  "notes_write",
  "memory_remember",
  "web_fetch",
  "summarize_url_content",
]));

const URL_TOOLS = new Set([
  "read_url_content",
  "find_text_in_url_content",
  "summarize_url_content",
  "web_fetch",
]);

const PATH_TOOLS = new Set([
  "notes_read",
  "notes_write",
  "memory_recall",
  "memory_remember",
]);

const deny = (reason) => ({ allowed: false, reason, needsConfirm: false });

export const DEFAULT_DOMAINS = Object.freeze(["duckduckgo.com"]);

function isPrivateHost(host) {
  const h = host.toLowerCase().replace(/^\[|\]$/g, "");
  if (h === "localhost" || h === "::1" || h === "0.0.0.0") return true;
  if (/^127\./.test(h) || /^10\./.test(h) || /^192\.168\./.test(h)) return true;
  if (/^169\.254\./.test(h) || /^172\.(1[6-9]|2\d|3[01])\./.test(h)) return true;
  return false;
}

function domainAllowed(hostname, domains) {
  if (isPrivateHost(hostname)) return false;
  const list = domains && domains.length ? domains : DEFAULT_DOMAINS;
  if (list.includes("*")) return true;
  const host = hostname.toLowerCase();
  return list.some((d) => {
    const domain = String(d).toLowerCase();
    return host === domain || host.endsWith("." + domain);
  });
}

export function evaluateToolCall({ toolName, args = {}, roots = {}, domains = DEFAULT_DOMAINS }) {
  if (!ALLOWED_TOOLS.has(toolName)) return deny("tool_not_allowed");

  if (URL_TOOLS.has(toolName)) {
    let url;
    try {
      url = new URL(String(args.url));
    } catch {
      return deny("invalid_url");
    }
    if (url.protocol !== "http:" && url.protocol !== "https:") return deny("invalid_url");
    if (!domainAllowed(url.hostname, domains)) return deny("domain_not_allowed");
  }

  if (PATH_TOOLS.has(toolName)) {
    if (typeof args.name !== "string" || args.name.length === 0) return deny("path_not_allowed");
    const root = toolName.startsWith("memory_") ? roots.memory : roots.notes;
    if (!root || !isPathAllowed(root, args.name)) return deny("path_not_allowed");
  }

  return {
    allowed: true,
    reason: "ok",
    needsConfirm: CONFIRM_TOOLS.has(toolName),
  };
}
