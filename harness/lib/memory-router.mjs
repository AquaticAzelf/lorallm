// Deterministic, rules-first intent routing for host memory orchestration.
// Pure and I/O-free so it can be unit-tested with no model or filesystem.

export const MEMORY_TAGS = Object.freeze([
  "profile", "targeted", "temporal", "conflict",
  "summary", "constraint", "state", "none",
]);

const RULES = Object.freeze([
  { tag: "profile", re: /what do i like|my prefer|what do i prefer|tell me about me|my name is|my favorite/ },
  { tag: "temporal", re: /when did|how long ago|\bfirst\b|\bbefore\b|\bafter\b|last time|chronolog/ },
  { tag: "conflict", re: /latest rule|did i change my mind|now i prefer|instead of|no longer/ },
  { tag: "constraint", re: /did i say not to|my rules|never do|don't ever|must not/ },
  { tag: "summary", re: /catch me up|summarize our|what have we talked about/ },
  { tag: "state", re: /status of|where are we on|ongoing|current project/ },
  { tag: "targeted", re: /what did i say about|remind me about|do you remember|find.*memory/ },
]);

export async function route(prompt, opts = {}) {
  const text = String(prompt ?? "").toLowerCase();
  for (const rule of RULES) {
    if (rule.re.test(text)) {
      return { tag: rule.tag, reason: "rule", confidence: 1 };
    }
  }
  if (typeof opts.classify === "function") {
    const tag = await opts.classify(String(prompt ?? ""));
    if (MEMORY_TAGS.includes(tag)) {
      return { tag, reason: "classifier", confidence: 0.8 };
    }
  }
  return { tag: "none", reason: "default", confidence: 0 };
}
