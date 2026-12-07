// Cheap deterministic checks for answers produced with memory evidence.
// No model call in v1; the escalation cap is a caller-side constant.

export const MAX_ESCALATIONS = 1;

const UNCERTAIN = /i don't know|i have no idea|not sure at all/i;

export function validate({ answer, evidence, tag } = {}) {
  const text = String(answer ?? "");
  const hasEvidence = String(evidence ?? "").trim().length > 0;
  if (!text.trim() && hasEvidence) {
    return { ok: false, reason: "empty_answer", escalate: true };
  }
  if (hasEvidence && UNCERTAIN.test(text)) {
    return { ok: false, reason: "uncertain_with_evidence", escalate: true };
  }
  return { ok: true, reason: "pass", escalate: false };
}
