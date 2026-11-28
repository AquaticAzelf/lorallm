export function appendPersonaCard(prompt, card) {
  const head = String(prompt ?? "").trimEnd();
  const body = String(card ?? "").trim();
  if (!body) return head;
  return `${head}\n\n## Editable persona card\n${body}`;
}
