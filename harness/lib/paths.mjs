import { resolve, sep } from "node:path";

export function isPathAllowed(root, candidate) {
  try {
    const base = resolve(root);
    const target = resolve(base, String(candidate));
    return target === base || target.startsWith(base + sep);
  } catch {
    return false;
  }
}
