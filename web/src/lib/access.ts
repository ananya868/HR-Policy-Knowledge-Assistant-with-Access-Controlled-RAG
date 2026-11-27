import type { Doc, Persona, Trace } from "../api";

/**
 * Whether a document is locked for a persona.
 *
 * When a trace is available the answer comes from the server: a document is
 * readable exactly when its paragraphs appear in the server's permission-
 * filtered relevance scores. The client-side rule is only used to preview
 * locks before a question has been asked, and mirrors the server's rule.
 */
export function isLocked(doc: Doc, persona: Persona, trace?: Trace | null): boolean {
  if (trace) {
    return !doc.paragraphs.some((p) => p.chunk_id in trace.heat.scores);
  }
  return failingAxes(doc, persona).length > 0;
}

export type Axis = "role" | "site" | "contract" | "seniority";

export function failingAxes(doc: Doc, p: Persona): Axis[] {
  const out: Axis[] = [];
  if (!doc.allowed_roles.includes(p.role)) out.push("role");
  if (!doc.allowed_regions.includes(p.region) && !doc.allowed_regions.includes("All"))
    out.push("site");
  if (!doc.allowed_employment_types.includes(p.employment_type)) out.push("contract");
  if (!doc.allowed_seniority.includes(p.seniority)) out.push("seniority");
  return out;
}

/** A short human reason, like "HR & execs only" or "Hamburg only". */
export function lockReason(doc: Doc, p: Persona): string {
  const axis = failingAxes(doc, p)[0];
  if (!axis) return "";
  if (axis === "role") {
    const r = doc.allowed_roles;
    if (r.every((x) => x === "HR Admin" || x === "Executive")) return "HR & execs only";
    if (!r.includes("Employee")) return "Managers & up";
    return `Not for ${p.role}`;
  }
  if (axis === "site") return `${doc.allowed_regions.join(" / ")} only`;
  if (axis === "contract") return `Not for ${p.employment_type.split("/")[0]}`;
  return `${doc.allowed_seniority.join(" / ")} only`;
}
