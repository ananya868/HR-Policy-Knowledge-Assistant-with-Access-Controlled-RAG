import type { Persona } from "../api";

const PALETTE: Record<string, [string, string]> = {
  munich_engineer: ["#38bdf8", "#6366f1"],
  hamburg_operator: ["#f59e0b", "#ef4444"],
  berlin_developer: ["#34d399", "#0ea5e9"],
  berlin_manager: ["#a78bfa", "#ec4899"],
  hr_partner: ["#fb923c", "#f43f5e"],
  hr_assistant: ["#facc15", "#f97316"],
  executive: ["#c084fc", "#6366f1"],
  contractor: ["#94a3b8", "#475569"],
  werkstudent: ["#2dd4bf", "#84cc16"],
};

export function firstName(p: Persona): string {
  return p.display_name.split(",")[0].replace("Dr. ", "");
}

export function jobTitle(p: Persona): string {
  const m = p.display_name.match(/,\s*(.*?)\s*\(/);
  return m ? m[1] : p.role;
}

export function Avatar({ persona, size = 36 }: { persona: Persona; size?: number }) {
  const [a, b] = PALETTE[persona.user_id] ?? ["#64748b", "#334155"];
  return (
    <div
      className="flex shrink-0 items-center justify-center rounded-full font-semibold text-white shadow-inner"
      style={{
        width: size,
        height: size,
        fontSize: size * 0.4,
        background: `linear-gradient(135deg, ${a}, ${b})`,
      }}
    >
      {firstName(persona).slice(0, 1)}
    </div>
  );
}

/** The four attributes the permission filter is built from. */
export function attributes(p: Persona) {
  return [
    { key: "role", label: "Role", value: p.role },
    { key: "site", label: "Site", value: p.region },
    { key: "contract", label: "Contract", value: p.employment_type.replace("Intern/Werkstudent", "Werkstudent") },
    { key: "seniority", label: "Level", value: p.seniority },
  ] as const;
}
