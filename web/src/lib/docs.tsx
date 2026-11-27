import {
  Archive,
  Ban,
  Banknote,
  BookOpen,
  Briefcase,
  CalendarDays,
  Car,
  Cctv,
  Clock,
  Factory,
  FileText,
  Handshake,
  HardHat,
  HeartPulse,
  House,
  Laptop,
  MapPin,
  Megaphone,
  Plane,
  Scale,
  ShieldAlert,
  SquareParking,
  Target,
  UserPlus,
  Utensils,
  type LucideIcon,
} from "lucide-react";

interface DocMeta {
  short: string;
  icon: LucideIcon;
}

const META: Record<string, DocMeta> = {
  "01-employee-handbook": { short: "Employee Handbook", icon: BookOpen },
  "02-leave-policy-general": { short: "Leave Policy", icon: CalendarDays },
  "02-leave-policy-bavaria-annex": { short: "Bavaria Holidays", icon: MapPin },
  "03-working-hours-office-flextime": { short: "Office Hours", icon: Clock },
  "03-working-hours-production-shift": { short: "Shift Work", icon: Factory },
  "04-remote-work-general": { short: "Remote Work", icon: House },
  "04-remote-work-production-restricted": { short: "Remote · Production", icon: Ban },
  "05-expense-travel": { short: "Travel & Expenses", icon: Plane },
  "06-it-data-usage": { short: "IT & Data", icon: Laptop },
  "07-code-of-conduct": { short: "Code of Conduct", icon: Scale },
  "08-works-council-munich-mobile-work": { short: "Works Council · MUC", icon: Handshake },
  "08-works-council-berlin-time-tracking": { short: "Works Council · BER", icon: Handshake },
  "08-works-council-groupwide-performance-agreement": { short: "Targets Agreement", icon: Target },
  "09-onboarding-offboarding-standard": { short: "Onboarding & Exit", icon: UserPlus },
  "09-onboarding-offboarding-executive-exit": { short: "Executive Exit", icon: Briefcase },
  "10-video-surveillance-hamburg": { short: "CCTV · Hamburg", icon: Cctv },
  "11-canteen-facility-rules-munich": { short: "Canteen · Munich", icon: Utensils },
  "12-company-car-policy": { short: "Company Car", icon: Car },
  "13-parking-policy": { short: "Parking", icon: SquareParking },
  "14-whistleblower-policy": { short: "Whistleblowing", icon: Megaphone },
  "15-health-safety-general": { short: "Health & Safety", icon: HeartPulse },
  "15-health-safety-production": { short: "Safety · Production", icon: HardHat },
  "16-anti-harassment-complaints-procedure": { short: "Anti-Harassment", icon: ShieldAlert },
  "17-compensation-bonus-policy": { short: "Salary & Bonus", icon: Banknote },
  "18-data-retention-policy": { short: "Data Retention", icon: Archive },
};

export function docMeta(docId: string, fallbackTitle = docId): DocMeta {
  return META[docId] ?? { short: fallbackTitle, icon: FileText };
}

export function DocIcon({ docId, className }: { docId: string; className?: string }) {
  const Icon = docMeta(docId).icon;
  return <Icon className={className} strokeWidth={1.8} />;
}

/** Last part of a heading path, without the document title. */
export function sectionOf(path: string[]): string {
  return path.length > 1 ? path[path.length - 1] : path[0] ?? "";
}
