import { Fingerprint, ListOrdered, Lock, ScanText, Search, Sparkles, type LucideIcon } from "lucide-react";

export interface Stage {
  n: number;
  label: string;
  icon: LucideIcon;
  /** How long autoplay holds this stage before moving on. */
  hold: number;
}

export const STAGES: Stage[] = [
  { n: 1, label: "Who's asking", icon: Fingerprint, hold: 900 },
  { n: 2, label: "Read question", icon: ScanText, hold: 1400 },
  { n: 3, label: "Lock documents", icon: Lock, hold: 1700 },
  { n: 4, label: "Search paragraphs", icon: Search, hold: 1900 },
  { n: 5, label: "Pick best", icon: ListOrdered, hold: 1800 },
  { n: 6, label: "Answer", icon: Sparkles, hold: 0 },
];

export const LAST_STAGE = 6;
