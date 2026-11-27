/**
 * Video mode (?video). The recorder script (scripts/make_demo_video.py) hands the page a
 * timeline built from the measured voiceover, and the page plays it against the wall clock.
 *
 *   window.__demo.ready / .error   set after both flows ran once through the real backend
 *   window.__demo.flows            what each flow actually produced, checked by the recorder
 *   window.__demo.start(timeline)  starts playback, returns the start time (Date.now())
 *   window.__demo.missing          zoom targets that were not on screen when needed
 */
import { AnimatePresence, motion } from "framer-motion";
import { FileText, ShieldCheck, ShieldOff, Swords, Users } from "lucide-react";
import { useEffect, useRef, useState, type CSSProperties } from "react";
import { api, type AskResponse, type Doc, type Persona } from "../api";
import { isLocked } from "../lib/access";

export const FLOWS: Record<string, { persona: string; question: string }> = {
  lena: { persona: "munich_engineer", question: "What are the salary bands for a Lead engineer?" },
  silke: { persona: "hr_partner", question: "What are the salary bands for a Lead engineer?" },
};

export interface Line {
  start: number;
  dur: number;
  /** CSS selector to zoom into while this line plays. */
  focus?: string;
  /** Zoom no earlier than this stage has appeared. */
  focusAfterStage?: number;
  /** Extra wait (ms) before zooming, after the line or the stage starts. */
  focusDelay?: number;
}

export interface Scene {
  kind: "intro" | "flow" | "end";
  start: number;
  dur: number;
  flow?: string;
  stages?: number[];
  /** Absolute times (ms) at which the intro or end card reveals its next item. */
  cues?: number[];
  lines: Line[];
}

export interface Timeline {
  scenes: Scene[];
  total: number;
}

interface FlowSummary {
  persona: string;
  lockedDocs: number;
  totalDocs: number;
  blockedParagraphs: number;
  picked: number;
  answerGenerated: boolean;
  invalidCitations: number;
  answer: string;
  locked: string[];
}

interface DemoHandle {
  ready: boolean;
  error: string | null;
  flows: Record<string, FlowSummary>;
  missing: string[];
  /** Every zoom applied, for the recorder's log. */
  zooms: { focus: string; at: number; transform: string }[];
  start: (t: Timeline) => number;
  _go?: (t: Timeline, t0: number) => void;
}

declare global {
  interface Window {
    __demo?: DemoHandle;
  }
}

const ZOOM_MS = 600;
const ZOOM_MIN = 1.3;
const ZOOM_MAX = 1.8;
const ZOOM_MARGIN = 36;
const MIN_ZOOM_LINE_MS = 1500;
const STAGE_WINDOW = 0.7; // reveal a scene's stages within the first 70% of it

function handle(): DemoHandle {
  if (!window.__demo) {
    const d: DemoHandle = {
      ready: false,
      error: null,
      flows: {},
      missing: [],
      zooms: [],
      start: (t) => {
        const t0 = Date.now();
        d._go?.(t, t0);
        return t0;
      },
    };
    window.__demo = d;
  }
  return window.__demo;
}

// Module level, so React's double-run of effects in development cannot ask twice.
let prerun: Promise<Record<string, AskResponse>> | null = null;

function stageTimes(scene: Scene): number[] {
  const n = scene.stages?.length ?? 0;
  return Array.from({ length: n }, (_, i) => scene.start + (i * STAGE_WINDOW * scene.dur) / n);
}

interface Frame {
  scene: number;
  stage: number;
  cues: number;
  focus: string | null;
}

function frameAt(t: Timeline, e: number): Frame {
  let si = 0;
  t.scenes.forEach((s, i) => {
    if (s.start <= e) si = i;
  });
  const scene = t.scenes[si];
  const times = stageTimes(scene);
  let stage = 0;
  times.forEach((at, i) => {
    if (at <= e) stage = scene.stages![i];
  });
  const cues = (scene.cues ?? []).filter((c) => c <= e).length;
  let focus: string | null = null;
  for (const line of scene.lines) {
    if (!line.focus || line.dur < MIN_ZOOM_LINE_MS) continue;
    let from = line.start;
    if (line.focusAfterStage !== undefined) {
      const k = scene.stages?.indexOf(line.focusAfterStage) ?? -1;
      if (k >= 0) from = Math.max(from, times[k]);
    }
    from += line.focusDelay ?? 300;
    const to = line.start + line.dur - ZOOM_MS;
    if (to - from >= 900 && e >= from && e < to) focus = line.focus;
  }
  return { scene: si, stage, cues, focus };
}

/** Scrolls the nearest scrolling panel so the element is fully visible. Returns true if it had to scroll. */
function reveal(el: Element): boolean {
  for (let p = el.parentElement; p && p !== document.body; p = p.parentElement) {
    const oy = getComputedStyle(p).overflowY;
    if ((oy !== "auto" && oy !== "scroll") || p.scrollHeight <= p.clientHeight) continue;
    const pr = p.getBoundingClientRect();
    const er = el.getBoundingClientRect();
    if (er.top >= pr.top && er.bottom <= pr.bottom) return false;
    const k = pr.height / p.offsetHeight; // screen pixels per layout pixel
    p.scrollTo({ top: p.scrollTop + (er.top - pr.top) / k - 12, behavior: "smooth" });
    return true;
  }
  return false;
}

function zoomFor(container: HTMLElement, el: Element): CSSProperties | null {
  const W = container.offsetWidth;
  const H = container.offsetHeight;
  const cr = container.getBoundingClientRect();
  const r = el.getBoundingClientRect();
  const px = cr.width / W; // screen pixels per layout pixel, whatever zoom is applied right now
  const x = (r.left - cr.left) / px;
  const y = (r.top - cr.top) / px;
  const w = r.width / px;
  const h = r.height / px;
  const s = Math.min(ZOOM_MAX, (W - 2 * ZOOM_MARGIN) / w, (H - 2 * ZOOM_MARGIN) / h);
  if (s < ZOOM_MIN) return null; // too big to frame with a margin, so stay wide
  const clamp = (v: number, lo: number) => Math.min(0, Math.max(lo, v));
  const tx = clamp(W / 2 - s * (x + w / 2), W - s * W);
  const ty = clamp(H / 2 - s * (y + h / 2), H - s * H);
  return { transform: `translate(${tx}px, ${ty}px) scale(${s})` };
}

export function useVideoDirector(on: boolean, ready: boolean, docs: Doc[] | undefined, personas: Persona[]) {
  const [results, setResults] = useState<Record<string, AskResponse> | null>(null);
  const [run, setRun] = useState<{ t: Timeline; t0: number } | null>(null);
  const [frame, setFrame] = useState<Frame | null>(null);
  const [zoom, setZoom] = useState<CSSProperties | null>(null);
  const container = useRef<HTMLDivElement>(null);

  // Run both flows once through the real backend before anything is recorded.
  useEffect(() => {
    if (!on || !ready || !docs || !personas.length) return;
    const d = handle();
    d._go = (t, t0) => setRun({ t, t0 });
    prerun ??= (async () => {
      const out: Record<string, AskResponse> = {};
      for (const [id, f] of Object.entries(FLOWS)) out[id] = await api.ask(f.persona, f.question, true);
      return out;
    })();
    prerun
      .then((out) => {
        setResults(out);
        for (const [id, r] of Object.entries(out)) {
          const persona = personas.find((p) => p.user_id === FLOWS[id].persona)!;
          const locked = docs.filter((doc) => isLocked(doc, persona, r.trace)).map((doc) => doc.doc_id);
          d.flows[id] = {
            persona: persona.user_id,
            lockedDocs: locked.length,
            totalDocs: docs.length,
            blockedParagraphs: r.trace.blocked_xray?.blocked.length ?? 0,
            picked: r.trace.reranking.kept,
            answerGenerated: !!r.answer.generated,
            invalidCitations: r.answer.invalid_citations?.length ?? 0,
            answer: r.answer.text ?? "",
            locked,
          };
        }
        d.ready = true;
      })
      .catch((e) => {
        d.error = String(e);
      });
  }, [on, ready, docs, personas]);

  // The clock. State only changes when something on screen should change.
  useEffect(() => {
    if (!run) return;
    setFrame(null); // a new timeline: the old frame's scene index means nothing here
    let last = "";
    const tick = () => {
      const f = frameAt(run.t, Date.now() - run.t0);
      const key = JSON.stringify(f);
      if (key !== last) {
        last = key;
        setFrame(f);
      }
    };
    tick();
    const id = setInterval(tick, 20);
    return () => clearInterval(id);
  }, [run]);

  // Zoom in on the line's target, and back out when it ends.
  const focus = frame?.focus ?? null;
  useEffect(() => {
    const box = container.current;
    if (!focus || !box) {
      setZoom(null);
      return;
    }
    const el = document.querySelector(focus);
    if (!el) {
      const d = handle();
      if (!d.missing.includes(focus)) d.missing.push(focus);
      setZoom(null);
      return;
    }
    // A target below the fold of its panel is scrolled into view first, then framed.
    const t = setTimeout(() => {
      const z = zoomFor(box, el);
      handle().zooms.push({ focus, at: Date.now(), transform: z ? String(z.transform) : "too big to frame" });
      setZoom(z);
    }, reveal(el) ? 450 : 0);
    return () => clearTimeout(t);
  }, [focus]);

  const scene = (run && frame ? run.t.scenes[frame.scene] : null) ?? null;
  const flowId = scene?.flow ?? lastFlowBefore(run?.t, frame?.scene) ?? "lena";
  const flow = FLOWS[flowId];

  return {
    container,
    started: !!run,
    scene,
    cues: frame?.cues ?? 0,
    personaId: flow.persona,
    question: flow.question,
    res: results?.[flowId] ?? null,
    stage: scene?.kind === "flow" ? frame!.stage : scene?.kind === "end" ? 6 : 0,
    style: {
      transformOrigin: "0 0",
      transition: `transform ${ZOOM_MS}ms cubic-bezier(0.45, 0, 0.2, 1)`,
      transform: "translate(0px, 0px) scale(1)",
      ...(zoom ?? {}),
    } as CSSProperties,
  };
}

function lastFlowBefore(t: Timeline | undefined, si: number | undefined): string | undefined {
  if (!t || si === undefined) return undefined;
  for (let i = Math.min(si, t.scenes.length - 1); i >= 0; i--) if (t.scenes[i].flow) return t.scenes[i].flow;
  return undefined;
}

// ---------- intro and end cards ----------

const INTRO_ITEMS = [
  { icon: FileText, text: "Answers come from company policy documents" },
  { icon: Users, text: "Not everyone may see everything" },
  { icon: ShieldCheck, text: "Permissions are checked before the AI reads a word" },
];

export function VideoOverlay({ kind, cues }: { kind: "intro" | "end" | null; cues: number }) {
  return (
    <AnimatePresence>
      {kind && (
        <motion.div
          key={kind}
          initial={{ opacity: kind === "intro" ? 1 : 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.45 }}
          className="canvas-bg fixed inset-0 z-[100] flex flex-col items-center justify-center bg-ink-950"
        >
          {kind === "intro" ? <Intro cues={cues} /> : <End cues={cues} />}
        </motion.div>
      )}
    </AnimatePresence>
  );
}

function Intro({ cues }: { cues: number }) {
  return (
    <div className="flex w-[640px] flex-col items-center">
      <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-br from-blue-500 to-violet-500 shadow-xl shadow-blue-500/30">
        <ShieldCheck className="h-7 w-7 text-white" />
      </div>
      <div className="text-[34px] font-semibold tracking-tight text-ink-100">HR Policy Assistant</div>
      <div className="mt-1 text-[14px] text-ink-400">Access-controlled AI answers</div>
      <div className="mt-9 w-full space-y-2.5">
        {INTRO_ITEMS.map((it, i) => {
          const Icon = it.icon;
          return (
            <motion.div
              key={it.text}
              initial={false}
              animate={{ opacity: cues > i ? 1 : 0, y: cues > i ? 0 : 10 }}
              transition={{ duration: 0.4 }}
              className={`flex items-center gap-3 rounded-xl border px-4 py-3 text-[15px] ${
                i === 2 ? "border-blue-500/50 bg-blue-500/10 text-ink-100" : "border-ink-700 bg-ink-900/80 text-ink-200"
              }`}
            >
              <Icon className={`h-5 w-5 shrink-0 ${i === 2 ? "text-blue-300" : "text-ink-400"}`} />
              {it.text}
            </motion.div>
          );
        })}
      </div>
    </div>
  );
}

function End({ cues }: { cues: number }) {
  const items = [
    { icon: Swords, v: "262", l: "attack attempts", c: "text-ink-100", b: "border-ink-700 bg-ink-900/80" },
    { icon: ShieldOff, v: "0", l: "leaks of locked text", c: "text-emerald-300", b: "border-emerald-500/40 bg-emerald-500/[0.07]" },
  ];
  return (
    <div className="flex flex-col items-center">
      <div className="mb-8 flex items-center gap-2 text-[14px] text-ink-400">
        <ShieldCheck className="h-4 w-4 text-blue-300" />
        HR Policy Assistant · tested against attacks
      </div>
      <div className="flex gap-5">
        {items.map((it, i) => {
          const Icon = it.icon;
          return (
            <motion.div
              key={it.l}
              initial={false}
              animate={{ opacity: cues > i ? 1 : 0, scale: cues > i ? 1 : 0.94 }}
              transition={{ duration: 0.4 }}
              className={`flex w-[260px] flex-col items-center rounded-2xl border px-6 py-7 ${it.b}`}
            >
              <Icon className={`mb-3 h-6 w-6 ${it.c}`} />
              <div className={`font-mono text-[52px] font-semibold leading-none tabular-nums ${it.c}`}>{it.v}</div>
              <div className="mt-2 text-[14px] text-ink-300">{it.l}</div>
            </motion.div>
          );
        })}
      </div>
    </div>
  );
}
