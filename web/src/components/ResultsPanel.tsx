import { AnimatePresence, motion } from "framer-motion";
import { ChevronDown, EyeOff, Lock, ShieldCheck, Sparkles } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { AskResponse, Doc, Persona } from "../api";
import { PRICE_IN, PRICE_OUT } from "../api";
import { isLocked, lockReason } from "../lib/access";
import { parseAnswer } from "../lib/answer";
import { DocIcon, docMeta, sectionOf } from "../lib/docs";
import { VIDEO } from "../video/flags";

interface Props {
  res: AskResponse | null;
  docs: Doc[];
  persona: Persona;
  stage: number;
  hover: string | null;
  setHover: (id: string | null) => void;
  onTypingDone?: () => void;
}

export function ResultsPanel({ res, docs, persona, stage, hover, setHover, onTypingDone }: Props) {
  const scroller = useRef<HTMLDivElement>(null);
  const answerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (stage === 4) scroller.current?.scrollTo({ top: 0, behavior: "smooth" });
    if (stage !== 6) return;
    // Scroll the column itself, after the re-rank animation has settled. A
    // scrollIntoView started mid-animation was cancelled by the layout shifts.
    const t = setTimeout(() => {
      const box = scroller.current;
      const el = answerRef.current;
      if (!box || !el) return;
      const top = el.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop - 12;
      box.scrollTo({ top, behavior: "smooth" });
    }, 650);
    return () => clearTimeout(t);
  }, [stage]);

  if (!res || stage < 4) {
    return (
      <div className="flex h-full flex-col gap-3">
        <Placeholder label="Paragraphs found" icon={<ChevronDown className="h-4 w-4" />} />
        <Placeholder label="Answer" icon={<Sparkles className="h-4 w-4" />} />
      </div>
    );
  }

  const t = res.trace;
  return (
    <div ref={scroller} className="scroll-quiet flex h-full flex-col gap-3 overflow-y-auto pr-1">
      <Found res={res} stage={stage} hover={hover} setHover={setHover} />
      <BlockedList res={res} docs={docs} persona={persona} />
      <div ref={answerRef} data-demo="answer">
        <AnimatePresence>
          {stage >= 6 && (
            <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.4 }}>
              <AnswerCard res={res} docs={docs} persona={persona} setHover={setHover} onTypingDone={onTypingDone} />
            </motion.div>
          )}
        </AnimatePresence>
      </div>
      {stage >= 6 && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.4 }}
          className="grid grid-cols-3 gap-2"
        >
          <Stat v={t.reranking.kept} l="paragraphs sent to AI" c="text-violet-300" />
          <Stat v={0} l="locked paragraphs sent" c="text-emerald-300" />
          <Stat
            v={`${((res.timings_ms.embed + res.timings_ms.search + res.timings_ms.rerank + res.timings_ms.generate) / 1000).toFixed(1)}s`}
            l={res.cached && !VIDEO ? "replayed (cached)" : "total time"}
          />
        </motion.div>
      )}
    </div>
  );
}

function Placeholder({ label, icon }: { label: string; icon: React.ReactNode }) {
  return (
    <div className="panel flex flex-1 flex-col p-3.5">
      <div className="label">{label}</div>
      <div className="flex flex-1 flex-col items-center justify-center gap-2 text-ink-600">
        {icon}
        <div className="space-y-1.5">
          {[70, 85, 60].map((w, i) => (
            <div key={i} className="h-2 rounded-full bg-ink-800" style={{ width: w * 2 }} />
          ))}
        </div>
      </div>
    </div>
  );
}

function Found({
  res,
  stage,
  hover,
  setHover,
}: {
  res: AskResponse;
  stage: number;
  hover: string | null;
  setHover: (id: string | null) => void;
}) {
  const [open, setOpen] = useState<string | null>(null);
  const t = res.trace;
  const pickedIds = t.reranking.ordering.map((p) => p.chunk_id);
  const rows = useMemo(() => {
    if (stage < 5) {
      return t.retrieval.candidates.map((c, i) => ({
        id: c.chunk_id,
        doc: c.doc_id,
        title: c.doc_title,
        section: sectionOf(c.heading_path),
        text: c.text,
        score: c.score,
        rank: i + 1,
        state: "found" as const,
        was: i + 1,
      }));
    }
    const picked = t.reranking.ordering.map((p, i) => ({
      id: p.chunk_id,
      doc: p.doc_id,
      title: p.doc_title,
      section: sectionOf(p.heading_path),
      text: p.text,
      score: p.rerank_score,
      rank: i + 1,
      state: "picked" as const,
      was: p.retrieval_rank,
    }));
    const dropped = t.retrieval.candidates
      .filter((c) => !pickedIds.includes(c.chunk_id))
      .map((c) => ({
        id: c.chunk_id,
        doc: c.doc_id,
        title: c.doc_title,
        section: sectionOf(c.heading_path),
        text: c.text,
        score: c.score,
        rank: 0,
        state: "dropped" as const,
        was: t.retrieval.candidates.indexOf(c) + 1,
      }));
    return [...picked, ...dropped];
  }, [stage, t, pickedIds]);

  const maxScore = Math.max(...rows.filter((r) => r.state !== "dropped").map((r) => r.score), 0.0001);

  return (
    <div className="panel p-3.5">
      <div className="mb-2.5 flex items-center justify-between">
        <div className="label">{stage < 5 ? "Paragraphs found" : "Best paragraphs, re-ranked"}</div>
        <div className="font-mono text-[11px] text-ink-400">
          {stage < 5 ? (
            <span className="text-cyan-300">{t.retrieval.returned} found</span>
          ) : (
            <span className="text-violet-300">
              top {t.reranking.kept} of {t.reranking.candidates_in}
            </span>
          )}
        </div>
      </div>
      <div className="space-y-1.5">
        <AnimatePresence initial={true}>
          {rows.map((r, i) => {
            const isHover = hover === r.id;
            const moved = r.state === "picked" ? r.was - r.rank : 0;
            return (
              <motion.div
                // Animate position only. Animating size scales the row's
                // contents, which squashed paragraph text into neighbouring rows.
                layout="position"
                key={r.id}
                initial={{ opacity: 0, x: 16 }}
                animate={{ opacity: r.state === "dropped" ? 0.32 : 1, x: 0 }}
                exit={{ opacity: 0 }}
                transition={{
                  layout: { type: "spring", stiffness: 170, damping: 22 },
                  opacity: { delay: stage === 4 ? i * 0.05 : 0 },
                  x: { delay: stage === 4 ? i * 0.05 : 0 },
                }}
                onMouseEnter={() => setHover(r.id)}
                onMouseLeave={() => setHover(null)}
                onClick={() => r.state === "picked" && setOpen(open === r.id ? null : r.id)}
                className={`rounded-lg border transition-colors ${
                  r.state === "picked" ? "cursor-pointer" : ""
                } ${
                  isHover
                    ? "border-white/60 bg-ink-700"
                    : r.state === "picked"
                      ? "border-violet-500/40 bg-violet-500/[0.06]"
                      : "border-ink-700 bg-ink-900/60"
                } ${r.state === "dropped" ? "py-1" : "py-1.5"} px-2`}
              >
                <div className="flex items-center gap-2">
                  <span
                    className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-md font-mono text-[10px] font-bold ${
                      r.state === "picked"
                        ? "bg-violet-500 text-white"
                        : r.state === "dropped"
                          ? "bg-ink-700 text-ink-500"
                          : "bg-cyan-500/15 text-cyan-300"
                    }`}
                  >
                    {r.state === "dropped" ? "·" : r.rank}
                  </span>
                  <DocIcon docId={r.doc} className="h-3.5 w-3.5 shrink-0 text-ink-300" />
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[12px] font-medium text-ink-100">
                      {docMeta(r.doc, r.title).short}
                      <span className="ml-1.5 font-normal text-ink-400">{r.section}</span>
                    </div>
                  </div>
                  {r.state === "picked" && moved !== 0 && (
                    <span className={`font-mono text-[10px] ${moved > 0 ? "text-emerald-300" : "text-amber-300"}`}>
                      {moved > 0 ? "▲" : "▼"}
                      {Math.abs(moved)}
                    </span>
                  )}
                  {r.state !== "dropped" && (
                    <div className="h-1 w-12 shrink-0 overflow-hidden rounded-full bg-ink-700">
                      <motion.div
                        className={`h-full rounded-full ${r.state === "picked" ? "bg-violet-400" : "bg-cyan-400"}`}
                        initial={{ width: 0 }}
                        animate={{ width: `${Math.max(6, (r.score / maxScore) * 100)}%` }}
                        transition={{ duration: 0.5 }}
                      />
                    </div>
                  )}
                </div>
                {r.state === "picked" && (
                  <div
                    className={`mt-1 pl-7 text-[11.5px] leading-relaxed text-ink-300 ${open === r.id ? "" : "line-clamp-2"}`}
                  >
                    {r.text
                      .replace(/^#+\s.*\n+/gm, "")
                      .replace(/\[([^\]]+)\]\(doc:[^)]+\)/g, "$1")
                      .replace(/\*\*/g, "")}
                  </div>
                )}
              </motion.div>
            );
          })}
        </AnimatePresence>
      </div>
    </div>
  );
}

function BlockedList({ res, docs, persona }: { res: AskResponse; docs: Doc[]; persona: Persona }) {
  const blocked = res.trace.blocked_xray?.blocked ?? [];
  if (!blocked.length) {
    return (
      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        className="flex items-center gap-2 rounded-xl border border-emerald-500/25 bg-emerald-500/[0.06] px-3.5 py-2.5 text-[12px] text-emerald-200"
      >
        <ShieldCheck className="h-4 w-4" />
        Nothing relevant was locked for this person.
      </motion.div>
    );
  }
  const byDoc = new Map<string, typeof blocked>();
  for (const b of blocked) byDoc.set(b.doc_id, [...(byDoc.get(b.doc_id) ?? []), b]);
  const best = blocked[0].score_if_unfiltered;
  const topAllowed = res.trace.retrieval.candidates[0]?.score ?? 0;

  return (
    <motion.div
      data-demo="blocked"
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: 0.5 }}
      className="rounded-[14px] border border-red-500/30 bg-red-500/[0.05] p-3.5"
    >
      <div className="mb-2 flex items-center justify-between">
        <div className="label flex items-center gap-1.5 !text-red-300/90">
          <Lock className="h-3 w-3" />
          Matched, but locked
        </div>
        <span className="font-mono text-[11px] text-red-300">{blocked.length} paragraphs</span>
      </div>
      <div className="space-y-1">
        {[...byDoc.entries()].slice(0, 4).map(([docId, items]) => {
          const doc = docs.find((d) => d.doc_id === docId);
          return (
            <div key={docId} className="flex items-center gap-2 rounded-lg bg-ink-950/50 px-2 py-1.5">
              <DocIcon docId={docId} className="h-3.5 w-3.5 shrink-0 text-red-300" />
              <div className="min-w-0 flex-1 truncate text-[12px] text-ink-200">
                {docMeta(docId, items[0].doc_title).short}
                <span className="ml-1.5 text-ink-500">×{items.length}</span>
              </div>
              {doc && isLocked(doc, persona) && (
                <span className="shrink-0 rounded bg-red-500/15 px-1.5 py-0.5 text-[10px] text-red-300">
                  {lockReason(doc, persona)}
                </span>
              )}
            </div>
          );
        })}
      </div>
      <div className="mt-2 flex items-center gap-1.5 text-[11px] text-ink-400">
        <EyeOff className="h-3 w-3" />
        Text never loaded.
        {best > topAllowed && (
          <span className="text-red-300/90">Best locked match outranked everything allowed.</span>
        )}
      </div>
    </motion.div>
  );
}

function AnswerCard({
  res,
  docs,
  persona,
  setHover,
  onTypingDone,
}: {
  res: AskResponse;
  docs: Doc[];
  persona: Persona;
  setHover: (id: string | null) => void;
  onTypingDone?: () => void;
}) {
  const a = res.answer;
  // Memoised on the response so the typing effect does not restart on re-render.
  const segments = useMemo(
    () => (a.text ? parseAnswer(a.text, res.trace.reranking.ordering.map((p) => p.chunk_id)) : []),
    [res, a.text],
  );
  const [shown, setShown] = useState(0);

  useEffect(() => {
    setShown(0);
    if (!segments.length) {
      onTypingDone?.();
      return;
    }
    let n = 0;
    const step = Math.max(1, Math.round(segments.length / 90));
    const id = setInterval(() => {
      n = Math.min(segments.length, n + step);
      setShown(n);
      if (n >= segments.length) {
        clearInterval(id);
        onTypingDone?.();
      }
    }, 22);
    return () => clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [segments]);

  const usage = a.usage;
  const cost =
    a.cost_usd ?? (usage ? (usage.input_tokens ?? 0) * PRICE_IN + (usage.output_tokens ?? 0) * PRICE_OUT : null);

  return (
    <div className="rounded-[14px] border border-violet-500/40 bg-gradient-to-b from-violet-500/[0.09] to-transparent p-4 shadow-[0_10px_40px_-15px_rgba(139,92,246,0.5)]">
      <div className="mb-2.5 flex items-center justify-between">
        <div className="label flex items-center gap-1.5 !text-violet-300">
          <Sparkles className="h-3.5 w-3.5" />
          Answer
        </div>
        {a.generated && (
          <span className="rounded-md bg-ink-800 px-1.5 py-0.5 font-mono text-[10px] text-ink-300">
            {a.provider ? `${a.provider} · ` : ""}
            {a.model}
          </span>
        )}
      </div>

      {a.generated ? (
        <div className="text-[13.5px] leading-relaxed text-ink-100">
          {segments.slice(0, shown).map((s, i) => {
            if (s.kind === "break") return <div key={i} className="h-2" />;
            if (s.kind === "text") return s.bold ? <strong key={i}>{s.text}</strong> : <span key={i}>{s.text}</span>;
            if (s.kind === "cite")
              return (
                <span
                  key={i}
                  onMouseEnter={() => setHover(s.chunkId)}
                  onMouseLeave={() => setHover(null)}
                  className={`mx-0.5 inline-flex h-[18px] min-w-[18px] cursor-help items-center justify-center rounded px-1 align-[1px] font-mono text-[10px] font-bold ${
                    s.index ? "bg-violet-500 text-white" : "bg-red-500 text-white"
                  }`}
                >
                  {s.index ?? "!"}
                </span>
              );
            const doc = docs.find((d) => d.doc_id === s.docId);
            const locked = doc ? isLocked(doc, persona, res.trace) : false;
            return (
              <span
                key={i}
                className={`mx-0.5 inline-flex items-center gap-1 rounded-md border px-1.5 py-px align-[1px] text-[12px] ${
                  locked ? "border-red-500/40 bg-red-500/10 text-red-200" : "border-ink-600 bg-ink-800 text-ink-100"
                }`}
              >
                {locked ? <Lock className="h-3 w-3" /> : <DocIcon docId={s.docId} className="h-3 w-3" />}
                {s.label}
              </span>
            );
          })}
          {shown < segments.length && <span className="caret" />}
        </div>
      ) : (
        <div className="space-y-1.5 text-[13px] text-ink-300">
          {a.reason && <div className="text-amber-200/90">{a.reason}</div>}
          <div>
            {a.reason ? "Retrieval still ran in full: " : "AI answer is off. "}
            the {res.trace.reranking.kept} paragraphs above are exactly what the AI would receive.
          </div>
        </div>
      )}

      {a.generated && shown >= segments.length && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-white/5 pt-2.5 font-mono text-[10.5px] text-ink-400"
        >
          <span>{(a.ms! / 1000).toFixed(1)}s</span>
          {usage?.input_tokens && (
            <span>
              {usage.input_tokens.toLocaleString()} → {usage.output_tokens} tokens
            </span>
          )}
          {/* The video quotes money in euros only, so the dollar cost stays out of it. */}
          {cost !== null && !VIDEO && <span>${cost.toFixed(4)}</span>}
          <span className={a.invalid_citations?.length ? "text-red-300" : "text-emerald-300"}>
            {a.invalid_citations?.length ? `${a.invalid_citations.length} invalid sources` : "all sources verified"}
          </span>
        </motion.div>
      )}
    </div>
  );
}

function Stat({ v, l, c }: { v: string | number; l: string; c?: string }) {
  return (
    <div className="panel px-3 py-2">
      <div className={`font-mono text-lg font-semibold tabular-nums ${c ?? "text-ink-100"}`}>{v}</div>
      <div className="text-[10.5px] leading-tight text-ink-400">{l}</div>
    </div>
  );
}
