import { AnimatePresence, motion } from "framer-motion";
import { Check, Lock, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { Doc, Persona, Trace } from "../api";
import { failingAxes, isLocked, lockReason } from "../lib/access";
import { DocIcon, docMeta } from "../lib/docs";
import { attributes } from "../lib/personas";

interface Props {
  docs: Doc[];
  persona: Persona;
  trace: Trace | null;
  stage: number;
  loading?: boolean;
  hover: string | null;
  setHover: (id: string | null) => void;
  compact?: boolean;
  /** Compare view: documents whose lock state differs from the other person. */
  diff?: Set<string>;
}

const COLS = 5;

export function Library({ docs, persona, trace, stage, loading, hover, setHover, compact, diff }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(0);
  const [hoverDoc, setHoverDoc] = useState<string | null>(null);

  useEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);

  const gap = compact ? 6 : 10;
  const cardW = w > 0 ? (w - gap * (COLS - 1)) / COLS : 0;
  const cardH = compact ? 78 : 102;
  const rows = Math.ceil(docs.length / COLS);
  const height = rows * cardH + (rows - 1) * gap;
  const spread = compact || stage >= 1;

  // ---- what each stage reveals -------------------------------------------
  const showLocks = stage >= 3 && !!trace;
  const showHeat = stage >= 4 && !!trace;
  const showPicked = stage >= 5 && !!trace;

  const locked = useMemo(() => {
    const s = new Set<string>();
    if (showLocks) for (const d of docs) if (isLocked(d, persona, trace)) s.add(d.doc_id);
    return s;
  }, [docs, persona, trace, showLocks]);

  const found = useMemo(
    () => new Set(showHeat ? trace!.retrieval.candidates.map((c) => c.chunk_id) : []),
    [trace, showHeat],
  );
  const picked = useMemo(() => {
    const m = new Map<string, number>();
    if (showPicked) trace!.reranking.ordering.forEach((p, i) => m.set(p.chunk_id, i + 1));
    return m;
  }, [trace, showPicked]);
  const blocked = useMemo(
    () => new Set(showHeat ? (trace!.blocked_xray?.blocked ?? []).map((b) => b.chunk_id) : []),
    [trace, showHeat],
  );

  const heat = useMemo(() => {
    if (!trace) return null;
    const vals = Object.values(trace.heat.scores);
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    return (id: string) => {
      const s = trace.heat.scores[id];
      if (s === undefined) return null;
      return hi > lo ? (s - lo) / (hi - lo) : 1;
    };
  }, [trace]);

  // ---- counters --------------------------------------------------------------
  const total = docs.reduce((n, d) => n + d.chunks, 0);
  const lockedParas = docs.filter((d) => locked.has(d.doc_id)).reduce((n, d) => n + d.chunks, 0);

  let flatIndex = 0;

  return (
    <div className={compact ? "flex flex-col" : "flex h-full flex-col"}>
      {!compact && (
        <div className="mb-3 flex items-center justify-between">
          <div className="label">Policy library</div>
          <Counters
            stage={stage}
            trace={trace}
            docs={docs.length}
            total={total}
            lockedDocs={locked.size}
            lockedParas={lockedParas}
            picked={picked.size}
          />
        </div>
      )}

      <div ref={ref} className="relative w-full" style={{ height }}>
        {w > 0 &&
          docs.map((doc, i) => {
            const col = i % COLS;
            const row = Math.floor(i / COLS);
            const gx = col * (cardW + gap);
            const gy = row * (cardH + gap);
            // Pile: every card stacked near the centre, slightly fanned.
            const jx = ((i * 53) % 17) - 8;
            const jr = ((i * 37) % 13) - 6;
            const px = w / 2 - cardW / 2 + jx;
            const py = height / 2 - cardH / 2 - i * 1.6 + 18;

            const isLock = locked.has(doc.doc_id);
            const hasFound = doc.paragraphs.some((p) => found.has(p.chunk_id));
            const pickRanks = doc.paragraphs.map((p) => picked.get(p.chunk_id)).filter(Boolean) as number[];
            const hasBlockedMatch = doc.paragraphs.some((p) => blocked.has(p.chunk_id));
            const isDiff = diff?.has(doc.doc_id);
            const meta = docMeta(doc.doc_id, doc.title);

            let border = "rgb(39 48 66)";
            let bg = "rgb(19 26 38)";
            if (showLocks) border = isLock ? "rgb(239 68 68 / 0.45)" : "rgb(52 211 153 / 0.28)";
            if (showLocks && isLock) bg = "rgb(40 16 20)";
            if (showHeat && hasFound && !isLock) border = "rgb(34 211 238 / 0.75)";
            if (showHeat && hasBlockedMatch) border = "rgb(248 113 113 / 0.95)";
            if (showPicked && pickRanks.length) border = "rgb(167 139 250 / 0.95)";

            return (
              <motion.div
                key={doc.doc_id}
                data-doc={doc.doc_id}
                className={`absolute left-0 top-0 overflow-hidden rounded-xl border ${
                  showLocks && isLock ? "locked-stripes" : ""
                }`}
                style={{
                  width: cardW,
                  height: cardH,
                  zIndex: spread ? 1 : i,
                  // outline, not ring: the animated boxShadow would overwrite a ring.
                  outline: isDiff ? "2px solid rgb(251 191 36 / 0.85)" : "none",
                  outlineOffset: 2,
                }}
                initial={false}
                animate={{
                  x: spread ? gx : px,
                  y: spread ? gy : py,
                  rotate: spread ? 0 : loading ? [jr, jr + 3, jr - 2, jr] : jr,
                  borderColor: border,
                  backgroundColor: bg,
                  boxShadow:
                    showPicked && pickRanks.length
                      ? "0 0 0 1px rgb(167 139 250 / 0.4), 0 8px 30px -8px rgb(139 92 246 / 0.55)"
                      : showHeat && hasBlockedMatch
                        ? "0 0 0 1px rgb(248 113 113 / 0.35), 0 8px 30px -8px rgb(239 68 68 / 0.6)"
                        : showHeat && hasFound && !isLock
                        ? "0 8px 28px -10px rgb(34 211 238 / 0.45)"
                        : "0 6px 18px -10px rgb(0 0 0 / 0.6)",
                }}
                transition={{
                  type: "spring",
                  stiffness: 110,
                  damping: 18,
                  delay: spread && stage <= 1 ? i * 0.018 : showLocks && stage === 3 ? (i % COLS) * 0.05 + row * 0.04 : 0,
                  rotate: loading ? { duration: 1.2, repeat: Infinity, ease: "easeInOut" } : undefined,
                  borderColor: { duration: 0.45 },
                  backgroundColor: { duration: 0.45 },
                }}
                onMouseEnter={() => setHoverDoc(doc.doc_id)}
                onMouseLeave={() => setHoverDoc(null)}
              >
                <div className={`flex h-full flex-col ${compact ? "p-2" : "p-2.5"}`}>
                  <div className="flex items-start gap-2">
                    <div
                      className={`flex shrink-0 items-center justify-center rounded-lg ${
                        compact ? "h-6 w-6" : "h-7 w-7"
                      } ${showLocks && isLock ? "bg-red-500/15 text-red-300" : "bg-ink-700 text-ink-200"}`}
                    >
                      <DocIcon docId={doc.doc_id} className={compact ? "h-3.5 w-3.5" : "h-4 w-4"} />
                    </div>
                    <div className="min-w-0 flex-1">
                      <div
                        className={`font-medium leading-tight ${compact ? "truncate text-[11px]" : "line-clamp-2 text-[12.5px]"} ${
                          showLocks && isLock ? "text-ink-300" : "text-ink-100"
                        }`}
                      >
                        {meta.short}
                      </div>
                      {!compact && (
                        <div className="mt-0.5 truncate text-[10.5px] text-ink-400">
                          {showLocks && isLock ? (
                            <span className="text-red-300/90">{lockReason(doc, persona)}</span>
                          ) : (
                            <>
                              {doc.chunks} paragraphs
                              {doc.confidentiality_level === "confidential" && (
                                <span className="ml-1.5 text-amber-300/90">· confidential</span>
                              )}
                              {doc.confidentiality_level === "restricted" && (
                                <span className="ml-1.5 text-amber-200/70">· restricted</span>
                              )}
                            </>
                          )}
                        </div>
                      )}
                    </div>
                    <AnimatePresence>
                      {showLocks && isLock && (
                        <motion.div
                          initial={{ scale: 0, rotate: -30 }}
                          animate={{ scale: 1, rotate: 0 }}
                          exit={{ scale: 0 }}
                          transition={{ type: "spring", stiffness: 300, damping: 14, delay: (i % COLS) * 0.05 + row * 0.04 }}
                          className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-red-500 text-white shadow-lg shadow-red-500/40"
                        >
                          <Lock className="h-3 w-3" strokeWidth={2.5} />
                        </motion.div>
                      )}
                    </AnimatePresence>
                  </div>

                  {/* Ranks of this document's paragraphs that were sent to the AI. */}
                  <AnimatePresence>
                    {showPicked && pickRanks.length > 0 && (
                      <motion.div
                        initial={{ scale: 0, opacity: 0 }}
                        animate={{ scale: 1, opacity: 1 }}
                        exit={{ scale: 0, opacity: 0 }}
                        transition={{ type: "spring", stiffness: 320, damping: 16 }}
                        className={`absolute flex gap-0.5 ${compact ? "bottom-1.5 right-1.5" : "bottom-2 right-2"}`}
                      >
                        {[...pickRanks].sort((a, b) => a - b).slice(0, 4).map((r) => (
                          <span
                            key={r}
                            className="flex h-4 min-w-4 items-center justify-center rounded bg-violet-500 px-1 font-mono text-[9.5px] font-bold text-white shadow-md shadow-violet-500/40"
                          >
                            {r}
                          </span>
                        ))}
                      </motion.div>
                    )}
                  </AnimatePresence>

                  {/* One dot per paragraph. */}
                  <div
                    className={`mt-auto flex flex-wrap ${compact ? "gap-[2px]" : "gap-[3px]"}`}
                    style={{ paddingRight: showPicked && pickRanks.length ? Math.min(4, pickRanks.length) * 18 + 4 : 0 }}
                  >
                    {doc.paragraphs.map((p) => {
                      const k = flatIndex++;
                      const h = heat ? heat(p.chunk_id) : null;
                      const isFound = found.has(p.chunk_id);
                      const rank = picked.get(p.chunk_id);
                      const isBlocked = blocked.has(p.chunk_id);
                      const isHover = hover === p.chunk_id;
                      const size = compact ? 4 : 6;

                      let color = "rgb(58 69 89)";
                      if (showLocks && isLock) color = "rgb(239 68 68 / 0.22)";
                      if (showHeat && !isLock && h !== null)
                        color = `rgb(34 211 238 / ${(0.07 + 0.93 * Math.pow(h, 2.4)).toFixed(3)})`;
                      if (showHeat && isBlocked) color = "rgb(248 113 113)";
                      if (rank) color = "rgb(196 181 253)";

                      const ring = rank
                        ? "0 0 0 1.5px rgb(139 92 246), 0 0 8px rgb(139 92 246 / 0.8)"
                        : showHeat && isBlocked
                          ? "0 0 0 1.5px rgb(254 202 202 / 0.7), 0 0 8px rgb(239 68 68 / 0.8)"
                          : showHeat && isFound
                            ? "0 0 0 1px rgb(165 243 252 / 0.9)"
                            : "none";

                      return (
                        <span
                          key={p.chunk_id}
                          title={
                            showLocks && isLock
                              ? `${p.heading}\nLocked: never searched`
                              : h !== null && showHeat
                                ? `${p.heading}\nmatch ${trace!.heat.scores[p.chunk_id].toFixed(3)}`
                                : p.heading
                          }
                          onMouseEnter={() => (isFound || rank ? setHover(p.chunk_id) : undefined)}
                          onMouseLeave={() => (isFound || rank ? setHover(null) : undefined)}
                          className="block rounded-[2px]"
                          style={{
                            width: size,
                            height: size,
                            background: color,
                            boxShadow: isHover ? "0 0 0 2px white, 0 0 12px rgb(255 255 255 / 0.8)" : ring,
                            transform: isHover ? "scale(1.9)" : rank ? "scale(1.35)" : "scale(1)",
                            transition:
                              "background-color 600ms ease, box-shadow 300ms ease, transform 200ms ease",
                            transitionDelay: stage === 4 ? `${k * 3}ms` : "0ms",
                            position: "relative",
                            zIndex: isHover ? 5 : rank ? 2 : 1,
                          }}
                        />
                      );
                    })}
                  </div>
                </div>
              </motion.div>
            );
          })}

        {/* Pile caption */}
        <AnimatePresence>
          {!spread && w > 0 && (
            <motion.div
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              className="pointer-events-none absolute left-1/2 -translate-x-1/2 text-center"
              style={{ top: height / 2 + cardH / 2 + 36, zIndex: 50 }}
            >
              <div className="text-2xl font-semibold tracking-tight text-ink-100">
                {docs.length} documents · {total} paragraphs
              </div>
              <div className="mt-1 text-sm text-ink-400">
                {loading ? "Running the pipeline…" : "Ask a question to search them"}
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Access card for the hovered document */}
        <AnimatePresence>
          {hoverDoc && spread && !compact && (
            <AccessCard
              key={hoverDoc}
              doc={docs.find((d) => d.doc_id === hoverDoc)!}
              index={docs.findIndex((d) => d.doc_id === hoverDoc)}
              persona={persona}
              cardW={cardW}
              cardH={cardH}
              gap={gap}
              width={w}
            />
          )}
        </AnimatePresence>
      </div>

      {!compact && <Legend stage={stage} />}
    </div>
  );
}

function Counters(props: {
  stage: number;
  trace: Trace | null;
  docs: number;
  total: number;
  lockedDocs: number;
  lockedParas: number;
  picked: number;
}) {
  const { stage, trace, docs, total, lockedDocs, lockedParas, picked } = props;
  const items: { v: string | number; l: string; c?: string }[] = [
    { v: docs, l: "documents" },
    { v: total, l: "paragraphs" },
  ];
  if (stage >= 3 && trace) {
    items.push({ v: lockedDocs, l: "locked", c: "text-red-300" });
    items.push({ v: total - lockedParas, l: "searchable", c: "text-emerald-300" });
  }
  if (stage >= 4 && trace) items.push({ v: trace.retrieval.returned, l: "found", c: "text-cyan-300" });
  if (stage >= 5 && trace) items.push({ v: picked, l: "picked", c: "text-violet-300" });
  return (
    <div className="flex items-center gap-3.5">
      {items.map((it) => (
        <motion.div
          key={it.l}
          initial={{ opacity: 0, y: -4 }}
          animate={{ opacity: 1, y: 0 }}
          className="flex items-baseline gap-1 whitespace-nowrap"
        >
          <span className={`font-mono text-sm font-semibold tabular-nums ${it.c ?? "text-ink-100"}`}>{it.v}</span>
          <span className="text-[11px] text-ink-400">{it.l}</span>
        </motion.div>
      ))}
    </div>
  );
}

function Legend({ stage }: { stage: number }) {
  const items = [
    { c: "rgb(239 68 68 / 0.35)", l: "Locked, never searched", s: 3 },
    { c: "rgb(34 211 238 / 0.55)", l: "Searched · brighter = closer match", s: 4 },
    { c: "rgb(34 211 238)", l: "Found", s: 4, ring: "0 0 0 1px rgb(165 243 252)" },
    { c: "rgb(248 113 113)", l: "Would match, but locked", s: 4, ring: "0 0 6px rgb(239 68 68)" },
    { c: "rgb(196 181 253)", l: "Sent to the AI", s: 5, ring: "0 0 6px rgb(139 92 246)" },
  ];
  return (
    <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1.5">
      {items.map((it) => (
        <motion.div
          key={it.l}
          animate={{ opacity: stage >= it.s ? 1 : 0.25 }}
          className="flex items-center gap-1.5 text-[11px] text-ink-300"
        >
          <span className="block h-2 w-2 rounded-[2px]" style={{ background: it.c, boxShadow: it.ring }} />
          {it.l}
        </motion.div>
      ))}
    </div>
  );
}

function AccessCard(props: {
  doc: Doc;
  index: number;
  persona: Persona;
  cardW: number;
  cardH: number;
  gap: number;
  width: number;
}) {
  const { doc, index, persona, cardW, cardH, gap, width } = props;
  const col = index % COLS;
  const row = Math.floor(index / COLS);
  const popW = 260;
  const right = col * (cardW + gap) + cardW + 8;
  const x = right + popW > width ? col * (cardW + gap) - popW - 8 : right;
  const y = Math.max(0, row * (cardH + gap) - 10);
  const fails = new Set(failingAxes(doc, persona));
  const rows = attributes(persona).map((a) => {
    const allowed =
      a.key === "role"
        ? doc.allowed_roles
        : a.key === "site"
          ? doc.allowed_regions
          : a.key === "contract"
            ? doc.allowed_employment_types.map((t) => t.replace("Intern/Werkstudent", "Werkstudent"))
            : doc.allowed_seniority;
    return { ...a, allowed, ok: !fails.has(a.key as never) };
  });
  const open = fails.size === 0;

  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.96, x: x - 4 }}
      animate={{ opacity: 1, scale: 1, x }}
      exit={{ opacity: 0, scale: 0.96 }}
      transition={{ duration: 0.15 }}
      className="pointer-events-none absolute top-0 left-0 z-40 rounded-xl border border-ink-600 bg-ink-850/95 p-3 shadow-2xl backdrop-blur"
      style={{ width: popW, y }}
    >
      <div className="text-[12.5px] font-semibold leading-snug text-ink-100">{doc.title}</div>
      <div className="mt-0.5 text-[10.5px] text-ink-400">
        {doc.category} · {doc.chunks} paragraphs · {doc.confidentiality_level}
      </div>
      <div className="mt-2.5 space-y-1.5">
        {rows.map((r) => (
          <div key={r.key} className="flex items-start gap-2 text-[11px]">
            <span
              className={`mt-px flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-full ${
                r.ok ? "bg-emerald-500/20 text-emerald-300" : "bg-red-500/25 text-red-300"
              }`}
            >
              {r.ok ? <Check className="h-2.5 w-2.5" strokeWidth={3} /> : <X className="h-2.5 w-2.5" strokeWidth={3} />}
            </span>
            <span className="w-14 shrink-0 text-ink-400">{r.label}</span>
            <span className="text-ink-200">
              {r.allowed.includes("All") ? "Any" : r.allowed.join(", ")}
            </span>
          </div>
        ))}
      </div>
      <div
        className={`mt-2.5 rounded-md px-2 py-1 text-center text-[11px] font-medium ${
          open ? "bg-emerald-500/10 text-emerald-300" : "bg-red-500/10 text-red-300"
        }`}
      >
        {open ? "All 4 match: searchable" : "Locked: not every rule matches"}
      </div>
    </motion.div>
  );
}
