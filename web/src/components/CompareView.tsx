import { AnimatePresence, motion } from "framer-motion";
import { CornerDownLeft, Lock, LoaderCircle, Sparkles } from "lucide-react";
import { useMemo, useState } from "react";
import { api, type AskResponse, type Doc, type Persona } from "../api";
import { isLocked } from "../lib/access";
import { parseAnswer } from "../lib/answer";
import { DocIcon } from "../lib/docs";
import { SUGGESTIONS, PersonaPicker } from "./CommandBar";
import { Library } from "./Library";

interface Props {
  personas: Persona[];
  docs: Doc[];
  generate: boolean;
}

export function CompareView({ personas, docs, generate }: Props) {
  const byId = (id: string) => personas.find((p) => p.user_id === id)!;
  const [aId, setA] = useState("munich_engineer");
  const [bId, setB] = useState("hr_partner");
  const [q, setQ] = useState(SUGGESTIONS[0].q);
  const [resA, setResA] = useState<AskResponse | null>(null);
  const [resB, setResB] = useState<AskResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [hover, setHover] = useState<string | null>(null);

  const run = async (question = q, a = aId, b = bId) => {
    if (!question.trim()) return;
    setLoading(true);
    setError(null);
    setResA(null);
    setResB(null);
    try {
      const [ra, rb] = await Promise.all([api.ask(a, question, generate), api.ask(b, question, generate)]);
      setResA(ra);
      setResB(rb);
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  };

  const diff = useMemo(() => {
    const s = new Set<string>();
    if (!resA || !resB) return s;
    for (const d of docs) if (isLocked(d, byId(aId), resA.trace) !== isLocked(d, byId(bId), resB.trace)) s.add(d.doc_id);
    return s;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resA, resB, docs]);

  return (
    <div className="flex h-full flex-col gap-4">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          run();
        }}
        className="flex items-center gap-3"
      >
        <PersonaPicker personas={personas} value={byId(aId)} onChange={(id) => (setA(id), resA && run(q, id, bId))} />
        <div className="flex h-12 flex-1 items-center gap-2 rounded-xl border border-ink-700 bg-ink-850 pl-4 pr-1.5 focus-within:border-blue-500/60">
          <input
            value={q}
            onChange={(e) => setQ(e.target.value)}
            className="h-full flex-1 bg-transparent text-[14.5px] outline-none"
            placeholder="Same question for both…"
          />
          <button
            type="submit"
            disabled={loading || !q.trim()}
            className="flex h-9 items-center gap-1.5 rounded-lg bg-blue-500 px-4 text-[13px] font-semibold text-white disabled:opacity-40"
          >
            {loading ? <LoaderCircle className="h-4 w-4 animate-spin" /> : <CornerDownLeft className="h-4 w-4" />}
            Compare
          </button>
        </div>
        <PersonaPicker
          personas={personas}
          value={byId(bId)}
          onChange={(id) => (setB(id), resB && run(q, aId, id))}
          align="right"
        />
      </form>

      {error && <div className="rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-2 text-sm text-red-200">{error}</div>}

      <div className="grid min-h-0 flex-1 grid-cols-2 gap-4">
        {[
          { p: byId(aId), r: resA },
          { p: byId(bId), r: resB },
        ].map(({ p, r }, idx) => (
          <Side
            key={idx}
            persona={p}
            res={r}
            docs={docs}
            loading={loading}
            hover={hover}
            setHover={setHover}
            diff={diff}
          />
        ))}
      </div>
      <AnimatePresence>
        {resA && resB && (
          <motion.div
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            className="flex items-center justify-center gap-2 text-[12px] text-ink-400"
          >
            <span className="h-2.5 w-2.5 rounded-sm ring-2 ring-amber-400/80" />
            {diff.size} documents are open to one person but locked for the other
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

function Side({
  persona,
  res,
  docs,
  loading,
  hover,
  setHover,
  diff,
}: {
  persona: Persona;
  res: AskResponse | null;
  docs: Doc[];
  loading: boolean;
  hover: string | null;
  setHover: (id: string | null) => void;
  diff: Set<string>;
}) {
  const locked = res ? docs.filter((d) => isLocked(d, persona, res.trace)).length : 0;
  const segs = useMemo(
    () =>
      res?.answer.text ? parseAnswer(res.answer.text, res.trace.reranking.ordering.map((x) => x.chunk_id)) : [],
    [res],
  );

  return (
    <div className="panel scroll-quiet flex min-h-0 flex-col gap-3 overflow-y-auto p-4">
      <div className="flex items-center justify-between">
        <div className="flex gap-3 font-mono text-[12px]">
          {res ? (
            <>
              <span className="text-red-300">
                <Lock className="mr-1 inline h-3 w-3" />
                {locked} locked
              </span>
              <span className="text-emerald-300">{res.trace.heat.permitted_paragraphs} searchable</span>
              <span className="text-violet-300">{res.trace.reranking.kept} sent to AI</span>
            </>
          ) : (
            <span className="text-ink-500">{loading ? "running…" : "ask to compare"}</span>
          )}
        </div>
        <span className="text-[11px] text-ink-400">{persona.display_name.split(",")[0]}</span>
      </div>

      <Library
        docs={docs}
        persona={persona}
        trace={res?.trace ?? null}
        stage={res ? 6 : 0}
        loading={loading}
        hover={hover}
        setHover={setHover}
        compact
        diff={res ? diff : undefined}
      />

      <AnimatePresence>
        {res && (
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.3 }}
            className="rounded-xl border border-violet-500/35 bg-violet-500/[0.06] p-3.5"
          >
            <div className="label mb-2 flex items-center gap-1.5 !text-violet-300">
              <Sparkles className="h-3 w-3" /> Answer
            </div>
            {res.answer.generated ? (
              <div className="text-[13px] leading-relaxed text-ink-100">
                {segs.map((s, i) =>
                  s.kind === "break" ? (
                    <div key={i} className="h-2" />
                  ) : s.kind === "text" ? (
                    s.bold ? (
                      <strong key={i}>{s.text}</strong>
                    ) : (
                      <span key={i}>{s.text}</span>
                    )
                  ) : s.kind === "cite" ? (
                    <span
                      key={i}
                      className="mx-0.5 inline-flex h-[17px] min-w-[17px] items-center justify-center rounded bg-violet-500 px-1 align-[1px] font-mono text-[10px] font-bold text-white"
                    >
                      {s.index ?? "!"}
                    </span>
                  ) : (
                    <span
                      key={i}
                      className="mx-0.5 inline-flex items-center gap-1 rounded border border-ink-600 bg-ink-800 px-1.5 text-[12px]"
                    >
                      <DocIcon docId={s.docId} className="h-3 w-3" />
                      {s.label}
                    </span>
                  ),
                )}
              </div>
            ) : (
              <div className="text-[12.5px] text-ink-400">{res.answer.reason ?? "AI answer is off."}</div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
