import { AnimatePresence, motion } from "framer-motion";
import { X } from "lucide-react";
import { useState } from "react";
import type { AskResponse } from "../api";

const TABS = ["Access filter", "Prompt sent to AI", "Timing", "Raw trace"] as const;

export function Inspector({ res, open, onClose }: { res: AskResponse | null; open: boolean; onClose: () => void }) {
  const [tab, setTab] = useState<(typeof TABS)[number]>(TABS[0]);
  return (
    <AnimatePresence>
      {open && res && (
        <>
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
            className="fixed inset-0 z-40 bg-black/50 backdrop-blur-[2px]"
          />
          <motion.aside
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ type: "spring", stiffness: 260, damping: 30 }}
            className="fixed inset-y-0 right-0 z-50 flex w-[620px] max-w-[92vw] flex-col border-l border-ink-700 bg-ink-900"
          >
            <div className="flex items-center justify-between border-b border-ink-700 px-5 py-3.5">
              <div className="text-[14px] font-semibold">Under the hood</div>
              <button onClick={onClose} className="rounded-lg p-1.5 text-ink-400 hover:bg-ink-700 hover:text-ink-100">
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="flex gap-1 border-b border-ink-700 px-4 py-2">
              {TABS.map((t) => (
                <button
                  key={t}
                  onClick={() => setTab(t)}
                  className={`rounded-lg px-3 py-1.5 text-[12.5px] font-medium transition ${
                    tab === t ? "bg-ink-700 text-ink-100" : "text-ink-400 hover:text-ink-200"
                  }`}
                >
                  {t}
                </button>
              ))}
            </div>
            <div className="scroll-quiet flex-1 overflow-y-auto p-5">
              {tab === "Access filter" && (
                <>
                  <p className="mb-3 text-[12.5px] text-ink-300">
                    Built server-side from the signed-in person and passed <b>into</b> the vector search, on both the
                    keyword and meaning paths.
                  </p>
                  <Code>{res.trace.filter.description}</Code>
                  <div className="h-3" />
                  <Code>{JSON.stringify(res.trace.filter.qdrant_filter, null, 2)}</Code>
                </>
              )}
              {tab === "Prompt sent to AI" && (
                <>
                  <p className="mb-3 text-[12.5px] text-ink-300">
                    The complete input the model received: {res.trace.prompt.excerpts} excerpts,{" "}
                    {res.trace.prompt.chars.toLocaleString()} characters. Nothing else.
                  </p>
                  <Code>{res.trace.prompt.user_prompt}</Code>
                  <div className="label mb-2 mt-4">System prompt</div>
                  <Code>{res.trace.prompt.system_prompt}</Code>
                </>
              )}
              {tab === "Timing" && (
                <div className="space-y-2">
                  {[
                    ["Read question (bge-m3, " + res.trace.embedding.device + ")", res.timings_ms.embed],
                    ["Filtered search (Qdrant)", res.timings_ms.search],
                    ["Re-rank (cross-encoder)", res.timings_ms.rerank],
                    ["Answer (" + (res.answer.model ?? "off") + ")", res.timings_ms.generate],
                  ].map(([l, v]) => (
                    <div key={l as string} className="flex justify-between rounded-lg bg-ink-850 px-3 py-2 text-[13px]">
                      <span className="text-ink-300">{l}</span>
                      <span className="font-mono text-ink-100">{(v as number).toFixed(0)} ms</span>
                    </div>
                  ))}
                  {res.cached && (
                    <p className="pt-2 text-[12px] text-ink-400">Replayed from cache; timings are from the original run.</p>
                  )}
                </div>
              )}
              {tab === "Raw trace" && <Code>{JSON.stringify(res, null, 2)}</Code>}
            </div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
}

function Code({ children }: { children: string }) {
  return (
    <pre className="scroll-quiet overflow-x-auto whitespace-pre-wrap break-words rounded-xl border border-ink-700 bg-ink-950 p-3.5 font-mono text-[11.5px] leading-relaxed text-ink-200">
      {children}
    </pre>
  );
}
