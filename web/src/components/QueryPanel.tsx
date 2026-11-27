import { AnimatePresence, motion } from "framer-motion";
import { ArrowDown, Lock, LockOpen } from "lucide-react";
import { useEffect, useRef } from "react";
import type { Persona, Trace } from "../api";
import { attributes, Avatar, jobTitle } from "../lib/personas";

interface Props {
  persona: Persona;
  question: string;
  trace: Trace | null;
  stage: number;
}

const reveal = {
  initial: { opacity: 0, y: 10 },
  animate: { opacity: 1, y: 0 },
  exit: { opacity: 0, y: -6 },
  transition: { duration: 0.35 },
};

export function QueryPanel({ persona, question, trace, stage }: Props) {
  const active = (n: number) => stage === n;
  const refs = useRef<(HTMLDivElement | null)[]>([]);

  // Keep the current step on screen as the flow advances.
  useEffect(() => {
    const el = refs.current[Math.min(stage, 3) - 1];
    if (el && stage >= 1 && stage <= 3) el.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [stage]);

  return (
    <div className="flex flex-col gap-2">
      {/* 1 · who is asking */}
      <Block n={1} stage={stage} title="Who's asking" innerRef={(el) => { refs.current[0] = el; }}>
        <div className="flex items-center gap-3">
          <Avatar persona={persona} size={40} />
          <div className="min-w-0">
            <div className="truncate text-[14px] font-semibold text-ink-100">{persona.display_name.split(",")[0]}</div>
            <div className="truncate text-[12px] text-ink-400">{jobTitle(persona)}</div>
          </div>
        </div>
        <div className="mt-3 grid grid-cols-2 gap-1.5">
          {attributes(persona).map((a, i) => (
            <motion.div
              key={a.key}
              animate={{
                borderColor: stage >= 3 ? "rgb(59 130 246 / 0.7)" : active(1) ? "rgb(59 130 246 / 0.4)" : "rgb(39 48 66)",
                backgroundColor: stage >= 3 ? "rgb(59 130 246 / 0.12)" : "rgb(15 20 30)",
              }}
              transition={{ delay: stage === 3 ? i * 0.12 : 0 }}
              className="rounded-lg border px-2 py-1.5"
            >
              <div className="text-[9.5px] font-semibold uppercase tracking-wider text-ink-400">{a.label}</div>
              <div className="truncate text-[12px] font-medium text-ink-100">{a.value}</div>
            </motion.div>
          ))}
        </div>
      </Block>

      <Arrow on={stage >= 2} />

      {/* 2 · the question, broken down */}
      <Block n={2} stage={stage} title="Question, broken down" innerRef={(el) => { refs.current[1] = el; }}>
        <div className="rounded-lg bg-ink-900/70 px-3 py-2 text-[13px] leading-snug text-ink-100">
          {question || <span className="text-ink-500">No question yet</span>}
        </div>
        <AnimatePresence>
          {stage >= 2 && trace && (
            <motion.div {...reveal} className="mt-3">
              <div className="mb-1.5 flex items-baseline justify-between">
                <span className="text-[11px] font-medium text-ink-300">Keywords</span>
                <span className="text-[10px] text-ink-500">weight</span>
              </div>
              <div className="space-y-1">
                {trace.embedding.terms.slice(0, 8).map((t, i) => {
                  const max = Math.max(...trace.embedding.terms.map((x) => x.weight), 0.001);
                  return (
                    <motion.div
                      key={t.token + i}
                      initial={{ opacity: 0, x: -8 }}
                      animate={{ opacity: 1, x: 0 }}
                      transition={{ delay: i * 0.08 }}
                      className="flex items-center gap-2"
                    >
                      <span className="w-24 truncate font-mono text-[11.5px] text-cyan-200">{t.token}</span>
                      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-ink-700">
                        <motion.div
                          className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-cyan-300"
                          initial={{ width: 0 }}
                          animate={{ width: `${(t.weight / max) * 100}%` }}
                          transition={{ delay: 0.15 + i * 0.08, duration: 0.5 }}
                        />
                      </div>
                      <span className="w-8 text-right font-mono text-[10px] tabular-nums text-ink-400">
                        {t.weight.toFixed(2)}
                      </span>
                    </motion.div>
                  );
                })}
              </div>

              <div className="mb-1.5 mt-3 flex items-baseline justify-between">
                <span className="text-[11px] font-medium text-ink-300">Meaning</span>
                <span className="text-[10px] text-ink-500">{trace.embedding.dense_dims}-d vector</span>
              </div>
              <div className="flex h-6 gap-px overflow-hidden rounded-md">
                {trace.embedding.dense_preview.map((v, i) => (
                  <motion.span
                    key={i}
                    className="flex-1"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    transition={{ delay: 0.4 + i * 0.006 }}
                    style={{
                      background:
                        v >= 0
                          ? `rgb(34 211 238 / ${(0.12 + 0.88 * Math.abs(v)).toFixed(2)})`
                          : `rgb(167 139 250 / ${(0.12 + 0.88 * Math.abs(v)).toFixed(2)})`,
                    }}
                  />
                ))}
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </Block>

      <Arrow on={stage >= 3} />

      {/* 3 · access filter */}
      <Block n={3} stage={stage} title="Access filter" innerRef={(el) => { refs.current[2] = el; }}>
        <div className="flex items-center gap-2.5">
          <motion.div
            animate={{
              backgroundColor: stage >= 3 ? "rgb(59 130 246)" : "rgb(28 36 51)",
              color: stage >= 3 ? "#fff" : "rgb(139 150 171)",
              rotate: stage === 3 ? [0, -12, 10, 0] : 0,
            }}
            transition={{ duration: 0.5 }}
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl"
          >
            {stage >= 3 ? <Lock className="h-4.5 w-4.5" /> : <LockOpen className="h-4.5 w-4.5" />}
          </motion.div>
          <div className="text-[12px] leading-snug text-ink-300">
            Only documents matching <span className="font-semibold text-ink-100">all 4</span> are searched.
          </div>
        </div>
        <AnimatePresence>
          {stage >= 3 && trace && (
            <motion.div {...reveal} className="mt-2.5 space-y-1 font-mono text-[11px]">
              {attributes(persona).map((a, i) => (
                <motion.div
                  key={a.key}
                  initial={{ opacity: 0, x: -6 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: 0.1 + i * 0.1 }}
                  className="flex items-center gap-1.5"
                >
                  <span className={i === 0 ? "w-7 text-ink-500" : "w-7 text-blue-300"}>{i === 0 ? "" : "AND"}</span>
                  <span className="text-ink-400">{a.label.toLowerCase()}</span>
                  <span className="text-ink-500">=</span>
                  <span className="truncate text-blue-200">{a.value}</span>
                </motion.div>
              ))}
            </motion.div>
          )}
        </AnimatePresence>
      </Block>
    </div>
  );
}

function Block({
  n,
  stage,
  title,
  children,
  innerRef,
}: {
  n: number;
  stage: number;
  title: string;
  children: React.ReactNode;
  innerRef?: (el: HTMLDivElement | null) => void;
}) {
  const on = stage >= n;
  const current = stage === n;
  return (
    <motion.div
      ref={innerRef}
      data-demo={`block-${n}`}
      animate={{
        opacity: stage === 0 || on ? 1 : 0.45,
        borderColor: current ? "rgb(59 130 246 / 0.55)" : "rgb(28 36 51)",
        boxShadow: current ? "0 0 0 3px rgb(59 130 246 / 0.12)" : "0 0 0 0 transparent",
      }}
      className="panel p-3.5"
    >
      <div className="label mb-2.5 flex items-center gap-1.5">
        <span
          className={`flex h-4 w-4 items-center justify-center rounded-full text-[9px] ${
            on ? "bg-blue-500 text-white" : "bg-ink-700 text-ink-400"
          }`}
        >
          {n}
        </span>
        {title}
      </div>
      {children}
    </motion.div>
  );
}

function Arrow({ on }: { on: boolean }) {
  return (
    <div className="flex justify-center">
      <motion.div animate={{ opacity: on ? 1 : 0.25, y: on ? [0, 2, 0] : 0 }} transition={{ duration: 0.6 }}>
        <ArrowDown className="h-3.5 w-3.5 text-ink-400" />
      </motion.div>
    </div>
  );
}
