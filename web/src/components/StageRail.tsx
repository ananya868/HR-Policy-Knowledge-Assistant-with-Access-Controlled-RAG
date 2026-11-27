import { motion } from "framer-motion";
import { ChevronLeft, ChevronRight, Code, Pause, Play, RotateCcw } from "lucide-react";
import type { AskResponse } from "../api";
import { LAST_STAGE, STAGES } from "../lib/stages";

interface Props {
  stage: number;
  setStage: (n: number) => void;
  res: AskResponse | null;
  loading: boolean;
  playing: boolean;
  setPlaying: (v: boolean) => void;
  onReplay: () => void;
  onInspect: () => void;
  hideControls?: boolean;
}

export function StageRail({ stage, setStage, res, loading, playing, setPlaying, onReplay, onInspect, hideControls }: Props) {
  const timing = (n: number): string | null => {
    if (!res) return null;
    const t = res.timings_ms;
    switch (n) {
      case 1:
        return "server-side";
      case 2:
        return `${t.embed.toFixed(0)} ms`;
      case 3:
        return "4 rules";
      case 4:
        return `${t.search.toFixed(0)} ms`;
      case 5:
        return `${t.rerank.toFixed(0)} ms`;
      case 6:
        return res.answer.generated ? `${(t.generate / 1000).toFixed(1)} s` : "off";
    }
    return null;
  };
  const progress = stage <= 1 ? 0 : (stage - 1) / (LAST_STAGE - 1);

  return (
    <div className="flex items-center gap-4">
      <div className="relative flex flex-1 items-start justify-between">
        {/* track */}
        <div className="absolute left-4 right-4 top-4 h-[2px] rounded-full bg-ink-700" />
        <motion.div
          className="absolute left-4 top-4 h-[2px] rounded-full bg-gradient-to-r from-blue-500 via-cyan-400 to-violet-400"
          animate={{ width: `calc((100% - 2rem) * ${progress})` }}
          transition={{ type: "spring", stiffness: 80, damping: 20 }}
        />
        {STAGES.map((s) => {
          const done = stage > s.n;
          const current = stage === s.n;
          const Icon = s.icon;
          return (
            <button
              key={s.n}
              disabled={!res}
              onClick={() => {
                setPlaying(false);
                setStage(s.n);
              }}
              className="relative z-10 flex w-[96px] flex-col items-center gap-1.5 disabled:cursor-default"
            >
              <motion.div
                animate={{
                  backgroundColor: current ? "rgb(59 130 246)" : done ? "rgb(30 58 138)" : "rgb(19 26 38)",
                  borderColor: current || done ? "rgb(96 165 250)" : "rgb(39 48 66)",
                  scale: current ? 1.12 : 1,
                  boxShadow: current ? "0 0 0 5px rgb(59 130 246 / 0.18)" : "0 0 0 0 transparent",
                }}
                className="flex h-8 w-8 items-center justify-center rounded-full border"
              >
                {loading && s.n <= 2 ? (
                  <motion.span
                    animate={{ opacity: [0.3, 1, 0.3] }}
                    transition={{ duration: 1, repeat: Infinity, delay: s.n * 0.2 }}
                  >
                    <Icon className="h-4 w-4 text-blue-300" />
                  </motion.span>
                ) : (
                  <Icon className={`h-4 w-4 ${current || done ? "text-white" : "text-ink-400"}`} />
                )}
              </motion.div>
              <span className={`text-[11.5px] font-medium ${current ? "text-ink-100" : done ? "text-ink-300" : "text-ink-500"}`}>
                {s.label}
              </span>
              <span className="h-3 font-mono text-[10px] text-ink-500">{stage >= s.n ? timing(s.n) : ""}</span>
            </button>
          );
        })}
      </div>

      {!hideControls && <div className="flex items-center gap-1 rounded-xl border border-ink-700 bg-ink-850 p-1">
        <Ctl disabled={!res || stage <= 1} onClick={() => (setPlaying(false), setStage(Math.max(1, stage - 1)))} title="Previous step">
          <ChevronLeft className="h-4 w-4" />
        </Ctl>
        <Ctl
          disabled={!res}
          onClick={() => (stage >= LAST_STAGE ? onReplay() : setPlaying(!playing))}
          title={playing ? "Pause" : stage >= LAST_STAGE ? "Replay" : "Play"}
          primary
        >
          {stage >= LAST_STAGE ? (
            <RotateCcw className="h-4 w-4" />
          ) : playing ? (
            <Pause className="h-4 w-4" />
          ) : (
            <Play className="h-4 w-4" />
          )}
        </Ctl>
        <Ctl
          disabled={!res || stage >= LAST_STAGE}
          onClick={() => (setPlaying(false), setStage(Math.min(LAST_STAGE, stage + 1)))}
          title="Next step"
        >
          <ChevronRight className="h-4 w-4" />
        </Ctl>
        <div className="mx-0.5 h-5 w-px bg-ink-700" />
        <Ctl disabled={!res} onClick={onInspect} title="Under the hood">
          <Code className="h-4 w-4" />
        </Ctl>
      </div>}
    </div>
  );
}

function Ctl({
  children,
  onClick,
  disabled,
  title,
  primary,
}: {
  children: React.ReactNode;
  onClick: () => void;
  disabled?: boolean;
  title: string;
  primary?: boolean;
}) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      title={title}
      className={`flex h-8 w-8 items-center justify-center rounded-lg transition disabled:opacity-30 ${
        primary ? "bg-blue-500 text-white hover:bg-blue-400" : "text-ink-300 hover:bg-ink-700 hover:text-ink-100"
      }`}
    >
      {children}
    </button>
  );
}
