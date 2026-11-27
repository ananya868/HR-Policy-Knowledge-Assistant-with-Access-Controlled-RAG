import { motion } from "framer-motion";
import { Columns2, Cpu, LoaderCircle, ShieldCheck, Workflow } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api, type AskResponse, type Corpus, type Health, type Persona } from "./api";
import { PersonaPicker, QuestionInput } from "./components/CommandBar";
import { CompareView } from "./components/CompareView";
import { Inspector } from "./components/Inspector";
import { Library } from "./components/Library";
import { QueryPanel } from "./components/QueryPanel";
import { ResultsPanel } from "./components/ResultsPanel";
import { StageRail } from "./components/StageRail";
import { LAST_STAGE, STAGES } from "./lib/stages";
import { useVideoDirector, VideoOverlay } from "./video/director";
import { VIDEO } from "./video/flags";

type View = "flow" | "compare";

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [corpus, setCorpus] = useState<Corpus | null>(null);
  const [bootError, setBootError] = useState(false);

  const [view, setView] = useState<View>("flow");
  const [personaId, setPersonaId] = useState("munich_engineer");
  const [question, setQuestion] = useState("");

  const [res, setRes] = useState<AskResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [stage, setStage] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [hover, setHover] = useState<string | null>(null);
  const [inspect, setInspect] = useState(false);
  const askId = useRef(0);

  // ---- boot: wait for the API (it loads two models on start) --------------
  useEffect(() => {
    let stop = false;
    const boot = async () => {
      while (!stop) {
        try {
          const [h, p, c] = await Promise.all([api.health(), api.personas(), api.corpus()]);
          if (stop) return;
          setHealth(h);
          setPersonas(p);
          setCorpus(c);
          setBootError(false);
          return;
        } catch {
          setBootError(true);
          await new Promise((r) => setTimeout(r, 2500));
        }
      }
    };
    boot();
    return () => {
      stop = true;
    };
  }, []);

  // ---- autoplay through the stages ----------------------------------------
  useEffect(() => {
    if (!playing || !res || stage >= LAST_STAGE) return;
    const hold = STAGES.find((s) => s.n === stage)?.hold ?? 1000;
    const t = setTimeout(() => setStage((s) => Math.min(LAST_STAGE, s + 1)), hold);
    return () => clearTimeout(t);
  }, [playing, stage, res]);

  const ask = useCallback(
    async (q?: string, who?: string) => {
      const text = (q ?? question).trim();
      const pid = who ?? personaId;
      if (!text) return;
      const id = ++askId.current;
      setLoading(true);
      setError(null);
      setRes(null);
      setStage(0);
      setPlaying(false);
      try {
        // Always ask for an AI answer when a provider is configured.
        const r = await api.ask(pid, text, true);
        if (id !== askId.current) return;
        setRes(r);
        setStage(1);
        setPlaying(true);
      } catch (e) {
        if (id === askId.current) setError(String(e));
      } finally {
        if (id === askId.current) setLoading(false);
      }
    },
    [question, personaId],
  );

  const video = useVideoDirector(VIDEO, !!health, corpus?.documents, personas);
  // In video mode the timeline decides who is asking, what, and how far the flow has got.
  const shownRes = VIDEO ? video.res : res;
  const shownStage = VIDEO ? video.stage : stage;
  const shownQuestion = VIDEO ? video.question : question;
  const persona = personas.find((p) => p.user_id === (VIDEO ? video.personaId : personaId));
  const overlay = !VIDEO ? null : !video.started || video.scene?.kind === "intro" ? "intro" : video.scene?.kind === "end" ? "end" : null;

  if (!health || !corpus || !persona) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 text-ink-300">
        <LoaderCircle className="h-6 w-6 animate-spin text-blue-400" />
        <div className="text-sm">{bootError ? "Waiting for the API to load its models…" : "Connecting…"}</div>
        {bootError && <div className="font-mono text-xs text-ink-500">python scripts/serve.py</div>}
      </div>
    );
  }

  return (
    <div className="h-full overflow-hidden bg-ink-950">
    {VIDEO && <VideoOverlay kind={overlay} cues={video.cues} />}
    <div ref={video.container} style={VIDEO ? video.style : undefined} className="flex h-full flex-col bg-ink-950">
      {/* header */}
      <header className="flex h-14 shrink-0 items-center justify-between border-b border-ink-800 px-6">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-blue-500 to-violet-500 shadow-lg shadow-blue-500/30">
            <ShieldCheck className="h-4.5 w-4.5 text-white" />
          </div>
          <div className="leading-tight">
            <div className="text-[14px] font-semibold tracking-tight">HR Policy Assistant</div>
            <div className="text-[11px] text-ink-400">Access-controlled RAG · Solvara Technik GmbH</div>
          </div>
        </div>
        <div className={`flex items-center gap-1 rounded-xl border border-ink-700 bg-ink-900 p-1 ${VIDEO ? "invisible" : ""}`}>
          {(
            [
              ["flow", "Pipeline", Workflow],
              ["compare", "Compare two people", Columns2],
            ] as const
          ).map(([v, l, Icon]) => (
            <button
              key={v}
              onClick={() => setView(v)}
              className={`relative flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-[12.5px] font-medium transition ${
                view === v ? "text-ink-100" : "text-ink-400 hover:text-ink-200"
              }`}
            >
              {view === v && (
                <motion.span layoutId="tab" className="absolute inset-0 rounded-lg bg-ink-700" transition={{ duration: 0.25 }} />
              )}
              <Icon className="relative h-3.5 w-3.5" />
              <span className="relative">{l}</span>
            </button>
          ))}
        </div>
        <div className="flex items-center gap-2 font-mono text-[11px] text-ink-400">
          <Cpu className="h-3.5 w-3.5" />
          {health.device.toUpperCase()} ·{" "}
          {health.generation_model
            ? `${health.generation_provider ? health.generation_provider + " " : ""}${health.generation_model}`
            : "no LLM"}{" "}
          · {health.chunks_indexed} paragraphs
        </div>
      </header>

      {view === "compare" ? (
        <main className="min-h-0 flex-1 p-5">
          <CompareView personas={personas} docs={corpus.documents} generate />
        </main>
      ) : (
        <main className="flex min-h-0 flex-1 flex-col gap-4 px-6 pb-5 pt-4">
          {/* ask */}
          <div className="flex items-start gap-3">
            <PersonaPicker
              personas={personas}
              value={persona}
              onChange={(id) => {
                setPersonaId(id);
                // Switching person re-asks the same question, so the lock pattern visibly changes.
                if (question.trim() && (res || loading)) ask(question, id);
                else {
                  setRes(null);
                  setStage(0);
                }
              }}
            />
            <QuestionInput
              value={shownQuestion}
              onChange={setQuestion}
              onSubmit={(q) => ask(q)}
              loading={loading}
              hideSuggestions={VIDEO}
            />
          </div>

          <StageRail
            stage={shownStage}
            setStage={setStage}
            res={shownRes}
            hideControls={VIDEO}
            loading={loading}
            playing={playing}
            setPlaying={setPlaying}
            onReplay={() => {
              setStage(1);
              setPlaying(true);
            }}
            onInspect={() => setInspect(true)}
          />

          {error && (
            <div className="rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-2 text-[13px] text-red-200">
              {error}
            </div>
          )}

          {/* the flow: question → library → results */}
          <div className="grid min-h-0 flex-1 grid-cols-[290px_minmax(0,1fr)_400px] gap-4">
            <div className="scroll-quiet min-h-0 overflow-y-auto pr-1">
              <QueryPanel
                persona={persona}
                question={shownRes?.question ?? shownQuestion}
                trace={shownRes?.trace ?? null}
                stage={shownStage}
              />
            </div>
            <div className="panel canvas-bg scroll-quiet min-h-0 overflow-y-auto p-4">
              <Library
                docs={corpus.documents}
                persona={persona}
                trace={shownRes?.trace ?? null}
                stage={shownStage}
                loading={loading}
                hover={hover}
                setHover={setHover}
              />
            </div>
            <div className="min-h-0">
              <ResultsPanel
                res={shownRes}
                docs={corpus.documents}
                persona={persona}
                stage={shownStage}
                hover={hover}
                setHover={setHover}
              />
            </div>
          </div>
        </main>
      )}

      <Inspector res={res} open={inspect} onClose={() => setInspect(false)} />
    </div>
    </div>
  );
}
