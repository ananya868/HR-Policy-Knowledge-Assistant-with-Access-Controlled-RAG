// Types mirror the FastAPI responses in src/hrrag/api.py.

export interface Persona {
  user_id: string;
  display_name: string;
  role: string;
  region: string;
  employment_type: string;
  seniority: string;
}

export interface Paragraph {
  chunk_id: string;
  heading: string;
  order: number;
}

export interface Doc {
  doc_id: string;
  title: string;
  category: string;
  category_number: number;
  confidentiality_level: string;
  allowed_roles: string[];
  allowed_regions: string[];
  allowed_employment_types: string[];
  allowed_seniority: string[];
  paragraphs: Paragraph[];
  chunks: number;
}

export interface Corpus {
  documents: Doc[];
  total_paragraphs: number;
}

export interface Health {
  status: string;
  chunks_indexed: number;
  generation_available: boolean;
  generation_model: string | null;
  generation_provider?: string | null;
  device: string;
}

export interface Term {
  token: string;
  weight: number;
}

export interface Candidate {
  chunk_id: string;
  doc_id: string;
  doc_title: string;
  heading_path: string[];
  score: number;
  text: string;
}

export interface Blocked {
  chunk_id: string;
  doc_id: string;
  doc_title: string;
  heading_path: string[];
  confidentiality_level: string;
  score_if_unfiltered: number;
  blocked_by: string[];
}

export interface Picked {
  chunk_id: string;
  doc_id: string;
  doc_title: string;
  heading_path: string[];
  rerank_score: number;
  retrieval_rank: number;
  text: string;
}

export interface Clause {
  axis: string;
  condition: string;
  value: string;
}

export interface Trace {
  identity: { user: Persona };
  filter: { description: string; clauses: Clause[]; composition: string; qdrant_filter: unknown };
  embedding: {
    model: string;
    device: string;
    dense_dims: number;
    sparse_terms: number;
    ms: number;
    terms: Term[];
    dense_preview: number[];
  };
  heat: { permitted_paragraphs: number; scores: Record<string, number> };
  retrieval: { ms: number; returned: number; candidates: Candidate[] };
  blocked_xray?: { blocked_count: number; blocked: Blocked[] };
  reranking: { model: string; ms: number; candidates_in: number; kept: number; ordering: Picked[] };
  prompt: { system_prompt: string; user_prompt: string; chars: number; excerpts: number };
}

export interface Answer {
  generated: boolean;
  provider?: string | null;
  cost_usd?: number | null;
  model?: string;
  ms?: number;
  text?: string;
  citations?: string[];
  invalid_citations?: string[];
  usage?: { input_tokens?: number; output_tokens?: number };
  reason?: string;
}

export interface AskResponse {
  question: string;
  cached: boolean;
  trace: Trace;
  answer: Answer;
  timings_ms: { embed: number; search: number; rerank: number; generate: number };
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`${res.status} ${res.statusText}${body ? `: ${body.slice(0, 200)}` : ""}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetch("/health").then((r) => json<Health>(r)),
  personas: () => fetch("/personas").then((r) => json<Persona[]>(r)),
  corpus: () => fetch("/corpus").then((r) => json<Corpus>(r)),
  ask: (user_id: string, question: string, generate: boolean) =>
    fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        user_id,
        question,
        generate,
        top_k: 6,
        retrieve_limit: 12,
        include_blocked_xray: true,
      }),
    }).then((r) => json<AskResponse>(r)),
};

// Fallback display prices (OpenAI gpt-4o list) when the server sends no cost.
export const PRICE_IN = 2.5 / 1e6;
export const PRICE_OUT = 10 / 1e6;
