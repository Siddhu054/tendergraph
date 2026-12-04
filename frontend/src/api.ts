export type Mode = "vector" | "hybrid" | "hybrid_rerank" | "graph";
export const MODES: Mode[] = ["vector", "hybrid", "hybrid_rerank", "graph"];
export const MODE_LABEL: Record<string, string> = {
  auto: "Auto",
  vector: "Vector",
  hybrid: "Hybrid",
  hybrid_rerank: "Hybrid + rerank",
  graph: "Graph",
};

export interface Doc {
  doc_id: string; filename: string; status: string; error: string; pages: number; chunks: number;
  flagged: number; refs_found: number; refs_resolved: number;
}
export interface Report {
  title: string; pages: number; tables: number;
  quality: { page: number; route: string; confidence: number; chars: number }[];
  safety: { page: number; kind: string; excerpt: string }[];
}
export interface PathStep { source: string; edge: string; target: string; reverse: boolean }
export interface Evidence {
  chunk_id: string; text: string; doc_id: string; clause_id: string; page: number; score: number;
  source: string; hop_distance: number; path: PathStep[]; heading_path: string[]; suspicious: boolean;
}
export interface Citation {
  cite_id: string; chunk_id: string; doc_id: string; clause_id: string; page: number;
  page_end: number; heading_path: string[]; text: string; path: PathStep[];
}
export interface QueryResult {
  question: string; mode: string; answer: string; reasoning_steps: string[]; confidence: number;
  abstained: boolean; citations: Citation[]; evidence: Evidence[]; warnings: string[];
  verification: { status: string; reason: string; groundedness: number | null } | null;
  usage: { calls: number; cached_calls: number; prompt_tokens: number; completion_tokens: number; cost_usd: number };
  trace: { step: string; latency_ms: number }[]; latency_ms: number;
}
export interface GNode { id: string; type: string; label: string; props: Record<string, unknown>; x?: number; y?: number }
export interface GLink { source: string | GNode; target: string | GNode; type: string }
export interface SubGraph { nodes: GNode[]; links: GLink[]; truncated: boolean }
export interface RunInfo {
  run_id: string; label: string; note: string; created: string; questions: number;
  unreviewed_questions: number; ai_checked_questions?: number; generation_evaluated: boolean;
}
export type Agg = Record<string, number | null>;
export interface Row {
  question_id: string; type: string; mode: string; question: string; answer: string | null;
  completeness_8: number | null; correct: number | null; judge_reason: string; error: string;
}
export interface Run {
  summary: RunInfo & { by_mode: Record<string, Agg>; by_type: Record<string, Record<string, Agg>> };
  rows: Row[];
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, init);
  } catch {
    throw new Error("The server cannot be reached.");
  }
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const e = body?.error;
    const detail = Array.isArray(e?.detail) ? e.detail.map((d: { problem: string }) => d.problem).join("; ") : "";
    throw new Error([e?.message ?? `Request failed (${res.status}).`, detail].filter(Boolean).join(" "));
  }
  return body as T;
}
const post = <T,>(path: string, data: unknown) =>
  call<T>(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

export const api = {
  docs: () => call<Doc[]>("/documents"),
  report: (id: string) => call<Report>(`/documents/${id}/report`),
  upload: (files: FileList) => {
    const form = new FormData();
    for (const f of files) form.append("files", f);
    return call<Doc[]>("/documents", { method: "POST", body: form });
  },
  query: (question: string, mode: string, docIds: string[], history: { role: string; content: string }[] = []) =>
    post<QueryResult>("/query", { question, mode, doc_ids: docIds.length ? docIds : null, history }),
  subgraph: (ids: string[], depth: number) =>
    call<SubGraph>(`/graph/subgraph?depth=${depth}&node_ids=${encodeURIComponent(ids.join(","))}`),
  stats: () => call<{ nodes: Record<string, number>; edges: Record<string, number> }>("/graph/stats"),
  runs: () => call<RunInfo[]>("/eval/runs"),
  run: (id: string) => call<Run>(`/eval/runs/${id}`),
  startEval: () => post<{ status: string }>("/eval/run", {}),
  evalStatus: () => call<{ status: string; detail: string }>("/eval/status"),
};
export const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));
