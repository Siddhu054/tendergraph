import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, errorText, MODE_LABEL, MODES, type Run, type RunInfo } from "../api";

const COLOR: Record<string, string> = { vector: "var(--s1)", hybrid: "var(--s2)", hybrid_rerank: "var(--s3)", graph: "var(--s4)" };
const pct = (v: number | null | undefined) => (v == null ? "n/a" : `${(100 * v).toFixed(1)}%`);
const METRICS: [string, string, (v: number | null) => string][] = [
  ["recall_5", "Recall@5", pct], ["recall_10", "Recall@10", pct], ["ndcg_10", "nDCG@10", (v) => v?.toFixed(3) ?? "n/a"],
  ["multi_hop_completeness", "Completeness (multi-hop)", pct], ["correct", "Correctness", pct],
  ["faithfulness", "Faithfulness", pct], ["citation_accuracy", "Citation accuracy", pct],
  ["abstention_accuracy", "Abstention", pct], ["false_refusal_rate", "False refusals", pct],
  ["retrieval_p50_ms", "Retrieval p50", (v) => (v == null ? "n/a" : `${v.toFixed(0)} ms`)],
  ["latency_p95_ms", "End-to-end p95", (v) => (v == null ? "n/a" : `${v.toFixed(0)} ms`)],
  ["cost_usd", "Cost / query", (v) => (v == null ? "n/a" : `$${v.toFixed(4)}`)],
];
const CHARTS: [string, string][] = [["completeness_8", "Evidence completeness@8 by question type"], ["recall_5", "Recall@5 by question type"], ["correct", "Answer correctness by question type"]];

export default function EvalPage() {
  const [runs, setRuns] = useState<RunInfo[]>([]);
  const [run, setRun] = useState<Run | null>(null);
  const [status, setStatus] = useState("idle");
  const [error, setError] = useState("");
  const open = (id: string) => api.run(id).then(setRun, (e) => setError(errorText(e)));

  useEffect(() => {
    api.runs().then((r) => { setRuns(r); if (r[0]) open(r[0].run_id); }, (e) => setError(errorText(e)));
  }, [status]);
  useEffect(() => {
    const poll = () => api.evalStatus().then((s) => { setStatus(s.status); if (s.status === "failed") setError(`Evaluation failed: ${s.detail}`); }, () => {});
    poll();
    const t = setInterval(poll, 5000);
    return () => clearInterval(t);
  }, []);
  const start = () => { setError(""); api.startEval().then((s) => setStatus(s.status), (e) => setError(errorText(e))); };

  const running = status === "running" || status === "queued";
  const modes = run ? MODES.filter((m) => run.summary.by_mode[m]) : [];
  const failures = run?.rows.filter((r) => r.mode === "graph" && (r.completeness_8 === 0 || (r.correct !== null && r.correct < 1) || r.error)) ?? [];
  return (
    <>
      <h1>Evaluation</h1>
      <p className="toolbar">
        <select aria-label="Run" value={run?.summary.run_id ?? ""} onChange={(e) => open(e.target.value)}>
          {!runs.length && <option value="">No runs yet</option>}
          {runs.map((r) => <option key={r.run_id} value={r.run_id}>{r.label} · {new Date(r.created).toLocaleString()} · {r.questions} questions</option>)}
        </select>
        <button onClick={start} disabled={running}>{running ? "Running…" : "Run benchmark"}</button>
      </p>
      {error && <p className="alert" role="alert">{error}</p>}
      {run && (
        <>
          {run.summary.unreviewed_questions > 0 && <p className="alert">⚠ {run.summary.unreviewed_questions} of {run.summary.questions} questions have not been reviewed by a person. Do not report these numbers.</p>}
          {(run.summary.ai_checked_questions ?? 0) > 0 && <p className="alert">⚠ {run.summary.ai_checked_questions} of {run.summary.questions} questions were checked by an AI assistant, not by a person. Treat the numbers as indicative.</p>}
          {!run.summary.generation_evaluated && <p className="alert">Retrieval only: no language model was used in this run.</p>}
          <div className="scroll"><table>
            <thead><tr><th>Mode</th>{METRICS.map(([k, t]) => <th key={k}>{t}</th>)}</tr></thead>
            <tbody>{modes.map((m) => (
              <tr key={m}><th>{MODE_LABEL[m]}</th>{METRICS.map(([k, , f]) => <td key={k}>{f(run.summary.by_mode[m][k] ?? null)}</td>)}</tr>
            ))}</tbody>
          </table></div>
          {CHARTS.filter(([k]) => modes.some((m) => run.summary.by_mode[m][k] != null)).map(([k, title]) => {
            const data = Object.entries(run.summary.by_type)
              .filter(([, per]) => modes.some((m) => per[m]?.[k] != null))
              .map(([t, per]) => ({ type: `${t.replaceAll("_", " ")} (${per[modes[0]].n})`, ...Object.fromEntries(modes.map((m) => [m, per[m]?.[k]])) }));
            return (
              <figure key={k}>
                <figcaption>{title}</figcaption>
                <ResponsiveContainer width="100%" height={280}>
                  <BarChart data={data} barGap={2} barCategoryGap="24%" maxBarSize={24}>
                    <CartesianGrid vertical={false} stroke="var(--grid)" />
                    <XAxis dataKey="type" tick={{ fill: "var(--ink2)", fontSize: 12 }} stroke="var(--axis)" tickLine={false} />
                    <YAxis domain={[0, 1]} tickFormatter={(v: number) => `${100 * v}%`} tick={{ fill: "var(--ink2)", fontSize: 12 }} axisLine={false} tickLine={false} />
                    <Tooltip cursor={{ fill: "var(--grid)", opacity: 0.5 }} formatter={(v) => pct(v as number)} contentStyle={{ background: "var(--surface)", borderColor: "var(--axis)", color: "var(--ink)" }} itemStyle={{ color: "var(--ink)" }} />
                    <Legend itemSorter={(i) => MODES.indexOf(i.dataKey as never)} formatter={(v: string) => <span style={{ color: "var(--ink)" }}>{v}</span>} />
                    {modes.map((m) => <Bar key={m} dataKey={m} name={MODE_LABEL[m]} fill={COLOR[m]} radius={[4, 4, 0, 0]} isAnimationActive={false} />)}
                  </BarChart>
                </ResponsiveContainer>
                <details><summary>Table</summary><table>
                  <thead><tr><th>Type</th>{modes.map((m) => <th key={m}>{MODE_LABEL[m]}</th>)}</tr></thead>
                  <tbody>{data.map((d) => <tr key={d.type}><th>{d.type}</th>{modes.map((m) => <td key={m}>{pct((d as Record<string, number | null | string>)[m] as number)}</td>)}</tr>)}</tbody>
                </table></details>
              </figure>
            );
          })}
          <h2>Graph-mode failures ({failures.length})</h2>
          <div className="scroll"><table>
            <thead><tr><th>Question</th><th>Type</th><th>Why</th></tr></thead>
            <tbody>{failures.map((r) => <tr key={r.question_id}><td>{r.question_id}: {r.question}</td><td>{r.type}</td><td>{r.error || r.judge_reason || "Gold evidence not fully retrieved"}</td></tr>)}</tbody>
          </table></div>
        </>
      )}
    </>
  );
}
