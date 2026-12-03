import { type FormEvent, useState } from "react";
import { api, errorText, MODE_LABEL, MODES, type Mode, type QueryResult } from "../api";
import { Answer, DocPicker } from "../components";
import type { AskProps } from "./Chat";

type Cell = { r?: QueryResult; error?: string; busy?: boolean };

export default function Compare(p: AskProps) {
  const [question, setQuestion] = useState("");
  const [cells, setCells] = useState<Partial<Record<Mode, Cell>>>({});
  const busy = Object.values(cells).some((c) => c?.busy);

  const ask = async (e: FormEvent) => {
    e.preventDefault();
    setCells(Object.fromEntries(MODES.map((m) => [m, { busy: true }])));
    // One at a time, so that the latencies shown are not inflated by each other.
    for (const m of MODES) {
      let cell: Cell;
      try { cell = { r: await api.query(question.trim(), m, p.selected) }; } catch (err) { cell = { error: errorText(err) }; }
      setCells((old) => ({ ...old, [m]: cell }));
    }
  };
  const clauses = (m: Mode) => new Set(cells[m]?.r?.evidence.map((e) => e.clause_id) ?? []);
  const base = clauses("vector");
  return (
    <>
      <h1>Compare retrieval modes</h1>
      <DocPicker docs={p.docs} selected={p.selected} setSelected={p.setSelected} />
      <form className="ask" onSubmit={ask}>
        <input aria-label="Question" value={question} minLength={3} maxLength={1000} required
          placeholder="Ask once, see all four modes" onChange={(e) => setQuestion(e.target.value)} />
        <button disabled={busy || !p.docs.length}>{busy ? "Working…" : "Compare"}</button>
      </form>
      <div className="columns">
        {MODES.filter((m) => cells[m]).map((m) => {
          const c = cells[m]!;
          const extra = [...clauses(m)].filter((x) => !base.has(x)).length;
          return (
            <article key={m}>
              <h3>{MODE_LABEL[m]}</h3>
              {c.busy && <p className="muted">Waiting…</p>}
              {c.error && <p className="alert">{c.error}</p>}
              {c.r && m !== "vector" && cells.vector?.r && <p className="muted">{extra} clause(s) that vector search did not return</p>}
              {c.r && <Answer r={c.r} showGraph={p.showGraph} evidenceOpen />}
            </article>
          );
        })}
      </div>
    </>
  );
}
