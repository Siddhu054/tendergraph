import { useState } from "react";
import { type Doc, MODE_LABEL, type QueryResult } from "./api";

export function DocPicker({ docs, selected, setSelected }: { docs: Doc[]; selected: string[]; setSelected: (s: string[]) => void }) {
  return (
    <details className="picker">
      <summary>{selected.length ? `${selected.length} document(s) selected` : `All ${docs.length} documents`}</summary>
      {docs.map((d) => (
        <label key={d.doc_id}>
          <input type="checkbox" checked={selected.includes(d.doc_id)}
            onChange={(e) => setSelected(e.target.checked ? [...selected, d.doc_id] : selected.filter((x) => x !== d.doc_id))} />
          {d.filename}
        </label>
      ))}
    </details>
  );
}

/** Answer text with [C1] / [C1, C2] turned into buttons. */
function Cited({ text, onCite }: { text: string; onCite: (id: string) => void }) {
  return (
    <p className="answer">
      {text.split(/(\[(?:\s*C\d+\s*[,;]?)+\])/).map((part, i) =>
        /^\[\s*C\d/.test(part)
          ? (part.match(/C\d+/g) ?? []).map((id) => <button key={`${i}${id}`} className="cite" onClick={() => onCite(id)}>{id}</button>)
          : <span key={i}>{part}</span>,
      )}
    </p>
  );
}

const short = (id: string) => id.split("::").slice(1).join(" ") || id;

export function Answer({ r, showGraph, evidenceOpen = false }: { r: QueryResult; showGraph: (r: QueryResult) => void; evidenceOpen?: boolean }) {
  const [open, setOpen] = useState<string | null>(null);
  const cite = r.citations.find((c) => c.cite_id === open);
  const tokens = r.usage.prompt_tokens + r.usage.completion_tokens;
  return (
    <div>
      {r.warnings.map((w) => <p key={w} className="alert">{w}</p>)}
      {r.answer && <Cited text={r.answer} onCite={(id) => setOpen(open === id ? null : id)} />}
      {cite && (
        <blockquote>
          <b>{cite.doc_id}, p. {cite.page}{cite.page_end > cite.page ? `–${cite.page_end}` : ""}</b> · {cite.heading_path.join(" › ")}
          <p>{cite.text}</p>
        </blockquote>
      )}
      <p className="badges">
        <span>{MODE_LABEL[r.mode]}</span>
        <span>{(r.latency_ms / 1000).toFixed(1)} s</span>
        {tokens > 0 && <span>{tokens.toLocaleString()} tokens</span>}
        {r.usage.cost_usd > 0 && <span>${r.usage.cost_usd.toFixed(4)}</span>}
        {r.abstained && <span>Abstained</span>}
        {r.verification?.status === "passed" && <span>Citations verified</span>}
        <button className="link" onClick={() => showGraph(r)}>Show in graph</button>
      </p>
      {r.reasoning_steps.length > 0 && (
        <details><summary>Reasoning</summary><ol>{r.reasoning_steps.map((s, i) => <li key={i}>{s}</li>)}</ol></details>
      )}
      <details open={evidenceOpen}>
        <summary>Evidence ({r.evidence.length})</summary>
        {r.evidence.map((e) => (
          <div key={e.chunk_id} className="evidence">
            <div>
              <b>{e.heading_path.at(-1) ?? short(e.clause_id)}</b>{" "}
              <span className="muted">{e.doc_id} · p. {e.page} · {e.score.toFixed(3)} · {e.source}</span>
              {e.suspicious && <span className="flag"> ⚠ flagged, not sent to the model</span>}
            </div>
            {e.path.length > 0 && (
              <div className="path">
                {short(e.path[0].source)}
                {e.path.map((s, i) => <span key={i}> {s.reverse ? "←" : "→"} <em>{s.edge}</em> {s.reverse ? "←" : "→"} {short(s.target)}</span>)}
              </div>
            )}
            <p>{e.text.slice(0, 400)}{e.text.length > 400 ? "…" : ""}</p>
          </div>
        ))}
      </details>
    </div>
  );
}
