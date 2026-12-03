import { type FormEvent, useState } from "react";
import { api, type Doc, errorText, MODE_LABEL, MODES, type QueryResult } from "../api";
import { Answer, DocPicker } from "../components";

export interface AskProps {
  docs: Doc[]; selected: string[]; setSelected: (s: string[]) => void; showGraph: (r: QueryResult) => void;
}

export default function Chat(p: AskProps) {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState("auto");
  const [items, setItems] = useState<QueryResult[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const ask = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError("");
    const history = items.slice(-3).filter((i) => i.answer).flatMap((i) => [
      { role: "user", content: i.question }, { role: "assistant", content: i.answer.slice(0, 4000) },
    ]);
    try {
      const r = await api.query(question.trim(), mode, p.selected, history);
      setItems((old) => [...old, r]);
      setQuestion("");
    } catch (err) { setError(errorText(err)); }
    setBusy(false);
  };
  return (
    <>
      <h1>Ask a question</h1>
      <DocPicker docs={p.docs} selected={p.selected} setSelected={p.setSelected} />
      {items.map((r, i) => <article key={i}><h3>{r.question}</h3><Answer r={r} showGraph={p.showGraph} /></article>)}
      {error && <p className="alert" role="alert">{error}</p>}
      <form className="ask" onSubmit={ask}>
        <input aria-label="Question" value={question} minLength={3} maxLength={1000} required
          placeholder="What penalty applies if delivery is delayed?" onChange={(e) => setQuestion(e.target.value)} />
        <select aria-label="Retrieval mode" value={mode} onChange={(e) => setMode(e.target.value)}>
          {["auto", ...MODES].map((m) => <option key={m} value={m}>{MODE_LABEL[m]}</option>)}
        </select>
        <button disabled={busy || !p.docs.length}>{busy ? "Working…" : "Ask"}</button>
        {items.length > 0 && <button type="button" className="link" onClick={() => setItems([])}>Clear</button>}
      </form>
      {!p.docs.length && <p className="muted">Add a document first.</p>}
    </>
  );
}
