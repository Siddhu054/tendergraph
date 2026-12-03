import { useState } from "react";
import { api, type Doc, errorText, type Report } from "../api";

export default function Documents({ docs }: { docs: Doc[] }) {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState<{ id: string; data: Report } | null>(null);

  const upload = async (input: HTMLInputElement) => {
    if (!input.files?.length) return;
    setBusy(true);
    setError("");
    try { await api.upload(input.files); } catch (e) { setError(errorText(e)); }
    input.value = "";
    setBusy(false);
  };
  const open = async (id: string) => {
    try { setReport({ id, data: await api.report(id) }); setError(""); } catch (e) { setError(errorText(e)); }
  };
  return (
    <>
      <h1>Documents</h1>
      <label className="button">
        {busy ? "Uploading…" : "Upload PDF or DOCX"}
        <input type="file" accept=".pdf,.docx" multiple disabled={busy} onChange={(e) => upload(e.currentTarget)} />
      </label>
      {error && <p className="alert" role="alert">{error}</p>}
      {docs.length === 0 ? <p className="muted">No documents yet. Upload a public tender to begin.</p> : (
        <div className="scroll"><table>
          <thead><tr><th>Document</th><th>Status</th><th>Pages</th><th>Chunks</th><th>References resolved</th><th>Flagged</th><th /></tr></thead>
          <tbody>{docs.map((d) => (
            <tr key={d.doc_id}>
              <td>{d.filename}</td>
              <td>{d.status.replace("_", " ")}{d.error && <div className="muted">{d.error}</div>}</td>
              <td>{d.pages || ""}</td><td>{d.chunks || ""}</td>
              <td>{d.refs_found ? `${d.refs_resolved} / ${d.refs_found}` : ""}</td>
              <td>{d.flagged ? <span className="flag">⚠ {d.flagged}</span> : "0"}</td>
              <td>{d.status === "ready" && <button className="link" onClick={() => open(d.doc_id)}>Report</button>}</td>
            </tr>
          ))}</tbody>
        </table></div>
      )}
      {report && (
        <article>
          <h2>{report.data.title}</h2>
          <p className="muted">{report.data.pages} pages, {report.data.tables} tables</p>
          <h3>Flagged content</h3>
          {report.data.safety.length === 0 ? <p>Nothing was flagged.</p> : (
            <ul>{report.data.safety.map((f, i) => <li key={i}><span className="flag">⚠ p. {f.page} {f.kind}</span>: {f.excerpt}</li>)}</ul>
          )}
          <h3>Parse quality</h3>
          <div className="scroll tall"><table>
            <thead><tr><th>Page</th><th>Parser</th><th>Confidence</th><th>Characters</th></tr></thead>
            <tbody>{report.data.quality.map((q) => (
              <tr key={q.page}><td>{q.page}</td><td>{q.route}</td><td>{q.confidence < 0.5 ? "⚠ " : ""}{q.confidence.toFixed(2)}</td><td>{q.chars}</td></tr>
            ))}</tbody>
          </table></div>
          <button className="link" onClick={() => setReport(null)}>Close</button>
        </article>
      )}
    </>
  );
}
