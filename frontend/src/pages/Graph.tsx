import { useEffect, useMemo, useRef, useState } from "react";
import ForceGraph2D from "react-force-graph-2d";
import { api, type Doc, errorText, type GLink, type GNode, type QueryResult, type SubGraph } from "../api";

// Shape class by node role; the label and the side panel carry the exact type.
const ROLE: Record<string, string> = {
  Document: "--s4", Section: "--s1", Clause: "--s1", Annex: "--s2", Definition: "--s3",
};
const LEGEND: [string, string][] = [["Clause / section", "--s1"], ["Annex", "--s2"], ["Definition", "--s3"], ["Document", "--s4"], ["Extracted fact", "--ink2"]];
const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const idOf = (x: string | GNode) => (typeof x === "string" ? x : x.id);

export default function GraphPage({ focus, docs }: { focus: QueryResult | null; docs: Doc[] }) {
  const [data, setData] = useState<SubGraph | null>(null);
  const [depth, setDepth] = useState(1);
  const [doc, setDoc] = useState("");
  const [picked, setPicked] = useState<GNode | null>(null);
  const [error, setError] = useState("");
  const [stats, setStats] = useState<Record<string, number>>({});
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(800);

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  useEffect(() => { api.stats().then((s) => setStats(s.nodes), () => {}); }, []);

  const paths = useMemo(() => (doc ? [] : focus?.evidence.flatMap((e) => e.path) ?? []), [focus, doc]);
  const onPath = useMemo(() => new Set(paths.flatMap((s) => [s.source, s.target])), [paths]);
  const pathLinks = useMemo(() => new Set(paths.map((s) => (s.reverse ? `${s.target}|${s.edge}|${s.source}` : `${s.source}|${s.edge}|${s.target}`))), [paths]);
  const used = useMemo(() => new Set(doc ? [] : focus?.evidence.map((e) => e.clause_id) ?? []), [focus, doc]);
  const ids = useMemo(() => (doc ? [doc] : [...new Set([...used, ...onPath])]), [doc, used, onPath]);

  useEffect(() => {
    setPicked(null);
    if (!ids.length) { setData(null); return; }
    let alive = true;
    api.subgraph(ids, depth).then(
      (d) => alive && (setData(d), setError("")),
      (e) => alive && setError(errorText(e)),
    );
    return () => { alive = false; };
  }, [ids, depth]);

  return (
    <>
      <h1>Graph explorer</h1>
      <p className="toolbar">
        <select aria-label="Graph to show" value={doc} onChange={(e) => setDoc(e.target.value)}>
          <option value="">{focus ? "Last answer" : "Choose a document"}</option>
          {docs.map((d) => <option key={d.doc_id} value={d.doc_id}>{d.filename}</option>)}
        </select>
        <label>Depth <select value={depth} onChange={(e) => setDepth(Number(e.target.value))}>{[0, 1, 2, 3].map((n) => <option key={n}>{n}</option>)}</select></label>
        <span className="muted">{Object.entries(stats).map(([k, v]) => `${v} ${k}`).join(" · ")}</span>
      </p>
      {error && <p className="alert" role="alert">{error}</p>}
      {!ids.length && <p className="muted">Ask a question and choose “Show in graph”, or pick a document.</p>}
      {focus && !doc && <p className="muted">Thick links are the retrieval path for “{focus.question}”.</p>}
      <p className="legend">{LEGEND.map(([t, c]) => <span key={t}><i style={{ background: `var(${c})` }} />{t}</span>)}</p>
      {data?.truncated && <p className="alert">Only the first 400 nodes are shown.</p>}
      <div className="graph" ref={box}>
        {data && (
          <ForceGraph2D
            width={width} height={520} graphData={data as never}
            backgroundColor={css("--surface")}
            linkDirectionalArrowLength={4} linkDirectionalArrowRelPos={1}
            linkLabel={(l) => (l as GLink).type}
            linkColor={(l) => { const k = l as GLink; return pathLinks.has(`${idOf(k.source)}|${k.type}|${idOf(k.target)}`) ? css("--ink") : css("--axis"); }}
            linkWidth={(l) => { const k = l as GLink; return pathLinks.has(`${idOf(k.source)}|${k.type}|${idOf(k.target)}`) ? 3 : 1; }}
            onNodeClick={(n) => setPicked(n as GNode)}
            nodePointerAreaPaint={(n, color, ctx) => {
              ctx.fillStyle = color;
              ctx.beginPath(); ctx.arc(n.x ?? 0, n.y ?? 0, 9, 0, 7); ctx.fill();
            }}
            nodeCanvasObject={(raw, ctx, scale) => {
              const n = raw as GNode;
              const hot = used.has(n.id) || onPath.has(n.id);
              ctx.fillStyle = css(ROLE[n.type] ?? "--ink2");
              ctx.beginPath(); ctx.arc(n.x ?? 0, n.y ?? 0, hot ? 6 : 4, 0, 7); ctx.fill();
              if (hot) { ctx.strokeStyle = css("--ink"); ctx.lineWidth = 1.5; ctx.stroke(); }
              if (hot || scale > 1.6) {
                ctx.font = `${11 / scale}px system-ui`;
                ctx.fillStyle = css("--ink");
                ctx.fillText(n.label.slice(0, 32), (n.x ?? 0) + 8, (n.y ?? 0) + 3);
              }
            }}
          />
        )}
      </div>
      {picked && (
        <article>
          <h3>{picked.label}</h3>
          <p className="muted">{picked.type} · {picked.id}</p>
          <table><tbody>{Object.entries(picked.props).filter(([k, v]) => v !== "" && !["chunk_ids", "chunk_id", "scope", "order"].includes(k)).map(([k, v]) => (
            <tr key={k}><th>{k.replaceAll("_", " ")}</th><td>{Array.isArray(v) ? v.join(" › ") : String(v)}</td></tr>
          ))}</tbody></table>
        </article>
      )}
    </>
  );
}
