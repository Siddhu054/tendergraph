import { lazy, Suspense, useEffect, useState } from "react";
import { api, type Doc, type QueryResult } from "./api";
import Chat from "./pages/Chat";
import Compare from "./pages/Compare";
import Documents from "./pages/Documents";

const GraphPage = lazy(() => import("./pages/Graph"));
const EvalPage = lazy(() => import("./pages/Eval"));
const TABS = ["Documents", "Chat", "Compare", "Graph", "Evaluation"] as const;
type Tab = (typeof TABS)[number];

export default function App() {
  const [tab, setTab] = useState<Tab>("Documents");
  const [docs, setDocs] = useState<Doc[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [focus, setFocus] = useState<QueryResult | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let alive = true;
    const load = () =>
      api.docs().then(
        (d) => alive && (setDocs(d), setError("")),
        (e) => alive && setError(e.message),
      );
    load();
    const timer = setInterval(load, 4000);
    return () => { alive = false; clearInterval(timer); };
  }, []);

  const showGraph = (r: QueryResult) => { setFocus(r); setTab("Graph"); };
  const ready = docs.filter((d) => d.status === "ready");
  return (
    <>
      <header>
        <strong>TenderGraph</strong>
        <nav>
          {TABS.map((t) => (
            <button key={t} className={t === tab ? "tab on" : "tab"} aria-current={t === tab} onClick={() => setTab(t)}>{t}</button>
          ))}
        </nav>
      </header>
      <main>
        {error && <p className="alert" role="alert">{error}</p>}
        <section hidden={tab !== "Documents"}><Documents docs={docs} /></section>
        <section hidden={tab !== "Chat"}><Chat docs={ready} selected={selected} setSelected={setSelected} showGraph={showGraph} /></section>
        <section hidden={tab !== "Compare"}><Compare docs={ready} selected={selected} setSelected={setSelected} showGraph={showGraph} /></section>
        <Suspense fallback={<p className="muted">Loading…</p>}>
          {tab === "Graph" && <GraphPage focus={focus} docs={ready} />}
          {tab === "Evaluation" && <EvalPage />}
        </Suspense>
      </main>
    </>
  );
}
