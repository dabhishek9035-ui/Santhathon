import { useEffect, useRef, useState } from "react";
import { fetchHealth, predictLesion } from "./api/client";
import { ImageUploader } from "./components/ImageUploader";
import { PredictionResult } from "./components/PredictionResult";
import { Guide } from "./components/Guide";
import { Icon } from "./components/Icon";
import { atlas, specimen } from "./atlas";
import {
  downloadReport,
  listReports,
  saveReport,
  type Report,
} from "./reports";
import "./App.css";

type View = "Scanner" | "History" | "Disease atlas";
const pages = [
  ["Scanner", "scan"],
  ["History", "history"],
  ["Disease atlas", "book"],
] as const;
function AtlasTile({
  d,
  open,
}: {
  d: (typeof atlas)[number];
  open: () => void;
}) {
  return (
    <button className="tile" onClick={open}>
      <img src={specimen(d.code)} alt="" loading="lazy" />
      <span>
        <small>{d.code.toUpperCase()}</small>
        <strong>{d.name}</strong>
      </span>
      <Icon name="arrow" size={16} />
    </button>
  );
}
export default function App() {
  const [view, setView] = useState<View>("Scanner"),
    [file, setFile] = useState<File | null>(null);
  const [reports, setReports] = useState<Report[]>([]),
    [scan, setScan] = useState<Report | null>(null),
    [opened, setOpened] = useState<Report | null>(null);
  const [disease, setDisease] = useState<string | null>(null),
    [query, setQuery] = useState("");
  const [busy, setBusy] = useState(false),
    [error, setError] = useState(""),
    [storeError, setStoreError] = useState("");
  const [status, setStatus] = useState("Connecting");
  const resultRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let live = true;
    const check = () =>
      fetchHealth()
        .then((h) => {
          if (live)
            setStatus(h.model_loaded ? "Model online" : "Model unavailable");
        })
        .catch(() => {
          if (live) setStatus("API offline");
        });
    check();
    const timer = setInterval(check, 30000);
    listReports()
      .then((rows) => {
        if (live)
          setReports((prev) => [
            ...prev,
            ...rows.filter((r) => !prev.some((p) => p.id === r.id)),
          ]);
      })
      .catch(() => {
        if (live)
          setStoreError(
            "Browser history is unavailable. Download your report after scanning.",
          );
      });
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, []);
  function go(page: View) {
    setView(page);
    setOpened(null);
    setDisease(null);
    setQuery("");
    window.scrollTo(0, 0);
  }
  function inspect(code: string) {
    go("Disease atlas");
    setDisease(code);
  }
  function select(next: File) {
    if (
      !/\.(jpe?g|png)$/i.test(next.name) ||
      next.size > 10 * 1024 * 1024 ||
      !next.size
    ) {
      setError("Choose a non-empty JPG or PNG under 10 MB.");
      return;
    }
    setFile(next);
    setScan(null);
    setError("");
  }
  async function analyze() {
    if (!file || busy) return;
    setBusy(true);
    setError("");
    try {
      const result = await predictLesion(file);
      const record = {
        id: crypto.randomUUID(),
        date: new Date().toISOString(),
        filename: file.name,
        result,
      };
      setScan(record);
      setReports((prev) => [record, ...prev]);
      setStatus("Model online");
      requestAnimationFrame(() =>
        resultRef.current?.scrollIntoView({ block: "start" }),
      );
      try {
        await saveReport(record);
      } catch {
        setStoreError(
          "This browser could not save your report. Download a copy before leaving.",
        );
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Analysis failed. Try again.");
    } finally {
      setBusy(false);
    }
  }
  const active = view === "History" ? opened : view === "Scanner" ? scan : null;
  const detail = atlas.find((d) => d.code === disease);
  return (
    <>
      <header className="top">
        <div className="topinner">
          <button className="brand" onClick={() => go("Scanner")}>
            <span className="mark">
              <Icon name="scan" size={22} />
            </span>
            Derma<span>Scope</span>
          </button>
          <nav aria-label="Workspace">
            {pages.map(([name, icon]) => (
              <button
                key={name}
                aria-current={view === name ? "page" : undefined}
                onClick={() => go(name)}
              >
                <Icon name={icon} size={16} />
                {name}
              </button>
            ))}
          </nav>
          <span className="status" role="status">
            <i className={status === "Model online" ? "live" : ""} />
            {status}
          </span>
        </div>
      </header>
      <main>
        <div className="crumb">
          Workspace <span>/</span> <b>{view}</b>
        </div>
        {view === "Scanner" && (
          <>
            <section className="hero">
              <div className="heroCopy">
                <span className="eyebrow">
                  <i /> Dermoscopy workspace
                </span>
                <h1>Lesion scanner</h1>
                <p>
                  Analyze a dermoscopic image and explore the model’s confidence
                  across seven skin lesion classes.
                </p>
              </div>
              <div className="instrument" aria-hidden="true">
                <span className="axis axisX" />
                <span className="axis axisY" />
                <div className="lens">
                  <img src={specimen("nv")} alt="" />
                  <div className="cross" />
                </div>
                <span className="readout">
                  DERMOSCOPY
                  <br />
                  REF · 0031588
                </span>
              </div>
            </section>
            <div className="scanGrid">
              <div>
                <ImageUploader
                  file={file}
                  busy={busy}
                  select={select}
                  analyze={analyze}
                />
                {error && (
                  <p className="notice" role="alert">
                    {error}
                  </p>
                )}
              </div>
              <aside className="panel notes">
                <span className="miniIcon">
                  <Icon name="layers" />
                </span>
                <h2>Scan protocol</h2>
                <div>
                  <b>01</b>
                  <section>
                    <h3>Choose an image</h3>
                    <p>Use a clear dermoscopic view of one lesion.</p>
                  </section>
                </div>
                <div>
                  <b>02</b>
                  <section>
                    <h3>Review confidence</h3>
                    <p>Compare model scores for all seven classes.</p>
                  </section>
                </div>
                <div>
                  <b>03</b>
                  <section>
                    <h3>Keep your report</h3>
                    <p>Revisit your results and next steps in History.</p>
                  </section>
                </div>
              </aside>
            </div>
            {storeError && <p role="status">{storeError}</p>}
            {scan && (
              <div ref={resultRef}>
                <PredictionResult report={scan} inspect={inspect} />
              </div>
            )}
            <section>
              <div className="sectionhead">
                <div>
                  <span className="eyebrow">Reference library</span>
                  <h2>Disease atlas</h2>
                </div>
                <button className="link" onClick={() => go("Disease atlas")}>
                  View all 7 <Icon name="arrow" />
                </button>
              </div>
              <div className="tiles">
                {atlas.slice(0, 3).map((d) => (
                  <AtlasTile key={d.code} d={d} open={() => inspect(d.code)} />
                ))}
              </div>
            </section>
          </>
        )}
        {view === "History" && (
          <>
            <div className="title">
              <span className="eyebrow">Local archive</span>
              <h1>Scan history</h1>
              <p>Review and download reports saved in this browser.</p>
            </div>
            {storeError && <p role="status">{storeError}</p>}
            {opened ? (
              <>
                <button className="link" onClick={() => setOpened(null)}>
                  ← All reports
                </button>
                <PredictionResult report={opened} inspect={inspect} />
              </>
            ) : reports.length ? (
              <div className="panel">
                {reports.map((r) => (
                  <div className="historyrow" key={r.id}>
                    <button
                      className="historyopen"
                      onClick={() => setOpened(r)}
                    >
                      <b>{r.result.top_prediction.name}</b>
                      <small>
                        {r.filename} · {new Date(r.date).toLocaleString()}
                      </small>
                    </button>
                    <button
                      className="outline"
                      aria-label={"Download report for " + r.filename}
                      onClick={() => downloadReport(r)}
                    >
                      <Icon name="download" /> Download
                    </button>
                  </div>
                ))}
              </div>
            ) : (
              <div className="panel empty">
                <Icon name="history" size={32} />
                <h2>No scans yet</h2>
                <p>Completed scans will appear here.</p>
                <button className="primary" onClick={() => go("Scanner")}>
                  Open scanner <Icon name="arrow" />
                </button>
              </div>
            )}
          </>
        )}
        {view === "Disease atlas" && (
          <>
            <div className="title">
              <span className="eyebrow">Reference library</span>
              <h1>Disease atlas</h1>
              <p>Explore the seven lesion classes the model recognizes.</p>
            </div>
            {detail ? (
              <>
                <button className="link" onClick={() => setDisease(null)}>
                  ← All conditions
                </button>
                <article className="panel detail">
                  <img
                    src={specimen(detail.code)}
                    alt={"Dermoscopic reference image of " + detail.name}
                  />
                  <section>
                    <span className="eyebrow">
                      {detail.code.toUpperCase()} · HAM10000
                    </span>
                    <h2>{detail.name}</h2>
                    <p>{detail.description}</p>
                    <small>
                      Reference specimen {detail.id}. Images from the HAM10000
                      dataset, Tschandl et al.
                    </small>
                  </section>
                </article>
                <section className="panel condition-care" aria-label="Condition guidance">
                  <h3>What you might notice</h3>
                  <p>{detail.signs}</p>
                  <h3>Precautions and when to get checked</h3>
                  <p>{detail.precautions}</p>
                  <h3>After a clinician confirms the diagnosis</h3>
                  <p>{detail.afterDiagnosis}</p>
                  <h3>Further reading</h3>
                  {detail.sources.map(url => (
                    <a key={url} href={url} target="_blank" rel="noreferrer">
                      DermNet · {url.split("/").pop()?.replace(/-/g, " ")} ↗
                    </a>
                  ))}
                </section>
              </>
            ) : (
              <>
                <label className="search">
                  <Icon name="lens" />
                  <input
                    placeholder="Search conditions…"
                    aria-label="Search conditions"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                  />
                </label>
                <div className="tiles">
                  {atlas
                    .filter((d) =>
                      (d.name + " " + d.common + " " + d.code)
                        .toLowerCase()
                        .includes(query.toLowerCase()),
                    )
                    .map((d) => (
                      <AtlasTile
                        key={d.code}
                        d={d}
                        open={() => setDisease(d.code)}
                      />
                    ))}
                </div>
                {!atlas.some((d) =>
                  (d.name + " " + d.common + " " + d.code)
                    .toLowerCase()
                    .includes(query.toLowerCase()),
                ) && <p>No matching conditions.</p>}
              </>
            )}
          </>
        )}
        <footer>
          <Icon name="shield" size={15} /> Research use only. A clinician should
          assess medical concerns.
        </footer>
      </main>
      <Guide page={view} report={active} condition={view === "Disease atlas" ? detail : undefined} />
    </>
  );
}
