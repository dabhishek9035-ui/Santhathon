import {
  confidenceText,
  downloadReport,
  percent,
  steps,
  type Report,
} from "../reports";
import { guidanceUrl } from "../atlas";
import { Icon } from "./Icon";

export function PredictionResult({
  report,
  inspect,
}: {
  report: Report;
  inspect: (code: string) => void;
}) {
  const { result } = report;
  return (
    <section className="panel report">
      <div className="panelhead">
        <div>
          <span className="eyebrow">Scan report</span>
          <h2>{result.top_prediction.name}</h2>
        </div>
        <button className="outline" onClick={() => downloadReport(report)}>
          <Icon name="download" /> Download
        </button>
      </div>
      <p className="meta">
        {report.filename} · {new Date(report.date).toLocaleString()}
      </p>
      <h3>Confidence map</h3>
      <p>{confidenceText}</p>
      {result.thresholds_applied && (
        <p>
          Tuned class weights determine the selected label. Bars show the raw
          scores.
        </p>
      )}
      <div className="bars">
        {[...result.predictions]
          .sort((a, b) => b.probability - a.probability)
          .map((p) => (
            <button
              className="bar"
              key={p.code}
              onClick={() => inspect(p.code)}
            >
              <span>{p.name}</span>
              <b>{percent(p.probability)}</b>
              <i>
                <em style={{ width: percent(p.probability) }} />
              </i>
            </button>
          ))}
      </div>
      <h3>Next steps</h3>
      <ol>
        {steps(report).map((s) => (
          <li key={s}>{s}</li>
        ))}
      </ol>
      <p><button className="link" onClick={() => inspect(result.top_prediction.code)}>
        Read precautions and follow-up for {result.top_prediction.name} →
      </button></p>
      <a href={guidanceUrl} target="_blank" rel="noreferrer">
        American Academy of Dermatology guidance ↗
      </a>
      <p className="meta">{result.disclaimer}</p>
    </section>
  );
}
