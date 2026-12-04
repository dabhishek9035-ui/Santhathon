import type { PredictionResponse } from "./types/prediction";
import { atlas, guidanceUrl } from "./atlas";

export interface Report {
  id: string;
  date: string;
  filename: string;
  result: PredictionResponse;
}
export const percent = (value: number) => `${(value * 100).toFixed(1)}%`;
export const confidenceText =
  "Scores show how the model divides its confidence among seven labels. A 70% score means that label received 70% of the model’s weight for this image. It does not establish a 70% chance of disease.";
export const guidance =
  "If a spot is new, changing, itching or bleeding, arrange a dermatology appointment promptly, whatever the scores.";
export function steps(report: Report) {
  const scores = [...report.result.predictions].sort(
    (a, b) => b.probability - a.probability,
  );
  const gap = scores[0].probability - scores[1].probability;
  return [
    `The two highest raw scores differ by ${(100 * gap).toFixed(1)} percentage points. Close scores indicate competing labels. If the result is unclear, ask a clinician to examine the spot.`,
    report.result.top_prediction.risk_level !== "low"
      ? "The selected label warrants clinical review. Contact a dermatologist and share this report and the original image."
      : "Save the original image and note when the spot appeared and how it has changed. A low-risk label cannot rule out cancer.",
    guidance,
  ];
}
let database: Promise<IDBDatabase> | undefined;
async function db() {
  if (!database)
    database = new Promise<IDBDatabase>((resolve, reject) => {
      const req = indexedDB.open("dermascope", 1);
      req.onupgradeneeded = () =>
        req.result.createObjectStore("reports", { keyPath: "id" });
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    }).catch((error) => {
      database = undefined;
      throw error;
    });
  return database;
}
export async function listReports(): Promise<Report[]> {
  const database = await db();
  return new Promise((resolve, reject) => {
    const req = database.transaction("reports").objectStore("reports").getAll();
    req.onsuccess = () =>
      resolve(
        (req.result as Report[]).sort((a, b) => b.date.localeCompare(a.date)),
      );
    req.onerror = () => reject(req.error);
  });
}
export async function saveReport(report: Report) {
  const database = await db();
  await new Promise<void>((resolve, reject) => {
    const tx = database.transaction("reports", "readwrite");
    tx.objectStore("reports").put(report);
    tx.oncomplete = () => resolve();
    tx.onabort = () => reject(tx.error);
  });
}
export function downloadReport(report: Report) {
  const { result } = report;
  const condition = atlas.find(entry => entry.code === result.top_prediction.code);
  const lines = [
    "DERMASCOPE  /  SCAN REPORT",
    new Date(report.date).toLocaleString(),
    report.filename,
    "",
    "Model prediction",
    result.top_prediction.name,
    "",
    "Confidence map",
    ...result.predictions.map((p) => `${p.name}: ${percent(p.probability)}`),
    "",
    confidenceText,
    result.thresholds_applied
      ? "Tuned class weights determined the selected label. Percentages show raw scores."
      : "",
    "",
    "Next steps",
    ...steps(report).map((step, i) => `${i + 1}. ${step}`),
    "",
    guidanceUrl,
    ...(condition ? [
      "", "About the model's selected label", condition.name, condition.description,
      "What you might notice", condition.signs,
      "Precautions and when to get checked", condition.precautions,
      "After a clinician confirms the diagnosis", condition.afterDiagnosis,
      "Further reading", ...condition.sources, ""
    ] : []),
    result.disclaimer,
  ];
  const url = URL.createObjectURL(
    new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = `dermascope-${report.id}.txt`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
