import type { HealthResponse, PredictionResponse } from "../types/prediction";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "/api";

export async function askGuide(context: object, signal: AbortSignal): Promise<string> {
  const res = await fetch(`${API_BASE}/guide`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(context),
    signal,
  });
  const data = await res.json().catch(() => null);
  if (!res.ok || typeof data?.answer !== "string") {
    throw new Error(data?.error ?? "The local guide is unavailable. Please try again.");
  }
  return data.answer;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) {
    throw new Error(`Health check failed (${res.status})`);
  }
  return res.json();
}

export async function predictLesion(file: File): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    body: formData,
  });

  if (res.status === 413) {
    throw new Error(
      "The upload is too large. Choose a smaller image under 10 MB.",
    );
  }
  const payload = await res.json().catch(() => null);
  if (!res.ok) {
    throw new Error(
      payload?.error ?? "The scanner service is unavailable. Please try again.",
    );
  }
  if (!payload?.top_prediction || payload.predictions?.length !== 7) {
    throw new Error(
      "The scanner returned an incomplete report. Please try again.",
    );
  }
  return payload as PredictionResponse;
}
