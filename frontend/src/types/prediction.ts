export type RiskLevel = "low" | "high" | "critical";
export interface ClassPrediction {
  code: string;
  name: string;
  risk_level: RiskLevel;
  probability: number;
}
export interface PredictionResponse {
  top_prediction: ClassPrediction;
  predictions: ClassPrediction[];
  thresholds_applied?: boolean;
  disclaimer: string;
}
export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  device: string;
  checkpoint_path: string;
}
