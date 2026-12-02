// Tipos de la API del backend (ver backend/schemas.py).
// Mapeo de clases: buena = 1 = TRUE, mala = 0 = FALSE.

export type PredictionStatus =
  | "APPROVED"
  | "REJECTED"
  | "REVIEW_REQUIRED"
  | "ANALYZING"
  | "CAP_DETECTED"
  | "WAITING_REMOVAL"
  | "NO_CAP_DETECTED"
  | "INCOMPLETE"
  | "NOT_CALIBRATED"
  | "INVALID_IMAGE"
  | "MODEL_UNAVAILABLE"
  | "INFERENCE_ERROR";

export interface Counters {
  approved: number;
  rejected: number;
  review: number;
  incomplete: number;
  errors: number;
}

export interface PredictionResponse {
  success: boolean;
  prediction_id: string;
  session_id: string | null;
  seq: number | null;
  mode: "session" | "single";
  status: PredictionStatus;
  message: string;
  label: "buena" | "mala" | null;
  class_id: 0 | 1 | null;
  approved: boolean;
  score: number | null;
  threshold: number | null;
  inspection_id: string | null;
  prediction_count: number;
  window: number | null;
  inference_time_ms: number | null;
  processing_time_ms: number;
  presence: string | null;
  roi: [number, number, number, number] | null;
  frame_size: [number, number] | null;
  counters: Counters | null;
  model_version: string | null;
  warnings: string[];
}

export interface HealthResponse {
  server: "ok";
  model_available: boolean;
  model_trained: boolean;
  ready: boolean;
  model_version: string | null;
  message: string;
  active_sessions: number;
  https: boolean;
}

export interface ModelInfo {
  ready: boolean;
  model_name: string | null;
  model_version: string | null;
  input_size: number[] | null;
  class_mapping: Record<string, number>;
  threshold: number | null;
  threshold_validated: boolean;
  roi: { size_ratio: number; offset_x: number; offset_y: number };
  message: string;
}

export interface SessionResponse {
  session_id: string;
  calibrated: boolean;
  ttl_s: number;
  calibration_frames: number;
  model_ready: boolean;
}

export interface CalibrationResponse {
  success: boolean;
  session_id: string;
  calibrated: boolean;
  message: string;
  frames: number;
  noise: number | null;
  roi: [number, number, number, number] | null;
  frame_size: [number, number] | null;
}

/** Estado de la pantalla (lo que se muestra como resultado principal). */
export type ViewState =
  | { kind: "idle" }
  | { kind: "prediction"; data: PredictionResponse; receivedAt: number }
  | { kind: "notice"; tone: "neutral" | "info" | "warn"; title: string; message: string }
  | { kind: "error"; title: string; message: string };
