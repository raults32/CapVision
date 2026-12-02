// Respuestas SIMULADAS de la API para las pruebas (no son resultados reales del modelo).
import type { PredictionResponse } from "../types/prediction";

export function prediction(overrides: Partial<PredictionResponse> = {}): PredictionResponse {
  return {
    success: true, prediction_id: "p1", session_id: "s1", seq: 1, mode: "session",
    status: "NO_CAP_DETECTED", message: "", label: null, class_id: null, approved: false,
    score: null, threshold: 0.5, inspection_id: null, prediction_count: 0, window: 3,
    inference_time_ms: null, processing_time_ms: 5, presence: "EMPTY", roi: [88, 48, 144, 144],
    frame_size: [320, 240], counters: { approved: 0, rejected: 0, review: 0, incomplete: 0, errors: 0 },
    model_version: "prueba", warnings: [],
    ...overrides,
  };
}
