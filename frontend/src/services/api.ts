// Cliente de la API. Solo rutas RELATIVAS (/api/...): frontend y backend se sirven
// desde el mismo origen HTTPS, sin direcciones IP escritas en el código.
import type {
  CalibrationResponse,
  HealthResponse,
  ModelInfo,
  PredictionResponse,
  SessionResponse,
} from "../types/prediction";

export type ApiErrorKind = "network" | "timeout" | "aborted" | "http";

export class ApiError extends Error {
  kind: ApiErrorKind;
  status?: number;
  code?: string;

  constructor(kind: ApiErrorKind, message: string, status?: number, code?: string) {
    super(message);
    this.kind = kind;
    this.status = status;
    this.code = code;
  }
}

interface RequestOptions {
  signal?: AbortSignal;
  timeoutMs?: number;
}

/** fetch con tiempo límite y cancelación externa; convierte todos los fallos en ApiError. */
async function request<T>(url: string, init: RequestInit, { signal, timeoutMs = 8000 }: RequestOptions = {}): Promise<T> {
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  const onAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) controller.abort();
    else signal.addEventListener("abort", onAbort, { once: true });
  }
  let response: Response;
  try {
    response = await fetch(url, { ...init, signal: controller.signal, cache: "no-store" });
  } catch {
    if (timedOut) throw new ApiError("timeout", "La computadora tardó demasiado en responder.");
    if (signal?.aborted) throw new ApiError("aborted", "Petición cancelada.");
    throw new ApiError("network", "Sin conexión con la computadora (¿backend apagado o Wi-Fi distinta?).");
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onAbort);
  }
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    const b = (body ?? {}) as { message?: string; status?: string };
    throw new ApiError("http", b.message ?? `Error del servidor (${response.status}).`, response.status, b.status);
  }
  return body as T;
}

export function getHealth(options?: RequestOptions): Promise<HealthResponse> {
  return request<HealthResponse>("/api/health", { method: "GET" }, { timeoutMs: 4000, ...options });
}

export function getModelInfo(options?: RequestOptions): Promise<ModelInfo> {
  return request<ModelInfo>("/api/model-info", { method: "GET" }, options);
}

export function createSession(options?: RequestOptions): Promise<SessionResponse> {
  return request<SessionResponse>("/api/session", { method: "POST" }, options);
}

export function endSession(sessionId: string): Promise<unknown> {
  // keepalive: se envía aunque la página se esté cerrando
  return request(`/api/session/${encodeURIComponent(sessionId)}`, { method: "DELETE", keepalive: true }, { timeoutMs: 3000 })
    .catch(() => undefined);
}

export function calibrate(sessionId: string, frames: Blob[], options?: RequestOptions): Promise<CalibrationResponse> {
  const form = new FormData();
  frames.forEach((blob, i) => form.append("frames", blob, `fondo_${i}.jpg`));
  return request<CalibrationResponse>(
    `/api/session/${encodeURIComponent(sessionId)}/calibrate`,
    { method: "POST", body: form },
    { timeoutMs: 15000, ...options },
  );
}

export function predict(
  image: Blob,
  { sessionId, seq, signal, timeoutMs = 8000 }: { sessionId?: string; seq?: number } & RequestOptions = {},
): Promise<PredictionResponse> {
  const form = new FormData();
  form.append("image", image, "frame.jpg");
  if (sessionId) form.append("session_id", sessionId);
  if (seq !== undefined) form.append("seq", String(seq));
  return request<PredictionResponse>("/api/predict", { method: "POST", body: form }, { signal, timeoutMs });
}
