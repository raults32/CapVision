// Bucle de envío de fotogramas.
// - Una sola petición activa por cliente: el siguiente envío espera a que termine el anterior.
// - Intervalo configurable (~500 ms entre inicios de envío, como máximo 2 por segundo).
// - stop() cancela la petición en curso; las respuestas que llegan tarde se descartan.
import { ApiError, predict as apiPredict } from "./api";
import type { PredictionResponse } from "../types/prediction";

export interface LoopCallbacks {
  onResult: (data: PredictionResponse) => void;
  onError: (error: ApiError) => void;
}

export interface LoopDeps {
  capture: () => Promise<Blob | null>;
  predict?: typeof apiPredict;
  sleep?: (ms: number, signal: AbortSignal) => Promise<void>;
  now?: () => number;
}

export const DEFAULT_INTERVAL_MS = 500;

function abortableSleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted || ms <= 0) return resolve();
    const timer = setTimeout(resolve, ms);
    signal.addEventListener("abort", () => { clearTimeout(timer); resolve(); }, { once: true });
  });
}

export class InspectionLoop {
  private controller: AbortController | null = null;
  private seq = 0;
  private lastApplied = 0;
  inFlight = 0;           // peticiones pendientes (nunca debe superar 1)
  maxInFlight = 0;
  sent = 0;

  constructor(
    private readonly sessionId: string,
    private readonly callbacks: LoopCallbacks,
    private readonly deps: LoopDeps,
    private readonly intervalMs = DEFAULT_INTERVAL_MS,
    private readonly timeoutMs = 8000,
  ) {}

  get running(): boolean {
    return this.controller !== null && !this.controller.signal.aborted;
  }

  start(): void {
    if (this.running) return;
    this.controller = new AbortController();
    void this.run(this.controller.signal);
  }

  stop(): void {
    this.controller?.abort();
    this.controller = null;
  }

  private async run(signal: AbortSignal): Promise<void> {
    const predict = this.deps.predict ?? apiPredict;
    const sleep = this.deps.sleep ?? abortableSleep;
    const now = this.deps.now ?? (() => performance.now());
    let failures = 0;
    while (!signal.aborted) {
      const started = now();
      const blob = await this.deps.capture();
      if (signal.aborted) break;
      if (blob) {
        const seq = ++this.seq;
        this.inFlight += 1;
        this.maxInFlight = Math.max(this.maxInFlight, this.inFlight);
        this.sent += 1;
        try {
          const data = await predict(blob, { sessionId: this.sessionId, seq, signal, timeoutMs: this.timeoutMs });
          // Respuesta antigua o llegada después de detener: se descarta
          if (!signal.aborted && (data.seq ?? seq) > this.lastApplied) {
            this.lastApplied = data.seq ?? seq;
            failures = 0;
            this.callbacks.onResult(data);
          }
        } catch (err) {
          const error = err instanceof ApiError ? err : new ApiError("network", String(err));
          if (error.kind !== "aborted" && !signal.aborted) {
            failures += 1;
            this.callbacks.onError(error);
          }
        } finally {
          this.inFlight -= 1;
        }
      }
      // Tras errores seguidos se espera más (hasta 3 s) para no saturar la red ni el servidor
      const backoff = failures > 0 ? Math.min(3000, 500 * 2 ** (failures - 1)) : 0;
      await sleep(Math.max(this.intervalMs - (now() - started), backoff), signal);
    }
  }
}
