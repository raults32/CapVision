import { describe, expect, it, vi } from "vitest";
import { ApiError } from "./api";
import { InspectionLoop } from "./inspectionLoop";
import { prediction } from "../test/fixtures";
import type { PredictionResponse } from "../types/prediction";

const blob = () => Promise.resolve(new Blob(["x"], { type: "image/jpeg" }));
const tick = () => new Promise((r) => setTimeout(r, 0));
const until = async (cond: () => boolean, limit = 200) => {
  for (let i = 0; i < limit && !cond(); i++) await tick();
  expect(cond()).toBe(true);
};

describe("InspectionLoop", () => {
  it("nunca tiene más de una petición activa y respeta el intervalo", async () => {
    const sleeps: number[] = [];
    const results: PredictionResponse[] = [];
    const loop = new InspectionLoop("s1", { onResult: (d) => results.push(d), onError: () => {} }, {
      capture: blob,
      predict: async (_b, opts) => { const seq = opts?.seq; await tick(); return prediction({ seq: seq ?? null }); },
      sleep: async (ms) => { sleeps.push(ms); await tick(); },
      now: () => 0,
    });
    loop.start();
    await until(() => results.length >= 5);
    loop.stop();
    expect(loop.maxInFlight).toBe(1);
    expect(sleeps.slice(0, 4).every((ms) => ms === 500)).toBe(true);
    expect(results.map((r) => r.seq)).toEqual([...results.map((r) => r.seq)].sort((a, b) => a! - b!));
  });

  it("stop() cancela la petición en curso y descarta su respuesta", async () => {
    let release: (v: PredictionResponse) => void = () => {};
    let seenSignal: AbortSignal | undefined;
    const onResult = vi.fn();
    const loop = new InspectionLoop("s1", { onResult, onError: vi.fn() }, {
      capture: blob,
      predict: (_b, opts) => { seenSignal = opts?.signal; return new Promise((r) => { release = r; }); },
      sleep: async () => {},
    });
    loop.start();
    await until(() => seenSignal !== undefined);
    loop.stop();
    expect(seenSignal!.aborted).toBe(true);
    release(prediction({ seq: 1 }));                   // llega tarde: no se aplica
    await tick();
    expect(onResult).not.toHaveBeenCalled();
    expect(loop.running).toBe(false);
  });

  it("descarta respuestas antiguas (seq menor que la ya mostrada)", async () => {
    const seqs = [2, 1, 3];
    const results: number[] = [];
    let i = 0;
    const loop = new InspectionLoop("s1", { onResult: (d) => results.push(d.seq!), onError: () => {} }, {
      capture: blob,
      predict: async () => prediction({ seq: seqs[i++] ?? 99 }),
      sleep: async () => { await tick(); if (i >= 3) loop.stop(); },
    });
    loop.start();
    await until(() => !loop.running);
    expect(results).toEqual([2, 3]);
  });

  it("errores de red: los informa y espera cada vez más (hasta 3 s)", async () => {
    const sleeps: number[] = [];
    const errors: ApiError[] = [];
    const loop = new InspectionLoop("s1", { onResult: () => {}, onError: (e) => errors.push(e) }, {
      capture: blob,
      predict: async () => { throw new ApiError("network", "sin red"); },
      sleep: async (ms) => { sleeps.push(ms); await tick(); if (sleeps.length >= 5) loop.stop(); },
      now: () => 0,
    });
    loop.start();
    await until(() => !loop.running);
    expect(errors.length).toBe(5);
    expect(sleeps).toEqual([500, 1000, 2000, 3000, 3000]);
  });

  it("si no hay fotograma disponible no envía nada", async () => {
    const predict = vi.fn();
    let n = 0;
    const loop = new InspectionLoop("s1", { onResult: () => {}, onError: () => {} }, {
      capture: async () => null,
      predict,
      sleep: async () => { await tick(); if (++n >= 3) loop.stop(); },
    });
    loop.start();
    await until(() => !loop.running);
    expect(predict).not.toHaveBeenCalled();
    expect(loop.sent).toBe(0);
  });
});
