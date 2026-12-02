import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, getHealth, predict } from "./api";
import { prediction } from "../test/fixtures";

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

describe("api", () => {
  afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); });

  it("predict envía la imagen como multipart a una URL relativa (mismo origen)", async () => {
    const fetchMock = vi.fn().mockResolvedValue(json(prediction({ seq: 7 })));
    vi.stubGlobal("fetch", fetchMock);
    const data = await predict(new Blob(["x"], { type: "image/jpeg" }), { sessionId: "s1", seq: 7 });
    expect(data.seq).toBe(7);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/predict");
    expect(init.method).toBe("POST");
    const form = init.body as FormData;
    expect(form.get("session_id")).toBe("s1");
    expect(form.get("seq")).toBe("7");
    expect(form.get("image")).toBeInstanceOf(Blob);
  });

  it("los errores HTTP conservan el mensaje del backend", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(
      json({ success: false, status: "INVALID_IMAGE", message: "Formato no permitido." }, 415)));
    const err = await predict(new Blob(["x"])).catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err).toMatchObject({ kind: "http", status: 415, code: "INVALID_IMAGE", message: "Formato no permitido." });
  });

  it("sin conexión con la PC → error de red", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Load failed")));
    const err = await getHealth().catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.kind).toBe("network");
  });

  it("tiempo de espera agotado → timeout", async () => {
    vi.stubGlobal("fetch", vi.fn((_url: string, init: RequestInit) => new Promise((_, reject) => {
      init.signal!.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
    })));
    const err = await predict(new Blob(["x"]), { timeoutMs: 20 }).catch((e) => e);
    expect(err.kind).toBe("timeout");
  });

  it("cancelación externa → aborted", async () => {
    vi.stubGlobal("fetch", vi.fn((_url: string, init: RequestInit) => new Promise((_, reject) => {
      init.signal!.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
    })));
    const controller = new AbortController();
    const pending = predict(new Blob(["x"]), { signal: controller.signal, timeoutMs: 5000 }).catch((e) => e);
    controller.abort();
    expect((await pending).kind).toBe("aborted");
  });
});
