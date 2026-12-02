import { describe as suite, expect, it } from "vitest";
import { describe } from "./resultView";
import { prediction } from "../test/fixtures";

const view = (o: Parameters<typeof prediction>[0]) => describe({ kind: "prediction", data: prediction(o), receivedAt: 0 });

suite("resultView", () => {
  it("buena = TRUE, verde, ✓", () => {
    const v = view({ status: "APPROVED", label: "buena", class_id: 1, approved: true, score: 0.9 });
    expect(v).toMatchObject({ tone: "good", icon: "✓", title: "TAPARROSCA BUENA", showScore: true });
    expect(v.subtitle).toContain("TRUE");
  });

  it("mala = FALSE, rojo, ✕", () => {
    const v = view({ status: "REJECTED", label: "mala", class_id: 0, score: 0.1 });
    expect(v).toMatchObject({ tone: "bad", icon: "✕", title: "TAPARROSCA MALA" });
    expect(v.subtitle).toContain("FALSE");
  });

  it("mantiene el resultado mientras se espera retirar la tapa", () => {
    expect(view({ status: "WAITING_REMOVAL", label: "buena" }).title).toBe("TAPARROSCA BUENA");
    expect(view({ status: "WAITING_REMOVAL", label: "mala" }).title).toBe("TAPARROSCA MALA");
  });

  it("estados neutrales, de análisis y de revisión", () => {
    expect(view({ status: "NO_CAP_DETECTED" })).toMatchObject({ tone: "neutral", title: "ESPERANDO TAPARROSCA" });
    expect(view({ status: "ANALYZING", prediction_count: 1, window: 3 })).toMatchObject({
      tone: "info", title: "ANALIZANDO", subtitle: "Predicción 2 de 3" });
    expect(view({ status: "REVIEW_REQUIRED" })).toMatchObject({ tone: "warn", title: "REQUIERE REVISIÓN" });
  });

  it("sin modelo o con error nunca se muestra como mala ni con score", () => {
    for (const status of ["MODEL_UNAVAILABLE", "INVALID_IMAGE", "INFERENCE_ERROR"] as const) {
      const v = view({ status, message: "detalle" });
      expect(v.tone).toBe("error");
      expect(v.title).not.toContain("MALA");
      expect(v.showScore).toBe(false);
      expect(v.subtitle).toBe("detalle");
    }
  });

  it("avisos y errores de la interfaz", () => {
    expect(describe({ kind: "idle" }).title).toBe("CÁMARA DETENIDA");
    expect(describe({ kind: "notice", tone: "warn", title: "CALIBRE EL FONDO", message: "m" }).tone).toBe("warn");
    expect(describe({ kind: "error", title: "SIN CONEXIÓN", message: "m" })).toMatchObject({ tone: "error", showScore: false });
  });
});
