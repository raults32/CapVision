// Cómo se presenta cada estado. Nunca solo color: siempre texto + icono.
// Un error, la falta de modelo o la ausencia de taparrosca NO se muestran como "mala".
import type { PredictionResponse, ViewState } from "../types/prediction";

export type Tone = "good" | "bad" | "neutral" | "info" | "warn" | "error";

export interface ResultView {
  tone: Tone;
  icon: string;
  title: string;
  subtitle: string;
  showScore: boolean;
}

export function describe(state: ViewState): ResultView {
  if (state.kind === "idle") {
    return { tone: "neutral", icon: "◎", title: "CÁMARA DETENIDA", subtitle: "Pulse «Iniciar cámara».", showScore: false };
  }
  if (state.kind === "notice") {
    const icon = state.tone === "warn" ? "!" : state.tone === "info" ? "…" : "◎";
    return { tone: state.tone, icon, title: state.title, subtitle: state.message, showScore: false };
  }
  if (state.kind === "error") {
    return { tone: "error", icon: "!", title: state.title, subtitle: state.message, showScore: false };
  }
  const d: PredictionResponse = state.data;
  switch (d.status) {
    case "APPROVED":
      return { tone: "good", icon: "✓", title: "TAPARROSCA BUENA", subtitle: "TRUE · clase 1", showScore: true };
    case "REJECTED":
      return { tone: "bad", icon: "✕", title: "TAPARROSCA MALA", subtitle: "FALSE · clase 0", showScore: true };
    case "WAITING_REMOVAL":
      if (d.label === "buena") {
        return { tone: "good", icon: "✓", title: "TAPARROSCA BUENA", subtitle: "TRUE · retire la taparrosca", showScore: true };
      }
      if (d.label === "mala") {
        return { tone: "bad", icon: "✕", title: "TAPARROSCA MALA", subtitle: "FALSE · retire la taparrosca", showScore: true };
      }
      return { tone: "warn", icon: "?", title: "REQUIERE REVISIÓN", subtitle: "Retire la taparrosca.", showScore: true };
    case "REVIEW_REQUIRED":
      return { tone: "warn", icon: "?", title: "REQUIERE REVISIÓN", subtitle: d.warnings[0] ?? "Resultado no concluyente.", showScore: true };
    case "ANALYZING":
      return {
        tone: "info", icon: "…", title: "ANALIZANDO",
        subtitle: d.window ? `Predicción ${Math.min(d.prediction_count + 1, d.window)} de ${d.window}` : "Mantenga la taparrosca quieta.",
        showScore: false,
      };
    case "CAP_DETECTED":
      return { tone: "info", icon: "…", title: "TAPARROSCA DETECTADA", subtitle: "Mantenga la taparrosca quieta.", showScore: false };
    case "NO_CAP_DETECTED":
      return { tone: "neutral", icon: "◎", title: "ESPERANDO TAPARROSCA", subtitle: d.warnings[0] ?? "Coloque una taparrosca dentro del recuadro.", showScore: false };
    case "INCOMPLETE":
      return { tone: "neutral", icon: "◎", title: "ESPERANDO TAPARROSCA", subtitle: "La anterior se retiró antes de terminar (no se contabilizó).", showScore: false };
    case "NOT_CALIBRATED":
      return { tone: "neutral", icon: "◎", title: "CALIBRE EL FONDO", subtitle: d.message, showScore: false };
    case "MODEL_UNAVAILABLE":
      return { tone: "error", icon: "!", title: "SIN MODELO ENTRENADO", subtitle: d.message, showScore: false };
    case "INVALID_IMAGE":
      return { tone: "error", icon: "!", title: "IMAGEN INVÁLIDA", subtitle: d.message, showScore: false };
    case "INFERENCE_ERROR":
      return { tone: "error", icon: "!", title: "ERROR DE INFERENCIA", subtitle: d.message, showScore: false };
    default:
      return { tone: "neutral", icon: "◎", title: d.message || "—", subtitle: "", showScore: false };
  }
}
