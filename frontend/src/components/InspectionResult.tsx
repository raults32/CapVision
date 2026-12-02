import type { ViewState } from "../types/prediction";
import { describe } from "../services/resultView";

function fmt(value: number | null | undefined, digits = 3): string {
  return value === null || value === undefined ? "—" : value.toFixed(digits);
}

export function InspectionResult({ state }: { state: ViewState }) {
  const view = describe(state);
  const data = state.kind === "prediction" ? state.data : null;
  return (
    <section className={`result result--${view.tone}`} role="status" aria-live="polite" data-testid="result">
      <div className="result__icon" aria-hidden="true">{view.icon}</div>
      <div className="result__text">
        <div className="result__title">{view.title}</div>
        {view.subtitle && <div className="result__subtitle">{view.subtitle}</div>}
        {data && view.showScore && (
          <div className="result__score" data-testid="score">
            Score {fmt(data.score)} · umbral {fmt(data.threshold)}
            {data.prediction_count > 0 && ` · ${data.prediction_count} pred.`}
            {data.inference_time_ms !== null && ` · ${data.inference_time_ms.toFixed(0)} ms`}
          </div>
        )}
      </div>
    </section>
  );
}
