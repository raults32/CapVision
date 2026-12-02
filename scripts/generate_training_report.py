"""Reporte de un experimento y comparación entre experimentos.

    python -m scripts.generate_training_report                 # último experimento
    python -m scripts.generate_training_report --run run_20261201_230000
    python -m scripts.generate_training_report --compare       # tabla de todas las corridas

Regenera las curvas de aprendizaje desde ``history.json`` y escribe
``experiments/<run>/report.md`` con configuración, diagnóstico y las métricas
que existan. Solo usa valores registrados: si algo no se ha calculado, lo dice.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software import config  # noqa: E402
from software import experiment_manager as em  # noqa: E402
from software.training_visualizer import diagnose_learning, plot_history  # noqa: E402

KEY_METRICS = ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "specificity", "roc_auc",
               "average_precision", "defect_approval_rate", "good_rejection_rate", "tp", "tn", "fp", "fn")


def _fmt(value) -> str:
    if value is None:
        return "n/d"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def build_report(exp: em.Experiment) -> tuple[str, dict]:
    cfg = exp.load_config()
    history = exp.read_json("history.json") or {}
    plots = plot_history(history, exp.plots_dir, exp.run_id, cfg.get("best_epoch"))
    diagnosis = diagnose_learning(history)
    hp = cfg.get("hyperparameters", {})
    lines = [
        f"# Reporte del experimento {exp.run_id}",
        "",
        f"- Estado: **{cfg.get('status')}**" + (f" ({cfg['error']})" if cfg.get("error") else ""),
        f"- Creado: {cfg.get('created')}   Duración: {_fmt(cfg.get('duration_s'))} s",
        f"- Épocas: {_fmt(cfg.get('epochs_run'))}/{_fmt(hp.get('epochs'))}   Mejor época: {_fmt(cfg.get('best_epoch'))}"
        f" (val_loss {_fmt(cfg.get('best_val_loss'))})",
        f"- Dispositivo: {cfg.get('device', {}).get('device', 'n/d')}   Versiones: {cfg.get('versions', {})}",
        f"- Parámetros: {cfg.get('architecture', {}).get('parameters')}",
        f"- Hiperparámetros: {hp}",
        f"- Pesos de clase: {cfg.get('class_weights')}",
        "",
        "## Datos",
        "",
        "| Conjunto | buenas (imágenes / tapas) | malas (imágenes / tapas) |",
        "|---|---|---|",
    ]
    for name, st in cfg.get("dataset", {}).items():
        lines.append(f"| {name} | {st['images']['buenas']} / {st['caps']['buenas']} | "
                     f"{st['images']['malas']} / {st['caps']['malas']} |")
    lines += ["", "## Diagnóstico de las curvas", ""] + [f"- {f}" for f in diagnosis["findings"]]
    lines += [f"- Recomendación: {r}" for r in diagnosis["recommendations"]]
    lines += ["", "Gráficas: " + (", ".join(p.name for p in plots["created"]) or "ninguna")]
    for name, why in plots["skipped"].items():
        lines.append(f"- {name} no generada: {why}")
    thr = exp.read_json("evaluation/threshold.json")
    lines += ["", "## Umbral", ""]
    lines.append(f"Elegido con validación: {thr['selected_threshold']} ({thr['criterion']}: {thr['reason']})"
                 if thr else "No optimizado todavía (python -m scripts.optimize_threshold).")
    for split in ("validation", "test"):
        res = exp.read_json(f"evaluation/metrics_{split}.json")
        lines += ["", f"## Métricas – {split}", ""]
        if not res:
            lines.append("No evaluado todavía.")
            continue
        lines.append(f"Umbral {res['threshold']} ({res['threshold_source']}); {res['metrics']['n_images']} imágenes.")
        lines += ["", "| métrica | valor |", "|---|---|"]
        lines += [f"| {k} | {_fmt(res['metrics'].get(k))} |" for k in KEY_METRICS]
        if res.get("warning"):
            lines.append(f"\n**Aviso:** {res['warning']}")
    text = "\n".join(lines) + "\n"
    (exp.path / "report.md").write_text(text, encoding="utf-8")
    return text, {"plots": plots, "diagnosis": diagnosis}


def write_comparison(base_dir: Path = config.EXPERIMENTS_DIR) -> tuple[list[dict], Path | None]:
    rows = em.compare_experiments(base_dir)
    if not rows:
        return rows, None
    path = Path(base_dir) / "comparison.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows, path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Genera el reporte de entrenamiento.")
    parser.add_argument("--run", default="latest")
    parser.add_argument("--compare", action="store_true", help="comparar todos los experimentos")
    args = parser.parse_args(argv)
    try:
        if args.compare:
            rows, path = write_comparison()
            if not rows:
                print("No hay experimentos registrados todavía.")
                return 0
            for r in rows:
                print(" | ".join(f"{k}={_fmt(v)}" for k, v in r.items()))
            print(f"Comparación: {path}")
            return 0
        text, _ = build_report(em.open_experiment(args.run))
    except em.ExperimentError as exc:
        print(f"ERROR: {exc}")
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
