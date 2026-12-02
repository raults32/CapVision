"""Inspección automática de taparroscas en tiempo real (Fase 8).

    python -m scripts.live_inspection
    python -m scripts.live_inspection --camera 1 --model "models/modelo_taparroscas.keras"
    python -m scripts.live_inspection --video "C:\\Videos\\prueba_taparroscas.mp4"
    python -m scripts.live_inspection --presence-only          # sin modelo: valida presencia y conteo

Controles:
    Espacio   pausar / reanudar las inspecciones
    F         calibrar el fondo (con la ROI VACÍA)
    R         mostrar / ocultar el recuadro de la ROI (solo visual; la ROI usada no cambia)
    C         guardar una captura de evidencia (fotograma limpio, sin superposiciones)
    S         exportar el resumen de la sesión
    Q / Esc   cerrar

El usuario no pulsa nada para clasificar: cada tapa que entra, se queda quieta
y se retira genera UNA inspección. Las tapas deben pasar de una en una, con
fondo vacío visible entre ellas.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from software import config
from software import inspection_manager as im
from software import inspection_result as ir
from software import presence_detector as pd
from software.result_overlay import ascii_text

WINDOW = "Inspeccion de taparroscas - Fase 8"

# Colores BGR por estado de la máquina.
STATE_COLORS = {
    im.APPROVED: config.DISPLAY_COLORS[config.STATUS_APPROVED],
    im.REJECTED: config.DISPLAY_COLORS[config.STATUS_REJECTED],
    im.REVIEW_REQUIRED: config.DISPLAY_COLORS[config.STATUS_REVIEW],
    im.ERROR: (180, 40, 200),                 # magenta: error claramente distinto del rechazo
    im.PAUSED: (140, 140, 140),
}
WAITING_COLOR = (200, 140, 40)                # azul: esperando / detectando / clasificando
RESULT_COLORS = {ir.APPROVED: STATE_COLORS[im.APPROVED], ir.REJECTED: STATE_COLORS[im.REJECTED],
                 ir.REVIEW_REQUIRED: STATE_COLORS[im.REVIEW_REQUIRED], ir.INCOMPLETE: (140, 140, 140),
                 ir.ERROR: STATE_COLORS[im.ERROR]}
RESULT_LABELS = {ir.APPROVED: "APROBADA (TRUE)", ir.REJECTED: "DEFECTUOSA (FALSE)",
                 ir.REVIEW_REQUIRED: "REVISION REQUERIDA (no aprobada)", ir.INCOMPLETE: "INCOMPLETA (no aprobada)",
                 ir.ERROR: "ERROR OPERATIVO (no aprobada)"}


def state_color(state: str) -> tuple[int, int, int]:
    return STATE_COLORS.get(state, WAITING_COLOR)


def _fmt(value, pattern="{:.3f}"):
    return "-" if value is None else pattern.format(value)


def draw_live(frame: np.ndarray, report, inspector, show_roi: bool = True, notice: str | None = None) -> np.ndarray:
    """Dibuja el estado sobre una COPIA del fotograma. El recuadro marca la región
    inspeccionada, no la ubicación de un defecto (la CNN clasifica la ROI completa)."""
    canvas = frame.copy()
    manager = inspector.manager
    state = report.state
    color = state_color(state)
    if show_roi and report.roi is not None:
        x, y, w, h = report.roi
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, max(2, min(canvas.shape[:2]) // 240))

    session = inspector.session
    counts = session.counts if session else {s: 0 for s in ir.INSPECTION_STATUSES}
    perf = inspector.monitor
    presence = report.presence.state if report.presence else "-"
    last = manager.last_result if manager else None
    info = inspector.model_info
    lines = [
        (f"Estado: {state}", color, 0.7),
        (f"Presencia: {presence}   Fuente: {'camara' if inspector.source.is_live else 'video'}"
         f"   FPS: {_fmt(perf.rate('capture'), '{:.1f}')}", (235, 235, 235), 0.5),
        (f"Umbral: {_fmt(info.threshold if info else None)}   Inferencia: "
         f"{_fmt((perf.stats('inference') or {}).get('mean_ms'), '{:.1f}')} ms   Ciclos de presencia: "
         f"{manager.presence_cycles if manager else 0}", (235, 235, 235), 0.5),
        (f"Aprobadas {counts[ir.APPROVED]} | Defectuosas {counts[ir.REJECTED]} | Revision {counts[ir.REVIEW_REQUIRED]}"
         f" | Incompletas {counts[ir.INCOMPLETE]} | Errores {counts[ir.ERROR]} | Validas "
         f"{counts[ir.APPROVED] + counts[ir.REJECTED]}", (235, 235, 235), 0.5),
    ]
    if last is not None:
        lines.append((f"Ultimo {last.inspection_id}: {RESULT_LABELS[last.status]}  score {_fmt(last.aggregated_score)}"
                      f"  n={last.prediction_count}  {_fmt(last.inspection_time_ms, '{:.0f}')} ms",
                      RESULT_COLORS[last.status], 0.55))
    if inspector.classifier is None:
        lines.append(("MODO SOLO PRESENCIA: no se clasifica (sin modelo)", (0, 200, 230), 0.5))
    if manager is not None and manager.state == im.ERROR:
        lines.append((f"ERROR: {manager.error_message}", STATE_COLORS[im.ERROR], 0.5))
    if notice:
        lines.append((notice, (0, 200, 230), 0.5))

    scale = max(0.6, canvas.shape[1] / 1280)
    line_h = int(26 * scale)
    band_h = line_h * len(lines) + 10
    overlay = canvas[:band_h].copy()
    overlay[:] = (20, 20, 20)
    canvas[:band_h] = cv2.addWeighted(overlay, 0.7, canvas[:band_h], 0.3, 0)
    for i, (text, c, s) in enumerate(lines):
        cv2.putText(canvas, ascii_text(text)[:120], (10, line_h * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    s * scale, c, 2 if i == 0 else 1, cv2.LINE_AA)
    cv2.putText(canvas, "Espacio pausa | F fondo | R ROI | C evidencia | S resumen | Q salir",
                (10, canvas.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspección automática de taparroscas en tiempo real.")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="Índice de la cámara.")
    src.add_argument("--video", help="Video pregrabado en lugar de la cámara.")
    parser.add_argument("--model", default=str(config.MODEL_PATH))
    parser.add_argument("--presence-only", action="store_true",
                        help="Sin modelo: solo detecta presencia y cuenta ciclos (validación del montaje).")
    parser.add_argument("--roi", default="", help="ROI fija 'x,y,ancho,alto' (por defecto la de la recolección).")
    parser.add_argument("--window", type=int, default=config.PREDICTION_WINDOW, help="Predicciones por inspección.")
    parser.add_argument("--strategy", default=config.PREDICTION_STRATEGY, help="median, mean, vote o consecutive.")
    parser.add_argument("--calibrate", action="store_true", help="Calibrar el fondo al iniciar (ROI vacía).")
    parser.add_argument("--no-session", action="store_true", help="No guardar la sesión en sessions/.")
    parser.add_argument("--no-display", action="store_true", help="Sin ventana (pruebas automáticas).")
    parser.add_argument("--max-frames", type=int, default=None, help="Detener tras N fotogramas.")
    parser.add_argument("--max-seconds", type=float, default=None, help="Detener tras N segundos de fuente.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from software.camera import CameraManager
    from software.image_processing import parse_roi
    from software.performance_monitor import PerformanceMonitor
    from software.presence_detector import CalibrationError
    from software.prediction_stabilizer import PredictionStabilizer
    from software.realtime_classifier import CameraSource, RealtimeError, RealtimeInspector, VideoSource
    from software.session_manager import SessionError, SessionManager

    try:
        roi_rect = parse_roi(args.roi)
        stabilizer = PredictionStabilizer(window=args.window, strategy=args.strategy)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    classifier = None
    if not args.presence_only:
        from software.predict import TaparroscaClassifier
        classifier = TaparroscaClassifier(args.model)
    source = VideoSource(args.video) if args.video else CameraSource(CameraManager(index=args.camera))
    inspector = RealtimeInspector(source, classifier, stabilizer=stabilizer, monitor=PerformanceMonitor(),
                                  roi_rect=roi_rect)
    try:
        inspector.start()
    except RealtimeError as exc:
        print(f"NO SE PUEDE INICIAR LA INSPECCIÓN: {exc}", file=sys.stderr)
        if classifier is not None and "Modelo" in str(exc):
            print("Sin modelo entrenado la clasificación real está pendiente. Para validar la cámara, la "
                  "presencia y el conteo use --presence-only.", file=sys.stderr)
        source.release()
        return 1

    try:
        # --no-session: contadores y resumen solo en memoria (no se escribe nada en disco).
        inspector.attach_session(SessionManager(config_data=inspector.session_config(), enabled=not args.no_session))
    except SessionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        inspector.close()
        return 1

    print(f"Fuente: {inspector.source.describe()}")
    if inspector.model_info:
        print(f"Modelo: {inspector.model_info.model_version} | umbral {inspector.model_info.threshold}")
    if inspector.session and inspector.session.path:
        print(f"Sesión: {inspector.session.path}")

    notice = None
    if args.calibrate:
        try:
            info = inspector.calibrate()
            notice = f"Fondo calibrado (ruido {info['noise']:.1f})."
        except CalibrationError as exc:
            notice = f"Calibración rechazada: {exc}"
        print(notice)

    show_roi, frames, exit_code = True, 0, 0
    first_t = None
    if not args.no_display:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while inspector.running:
            report = inspector.step()
            frames += 1
            first_t = report.time_ms if first_t is None else first_t
            if report.result is not None:
                r = report.result
                print(f"{r.inspection_id}: {r.status} ({r.description}) score={_fmt(r.aggregated_score)} "
                      f"n={r.prediction_count} t={_fmt(r.inspection_time_ms, '{:.0f}')} ms"
                      + (f" | {r.error_message}" if r.error_message else ""))
            if report.frame is None:
                if inspector.source.finished:
                    print("Fin del video.")
                    break
                if inspector.camera_error:
                    print(f"ERROR CRÍTICO: {inspector.camera_error}", file=sys.stderr)
                    exit_code = 1
                    break
                continue
            if report.presence and report.presence.state == pd.UNCALIBRATED and notice is None:
                notice = "Fondo sin calibrar: deje la ROI vacia y pulse F."
            if not args.no_display:
                cv2.imshow(WINDOW, draw_live(report.frame, report, inspector, show_roi, notice))
                inspector.monitor.tick("display")
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord(" "):
                    notice = "PAUSA: no se inspecciona." if inspector.toggle_pause() else "Inspección reanudada."
                elif key in (ord("f"), ord("F")):
                    try:
                        info = inspector.calibrate()
                        notice = f"Fondo calibrado (ruido {info['noise']:.1f})."
                    except CalibrationError as exc:
                        notice = f"Calibracion rechazada: {exc}"
                elif key in (ord("r"), ord("R")):
                    show_roi = not show_roi
                elif key in (ord("c"), ord("C")):
                    try:
                        path = inspector.save_evidence()
                        notice = f"Evidencia: {path.name}" if path else "Sin sesión: evidencia no guardada."
                    except SessionError as exc:
                        notice = str(exc)
                elif key in (ord("s"), ord("S")) and inspector.session:
                    try:
                        perf = inspector.monitor.summary()
                        perf["presence_cycles"] = inspector.manager.presence_cycles
                        notice = f"Resumen: {inspector.session.export_summary(perf).name}"
                    except SessionError as exc:
                        notice = str(exc)
            if args.max_frames and frames >= args.max_frames:
                break
            if args.max_seconds and report.time_ms - first_t >= args.max_seconds * 1000:
                break
    except KeyboardInterrupt:
        print("Interrumpido por el usuario (Ctrl+C).")
    finally:
        summary = inspector.close()
        cv2.destroyAllWindows()

    if summary:
        keys = ("approved", "rejected", "review_required", "incomplete", "errors", "valid_decisions",
                "approval_rate", "mean_inspection_ms")
        print("RESUMEN: " + json.dumps({k: summary[k] for k in keys}, ensure_ascii=False))
        perf = summary["performance"] or {}
        print(f"Fotogramas: {perf.get('frames_captured')} | FPS medios: {_fmt(perf.get('capture_fps_mean'), '{:.1f}')}"
              f" | FPS recientes: {_fmt(perf.get('capture_fps_recent'), '{:.1f}')}"
              f" | ciclos de presencia: {perf.get('presence_cycles')}")
        durations = perf.get("durations") or {}
        for name in ("presence", "frame", "inference"):
            if durations.get(name):
                d = durations[name]
                print(f"  {name}: media {d['mean_ms']:.1f} ms | p95 {d['p95_ms']:.1f} ms | n={d['count']}")
        print(f"Nota: {summary['note']}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
