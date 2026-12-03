"""Sesiones de inspección, calibración del fondo y POST /api/predict.

La inferencia es bloqueante (TensorFlow): se ejecuta en un hilo de trabajo
(``asyncio.to_thread``) para no detener el event loop, y un semáforo limita las
inferencias simultáneas. Cada sesión procesa sus fotogramas de uno en uno.
"""

from __future__ import annotations

import asyncio
import time
import uuid

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from backend import schemas as s
from backend.services.classifier_service import (MESSAGES, PREDICTION_STATUS, ImageRejected,
                                                 decode_image)
from software.presence_detector import CalibrationError

router = APIRouter(prefix="/api", tags=["inspección"])


def _error(status_code: int, status: str, message: str, seq: int | None = None) -> JSONResponse:
    return JSONResponse(status_code=status_code,
                        content=s.ErrorResponse(status=status, message=message, seq=seq).model_dump())


async def _read_limited(upload: UploadFile, limit: int) -> bytes:
    """Lee como máximo ``limit + 1`` bytes: un archivo enorme no llega a cargarse entero en memoria."""
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise ImageRejected(f"La imagen supera el límite de {limit // (1024 * 1024)} MB.", 413)
    return data


async def _with_slot(request: Request, func, *args):
    """Ejecuta ``func`` en un hilo, respetando el límite de inferencias simultáneas."""
    st = request.app.state.tapavision
    try:
        await asyncio.wait_for(st.inference_slots.acquire(), timeout=st.settings.queue_timeout_s)
    except asyncio.TimeoutError:
        raise HTTPException(503, "Servidor ocupado: demasiadas solicitudes simultáneas.") from None
    try:
        return await asyncio.to_thread(func, *args)
    finally:
        st.inference_slots.release()


# -- Sesiones ------------------------------------------------------------------------

@router.post("/session", response_model=s.SessionResponse)
def create_session(request: Request) -> s.SessionResponse:
    st = request.app.state.tapavision
    session = st.sessions.create()
    return s.SessionResponse(session_id=session.session_id, calibrated=False, ttl_s=st.settings.session_ttl_s,
                             calibration_frames=st.settings.inspection.calibration_frames,
                             model_ready=st.model.ready)


@router.delete("/session/{session_id}")
def end_session(session_id: str, request: Request) -> dict:
    """Al detener la cámara: se borra el estado de la sesión (fondo, ventana y contadores)."""
    removed = request.app.state.tapavision.sessions.remove(session_id)
    return {"success": True, "removed": removed}


@router.post("/session/{session_id}/calibrate", response_model=s.CalibrationResponse)
async def calibrate(session_id: str, request: Request, frames: list[UploadFile] = File(...)):
    st = request.app.state.tapavision
    session = st.sessions.get(session_id)
    if session is None:
        return _error(404, "SESSION_NOT_FOUND", "La sesión no existe o caducó. Vuelva a iniciar la cámara.")
    if not 3 <= len(frames) <= st.settings.max_calibration_frames:
        return _error(422, s.INVALID_IMAGE, f"Envíe entre 3 y {st.settings.max_calibration_frames} fotogramas.")
    try:
        images = [decode_image(await _read_limited(f, st.settings.max_upload_bytes), st.settings) for f in frames]
    except ImageRejected as exc:
        return _error(exc.http_status, s.INVALID_IMAGE, str(exc))

    def run():
        with session.lock:
            return session.calibrate(images)

    try:
        info = await asyncio.to_thread(run)
    except CalibrationError as exc:
        return s.CalibrationResponse(success=False, session_id=session_id, calibrated=False, message=str(exc),
                                     frames=len(images))
    h, w = images[0].shape[:2]
    return s.CalibrationResponse(success=True, session_id=session_id, calibrated=True, frames=info["frames"],
                                 noise=round(info["noise"], 2), roi=list(session.roi), frame_size=[w, h],
                                 message="Fondo calibrado. Coloque una taparrosca dentro del recuadro.")


# -- Clasificación ----------------------------------------------------------------------

def _defect_fields(label, score, threshold, configured=None) -> dict:
    defect_threshold = configured
    if defect_threshold is None and threshold is not None:
        defect_threshold = round(1 - threshold, 15)
    return {
        "clase": label.capitalize() if label else None,
        "probabilidad_defecto": round(1 - score, 4) if score is not None else None,
        "umbral_usado": defect_threshold if score is not None else None,
    }

@router.post("/predict", response_model=s.PredictionResponse, responses={413: {"model": s.ErrorResponse},
                                                                         415: {"model": s.ErrorResponse},
                                                                         422: {"model": s.ErrorResponse}})
async def predict(request: Request, image: UploadFile = File(...), session_id: str | None = Form(None),
                  seq: int | None = Form(None)):
    """Clasifica una imagen.

    - Con ``session_id``: inspección continua (presencia, estabilización y una
      sola inspección por taparrosca). Requiere calibrar el fondo.
    - Sin ``session_id``: clasificación directa de UNA fotografía (sin detector
      de presencia: el usuario confirma que hay una taparrosca en el recuadro).
    """
    st = request.app.state.tapavision
    received = time.perf_counter()
    now_ms = time.monotonic() * 1000.0
    prediction_id = uuid.uuid4().hex
    session = None
    if session_id:
        session = st.sessions.get(session_id)
        if session is None:
            return _error(404, "SESSION_NOT_FOUND", "La sesión no existe o caducó. Vuelva a iniciar la cámara.", seq)
    try:
        frame = decode_image(await _read_limited(image, st.settings.max_upload_bytes), st.settings)
    except ImageRejected as exc:
        return _error(exc.http_status, s.INVALID_IMAGE, str(exc), seq)
    st.model.ensure_loaded()
    defect_threshold = st.settings.defect_threshold if st.model.preprocessing is not None else None

    if session is not None:
        def run():
            with session.lock:
                return session.process(frame, now_ms)
        fields = await _with_slot(request, run)
        fields.setdefault("message", MESSAGES.get(fields["status"], ""))
        fields.update(_defect_fields(fields.get("label"), fields.get("score"), fields.get("threshold"),
                                     defect_threshold))
        return s.PredictionResponse(success=True, prediction_id=prediction_id, session_id=session_id, seq=seq,
                                    mode="session", window=st.settings.inspection.window,
                                    processing_time_ms=(time.perf_counter() - received) * 1000.0,
                                    model_version=st.model.info.model_version if st.model.ready else None,
                                    **fields)

    h, w = frame.shape[:2]
    roi = st.model.roi(frame.shape)
    base = dict(success=True, prediction_id=prediction_id, seq=seq, mode="single", roi=list(roi), frame_size=[w, h])
    if not st.model.ready:
        return s.PredictionResponse(**base, status=s.MODEL_UNAVAILABLE,
                                    message=st.model.error or MESSAGES[s.MODEL_UNAVAILABLE],
                                    processing_time_ms=(time.perf_counter() - received) * 1000.0)
    result = await _with_slot(request, st.model.predict, frame, roi)
    status = PREDICTION_STATUS.get(result.status, s.INFERENCE_ERROR)
    decided = result.is_prediction and status in (s.APPROVED, s.REJECTED)
    message = MESSAGES[status] if status != s.INFERENCE_ERROR else "Error durante la inferencia; intente de nuevo."
    if status == s.INVALID_IMAGE and result.error_message:
        message = result.error_message
    return s.PredictionResponse(
        **base, status=status, message=message, label=result.class_name if decided else None,
        class_id=result.predicted_class if decided else None, approved=bool(decided and result.approved),
        score=result.score_good, threshold=result.threshold, prediction_count=1 if result.is_prediction else 0,
        inference_time_ms=result.inference_time_ms, model_version=result.model_version,
        processing_time_ms=(time.perf_counter() - received) * 1000.0,
        warnings=list(result.warnings) + ["Fotografía individual: sin detección de presencia ni estabilización."],
        **_defect_fields(result.class_name if decided else None, result.score_good, result.threshold, defect_threshold))
