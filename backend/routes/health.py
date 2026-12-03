"""GET /api/health y GET /api/model-info."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, Request

from backend.schemas import HealthResponse, ModelInfoResponse
from software import config as sw

router = APIRouter(prefix="/api", tags=["estado"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    st = request.app.state.tapavision
    model = st.model
    model.ensure_loaded()
    meta = model.metadata() if not model.ready else {}
    trained = model.ready or bool(meta.get("trained"))
    message = ("Servidor listo: modelo cargado." if model.ready else model.error or "Modelo no cargado.")
    return HealthResponse(model_available=model.file_exists(), model_trained=trained, ready=model.ready,
                          model_version=model.info.model_version if model.ready else None, message=message,
                          active_sessions=len(st.sessions), https=request.url.scheme == "https")


@router.get("/model-info", response_model=ModelInfoResponse)
def model_info(request: Request) -> ModelInfoResponse:
    st = request.app.state.tapavision
    model, settings = st.model, st.settings
    model.ensure_loaded()
    roi = {"size_ratio": settings.roi_size_ratio, "offset_x": settings.roi_offset_x,
           "offset_y": settings.roi_offset_y, "shape": "cuadrado centrado sobre el lado menor"}
    p = asdict(settings.inspection)
    if model.ready:
        info = model.info
        validated = bool(info.validated) and "provisional" not in str(info.threshold_status or "")
        threshold_status = info.threshold_status
        if model.preprocessing is not None:
            roi.update(asdict(model.preprocessing))
            threshold_status = "configurado por API (probabilidad de defecto)"
            validated = False
        return ModelInfoResponse(ready=True, model_name=info.model_name, model_version=info.model_version,
                                 input_size=[info.input_height, info.input_width, info.input_channels],
                                 class_mapping=dict(info.class_mapping), threshold=model.threshold,
                                 threshold_status=threshold_status, threshold_validated=validated,
                                 model_status=info.model_status, roi=roi, inspection=p,
                                 message="Modelo cargado.")
    meta = model.metadata()
    inp = meta.get("input") or {}
    size = [inp["height"], inp["width"], inp.get("channels", 3)] if "height" in inp else None
    return ModelInfoResponse(ready=False, model_name=meta.get("model_name"), model_version=None, input_size=size,
                             class_mapping=dict(sw.CLASS_MAPPING), threshold=None,
                             threshold_status=meta.get("threshold_status"), threshold_validated=False,
                             model_status=meta.get("model_status"), roi=roi, inspection=p,
                             message=model.error or "Modelo no cargado.")
