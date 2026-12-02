"""Pruebas del backend web (Fase 9).

Todo es SIMULADO: un modelo sintético de brillo (conftest) y escenas dibujadas
con OpenCV. Verifican la lógica (validación, estados, conteo, seguridad), NO la
exactitud real del clasificador ni el funcionamiento en un iPhone.
"""

from __future__ import annotations

import asyncio
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import schemas as s
from backend.config import Settings, WebInspectionParams
from backend.main import create_app
from backend.services.classifier_service import (ImageRejected, InspectionSession, ModelService, SessionStore,
                                                  compute_roi, decode_image)
from tests.conftest import encode, scene

GOOD, BAD = 235, 15          # modelo sintético: tapa clara -> score alto; oscura -> bajo


def jpeg(image: np.ndarray) -> bytes:
    return encode(image, ".jpg")


def make_settings(tmp_path, model_path=None, **overrides) -> Settings:
    params = overrides.pop("inspection", WebInspectionParams(stabilization_ms=0.0))
    return Settings(model_path=model_path or tmp_path / "no_existe" / "modelo_taparroscas.keras",
                    frontend_dist=tmp_path / "dist", certs_dir=tmp_path / "certs", check_quality=False,
                    inspection=params, **overrides)


@pytest.fixture
def model_path(inference_model):
    return inference_model(decision_threshold=0.45, companions=False)


@pytest.fixture
def no_model_client(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as client:
        yield client


@pytest.fixture
def client(tmp_path, model_path):
    with TestClient(create_app(make_settings(tmp_path, model_path))) as client:
        yield client


# ---------------------------------------------------------------------------
# Arranque, salud e información del modelo
# ---------------------------------------------------------------------------

def test_arranca_sin_modelo_y_lo_informa(no_model_client):
    data = no_model_client.get("/api/health").json()
    assert data["server"] == "ok" and data["model_available"] is False and data["ready"] is False
    assert "modelo" in data["message"].lower()
    assert "\\" not in data["message"] and "tmp" not in data["message"].lower()      # sin rutas internas


def test_model_info_sin_modelo(no_model_client):
    r = no_model_client.get("/api/model-info")
    assert r.status_code == 200 and r.json()["ready"] is False


def test_health_y_model_info_con_modelo(client):
    health = client.get("/api/health").json()
    assert health["ready"] is True and health["model_available"] is True
    info = client.get("/api/model-info").json()
    assert info["ready"] is True and info["input_size"] == [32, 32, 3] and info["threshold"] == pytest.approx(0.45)
    assert info["class_mapping"] == {"buenas": 1, "malas": 0}


def test_cabeceras_de_seguridad(no_model_client):
    r = no_model_client.get("/api/health")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "no-store"
    assert "camera=(self)" in r.headers["permissions-policy"]


def test_sin_frontend_compilado_muestra_aviso(no_model_client):
    r = no_model_client.get("/")
    assert r.status_code == 200 and "npm run build" in r.text


def test_sirve_frontend_compilado(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>TapaVision AI</title>", encoding="utf-8")
    with TestClient(create_app(make_settings(tmp_path))) as c:
        assert "TapaVision AI" in c.get("/").text


def test_cors_restrictivo_por_defecto(no_model_client):
    r = no_model_client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r.headers


# ---------------------------------------------------------------------------
# Validación de imágenes
# ---------------------------------------------------------------------------

def test_decode_valida_formato_real(tmp_path):
    st = make_settings(tmp_path)
    img = scene(GOOD)
    assert decode_image(jpeg(img), st).shape == img.shape
    assert decode_image(encode(img, ".png"), st).shape == img.shape
    with pytest.raises(ImageRejected) as e:
        decode_image(b"", st)
    assert e.value.http_status == 422
    with pytest.raises(ImageRejected) as e:
        decode_image(b"GIF89a" + b"\0" * 100, st)                      # formato no permitido
    assert e.value.http_status == 415
    with pytest.raises(ImageRejected) as e:
        decode_image(b"\xff\xd8\xff" + b"basura" * 50, st)             # cabecera JPEG pero dañado
    assert e.value.http_status == 422


def test_decode_valida_dimensiones_y_tamano(tmp_path):
    st = make_settings(tmp_path, max_upload_bytes=50_000)
    with pytest.raises(ImageRejected):
        decode_image(jpeg(np.zeros((20, 20, 3), np.uint8)), st)        # demasiado pequeña
    big = np.random.default_rng(0).integers(0, 255, (400, 400, 3), np.uint8)
    with pytest.raises(ImageRejected) as e:
        decode_image(encode(big, ".png"), st)
    assert e.value.http_status == 413


def test_predict_rechaza_archivo_no_imagen(client):
    r = client.post("/api/predict", files={"image": ("x.txt", b"hola mundo", "text/plain")})
    assert r.status_code == 415 and r.json()["status"] == s.INVALID_IMAGE and r.json()["success"] is False


def test_predict_rechaza_carga_excesiva(tmp_path, model_path):
    st = make_settings(tmp_path, model_path, max_upload_bytes=10_000)
    big = np.random.default_rng(1).integers(0, 255, (300, 300, 3), np.uint8)
    with TestClient(create_app(st)) as c:
        r = c.post("/api/predict", files={"image": ("a.png", encode(big, ".png"), "image/png")})
    assert r.status_code == 413 and r.json()["status"] == s.INVALID_IMAGE


def test_predict_sin_imagen_es_error_controlado(client):
    r = client.post("/api/predict", data={"seq": "1"})
    assert r.status_code == 422 and r.json()["success"] is False
    assert "Traceback" not in r.text


# ---------------------------------------------------------------------------
# Clasificación directa (una fotografía)
# ---------------------------------------------------------------------------

def test_foto_individual_buena_es_true(client):
    r = client.post("/api/predict", files={"image": ("a.jpg", jpeg(scene(GOOD)), "image/jpeg")}).json()
    assert r["status"] == s.APPROVED and r["label"] == "buena" and r["class_id"] == 1 and r["approved"] is True
    assert r["mode"] == "single" and r["score"] > r["threshold"]
    assert any("individual" in w for w in r["warnings"])


def test_foto_individual_mala_es_false(client):
    r = client.post("/api/predict", files={"image": ("a.jpg", jpeg(scene(BAD)), "image/jpeg")}).json()
    assert r["status"] == s.REJECTED and r["label"] == "mala" and r["class_id"] == 0 and r["approved"] is False


def test_sin_modelo_nunca_responde_mala(no_model_client):
    r = no_model_client.post("/api/predict", files={"image": ("a.jpg", jpeg(scene(BAD)), "image/jpeg")}).json()
    assert r["status"] == s.MODEL_UNAVAILABLE
    assert r["label"] is None and r["class_id"] is None and r["approved"] is False and r["score"] is None


def test_preprocesamiento_identico_al_clasificador(tmp_path, model_path):
    """La API usa el MISMO TaparroscaClassifier que la Fase 7 (mismo ROI y mismo score)."""
    from software.predict import TaparroscaClassifier

    st = make_settings(tmp_path, model_path)
    img = scene(GOOD, seed=3)
    roi = compute_roi(img.shape, st)
    expected = TaparroscaClassifier(model_path, check_quality=False).predict_array(img, roi).score_good
    with TestClient(create_app(st)) as c:
        got = c.post("/api/predict", files={"image": ("a.png", encode(img, ".png"), "image/png")}).json()
    assert got["score"] == pytest.approx(expected, abs=1e-6)


# ---------------------------------------------------------------------------
# Sesión continua: presencia, estabilización y conteo único
# ---------------------------------------------------------------------------

def start_session(c, n=5, background=None):
    sid = c.post("/api/session").json()["session_id"]
    frames = [("frames", (f"f{k}.jpg", jpeg(background or scene(None, seed=k)), "image/jpeg")) for k in range(n)]
    cal = c.post(f"/api/session/{sid}/calibrate", files=frames).json()
    assert cal["success"] is True and cal["calibrated"] is True
    return sid


def send(c, sid, img, seq):
    return c.post("/api/predict", files={"image": ("f.jpg", jpeg(img), "image/jpeg")},
                  data={"session_id": sid, "seq": str(seq)}).json()


def run_sequence(c, sid, parts):
    out, seq = [], 0
    for value, n in parts:
        for _ in range(n):
            seq += 1
            out.append(send(c, sid, scene(value, seed=seq + 100), seq))
    return out


def test_sin_calibrar_pide_calibracion(client):
    sid = client.post("/api/session").json()["session_id"]
    r = send(client, sid, scene(GOOD), 1)
    assert r["status"] == s.NOT_CALIBRATED and r["label"] is None and r["roi"]


def test_roi_vacia_no_clasifica(client):
    sid = start_session(client)
    statuses = {r["status"] for r in run_sequence(client, sid, [(None, 8)])}
    assert statuses == {s.NO_CAP_DETECTED}


def test_tapa_buena_y_mala_se_cuentan_una_vez(client):
    sid = start_session(client)
    rs = run_sequence(client, sid, [(None, 3), (GOOD, 10), (None, 4), (BAD, 10), (None, 4)])
    finals = [r for r in rs if r["status"] in (s.APPROVED, s.REJECTED, s.REVIEW_REQUIRED)]
    assert [r["status"] for r in finals] == [s.APPROVED, s.REJECTED]
    assert [r["label"] for r in finals] == ["buena", "mala"] and [r["class_id"] for r in finals] == [1, 0]
    assert all(r["prediction_count"] == 3 for r in finals)                  # ventana de 3 predicciones
    assert any(r["status"] == s.ANALYZING for r in rs)
    # Mientras la tapa sigue frente a la cámara se mantiene el resultado, sin volver a contar
    held = [r for r in rs if r["status"] == s.WAITING_REMOVAL]
    assert held and {r["label"] for r in held} == {"buena", "mala"}
    last = rs[-1]
    assert last["counters"]["approved"] == 1 and last["counters"]["rejected"] == 1
    assert last["status"] == s.NO_CAP_DETECTED and last["label"] is None


def test_retirar_antes_de_terminar_no_cuenta_decision(tmp_path, model_path):
    st = make_settings(tmp_path, model_path, inspection=WebInspectionParams(stabilization_ms=0.0, window=5))
    with TestClient(create_app(st)) as c:
        sid = start_session(c)
        rs = run_sequence(c, sid, [(None, 3), (GOOD, 4), (None, 4)])
    assert not any(r["status"] in (s.APPROVED, s.REJECTED) for r in rs)
    assert rs[-1]["counters"]["approved"] == 0 and rs[-1]["counters"]["rejected"] == 0


def test_sin_modelo_sesion_detecta_presencia_pero_no_clasifica(no_model_client):
    sid = start_session(no_model_client)
    rs = run_sequence(no_model_client, sid, [(None, 3), (BAD, 8), (None, 4)])
    assert not any(r["label"] for r in rs)
    assert not any(r["status"] in (s.APPROVED, s.REJECTED) for r in rs)
    assert any(r["status"] == s.MODEL_UNAVAILABLE for r in rs)
    assert not any(r["status"] == s.ANALYZING for r in rs)          # no se finge un análisis
    assert rs[-1]["counters"]["rejected"] == 0


def test_cambio_de_orientacion_exige_recalibrar(client):
    sid = start_session(client)
    rotated = cv2.rotate(scene(None), cv2.ROTATE_90_CLOCKWISE)
    assert send(client, sid, rotated, 1)["status"] == s.NOT_CALIBRATED
    assert send(client, sid, scene(None), 2)["status"] == s.NOT_CALIBRATED


def test_sesiones_independientes(client):
    a, b = start_session(client), start_session(client)
    run_sequence(client, a, [(None, 3), (GOOD, 10), (None, 4)])
    rb = send(client, b, scene(None), 1)
    assert rb["counters"]["approved"] == 0 and rb["session_id"] == b


def test_sesion_desconocida_404(client):
    r = client.post("/api/predict", files={"image": ("f.jpg", jpeg(scene(None)), "image/jpeg")},
                    data={"session_id": "no-existe", "seq": "4"})
    assert r.status_code == 404 and r.json()["status"] == "SESSION_NOT_FOUND" and r.json()["seq"] == 4
    frames = [("frames", (f"f{k}.jpg", jpeg(scene(None)), "image/jpeg")) for k in range(3)]
    assert client.post("/api/session/no-existe/calibrate", files=frames).status_code == 404


def test_calibracion_valida_numero_de_fotogramas(client):
    sid = client.post("/api/session").json()["session_id"]
    frames = [("frames", ("f.jpg", jpeg(scene(None)), "image/jpeg"))]
    assert client.post(f"/api/session/{sid}/calibrate", files=frames).status_code == 422


def test_cerrar_sesion_borra_estado(client):
    sid = start_session(client)
    assert client.delete(f"/api/session/{sid}").json()["removed"] is True
    assert send(client, sid, scene(None), 1).get("status") == "SESSION_NOT_FOUND"


def test_no_guarda_imagenes(tmp_path, model_path):
    st = make_settings(tmp_path, model_path)
    before = set(p for p in tmp_path.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    with TestClient(create_app(st)) as c:
        sid = start_session(c)
        run_sequence(c, sid, [(None, 3), (GOOD, 8)])
    after = set(p for p in tmp_path.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    assert after == before


# ---------------------------------------------------------------------------
# Servicios: caducidad de sesiones y concurrencia
# ---------------------------------------------------------------------------

def test_sesiones_caducan_y_tienen_limite(tmp_path):
    st = make_settings(tmp_path, session_ttl_s=10.0, max_sessions=2)
    store = SessionStore(st, ModelService(st))
    a = store.create()
    store.create()
    store.create()                                             # expulsa la más antigua
    assert len(store) == 2 and store.get(a.session_id) is None
    for sess in list(store._sessions.values()):
        sess.last_seen = time.monotonic() - 60
    assert store.cleanup() == 2 and len(store) == 0


def test_estado_de_sesion_directo_con_reloj_controlado(tmp_path, model_path):
    st = make_settings(tmp_path, model_path, inspection=WebInspectionParams())   # estabilización de 300 ms
    model = ModelService(st)
    assert model.load()
    sess = InspectionSession("prueba-sesion", st, model)
    sess.calibrate([scene(None, seed=k) for k in range(5)])
    statuses, t = [], 0.0
    for value, n in [(None, 3), (GOOD, 10), (None, 3)]:
        for k in range(n):
            t += 500.0                                          # un envío cada 500 ms
            statuses.append(sess.process(scene(value, seed=int(t)), t)["status"])
    assert statuses.count(s.APPROVED) == 1 and sess.counters.approved == 1
    assert statuses.index(s.APPROVED) > statuses.index(s.ANALYZING)


def test_limite_de_concurrencia(tmp_path, model_path):
    """Con 1 turno y una espera máxima corta, una segunda solicitud simultánea recibe 503."""
    st = make_settings(tmp_path, model_path, queue_timeout_s=0.2)

    class SlowService(ModelService):
        def predict(self, image, roi=None):
            time.sleep(1.0)
            return super().predict(image, roi)

    app = create_app(st, SlowService(st))
    import httpx

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as ac:
                body = jpeg(scene(GOOD))
                reqs = [ac.post("/api/predict", files={"image": ("a.jpg", body, "image/jpeg")}) for _ in range(2)]
                return await asyncio.gather(*reqs)

    codes = sorted(r.status_code for r in asyncio.run(scenario()))
    assert codes == [200, 503]


def test_error_interno_sin_detalles(tmp_path, model_path):
    st = make_settings(tmp_path, model_path)

    class Broken(ModelService):
        def predict(self, image, roi=None):
            raise RuntimeError("C:\\ruta\\secreta fallo interno")

    with TestClient(create_app(st, Broken(st)), raise_server_exceptions=False) as c:
        r = c.post("/api/predict", files={"image": ("a.jpg", jpeg(scene(GOOD)), "image/jpeg")})
    assert r.status_code == 500 and "secreta" not in r.text and "Traceback" not in r.text
