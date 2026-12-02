"""TapaVision AI: backend FastAPI local (Fase 9).

La computadora Windows ejecuta la CNN; el iPhone solo captura y envía imágenes.
Frontend compilado y API se sirven desde el MISMO origen HTTPS, así que en el
iPhone se abre una sola dirección: ``https://<IP-de-la-PC>:8000``.

Uso::

    python -m backend.main            # HTTPS con los certificados de certs/
    python -m backend.main --http     # solo para pruebas en la propia PC (Safari no dará la cámara)

    # Alternativa de desarrollo (HTTP):
    python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import Settings
from backend.network import certificate_ips, lan_addresses
from backend.routes import health, prediction
from backend.services.classifier_service import ModelService, SessionStore

log = logging.getLogger("tapavision")


@dataclass
class AppState:
    settings: Settings
    model: ModelService
    sessions: SessionStore
    inference_slots: asyncio.Semaphore


NOT_BUILT_PAGE = """<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>TapaVision AI</title>
<body style="font-family:system-ui;background:#10151D;color:#E2E8F0;padding:24px">
<h1>TapaVision AI</h1><p>El backend está funcionando, pero el frontend no está compilado.</p>
<p>En la computadora ejecute:</p><pre>cd frontend
npm install
npm run build</pre><p>Estado de la API: <a style="color:#3B82F6" href="/api/health">/api/health</a></p></body></html>"""


def create_app(settings: Settings | None = None, model_service: ModelService | None = None) -> FastAPI:
    settings = settings or Settings()
    model = model_service or ModelService(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state = AppState(settings, model, SessionStore(settings, model),
                         asyncio.Semaphore(settings.max_concurrent_inferences))
        app.state.tapavision = state
        await asyncio.to_thread(model.load)          # una sola carga al iniciar (TensorFlow tarda unos segundos)

        async def cleanup_loop():
            while True:
                await asyncio.sleep(30)
                removed = state.sessions.cleanup()
                if removed:
                    log.info("%d sesión(es) inactiva(s) eliminada(s)", removed)

        task = asyncio.create_task(cleanup_loop())
        try:
            yield
        finally:
            task.cancel()
            state.sessions.clear()
            if model.ready:
                from software.model_loader import clear_cache
                clear_cache()
            log.info("Backend detenido: sesiones y modelo liberados.")

    app = FastAPI(title="TapaVision AI", version="0.9.0", lifespan=lifespan,
                  description="Inspección de taparroscas: el iPhone envía imágenes y la PC ejecuta la CNN.")

    if settings.cors_origins:                          # solo desarrollo; orígenes explícitos, nunca "*"
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST", "DELETE"],
                           allow_headers=["*"])

    limit = settings.max_upload_bytes * settings.max_calibration_frames + 256 * 1024

    @app.middleware("http")
    async def guard(request: Request, call_next):
        length = request.headers.get("content-length")
        if request.url.path.startswith("/api") and length and length.isdigit() and int(length) > limit:
            return JSONResponse(status_code=413, content={"success": False, "status": "INVALID_IMAGE",
                                                          "message": "La petición es demasiado grande."})
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(self), microphone=()"
        if request.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        code = {503: "SERVER_BUSY", 404: "NOT_FOUND"}.get(exc.status_code, "ERROR")
        return JSONResponse(status_code=exc.status_code,
                            content={"success": False, "status": code, "message": str(exc.detail)})

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"success": False, "status": "INVALID_REQUEST",
                                                      "message": "Petición incompleta: falta la imagen o un campo."})

    @app.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception):      # sin detalles internos para el cliente
        log.exception("Error no controlado en %s", request.url.path)
        return JSONResponse(status_code=500, content={"success": False, "status": "INFERENCE_ERROR",
                                                      "message": "Error interno del servidor."})

    app.include_router(health.router)
    app.include_router(prediction.router)

    dist = settings.frontend_dist
    if (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    else:
        @app.get("/", include_in_schema=False)
        def not_built():
            return HTMLResponse(NOT_BUILT_PAGE)

    return app


app = create_app()


# ---------------------------------------------------------------------------
# Arranque desde la línea de comandos
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backend local de TapaVision AI.")
    parser.add_argument("--http", action="store_true",
                        help="Sin HTTPS (solo pruebas en la PC: Safari en iPhone no permitirá la cámara).")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    settings = Settings()
    host, port = args.host or settings.host, args.port or settings.port
    ssl = {}
    if not args.http:
        if not (settings.cert_file.is_file() and settings.key_file.is_file()):
            print("No se encontraron certs/server.crt y certs/server.key.\n"
                  "Genérelos con:  python -m scripts.generate_certs\n"
                  "(o use --http solo para pruebas en la propia computadora).")
            return 2
        ssl = {"ssl_certfile": str(settings.cert_file), "ssl_keyfile": str(settings.key_file)}
        covered = certificate_ips(settings.cert_file)
        missing = [ip for ip in lan_addresses() if covered is not None and ip not in covered]
        if missing:
            print(f"AVISO: el certificado no incluye la IP actual ({', '.join(missing)}). "
                  "Regenérelo con:  python -m scripts.generate_certs")
    if not (settings.frontend_dist / "index.html").is_file():
        print("AVISO: frontend no compilado (frontend/dist). Ejecute: cd frontend && npm install && npm run build")
    probe = ModelService(settings)
    meta = probe.metadata()
    if not probe.file_exists():
        print("MODELO: no hay modelo entrenado (models/). La app funcionará solo en modo de presencia y\n"
              "        mostrará 'SIN MODELO ENTRENADO'; nunca se inventan resultados. Entrene con software/train.py.")
    elif not meta.get("trained"):
        print("MODELO: existe el archivo pero metadata.json no lo marca como entrenado; se verificará al cargar.")
    else:
        print(f"MODELO: {meta.get('model_name', 'modelo')} v{meta.get('model_version', '?')} "
              f"(validado: {'sí' if meta.get('validated') else 'no'}); se carga una vez al iniciar.")
    scheme = "http" if args.http else "https"
    print("\nTapaVision AI — abra en Safari del iPhone (misma red Wi-Fi):")
    for ip in lan_addresses() or ["<IP de la PC (ver ipconfig)>"]:
        print(f"   {scheme}://{ip}:{port}")
    print(f"   (en esta PC: {scheme}://localhost:{port})\n")
    import uvicorn
    uvicorn.run(app, host=host, port=port, log_level="info", **ssl)
    return 0


if __name__ == "__main__":
    sys.exit(main())
