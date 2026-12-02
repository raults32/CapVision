// TapaVision AI: una sola pantalla. El iPhone captura; la computadora ejecuta la CNN.
import { useCallback, useEffect, useRef, useState } from "react";
import { CameraView, centeredRoi, type Roi } from "./components/CameraView";
import { ConnectionStatus, type Connection } from "./components/ConnectionStatus";
import { InspectionResult } from "./components/InspectionResult";
import { cameraSupported, captureSize, useCamera } from "./hooks/useCamera";
import * as api from "./services/api";
import { ApiError } from "./services/api";
import { DEFAULT_INTERVAL_MS, InspectionLoop } from "./services/inspectionLoop";
import { describe } from "./services/resultView";
import type { Counters, ModelInfo, PredictionResponse, ViewState } from "./types/prediction";

const HEALTH_EVERY_MS = 5000;
const CALIBRATION_GAP_MS = 200;

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

function errorView(err: unknown): ViewState {
  const e = err instanceof ApiError ? err : new ApiError("network", String(err));
  if (e.kind === "network") return { kind: "error", title: "SIN CONEXIÓN", message: e.message };
  if (e.kind === "timeout") return { kind: "error", title: "SIN RESPUESTA", message: e.message };
  if (e.status === 503) return { kind: "error", title: "SERVIDOR OCUPADO", message: e.message };
  if (e.status === 413) return { kind: "error", title: "IMAGEN DEMASIADO GRANDE", message: e.message };
  if (e.status === 415 || e.status === 422) return { kind: "error", title: "IMAGEN INVÁLIDA", message: e.message };
  return { kind: "error", title: "ERROR", message: e.message };
}

export default function App() {
  const camera = useCamera();
  const [connection, setConnection] = useState<Connection>("checking");
  const [modelReady, setModelReady] = useState<boolean | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [view, setView] = useState<ViewState>({ kind: "idle" });
  const [counters, setCounters] = useState<Counters | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [calibrated, setCalibrated] = useState(false);
  const [busy, setBusy] = useState<"calibrating" | "single" | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [lastRoi, setLastRoi] = useState<{ roi: Roi; frame: [number, number] } | null>(null);
  const [latency, setLatency] = useState<number | null>(null);
  const loopRef = useRef<InspectionLoop | null>(null);
  const sessionRef = useRef<string | null>(null);
  const cameraActive = camera.status === "active";

  // -- Conexión y modelo ------------------------------------------------------------------
  const checkHealth = useCallback(async () => {
    try {
      const h = await api.getHealth();
      setConnection("online");
      setModelReady(h.ready);
      return h;
    } catch {
      setConnection("offline");
      return null;
    }
  }, []);

  useEffect(() => {
    void checkHealth();
    api.getModelInfo().then(setModelInfo).catch(() => undefined);
    const timer = setInterval(() => {
      if (!loopRef.current?.running) void checkHealth();     // durante la inspección, las respuestas ya informan
    }, HEALTH_EVERY_MS);
    return () => clearInterval(timer);
  }, [checkHealth]);

  useEffect(() => {
    if (modelReady) api.getModelInfo().then(setModelInfo).catch(() => undefined);
  }, [modelReady]);

  // -- Bucle de inspección ------------------------------------------------------------------
  const stopLoop = useCallback(() => {
    loopRef.current?.stop();
    loopRef.current = null;
  }, []);

  const handleResult = useCallback((data: PredictionResponse) => {
    setConnection("online");
    setView({ kind: "prediction", data, receivedAt: Date.now() });
    if (data.counters) setCounters(data.counters);
    if (data.roi && data.frame_size) setLastRoi({ roi: data.roi, frame: data.frame_size });
    if (data.status === "MODEL_UNAVAILABLE") setModelReady(false);
    else if (data.model_version) setModelReady(true);
    if (data.status === "NOT_CALIBRATED") {
      // p. ej. se giró el celular: el fondo calibrado ya no corresponde
      setCalibrated(false);
      loopRef.current?.stop();
      loopRef.current = null;
    }
  }, []);

  const startLoop = useCallback((sid: string) => {
    stopLoop();
    const loop = new InspectionLoop(
      sid,
      {
        onResult: handleResult,
        onError: (err) => {
          if (err.status === 404) {
            // la sesión caducó en el servidor: se necesita una nueva y recalibrar
            loopRef.current?.stop();
            loopRef.current = null;
            setCalibrated(false);
            sessionRef.current = null;
            setSessionId(null);
            setView({ kind: "notice", tone: "warn", title: "SESIÓN CADUCADA", message: "Pulse «Calibrar fondo» para continuar." });
            return;
          }
          if (err.kind === "network" || err.kind === "timeout") setConnection("offline");
          setView(errorView(err));          // el resultado anterior deja de mostrarse
        },
      },
      {
        capture: camera.captureFrame,
        predict: async (blob, opts) => {
          const t0 = performance.now();
          const res = await api.predict(blob, opts);
          setLatency(performance.now() - t0);
          return res;
        },
      },
      DEFAULT_INTERVAL_MS,
    );
    loopRef.current = loop;
    loop.start();
  }, [camera.captureFrame, handleResult, stopLoop]);

  // -- Acciones del usuario --------------------------------------------------------------
  const ensureSession = useCallback(async (): Promise<string> => {
    if (sessionRef.current) return sessionRef.current;
    const s = await api.createSession();
    sessionRef.current = s.session_id;
    setSessionId(s.session_id);
    return s.session_id;
  }, []);

  const startCamera = useCallback(async () => {
    setNotice(null);
    const ok = await camera.start();
    if (!ok) return;
    setCalibrated(false);
    setLastRoi(null);
    try {
      await ensureSession();
      setView({ kind: "notice", tone: "neutral", title: "CALIBRE EL FONDO", message: "Deje el recuadro VACÍO y pulse «Calibrar fondo»." });
    } catch (err) {
      setView(errorView(err));
    }
  }, [camera, ensureSession]);

  const stopCamera = useCallback(() => {
    stopLoop();
    camera.stop();
    if (sessionRef.current) void api.endSession(sessionRef.current);
    sessionRef.current = null;
    setSessionId(null);
    setCalibrated(false);
    setLastRoi(null);
    setView({ kind: "idle" });
  }, [camera, stopLoop]);

  const calibrateBackground = useCallback(async () => {
    if (!cameraActive) return;
    stopLoop();
    setBusy("calibrating");
    setView({ kind: "notice", tone: "info", title: "CALIBRANDO…", message: "Mantenga el recuadro vacío y el celular quieto." });
    try {
      let sid = await ensureSession();
      const frames: Blob[] = [];
      for (let i = 0; i < 5; i += 1) {
        const blob = await camera.captureFrame();
        if (blob) frames.push(blob);
        await sleep(CALIBRATION_GAP_MS);
      }
      let res;
      try {
        res = await api.calibrate(sid, frames);
      } catch (err) {
        if (!(err instanceof ApiError && err.status === 404)) throw err;
        sessionRef.current = null;                  // la sesión caducó: se crea otra
        sid = await ensureSession();
        res = await api.calibrate(sid, frames);
      }
      setConnection("online");
      if (!res.success) {
        setView({ kind: "notice", tone: "warn", title: "CALIBRACIÓN RECHAZADA", message: res.message });
        return;
      }
      setCalibrated(true);
      if (res.roi && res.frame_size) setLastRoi({ roi: res.roi, frame: res.frame_size });
      setView({ kind: "notice", tone: "info", title: "FONDO CALIBRADO", message: res.message });
      startLoop(sid);
    } catch (err) {
      setView(errorView(err));
    } finally {
      setBusy(null);
    }
  }, [camera, cameraActive, ensureSession, startLoop, stopLoop]);

  const classifyPhoto = useCallback(async (file: File) => {
    setBusy("single");
    camera.setError(null);      // el aviso de cámara ya se vio: ahora manda el resultado de la foto
    setView({ kind: "notice", tone: "info", title: "ANALIZANDO", message: "Enviando la foto a la computadora…" });
    try {
      const data = await api.predict(file, { timeoutMs: 20000 });
      setConnection("online");
      setView({ kind: "prediction", data, receivedAt: Date.now() });
      if (data.roi && data.frame_size) setLastRoi({ roi: data.roi, frame: data.frame_size });
    } catch (err) {
      setView(errorView(err));
    } finally {
      setBusy(null);
    }
  }, [camera]);

  // -- Página oculta: se detiene todo; al volver, reinicio controlado por el usuario -------------
  useEffect(() => {
    const onVisibility = () => {
      if (document.visibilityState === "hidden" && (cameraActive || loopRef.current)) {
        stopCamera();
        setNotice("La inspección se detuvo al salir de la página. Pulse «Iniciar cámara» para continuar (se pedirá recalibrar).");
      }
    };
    const onPageHide = () => {
      if (sessionRef.current) void api.endSession(sessionRef.current);
    };
    document.addEventListener("visibilitychange", onVisibility);
    window.addEventListener("pagehide", onPageHide);
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("pagehide", onPageHide);
    };
  }, [cameraActive, stopCamera]);

  useEffect(() => () => loopRef.current?.stop(), []);

  // -- ROI que se dibuja ----------------------------------------------------------------------
  let roi: Roi | null = null;
  let roiFrame: [number, number] | null = null;
  if (lastRoi && camera.frameSize) {
    const [cw, ch] = captureSize(camera.frameSize[0], camera.frameSize[1]);
    // si cambió la orientación, la ROI guardada ya no corresponde
    if ((lastRoi.frame[0] > lastRoi.frame[1]) === (cw > ch)) {
      roi = lastRoi.roi;
      roiFrame = lastRoi.frame;
    }
  }
  if (!roi && camera.frameSize && modelInfo) {
    roiFrame = captureSize(camera.frameSize[0], camera.frameSize[1]);
    roi = centeredRoi(roiFrame[0], roiFrame[1], modelInfo.roi.size_ratio, modelInfo.roi.offset_x, modelInfo.roi.offset_y);
  }

  const shownView: ViewState = camera.status === "error" && camera.error
    ? { kind: "error", title: "CÁMARA NO DISPONIBLE", message: camera.error }
    : view;
  const tone = describe(shownView).tone;
  const showFileFallback = !cameraSupported() || camera.status === "error";

  return (
    <div className="app">
      <header className="topbar">
        <h1 className="brand">TapaVision <span>AI</span></h1>
        <ConnectionStatus connection={connection} modelReady={modelReady} latencyMs={loopRef.current?.running ? latency : null} />
      </header>

      <main className="layout">
        <CameraView
          videoRef={camera.videoRef}
          active={cameraActive}
          frameSize={camera.frameSize}
          roi={roi}
          roiFrame={roiFrame}
          tone={tone}
          placeholder={camera.status === "starting" ? "Iniciando cámara…" : "Cámara detenida"}
        />

        <div className="panel">
          <InspectionResult state={shownView} />

          {modelReady === false && connection === "online" && (
            <p className="note note--warn">No hay un modelo entrenado en la computadora: la clasificación está bloqueada.</p>
          )}
          {notice && <p className="note">{notice}</p>}

          <div className="controls">
            {!cameraActive ? (
              <button className="btn btn--primary" onClick={startCamera} disabled={camera.status === "starting"}>
                Iniciar cámara
              </button>
            ) : (
              <button className="btn btn--danger" onClick={stopCamera}>Detener cámara</button>
            )}
            {cameraActive && (
              <button className="btn" onClick={calibrateBackground} disabled={busy !== null || connection === "offline"}>
                {busy === "calibrating" ? "Calibrando…" : calibrated ? "Recalibrar fondo" : "Calibrar fondo"}
              </button>
            )}
          </div>

          {showFileFallback && (
            <label className="btn btn--file">
              {busy === "single" ? "Analizando foto…" : "Tomar o elegir una foto"}
              <input
                type="file"
                accept="image/jpeg,image/png,image/webp,image/*"
                capture="environment"
                disabled={busy !== null}
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = "";
                  if (file) void classifyPhoto(file);
                }}
              />
            </label>
          )}

          {counters && (
            <dl className="counters" aria-label="Contadores de la sesión">
              <div><dt>Buenas</dt><dd>{counters.approved}</dd></div>
              <div><dt>Malas</dt><dd>{counters.rejected}</dd></div>
              <div><dt>Revisión</dt><dd>{counters.review}</dd></div>
            </dl>
          )}
          {sessionId === null && cameraActive && connection === "offline" && (
            <p className="note note--warn">Sin conexión: verifique que la PC y el iPhone estén en la misma red Wi-Fi.</p>
          )}
        </div>
      </main>
    </div>
  );
}
