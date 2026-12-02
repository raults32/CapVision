// Cámara trasera del celular mediante MediaDevices.getUserMedia (sin micrófono).
// - Se inicia SOLO por una acción del usuario (requisito de Safari en iPhone).
// - stop() detiene todas las MediaStreamTracks (se apaga el indicador de cámara).
// - captureFrame() copia el fotograma actual a un <canvas> y lo convierte en JPEG.
import { useCallback, useEffect, useRef, useState } from "react";

export type CameraStatus = "idle" | "starting" | "active" | "error";

export const CAMERA_CONSTRAINTS: MediaStreamConstraints = {
  video: {
    facingMode: { ideal: "environment" },
    width: { ideal: 1280 },
    height: { ideal: 720 },
  },
  audio: false,
};

/** Lado mayor de la imagen enviada: conserva detalle en la ROI (≈60 % del lado menor) sin enviar fotos pesadas. */
export const CAPTURE_MAX_SIDE = 960;
export const JPEG_QUALITY = 0.85;

export function cameraErrorMessage(error: unknown): string {
  const name = (error as { name?: string })?.name ?? "";
  if (typeof window !== "undefined" && !window.isSecureContext) {
    return "La cámara requiere HTTPS. Abra la aplicación con https:// y confíe en el certificado (ver docs/conexion_iphone.md).";
  }
  switch (name) {
    case "NotAllowedError":
    case "PermissionDeniedError":
      return "Permiso de cámara denegado. En el iPhone: Ajustes › Safari › Cámara › Permitir, y recargue la página.";
    case "NotFoundError":
    case "DevicesNotFoundError":
    case "OverconstrainedError":
      return "No se encontró una cámara disponible en este dispositivo.";
    case "NotReadableError":
    case "TrackStartError":
      return "La cámara está siendo usada por otra aplicación. Ciérrela e inténtelo de nuevo.";
    case "SecurityError":
      return "El navegador bloqueó la cámara por seguridad (se requiere HTTPS).";
    case "AbortError":
      return "Se interrumpió el inicio de la cámara. Inténtelo de nuevo.";
    default:
      return "No se pudo iniciar la cámara.";
  }
}

export function cameraSupported(): boolean {
  return typeof navigator !== "undefined" && !!navigator.mediaDevices?.getUserMedia;
}

/** Tamaño de captura manteniendo la proporción y limitando el lado mayor. */
export function captureSize(width: number, height: number, maxSide = CAPTURE_MAX_SIDE): [number, number] {
  const scale = Math.min(1, maxSide / Math.max(width, height));
  return [Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale))];
}

export function useCamera() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [status, setStatus] = useState<CameraStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [frameSize, setFrameSize] = useState<[number, number] | null>(null);

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setFrameSize(null);
    setStatus((s) => (s === "error" ? s : "idle"));
  }, []);

  const start = useCallback(async () => {
    setError(null);
    if (!cameraSupported() || !window.isSecureContext) {
      setStatus("error");
      setError(cameraErrorMessage(new Error("unsupported")));
      return false;
    }
    setStatus("starting");
    try {
      const stream = await navigator.mediaDevices.getUserMedia(CAMERA_CONSTRAINTS);
      streamRef.current = stream;
      const video = videoRef.current;
      if (!video) throw new Error("Sin elemento de video");
      video.srcObject = stream;
      video.muted = true;
      video.setAttribute("playsinline", "true");     // Safari: reproducir dentro de la página
      await video.play();
      stream.getVideoTracks()[0]?.addEventListener("ended", () => {
        setStatus("error");
        setError("La cámara se detuvo (otra aplicación la tomó o el sistema la suspendió).");
      });
      setFrameSize([video.videoWidth, video.videoHeight]);
      setStatus("active");
      return true;
    } catch (err) {
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      setStatus("error");
      setError(cameraErrorMessage(err));
      return false;
    }
  }, []);

  // Cambios de orientación: el iPhone intercambia ancho y alto del video
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    const update = () => {
      if (video.videoWidth && video.videoHeight) setFrameSize([video.videoWidth, video.videoHeight]);
    };
    video.addEventListener("resize", update);
    video.addEventListener("loadedmetadata", update);
    window.addEventListener("orientationchange", update);
    return () => {
      video.removeEventListener("resize", update);
      video.removeEventListener("loadedmetadata", update);
      window.removeEventListener("orientationchange", update);
    };
  }, []);

  // Liberar la cámara al desmontar
  useEffect(() => () => streamRef.current?.getTracks().forEach((t) => t.stop()), []);

  const captureFrame = useCallback(async (): Promise<Blob | null> => {
    const video = videoRef.current;
    if (!video || !streamRef.current || video.readyState < 2 || !video.videoWidth) return null;
    const [w, h] = captureSize(video.videoWidth, video.videoHeight);
    const canvas = canvasRef.current ?? (canvasRef.current = document.createElement("canvas"));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, w, h);
    return new Promise((resolve) => canvas.toBlob((blob) => resolve(blob), "image/jpeg", JPEG_QUALITY));
  }, []);

  return { videoRef, status, error, frameSize, start, stop, captureFrame, setError };
}
