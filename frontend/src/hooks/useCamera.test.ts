import { afterEach, describe, expect, it, vi } from "vitest";
import { CAMERA_CONSTRAINTS, cameraErrorMessage, captureSize } from "./useCamera";

describe("useCamera (utilidades)", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("pide la cámara trasera, sin audio", () => {
    const video = CAMERA_CONSTRAINTS.video as MediaTrackConstraints;
    expect(video.facingMode).toEqual({ ideal: "environment" });
    expect(CAMERA_CONSTRAINTS.audio).toBe(false);
  });

  it("reduce la captura manteniendo la proporción", () => {
    expect(captureSize(1920, 1080)).toEqual([960, 540]);
    expect(captureSize(720, 1280)).toEqual([540, 960]);
    expect(captureSize(640, 480)).toEqual([640, 480]);
  });

  it("mensajes específicos para cada error de cámara", () => {
    vi.stubGlobal("isSecureContext", true);
    expect(cameraErrorMessage({ name: "NotAllowedError" })).toContain("Permiso de cámara denegado");
    expect(cameraErrorMessage({ name: "NotFoundError" })).toContain("No se encontró");
    expect(cameraErrorMessage({ name: "NotReadableError" })).toContain("otra aplicación");
    vi.stubGlobal("isSecureContext", false);
    expect(cameraErrorMessage({ name: "NotAllowedError" })).toContain("HTTPS");
  });
});
