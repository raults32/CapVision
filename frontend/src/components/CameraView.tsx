import type { RefObject } from "react";
import type { Tone } from "../services/resultView";

export type Roi = [number, number, number, number];

/** Misma ROI que el backend (software.image_processing.compute_inspection_roi): cuadrado centrado. */
export function centeredRoi(width: number, height: number, ratio: number, offsetX = 0, offsetY = 0): Roi {
  const side = Math.max(1, Math.floor(Math.min(width, height) * ratio));
  const x = Math.min(Math.max(0, Math.floor((width - side) / 2) + Math.trunc(offsetX * width)), width - side);
  const y = Math.min(Math.max(0, Math.floor((height - side) / 2) + Math.trunc(offsetY * height)), height - side);
  return [x, y, side, side];
}

interface Props {
  videoRef: RefObject<HTMLVideoElement | null>;
  active: boolean;
  frameSize: [number, number] | null;
  /** ROI en píxeles de una imagen de tamaño ``roiFrame`` (la que recibió el backend). */
  roi: Roi | null;
  roiFrame: [number, number] | null;
  tone: Tone;
  placeholder: string;
}

export function CameraView({ videoRef, active, frameSize, roi, roiFrame, tone, placeholder }: Props) {
  const aspect = frameSize ? `${frameSize[0]} / ${frameSize[1]}` : "3 / 4";
  const box =
    roi && roiFrame
      ? {
          left: `${(roi[0] / roiFrame[0]) * 100}%`,
          top: `${(roi[1] / roiFrame[1]) * 100}%`,
          width: `${(roi[2] / roiFrame[0]) * 100}%`,
          height: `${(roi[3] / roiFrame[1]) * 100}%`,
        }
      : null;
  return (
    <div className="camera" style={{ aspectRatio: aspect }} data-testid="camera-view">
      <video ref={videoRef} className="camera__video" playsInline muted autoPlay aria-label="Vista de la cámara trasera" />
      {!active && <div className="camera__placeholder">{placeholder}</div>}
      {active && box && <div className={`camera__roi camera__roi--${tone}`} style={box} aria-hidden="true" />}
    </div>
  );
}
