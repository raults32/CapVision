import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ConnectionStatus } from "./ConnectionStatus";
import { InspectionResult } from "./InspectionResult";
import { CameraView, centeredRoi } from "./CameraView";
import { prediction } from "../test/fixtures";

describe("InspectionResult", () => {
  it("muestra el resultado bueno con score y umbral", () => {
    render(<InspectionResult state={{ kind: "prediction", receivedAt: 0,
      data: prediction({ status: "APPROVED", label: "buena", class_id: 1, approved: true, score: 0.91, threshold: 0.5 }) }} />);
    expect(screen.getByTestId("result")).toHaveClass("result--good");
    expect(screen.getByText("TAPARROSCA BUENA")).toBeInTheDocument();
    expect(screen.getByTestId("score")).toHaveTextContent("0.91");
    expect(screen.getByRole("status")).toBeInTheDocument();
  });

  it("un error no muestra score anterior", () => {
    render(<InspectionResult state={{ kind: "error", title: "SIN CONEXIÓN CON LA PC", message: "Revise el Wi-Fi." }} />);
    expect(screen.getByText("SIN CONEXIÓN CON LA PC")).toBeInTheDocument();
    expect(screen.queryByTestId("score")).toBeNull();
  });
});

describe("ConnectionStatus", () => {
  it("textos de cada estado", () => {
    const { rerender } = render(<ConnectionStatus connection="checking" modelReady={null} latencyMs={null} />);
    expect(screen.getByTestId("connection")).toHaveTextContent("Conectando");
    rerender(<ConnectionStatus connection="offline" modelReady={null} latencyMs={null} />);
    expect(screen.getByTestId("connection")).toHaveTextContent("Sin conexión con la PC");
    rerender(<ConnectionStatus connection="online" modelReady={false} latencyMs={null} />);
    expect(screen.getByTestId("connection")).toHaveTextContent("sin modelo");
    rerender(<ConnectionStatus connection="online" modelReady latencyMs={123.4} />);
    expect(screen.getByTestId("connection")).toHaveTextContent("123 ms");
  });
});

describe("CameraView", () => {
  it("la ROI coincide con la del backend (cuadrado centrado, 0.6 del lado menor)", () => {
    expect(centeredRoi(320, 240, 0.6)).toEqual([88, 48, 144, 144]);
    expect(centeredRoi(720, 1280, 0.6)).toEqual([144, 424, 432, 432]);
    const [x, , side] = centeredRoi(100, 100, 0.5, 0.9, 0);
    expect(x + side).toBeLessThanOrEqual(100);                 // nunca sale de la imagen
  });

  it("dibuja el recuadro en porcentajes y el video con playsInline y muted", () => {
    const ref = { current: null };
    render(<CameraView videoRef={ref} active frameSize={[320, 240]} roi={[88, 48, 144, 144]} roiFrame={[320, 240]}
      tone="info" placeholder="" />);
    const video = screen.getByTestId("camera-view").querySelector("video")!;
    expect(video.muted).toBe(true);
    expect(video.hasAttribute("playsinline")).toBe(true);
    const box = screen.getByTestId("camera-view").querySelector(".camera__roi") as HTMLElement;
    expect(box.style.left).toBe("27.5%");
    expect(box.className).toContain("camera__roi--info");
  });
});
