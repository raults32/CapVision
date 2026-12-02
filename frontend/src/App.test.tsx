// Pruebas de la pantalla con el backend SIMULADO (fetch falso). No usan cámara ni iPhone reales.
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { prediction } from "./test/fixtures";

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

const health = (ready: boolean) => ({
  server: "ok", model_available: ready, model_trained: ready, ready, model_version: ready ? "v1" : null,
  message: ready ? "Modelo listo." : "No existe un modelo entrenado.", active_sessions: 0, https: true,
});

const modelInfo = {
  ready: false, class_mapping: { buenas: 1, malas: 0 }, roi: { size_ratio: 0.6, offset_x: 0, offset_y: 0 },
  inspection: {}, message: "",
};

function mockBackend(ready: boolean, predictBody: unknown) {
  const fetchMock = vi.fn(async (url: string) => {
    if (url === "/api/health") return json(health(ready));
    if (url === "/api/model-info") return json({ ...modelInfo, ready });
    if (url === "/api/predict") return json(predictBody);
    return json({}, 404);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("App", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("una sola pantalla: nombre, conexión, cámara detenida y controles", async () => {
    mockBackend(false, {});
    render(<App />);
    expect(screen.getByRole("heading", { name: /TapaVision/ })).toBeInTheDocument();
    expect(screen.getByText("CÁMARA DETENIDA")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Iniciar cámara" })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByTestId("connection")).toHaveTextContent("sin modelo"));
    expect(screen.getByText(/No hay un modelo entrenado/)).toBeInTheDocument();
  });

  it("sin cámara (jsdom) ofrece la foto como alternativa y muestra el resultado de la API", async () => {
    const fetchMock = mockBackend(true, prediction({
      mode: "single", status: "APPROVED", label: "buena", class_id: 1, approved: true, score: 0.88, threshold: 0.5,
    }));
    render(<App />);
    const input = screen.getByLabelText(/Tomar o elegir una foto/) as HTMLInputElement;
    expect(input.accept).toContain("image/jpeg");
    fireEvent.change(input, { target: { files: [new File(["x"], "tapa.jpg", { type: "image/jpeg" })] } });
    await waitFor(() => expect(screen.getByText("TAPARROSCA BUENA")).toBeInTheDocument());
    expect(screen.getByTestId("score")).toHaveTextContent("0.88");
    expect(fetchMock.mock.calls.some(([url]) => url === "/api/predict")).toBe(true);
  });

  it("sin modelo, la foto NO se muestra como mala", async () => {
    mockBackend(false, prediction({ mode: "single", status: "MODEL_UNAVAILABLE", message: "No existe un modelo entrenado." }));
    render(<App />);
    const input = screen.getByLabelText(/Tomar o elegir una foto/);
    fireEvent.change(input, { target: { files: [new File(["x"], "tapa.jpg", { type: "image/jpeg" })] } });
    await waitFor(() => expect(screen.getByText("SIN MODELO ENTRENADO")).toBeInTheDocument());
    expect(screen.queryByText("TAPARROSCA MALA")).toBeNull();
  });

  it("al pulsar Iniciar cámara sin soporte muestra un error específico", async () => {
    mockBackend(true, {});
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Iniciar cámara" }));
    await waitFor(() => expect(screen.getByText("CÁMARA NO DISPONIBLE")).toBeInTheDocument());
  });

  it("tras un error de cámara, el resultado de la foto reemplaza al aviso", async () => {
    mockBackend(true, prediction({ mode: "single", status: "REJECTED", label: "mala", class_id: 0, score: 0.1 }));
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Iniciar cámara" }));
    await waitFor(() => expect(screen.getByText("CÁMARA NO DISPONIBLE")).toBeInTheDocument());
    fireEvent.change(screen.getByLabelText(/Tomar o elegir una foto/),
      { target: { files: [new File(["x"], "tapa.jpg", { type: "image/jpeg" })] } });
    await waitFor(() => expect(screen.getByText("TAPARROSCA MALA")).toBeInTheDocument());
    expect(screen.queryByText("CÁMARA NO DISPONIBLE")).toBeNull();
    expect(screen.getByLabelText(/Tomar o elegir una foto/)).toBeInTheDocument();   // sigue disponible
  });
});
