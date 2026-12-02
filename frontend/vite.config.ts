/// <reference types="vitest/config" />
import fs from "node:fs";
import path from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Desarrollo opcional: `npm run dev` sirve el frontend con recarga en caliente y
// reenvía /api al backend FastAPI. Para la demostración NO hace falta: FastAPI
// sirve frontend/dist y la API desde el mismo origen HTTPS.
const certs = path.resolve(import.meta.dirname, "../certs");
const hasCerts = fs.existsSync(path.join(certs, "server.crt")) && fs.existsSync(path.join(certs, "server.key"));
const backend = process.env.TAPAVISION_BACKEND ?? (hasCerts ? "https://localhost:8000" : "http://localhost:8000");

export default defineConfig({
  plugins: [react()],
  server: {
    host: true,
    port: 5173,
    https: hasCerts
      ? { cert: fs.readFileSync(path.join(certs, "server.crt")), key: fs.readFileSync(path.join(certs, "server.key")) }
      : undefined,
    proxy: {
      // secure:false solo afecta al salto local Vite -> FastAPI en esta misma PC
      "/api": { target: backend, changeOrigin: true, secure: false },
    },
  },
  build: { outDir: "dist", sourcemap: false, target: "safari15" },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/test/setup.ts"],
    css: false,
  },
});
