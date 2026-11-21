import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

/** The API is a separate FastAPI process; both the dev and preview servers forward /api to it. */
const api = { "/api": "http://127.0.0.1:8000" };

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: api },
  preview: { port: 4173, proxy: api },
});
