import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import path from "path";

export default defineConfig(({ command }) => ({
  plugins: [react()],
  base: command === "build" ? "/static/dist/" : "/",
  build: {
    outDir: path.resolve(__dirname, "../app/static/dist"),
    emptyOutDir: true,
    sourcemap: false,
  },
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/predict": "http://127.0.0.1:8000",
      "/feedback": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
      "/figures": "http://127.0.0.1:8000",
    },
  },
}));
