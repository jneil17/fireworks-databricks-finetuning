import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Source in ./frontend, build to ./static, which FastAPI serves at /.
// `npm run dev` proxies /api to a local uvicorn on :8000.
export default defineConfig({
  root: "frontend",
  plugins: [react()],
  build: { outDir: "../static", emptyOutDir: true },
  server: { proxy: { "/api": "http://localhost:8000" } },
});
