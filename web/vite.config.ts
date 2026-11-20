import { defineConfig } from "vite";

// `npm run dev` serves the UI with hot reload and proxies the API to a gateway,
// e.g. through `ssh -L 7860:localhost:7860 jspark1.echo-tint.ts.net`.
export default defineConfig({
  server: { port: 5173, proxy: { "/api": "http://localhost:7860" } },
  build: { outDir: "dist", emptyOutDir: true, sourcemap: true },
});
