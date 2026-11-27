import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// In development the API runs separately on :8000; these paths are proxied to
// it so the frontend can use relative URLs in both dev and production.
const api = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/ask": api,
      "/health": api,
      "/personas": api,
      "/corpus": api,
    },
  },
});
