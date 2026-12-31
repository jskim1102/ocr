import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

function readPort(env, name) {
  const port = Number(env[name]);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error(`${name} must be a valid TCP port`);
  }
  return port;
}

export default defineConfig(({ command, mode }) => {
  const config = { plugins: [react()], envDir: ".." };
  if (command === "serve") {
    const env = loadEnv(mode, config.envDir, "");
    config.server = {
      host: "127.0.0.1",
      port: readPort(env, "FRONTEND_PORT"),
      strictPort: true,
      proxy: { "/api": `http://127.0.0.1:${readPort(env, "BACKEND_PORT")}` },
    };
  }
  return config;
});
