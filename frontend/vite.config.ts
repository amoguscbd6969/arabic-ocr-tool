import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ mode }) => {
  // Server-only setting: the Docker gateway exposes /api on port 8080.
  const env = loadEnv(mode, process.cwd(), 'STUDIO_');
  return {
    plugins: [react()],
    server: { proxy: { '/api': env.STUDIO_API_TARGET || 'http://127.0.0.1:8080' } },
  };
});
