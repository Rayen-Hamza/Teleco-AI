import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // `spec-rag serve` binds 127.0.0.1:8000 (backend/src/spec_rag/cli.py).
    proxy: { '/api': 'http://127.0.0.1:8000' },
  },
})
