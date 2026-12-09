import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Dev: `npm run dev` serves the app on :5173 and forwards /api to the FastAPI backend.
const API = process.env.API_URL || 'http://localhost:8010'

export default defineConfig({
  plugins: [react()],
  server: { host: true, port: 5173, proxy: { '/api': API } },
})
