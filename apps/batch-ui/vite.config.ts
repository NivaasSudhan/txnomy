import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react-swc'
import path from 'path'

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    host: '0.0.0.0',  // Allow external connections (Docker)
    port: 3000,
    watch: {
      usePolling: true,  // Required for Docker volume mounts
    },
    hmr: {
      host: 'localhost',  // HMR client connects to localhost
      port: 3000,
    },
    proxy: {
      '/api': {
        target: 'http://api:8000',  // Use service name in Docker
        changeOrigin: true,
      },
    },
  },
})

