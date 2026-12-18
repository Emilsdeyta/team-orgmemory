import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

// The FastAPI app serves the build: index.html at "/", the rest under "/static/".
// File names stay fixed (no hashes) so the service worker's shell list and the API routes
// never change between builds. The manifest and the service worker are served at the root.
const OUT_DIR = '../src/orgmemory/app/web';

function rootLinks(): Plugin {
  return {
    name: 'orgmemory-root-links',
    transformIndexHtml: {
      order: 'post',
      handler: (html) => html.replace('href="/static/manifest.webmanifest"', 'href="/manifest.webmanifest"'),
    },
  };
}

export default defineConfig({
  base: '/static/',
  plugins: [react(), rootLinks()],
  build: {
    outDir: OUT_DIR,
    emptyOutDir: true,
    assetsDir: '',
    target: 'es2022',
    cssCodeSplit: false,
    rollupOptions: {
      output: {
        entryFileNames: 'app.js',
        chunkFileNames: 'app-[name].js',
        assetFileNames: (info) => (info.names?.some((n) => n.endsWith('.css')) ? 'styles.css' : '[name][extname]'),
      },
    },
  },
  server: {
    proxy: {
      '^/(ask|timeline|summarize|personas|about|health|ready|login|logout|me|inbox|changes)': 'http://127.0.0.1:8000',
    },
  },
  test: { environment: 'node' },
} as Parameters<typeof defineConfig>[0]);
