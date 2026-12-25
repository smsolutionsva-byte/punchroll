import { defineConfig } from 'vite';

// These headers let the song splitter use several CPU cores.
const headers = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'credentialless',
};
export default defineConfig({
  base: './', // works from any folder, such as name.github.io/punchroll/
  server: { headers },
  preview: { headers },
  worker: { format: 'es' },
});
