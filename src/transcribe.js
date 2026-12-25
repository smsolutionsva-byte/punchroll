import * as tf from '@tensorflow/tfjs-core';
import '@tensorflow/tfjs-backend-webgpu';
import { setWasmPaths } from '@tensorflow/tfjs-backend-wasm';
import wasmPlain from '@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm.wasm?url';
import wasmSimd from '@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm-simd.wasm?url';
import wasmThreaded from '@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm-threaded-simd.wasm?url';
import { loadGraphModel } from '@tensorflow/tfjs-converter';
import {
  FRAMES_PER_HOP, HOP_SAMPLES, KEYS, TRIM_FRAMES, WINDOW_SAMPLES, SECONDS_PER_FRAME,
} from './extract.js';

export const MODEL_RATE = 22050;
const LEAD_IN = 15 * 256;
const OUTPUTS = ['Identity_1', 'Identity_2']; // held notes, note starts

setWasmPaths({
  'tfjs-backend-wasm.wasm': wasmPlain,
  'tfjs-backend-wasm-simd.wasm': wasmSimd,
  'tfjs-backend-wasm-threaded-simd.wasm': wasmThreaded,
});

// TensorFlow builds its helper threads from its own source text, which a minified
// build breaks: it then hangs forever. One thread is plenty for this model.
tf.env().set('WASM_HAS_MULTITHREAD_SUPPORT', false);

// WebGPU is fastest. WebAssembly covers browsers without it. (WebGL works too,
// but spent 25 s compiling shaders on Windows before the first result.)
async function pickBackend() {
  const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
  if (adapter && (await tf.setBackend('webgpu').catch(() => false))) return;
  if (!(await tf.setBackend('wasm'))) throw new Error('No way to run the model in this browser');
}

let modelPromise;
/** Loads the model and runs it once, so the slow first run is out of the way. */
export function loadModel() {
  modelPromise ??= (async () => {
    await pickBackend();
    await tf.ready();
    const model = await loadGraphModel(`${import.meta.env.BASE_URL}model/model.json`);
    // One size only: every new input shape would mean compiling again.
    const batch = tf.getBackend() === 'webgpu' ? 4 : 1;
    const warm = tf.tidy(() => model.execute(tf.zeros([batch, WINDOW_SAMPLES, 1]), OUTPUTS));
    await Promise.all(warm.map((t) => t.data()));
    tf.dispose(warm);
    return { model, batch };
  })().catch((error) => {
    modelPromise = undefined; // let the next attempt retry
    throw error;
  });
  return modelPromise;
}

/**
 * Reads notes from mono 22050 Hz audio that may still be filling up.
 * Call `advance` with how many samples are in place; it processes every window
 * that is complete and updates `frames`, `onsets` and `done` (frames so far).
 */
export function createTranscription(samples) {
  const total = Math.max(1, Math.floor(samples.length / MODEL_RATE / SECONDS_PER_FRAME));
  const windows = Math.ceil(total / FRAMES_PER_HOP);
  let next = 0;
  const state = {
    frames: new Float32Array(total * KEYS),
    onsets: new Float32Array(total * KEYS),
    done: 0,
    progress: 0,
    async advance(ready, { signal, onStep } = {}) {
      const { model, batch } = await loadModel();
      const complete = ready >= samples.length
        ? windows
        : Math.max(0, Math.floor((ready + LEAD_IN - WINDOW_SAMPLES) / HOP_SAMPLES) + 1);
      while (next < complete) {
        signal?.throwIfAborted();
        const count = Math.min(batch, complete - next);
        const input = new Float32Array(batch * WINDOW_SAMPLES);
        for (let w = 0; w < count; w++) {
          const from = (next + w) * HOP_SAMPLES - LEAD_IN;
          const slice = samples.subarray(Math.max(0, from), Math.max(0, from + WINDOW_SAMPLES));
          input.set(slice, w * WINDOW_SAMPLES + Math.max(0, -from));
        }
        const outputs = tf.tidy(() => {
          const x = tf.tensor3d(input, [batch, WINDOW_SAMPLES, 1]);
          return model.execute(x, OUTPUTS).map((t) =>
            tf.slice(t, [0, TRIM_FRAMES, 0], [-1, FRAMES_PER_HOP, -1]));
        });
        const [f, o] = await Promise.all(outputs.map((t) => t.data()));
        tf.dispose(outputs);
        signal?.throwIfAborted();

        const at = next * FRAMES_PER_HOP * KEYS;
        const room = Math.min(count * FRAMES_PER_HOP * KEYS, state.frames.length - at);
        state.frames.set(f.subarray(0, room), at);
        state.onsets.set(o.subarray(0, room), at);
        next += count;
        state.done = Math.min(total, next * FRAMES_PER_HOP);
        state.progress = next / windows;
        onStep?.(state);
        await new Promise((r) => setTimeout(r)); // let the page paint
      }
    },
  };
  return state;
}
