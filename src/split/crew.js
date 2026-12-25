// Threads that share one block of memory and work through a list of steps
// together. A step is { fn, args, chunks }: whoever is free takes the next
// chunk, and everyone waits for the last one before the next step starts.
import { compute } from './compute.js';

export class Crew {
  /** @param bytes the engine; @param makeWorker starts a crew.worker.js, or null to work alone */
  static async start({ bytes, size, makeWorker, memoryBytes }) {
    const shared = size > 1;
    const pages = Math.ceil(memoryBytes / 65536);
    const memory = new WebAssembly.Memory({ initial: pages, maximum: 16384, shared });
    const control = new Int32Array(shared ? new SharedArrayBuffer(16) : new ArrayBuffer(16));
    const module = await WebAssembly.compile(shared ? withSharedMemory(bytes) : bytes);
    const crew = new Crew();
    Object.assign(crew, { memory, control, size, workers: [] });
    crew.member = compute({ module, memory, control, size, index: 0 });
    await Promise.all(Array.from({ length: size - 1 }, (_, i) => new Promise((resolve, reject) => {
      const worker = makeWorker();
      crew.workers.push(worker);
      worker.onmessage = resolve;
      worker.onerror = (e) => reject(new Error(e.message || 'A splitter thread failed to start'));
      worker.postMessage({ module, memory, control, size, index: i + 1 });
    })));
    return crew;
  }

  /** Runs the steps on every thread, this one included. */
  run(steps) {
    if (!steps.sent) { steps.sent = ++sent; for (const w of this.workers) w.postMessage({ id: steps.sent, steps: [...steps] }); }
    for (const w of this.workers) w.postMessage({ run: steps.sent });
    this.member(steps);
  }

  stop() { for (const w of this.workers) w.terminate(); }
}
let sent = 0;

/** The engine is built for ordinary memory; this flips the one bit that asks for shared. */
function withSharedMemory(bytes) {
  const copy = new Uint8Array(bytes.slice(0));
  const name = [6, ...new TextEncoder().encode('memory'), 2, 1]; // "memory", a memory import, with a maximum
  const at = copy.findIndex((_, i) => name.every((b, j) => copy[i + j] === b));
  copy[at + name.length - 1] = 3;
  return copy;
}
