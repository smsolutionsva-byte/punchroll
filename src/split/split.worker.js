// Splits songs off the main thread, along with the drum and bass listening that
// needs the split audio.
import plainUrl from './engine.wasm?url';
import fusedUrl from './engine-fma.wasm?url';
import { bassFeatures, bassFrames, shrinkBass } from '../bass.js';
import { drumFeatures, drumFrames } from '../drums.js';
import { splitAudio, SPLIT_RATE, STEMS } from './segments.js';
import { Separator } from './separator.js';
import { readWeights } from './weights.js';

// Sharing work between threads needs cross-origin isolation (see vite.config.js).
// Half the logical cores is all the real ones on most PCs; more doesn't help.
const threads = self.crossOriginIsolated ? Math.min(8, Math.max(1, navigator.hardwareConcurrency >> 1)) : 1;
const makeWorker = () => new Worker(new URL('./crew.worker.js', import.meta.url), { type: 'module' });

async function load(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Couldn't load the splitter (${response.status})`);
  return response.arrayBuffer();
}

let ready;
function getSeparator({ weightsUrl, only }) {
  ready ??= (async () => {
    const [weights, fused] = await Promise.all([load(weightsUrl), load(fusedUrl)]);
    // Older browsers can't run the build that uses fused multiply-add.
    const engineBytes = WebAssembly.validate(fused) ? fused : await load(plainUrl);
    return Separator.start({ records: readWeights(weights), engineBytes, threads, makeWorker, only });
  })();
  ready.catch(() => { ready = undefined; }); // let the next attempt retry
  return ready;
}

const toInt16 = (x) => {
  const out = new Int16Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = Math.max(-1, Math.min(1, x[i])) * 32767;
  return out;
};
const toMono = ([l, r]) => {
  const out = new Float32Array(l.length);
  for (let i = 0; i < l.length; i++) out[i] = (l[i] + r[i]) / 2;
  return out;
};

class Cancelled extends Error {}
let current = 0;
onmessage = async ({ data }) => {
  if (data.type === 'cancel') { current++; return; }
  if (data.type === 'prepare') { getSeparator(data).catch(() => {}); return; }
  const { left, right, id } = data;
  const mine = ++current;
  const send = (message, transfer) => postMessage({ id, ...message }, transfer);
  try {
    const separator = await getSeparator(data);
    const drums = new Float32Array(left.length);
    const bass = new Float32Array(left.length);
    const small = new Float32Array(Math.floor(left.length / 8));
    let drumsDone = 0, bassDone = 0, smallDone = 0;
    const separate = async (l, r) => {
      await new Promise((resolve) => setTimeout(resolve)); // hear about a cancel
      if (mine !== current) throw new Cancelled();
      return separator.separate(l, r);
    };
    await splitAudio([left, right], separate, ({ start, end, stems, progress }) => {
      drums.set(toMono(stems.drums), start);
      bass.set(toMono(stems.bass), start);
      const finished = end === left.length;

      // Stop a little short of the edge: the last frames need audio still to come.
      const drumsTo = drumFrames(finished ? end : end - 1024);
      const drumsHeard = drumFeatures(drums, SPLIT_RATE, drumsDone, drumsTo);
      const smallTo = finished ? small.length : (end >> 3) - 2;
      shrinkBass(bass, SPLIT_RATE, small, smallDone, smallTo);
      smallDone = smallTo;
      const bassTo = bassFrames(finished ? smallTo : smallTo - 600);
      const bassHeard = bassFeatures(small, bassDone, bassTo);

      const audio = Object.fromEntries(STEMS.map((s) => [s, stems[s].map(toInt16)]));
      send(
        { type: 'piece', start, end, progress, audio, drums: { from: drumsDone, ...drumsHeard }, bass: { from: bassDone, ...bassHeard }, engine: separator.name, note: separator.note },
        STEMS.flatMap((s) => audio[s].map((c) => c.buffer)),
      );
      drumsDone = drumsTo;
      bassDone = bassTo;
    });
    send({ type: 'done' });
  } catch (error) {
    if (!(error instanceof Cancelled)) send({ type: 'error', message: String(error?.message ?? error) });
  }
};
