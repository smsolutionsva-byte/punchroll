// The splitting network (SCNet), as a plain list of layers that either engine
// (cpu.js, gpu.js) can run. Tensors are [frequency][time][channel].
export const TIMES = 476;
export const BINS = 2049;
export const HALF = TIMES / 2 + 1; // frequencies in a Fourier transform along time
export const STEM_COUNT = 4;

// Low, middle and high frequencies are squeezed by different amounts.
const TAPS = [3, 4, 16];
const STRIDE = [1, 4, 16];
const DOWN = [
  { from: 4, to: 32, starts: [0, 359, 1162, 2049], rows: [359, 201, 56], pad: [1, 0, 4] },
  { from: 32, to: 64, starts: [0, 108, 350, 616], rows: [108, 61, 17], pad: [1, 1, 3] },
  { from: 64, to: 128, starts: [0, 33, 106, 186], rows: [33, 19, 5], pad: [1, 1, 0] },
];
const BLOCKS = [3, 2, 1]; // residual blocks in each band
const UP = [
  { to: 64, crop: [1, 1, 0] },
  { to: 32, crop: [1, 1, 3] },
  { to: 16, crop: [1, 0, 4] },
];
const REPEATS = 3;
const sum = (list) => list.reduce((a, b) => a + b, 0);

/**
 * @returns {{ tensors: Record<string, number[]>, layers: object[] }}
 * A layer's `weights` are indexes into the weight file, which is in the same order.
 */
export function describeNet() {
  const tensors = { spectrum: [BINS, TIMES, 4] };
  const layers = [];
  let next = 0;
  const take = (n) => Array.from({ length: n }, () => next++);
  const tensor = (name, ...shape) => { tensors[name] = shape; return name; };
  const layer = (type, options) => layers.push({ type, ...options });

  let x = 'spectrum';
  DOWN.forEach(({ from, to, starts, rows, pad }, level) => {
    const y = tensor(`down${level}`, sum(rows), TIMES, to);
    const band = (b) => ({ row: sum(rows.slice(0, b)), rows: rows[b] });
    for (let b = 0; b < 3; b++) {
      layer('conv', {
        x, y, from, to, tapsF: TAPS[b], tapsT: 1, stride: STRIDE[b], pad: pad[b],
        rowIn: starts[b], rowsIn: starts[b + 1] - starts[b], rowOut: band(b).row, rowsOut: band(b).rows, weights: take(1),
      });
    }
    for (let b = 0; b < 3; b++) {
      for (let i = 0; i < BLOCKS[b]; i++) {
        layer('block', { x: y, ...band(b), channels: to, hidden: to / 4, weights: take(5) });
      }
    }
    layer('gelu', { x: y });
    x = tensor(`mixed${level}`, sum(rows), TIMES, to);
    layer('conv', { x: y, y: x, from: to, to, tapsF: 3, tapsT: 3, stride: 1, pad: 1, rowIn: 0, rowsIn: sum(rows), rowOut: 0, rowsOut: sum(rows), weights: take(1) });
  });

  // The middle listens along frequency, then along time; every other pass
  // works on the Fourier transform along time instead.
  const [rows, , width] = tensors[x];
  const waves = tensor('waves', rows, HALF, 2 * width);
  const listen = (t) => {
    const [, times, channels] = tensors[t];
    for (const alongTime of [false, true]) {
      const y = tensor(`heard${channels}`, rows, times, 2 * channels);
      layer('lstm', { x: t, y, alongTime, channels, weights: take(5) });
      layer('linear', { x: y, y: t, weights: take(1) });
    }
  };
  for (let i = 0; i < REPEATS; i++) {
    listen(x);
    layer('toWaves', { x, y: waves });
    listen(waves);
    layer('fromWaves', { x: waves, y: x });
  }

  UP.forEach(({ to, crop }, i) => {
    const mirror = DOWN[2 - i];
    const from = mirror.to, skip = `down${2 - i}`;
    layer('add', { x, y: skip });
    const gated = tensor(`gated${i}`, sum(mirror.rows), TIMES, from);
    const all = { rowIn: 0, rowsIn: sum(mirror.rows), rowOut: 0, rowsOut: sum(mirror.rows) };
    layer('conv', { x, y: gated, from, to: 2 * from, tapsF: 3, tapsT: 3, stride: 1, pad: 1, ...all, gated: true, weights: take(1) });
    x = tensor(i === 2 ? 'stems' : `up${i}`, mirror.starts[3], TIMES, to);
    for (let b = 0; b < 3; b++) {
      layer('conv', {
        x: gated, y: x, from, to, tapsF: TAPS[b], tapsT: 1, stride: STRIDE[b], pad: crop[b], up: true,
        rowIn: sum(mirror.rows.slice(0, b)), rowsIn: mirror.rows[b], rowOut: mirror.starts[b], rowsOut: mirror.starts[b + 1] - mirror.starts[b], weights: take(1),
      });
    }
  });
  return { tensors, layers };
}

/** cos and -sin of a Fourier transform along time, scaled so it keeps the signal's size. */
export function waveTables() {
  const cos = new Float32Array(HALF * HALF), sin = new Float32Array(HALF * HALF);
  for (let i = 0; i < HALF; i++) for (let j = 0; j < HALF; j++) {
    const angle = (2 * Math.PI * ((i * j) % TIMES)) / TIMES;
    cos[i * HALF + j] = Math.cos(angle) / Math.sqrt(TIMES);
    sin[i * HALF + j] = -Math.sin(angle) / Math.sqrt(TIMES);
  }
  return { cos, sin };
}

/** Which tensors each layer is the last to use, so their memory can be reused. */
export function lifetimes({ tensors, layers }) {
  const first = {}, last = {};
  layers.forEach(({ x, y }, i) => { for (const t of [x, y]) if (t) { first[t] ??= i; last[t] = i; } });
  first.spectrum = 0;
  last.stems = layers.length;
  return Object.keys(tensors).map((name) => ({ name, first: first[name], last: last[name] }));
}
