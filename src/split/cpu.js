// Runs the splitting network on the processor.
import { layout } from './compute.js';
import { Crew } from './crew.js';
import { BINS, describeNet, lifetimes, STEM_COUNT, TIMES, waveTables } from './net.js';
import { weightsFor } from './weights.js';

export const SIZE = 4096, HOP = 1024;
export const PADDED = (TIMES - 1) * HOP;
const SPAN = 8; // frames per chunk when turning spectrograms back into audio
const LINE = PADDED + SIZE;

/** Spectrograms and, unless `audioOnly`, the network itself, on several threads. */
export class CpuEngine {
  static async start({ records, bytes, size, makeWorker, audioOnly = false }) {
    const net = describeNet();
    const plan = new Plan(layout(size).end);
    const audioIn = [plan.place(PADDED), plan.place(PADDED)];
    const audioOut = plan.place(2 * STEM_COUNT * LINE);
    const waves = plan.put(fourierTable());
    let at;
    if (audioOnly) {
      at = { spectrum: plan.place(BINS * TIMES * 4), stems: plan.place(BINS * TIMES * 4 * STEM_COUNT) };
    } else at = plan.tensors(net);
    const steps = audioOnly ? [] : lower(net, records, at, plan, size);

    const crew = await Crew.start({ bytes, size, makeWorker, memoryBytes: plan.end });
    const engine = new CpuEngine();
    Object.assign(engine, { crew, at, audioIn, audioOut, name: `CPU x${size}` });
    const memory = crew.memory.buffer;
    for (const { address, data } of plan.constants) new Float32Array(memory, address, data.length).set(data);
    engine.view = (address, length) => new Float32Array(memory, address, length);
    engine.listening = [{ fn: 'to_spectrum', args: [...audioIn, at.spectrum, TIMES, waves], chunks: Math.ceil(TIMES / 4) }];
    engine.thinking = steps;
    const back = (parity) => ({ fn: 'from_spectrum', args: [at.stems, audioOut, LINE, TIMES, SPAN, parity, waves], chunks: Math.ceil(TIMES / SPAN / 2) });
    engine.playing = [back(0), back(1)];
    return engine;
  }

  /** Audio (up to PADDED samples a side) to a spectrogram, left in memory. */
  listen(left, right) {
    [left, right].forEach((channel, i) => {
      const to = this.view(this.audioIn[i], PADDED);
      to.set(channel);
      to.fill(0, channel.length);
    });
    this.crew.run(this.listening);
    return this.view(this.at.spectrum, BINS * TIMES * 4);
  }

  /** The stems' spectrograms, once `run` is done or they've been filled in from elsewhere. */
  get stems() { return this.view(this.at.stems, BINS * TIMES * 4 * STEM_COUNT); }

  run() { this.crew.run(this.thinking); }

  /** @returns for each stem, left and right: new arrays of `length` samples */
  play(length) {
    this.view(this.audioOut, 2 * STEM_COUNT * LINE).fill(0);
    this.crew.run(this.playing);
    return Array.from({ length: STEM_COUNT }, (_, s) => [0, 1].map((side) => {
      const audio = this.view(this.audioOut + 4 * ((2 * s + side) * LINE + SIZE / 2), length).slice();
      for (let i = 0; i < length; i++) {
        const block = (i + SIZE / 2) >> 10;
        const overlaps = Math.min(block, TIMES - 1) - Math.max(0, block - 3) + 1;
        audio[i] /= overlaps;
      }
      return audio;
    }));
  }

  /** How long one layer of the given shape takes, in ms. Uses the stems' memory to work in. */
  speedTest({ rows, times, from, to }) {
    const { stems: at } = this.at;
    const x = at, y = x + 4 * rows * times * from, w = y + 4 * rows * times * to, bias = w + 4 * from * to;
    const steps = [{ fn: 'linear', args: [x, y, times, from, to, w, bias], chunks: rows }];
    let best = Infinity;
    for (let i = 0; i < 3; i++) {
      const began = performance.now();
      this.crew.run(steps);
      best = Math.min(best, performance.now() - began);
    }
    return best;
  }

  stop() { this.crew.stop(); }
}

/** Decides where everything goes in memory. */
class Plan {
  constructor(start) { this.end = start; this.constants = []; }
  place(floats) {
    const address = this.end;
    this.end += Math.ceil(floats / 16) * 64;
    return address;
  }
  put(data) {
    const address = this.place(data.length);
    this.constants.push({ address, data });
    return address;
  }
  /** Tensors that are never needed at the same time share space. */
  tensors(net) {
    const placed = [];
    const at = {};
    const size = ([a, b, c]) => Math.ceil((a * b * c) / 16) * 64;
    const list = lifetimes(net).sort((a, b) => size(net.tensors[b.name]) - size(net.tensors[a.name]));
    let top = this.end;
    for (const { name, first, last } of list) {
      const bytes = size(net.tensors[name]);
      const clash = placed.filter((p) => p.first <= last && p.last >= first).sort((a, b) => a.from - b.from);
      let from = this.end;
      for (const p of clash) if (from + bytes > p.from && from < p.to) from = p.to;
      placed.push({ first, last, from, to: from + bytes });
      at[name] = from;
      top = Math.max(top, from + bytes);
    }
    this.end = top;
    return at;
  }
}

/** Weights in panels of 8 outputs, the order the engine reads them in. */
function panels(list) {
  const n = list[0].n, k = list.reduce((sum, w) => sum + w.k, 0);
  const out = new Float32Array(k * n);
  let row = 0;
  for (const w of list) {
    for (let i = 0; i < w.k; i++, row++) {
      for (let j = 0; j < n; j++) out[((j >> 3) * k + row) * 8 + (j & 7)] = w.data[i * n + j];
    }
  }
  return out;
}

function fourierTable() {
  const table = new Float32Array(2 * SIZE);
  for (let half = 1; half < SIZE; half *= 2) {
    for (let k = 0; k < half; k++) {
      table[half + k] = Math.cos((Math.PI * k) / half);
      table[SIZE + half + k] = -Math.sin((Math.PI * k) / half);
    }
  }
  return table;
}

function lower({ tensors, layers }, records, at, plan, threads) {
  const steps = [];
  const step = (fn, chunks, ...args) => steps.push({ fn, chunks, args });
  const table = waveTables();
  const cos = plan.put(table.cos), sin = plan.put(table.sin);
  const stats = plan.place(4 * BINS);
  const line = (name) => tensors[name][1] * tensors[name][2];
  const used = weightsFor(layers, records);

  layers.forEach((l, i) => {
    const [rows, times, channels] = tensors[l.x];
    const x = at[l.x], y = at[l.y];
    const w = used[i];
    if (l.type === 'conv') {
      step('conv', l.rowsOut, x + 4 * l.rowIn * line(l.x), y + 4 * l.rowOut * line(l.y), plan.put(panels(w)), plan.put(w[0].bias),
        l.rowsIn, times, l.from, l.to, l.tapsF, l.tapsT, l.stride, l.pad, +!!l.up, +!!l.gated);
    } else if (l.type === 'block') {
      const [n1, mix, smooth, n2, out] = w;
      step('module', l.rows, x + 4 * l.row * line(l.x), times, l.channels, l.hidden,
        plan.put(n1.scale), plan.put(n1.shift), plan.put(panels([mix])), plan.put(mix.bias), plan.put(smooth.data), plan.put(smooth.bias),
        plan.put(n2.scale), plan.put(n2.shift), plan.put(panels([out])), plan.put(out.bias));
    } else if (l.type === 'gelu') step('activate', rows, x, line(l.x));
    else if (l.type === 'add') step('add', rows, x, y, line(l.x));
    else if (l.type === 'lstm') {
      const [norm, ...gates] = w;
      const both = [panels(gates.slice(0, 2)), panels(gates.slice(2))];
      const weights = plan.put(both[0]);
      plan.put(both[1]);
      const bias = plan.put(Float32Array.from([...gates[0].bias, ...gates[2].bias]));
      // Enough pieces to share out evenly, each big enough to be worth it.
      const sequences = l.alongTime ? rows : times;
      const batch = Math.max(4, Math.min(48, Math.ceil(sequences / Math.max(1, Math.ceil(threads / 2)) / 4) * 4));
      step('measure', rows, x, line(l.x), stats);
      step('lstm', 2 * Math.ceil(sequences / batch), x, y, rows, times, channels, channels,
        weights, bias, plan.put(norm.scale), plan.put(norm.shift), stats, +l.alongTime, batch);
    } else if (l.type === 'linear') {
      step('linear', rows, x, y, times, channels, tensors[l.y][2], plan.put(panels(w)), plan.put(w[0].bias));
    } else if (l.type === 'toWaves') step('to_waves', rows, x, y, times, channels, cos, sin);
    else if (l.type === 'fromWaves') step('from_waves', rows, x, y, TIMES, channels / 2, cos, sin);
  });
  return steps;
}
