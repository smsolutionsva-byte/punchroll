// Sounds made from scratch: the ones phonk needs that General MIDI samples lack.
import { CLAP, HAT, KICK, OPEN_HAT, SNARE } from './drums.js';

const RATE = 44100;
const hertz = (pitch) => 440 * 2 ** ((pitch - 69) / 12);
const make = (seconds, fn) => Float32Array.from({ length: Math.round(seconds * RATE) }, (_, i) => fn(i / RATE, i));

function noise(seed = 7) {
  let s = seed;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 2 ** 31 - 1; };
}
/** One-pole filters: gentle, but enough to shape noise. */
function lowPass(x, cutoff) {
  const a = 1 - Math.exp((-2 * Math.PI * cutoff) / RATE);
  let y = 0;
  return x.map((v) => (y += a * (v - y)));
}
const highPass = (x, cutoff) => { const low = lowPass(x, cutoff); return x.map((v, i) => v - low[i]); };

// Square wave with its corners rounded off, so high notes don't alias harshly.
const square = (phase) => Math.tanh(6 * Math.sin(2 * Math.PI * phase));

export const PITCHED = {
  cowbell: (pitch) => {
    const f = hertz(pitch);
    const tone = make(0.6, (t) => (square(f * t) + 0.65 * square(1.5 * f * t)) * (0.35 * Math.exp(-t / 0.02) + 0.65 * Math.exp(-t / 0.13)));
    return highPass(lowPass(tone, 6000), f * 0.6);
  },
  bass808: (pitch) => {
    const f = hertz(pitch);
    return make(3.5, (t) => {
      const bend = 0.012 * (1 - Math.exp(-t / 0.012)); // starts sharp, falls into place
      return Math.tanh(3.2 * Math.sin(2 * Math.PI * f * (t + bend * 2)) * Math.exp(-t / 1.1)) * Math.min(1, t / 0.002);
    });
  },
};

const kick = (drop, length) => make(0.5, (t) => Math.tanh(2.4 * Math.sin(2 * Math.PI * (46 * t + drop * 0.03 * (1 - Math.exp(-t / 0.03)))) * Math.exp(-t / length)));
const hiss = (seconds, decay, cutoff, seed) => { const n = noise(seed); return highPass(highPass(make(seconds, (t) => n() * Math.exp(-t / decay)), cutoff), cutoff); };

export const KITS = {
  kit808: {
    [KICK]: () => kick(130, 0.16),
    [SNARE]: () => { const n = hiss(0.35, 0.09, 1200, 3); return make(0.35, (t, i) => 0.7 * n[i] + 0.6 * Math.sin(2 * Math.PI * (185 * t + 1.2 * (1 - Math.exp(-t / 0.02)))) * Math.exp(-t / 0.06)); },
    [CLAP]: () => {
      const n = noise(5);
      const raw = make(0.4, (t) => {
        let e = 0;
        for (const d of [0, 0.011, 0.022]) if (t >= d) e = Math.max(e, Math.exp(-(t - d) / (d > 0.02 ? 0.08 : 0.006)));
        return n() * e;
      });
      return highPass(lowPass(lowPass(raw, 2800), 2800), 900).map((v) => v * 1.8);
    },
    [HAT]: () => hiss(0.12, 0.022, 7000, 11),
    [OPEN_HAT]: () => hiss(0.45, 0.13, 7000, 13),
  },
  kitChip: Object.fromEntries([[KICK, 0.09, 30], [SNARE, 0.09, 4], [CLAP, 0.07, 3], [HAT, 0.025, 1], [OPEN_HAT, 0.1, 1]].map(([pitch, decay, hold]) => [pitch, () => {
    const n = noise(pitch);
    let value = 0;
    if (pitch === KICK) return make(0.25, (t) => (Math.sin(2 * Math.PI * (55 * t + 6 * (1 - Math.exp(-t / 0.03)))) > 0 ? 1 : -1) * Math.round(8 * Math.exp(-t / decay)) / 8);
    return make(0.35, (t, i) => { if (i % hold === 0) value = n() > 0 ? 1 : -1; return (value * Math.round(8 * Math.exp(-t / decay))) / 8; });
  }])),
};
