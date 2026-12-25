// Turns a drum recording into General MIDI drum hits.
// Each family of drums lives in its own frequency range, so watch each range
// for sudden rises in energy, then tell similar drums apart by how they ring.
import { createFFT } from './fft.js';

const SIZE = 1024;
const HOP = 256;

export const KICK = 36, SNARE = 38, CLAP = 39, HAT = 42, OPEN_HAT = 46;
export const DRUM_NAMES = { [KICK]: 'Kick', [SNARE]: 'Snare', [CLAP]: 'Clap', [HAT]: 'Hi-hat', [OPEN_HAT]: 'Open hat' };

export const drumFrames = (samples) => Math.floor(samples / HOP);

const BANDS = {
  kick: { from: 35, to: 130, gap: 0.09 },
  snare: { from: 900, to: 4000, gap: 0.08 },
  hat: { from: 7000, to: 16000, gap: 0.05 },
};

/** Energy over time in each band, plus the snare's body (its drum tone), for frames [from, to). */
export function drumFeatures(audio, rate, from = 0, to = drumFrames(audio.length)) {
  const fft = createFFT(SIZE);
  const window = Float64Array.from({ length: SIZE }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / SIZE));
  const count = to - from;
  const ranges = { ...BANDS, body: { from: 150, to: 350 } };
  const out = Object.fromEntries(Object.keys(ranges).map((k) => [k, new Float32Array(count)]));
  const re = new Float64Array(SIZE);
  const im = new Float64Array(SIZE);
  for (let t = 0; t < count; t++) {
    const start = (from + t) * HOP - SIZE / 2;
    for (let i = 0; i < SIZE; i++) re[i] = (audio[start + i] ?? 0) * window[i];
    im.fill(0);
    fft.forward(re, im);
    for (const [name, band] of Object.entries(ranges)) {
      let sum = 0;
      const last = Math.min(SIZE / 2 - 1, Math.round((band.to * SIZE) / rate));
      for (let f = Math.max(1, Math.round((band.from * SIZE) / rate)); f <= last; f++) sum += re[f] * re[f] + im[f] * im[f];
      out[name][t] = Math.sqrt(sum) / SIZE;
    }
  }
  return out;
}

function percentile(values, p) {
  const sorted = Float32Array.from(values).sort();
  return sorted[Math.floor(p * (sorted.length - 1))];
}

function findHits(energy, gapFrames, sensitivity, minimum = 0.34) {
  const loud = percentile(energy, 0.98);
  if (loud < 1e-4) return [];
  const floor = loud * 0.01;
  const rise = new Float32Array(energy.length);
  const level = (t) => Math.log((energy[t] ?? 0) + floor);
  for (let t = 2; t < energy.length; t++) rise[t] = Math.max(0, level(t) - Math.min(level(t - 2), level(t - 1)));

  const need = 1.5 - sensitivity; // how sharply it must jump (log scale)
  const quietest = loud * Math.max(0.05, minimum - 0.24 * sensitivity);
  const hits = [];
  for (let t = 1; t < rise.length - 1; t++) {
    if (rise[t] < need || rise[t] < rise[t - 1] || rise[t] < rise[t + 1]) continue;
    let peak = 0;
    for (let k = t; k < Math.min(energy.length, t + 5); k++) peak = Math.max(peak, energy[k]);
    if (peak < quietest) continue;
    const previous = hits.at(-1);
    if (previous && t - previous.t < gapFrames) {
      if (rise[t] > previous.rise * 1.3) Object.assign(previous, { t, rise: rise[t], peak });
      continue;
    }
    hits.push({ t, rise: rise[t], peak });
  }
  return hits.map((h) => ({ ...h, velocity: Math.min(1, 0.35 + 0.65 * (h.peak / loud)) }));
}

/** @returns {{pitch:number,start:number,duration:number,velocity:number}[]} */
export function findDrums(energy, rate, { sensitivity = 0.5 } = {}) {
  const seconds = HOP / rate;
  const notes = [];
  const add = (hit, pitch) => notes.push({ pitch, start: hit.t * seconds, duration: 0.1, velocity: hit.velocity });
  const frames = (s) => Math.round(s / seconds);

  for (const hit of findHits(energy.kick, frames(BANDS.kick.gap), sensitivity)) add(hit, KICK);

  const snares = findHits(energy.snare, frames(BANDS.snare.gap), sensitivity, 0.55);
  for (const hit of snares) {
    // A snare has a drum tone underneath; a clap is noise alone.
    let body = 0, noise = 0;
    for (let k = hit.t; k < hit.t + 6; k++) { body += energy.body[k] ?? 0; noise += energy.snare[k] ?? 0; }
    add(hit, body > 0.6 * noise ? SNARE : CLAP);
  }

  for (const hit of findHits(energy.hat, frames(BANDS.hat.gap), sensitivity)) {
    // Snares and claps reach up here too: only a hat if the top end stands out.
    const snare = snares.find((s) => Math.abs(s.t - hit.t) <= 3);
    if (snare && energy.hat[hit.t + 1] < 0.5 * energy.snare[hit.t + 1]) continue;
    const later = Math.max(energy.hat[hit.t + frames(0.09)] ?? 0, energy.hat[hit.t + frames(0.1)] ?? 0);
    add(hit, later > 0.3 * hit.peak ? OPEN_HAT : HAT);
  }
  return notes.sort((a, b) => a.start - b.start || a.pitch - b.pitch);
}
