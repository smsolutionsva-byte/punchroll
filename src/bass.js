// Follows a bassline: one note at a time, low, and often re-struck on the same
// pitch (808s), which the general note model blurs into one long note.

const RATE = 5512.5; // plenty for bass, and fast
const HOP = 55; // about 10 ms
const WINDOW = 330;
const LOWEST = 27;
const HIGHEST = 330;

/** Fills `out` between two of its positions, or all of it. */
export function shrinkBass(audio, rate, out, from = 0, to) {
  const step = Math.round(rate / RATE);
  out ??= new Float32Array(Math.floor(audio.length / step));
  for (let i = from; i < (to ?? out.length); i++) {
    let sum = 0;
    for (let k = 0; k < 2 * step; k++) sum += audio[i * step + k - (step >> 1)] ?? 0;
    out[i] = sum / (2 * step);
  }
  return out;
}

/** YIN pitch detection: the shortest delay at which the wave repeats itself. */
function pitchAt(x, start) {
  const longest = Math.floor(RATE / LOWEST);
  const shortest = Math.floor(RATE / HIGHEST);
  if (start < 0 || start + WINDOW + longest >= x.length) return null;
  const d = new Float32Array(longest + 1);
  let running = 0;
  for (let lag = 1; lag <= longest; lag++) {
    let sum = 0;
    for (let i = start; i < start + WINDOW; i++) { const e = x[i] - x[i + lag]; sum += e * e; }
    running += sum;
    d[lag] = running > 0 ? (sum * lag) / running : 1;
  }
  let best = 0;
  for (let lag = shortest; lag < longest; lag++) {
    if (d[lag] < 0.2 && d[lag] <= d[lag + 1]) { best = lag; break; }
  }
  if (!best) return null;
  const bend = d[best - 1] + d[best + 1] - 2 * d[best];
  const exact = best + (bend > 0 ? (d[best - 1] - d[best + 1]) / (2 * bend) : 0);
  return 69 + 12 * Math.log2(RATE / exact / 440);
}

export const bassFrames = (shrunkLength) => Math.floor(shrunkLength / HOP);

/** Loudness and pitch over time for frames [from, to) of shrunken audio. */
export function bassFeatures(x, from = 0, to = bassFrames(x.length)) {
  const level = new Float32Array(to - from);
  const pitch = new Float32Array(to - from).fill(NaN);
  for (let t = from; t < to; t++) {
    let sum = 0;
    for (let i = t * HOP - HOP; i < t * HOP + 2 * HOP; i++) sum += (x[i] ?? 0) ** 2;
    level[t - from] = Math.sqrt(sum / (3 * HOP));
    if (level[t - from] > 2e-3) pitch[t - from] = pitchAt(x, t * HOP) ?? NaN;
  }
  return { level, pitch };
}

const median = (list) => [...list].sort((a, b) => a - b)[list.length >> 1];

/** @returns {{pitch:number,start:number,duration:number,velocity:number}[]} */
export function findBass({ level, pitch: pitches }, { sensitivity = 0.5, minDuration = 0.08 } = {}) {
  const count = level.length;
  const seconds = HOP / RATE;
  const loud = Float32Array.from(level).sort()[Math.floor(0.95 * (count - 1))] ?? 0;
  if (loud < 1e-3) return [];
  const quiet = loud * (0.3 - 0.3 * sensitivity + 0.03);

  // Cut the line into stretches: at silences, and wherever the level jumps back up.
  const stretches = [];
  let from = -1;
  for (let t = 0; t <= count; t++) {
    const on = t < count && level[t] > quiet;
    if (from < 0) { if (on) from = t; continue; }
    const before = Math.min(level[t - 2] ?? 0, level[t - 3] ?? 0, level[t - 4] ?? 0);
    const struck = on && t - from > 8 && level[t] > 1.6 * before && level[t] > 0.35 * loud;
    if (!on || struck) { stretches.push([from, t]); from = on ? t : -1; }
  }

  const notes = [];
  for (const [a, b] of stretches) {
    // Within a stretch, a lasting change of pitch starts a new note.
    let start = a, heard = [], next = [];
    const finish = (end) => {
      if (heard.length < 3 || (end - start) * seconds < minDuration) return;
      let peak = 0;
      for (let t = start; t < end; t++) peak = Math.max(peak, level[t]);
      notes.push({
        pitch: Math.round(median(heard)), start: start * seconds, duration: (end - start) * seconds,
        velocity: Math.min(1, 0.3 + 0.7 * (peak / loud)),
      });
    };
    for (let t = a; t < b; t++) {
      const pitch = pitches[t];
      if (Number.isNaN(pitch)) continue;
      if (heard.length < 3 || Math.abs(pitch - median(heard.slice(-15))) < 0.7) { heard.push(pitch); next = []; continue; }
      next.push([t, pitch]);
      if (next.length >= 6) {
        finish(next[0][0]);
        start = next[0][0];
        heard = next.map(([, p]) => p);
        next = [];
      }
    }
    finish(b);
  }
  return notes;
}
