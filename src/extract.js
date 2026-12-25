// Turns the Basic Pitch model's output into notes.
//
// Same algorithm as outputToNotesPoly in @spotify/basic-pitch (Apache-2.0),
// reworked to be fast on full songs: the original rescans every frame for each
// note it finds; this sorts the candidates once. test/extract.test.js checks
// that both give the same notes.

export const KEYS = 88;
export const LOWEST_MIDI = 21; // A0

const SAMPLE_RATE = 22050;
const FFT_HOP = 256;
export const WINDOW_SAMPLES = SAMPLE_RATE * 2 - FFT_HOP;
export const WINDOW_FRAMES = 172;
export const TRIM_FRAMES = 15; // dropped from each end of a window
export const HOP_SAMPLES = WINDOW_SAMPLES - 2 * TRIM_FRAMES * FFT_HOP;
export const FRAMES_PER_HOP = WINDOW_FRAMES - 2 * TRIM_FRAMES;

// Each hop advances slightly less audio than its frames suggest, so derive the
// frame length from the hop to stop long songs drifting.
export const SECONDS_PER_FRAME = HOP_SAMPLES / FRAMES_PER_HOP / SAMPLE_RATE;

const ENERGY_TOLERANCE = 11; // frames a note may dip below threshold and survive

/** Note starts don't depend on the thresholds, so find them once per song. */
export function findOnsetPeaks(frames, onsets) {
  const n = frames.length / KEYS;
  const diff = new Float32Array(frames.length);
  let onsetMax = 0;
  let diffMax = 0;
  for (let i = 0; i < frames.length; i++) {
    if (onsets[i] > onsetMax) onsetMax = onsets[i];
    if (i < 2 * KEYS) continue;
    const rise = Math.min(frames[i] - frames[i - KEYS], frames[i] - frames[i - 2 * KEYS]);
    if (rise > 0) {
      diff[i] = rise;
      if (rise > diffMax) diffMax = rise;
    }
  }
  const scale = diffMax > 0 ? onsetMax / diffMax : 0;
  for (let i = 0; i < diff.length; i++) diff[i] = Math.max(onsets[i], diff[i] * scale);

  const peaks = [];
  for (let row = 0; row < n; row++) {
    for (let key = 0; key < KEYS; key++) {
      const i = row * KEYS + key;
      const v = diff[i];
      if (row > 0 && v <= diff[i - KEYS]) continue;
      if (row < n - 1 && v <= diff[i + KEYS]) continue;
      if (v > 0) peaks.push({ row, key, strength: v });
    }
  }
  return peaks;
}

/** @returns {{pitch:number,start:number,duration:number,velocity:number}[]} sorted by start */
export function extractNotes(frames, peaks, { onsetThreshold = 0.5, frameThreshold = 0.3, minFrames = 11 } = {}) {
  const n = frames.length / KEYS;
  const energy = Float32Array.from(frames);
  const notes = [];

  const clear = (row, key) => {
    const i = row * KEYS + key;
    energy[i] = 0;
    if (key < KEYS - 1) energy[i + 1] = 0;
    if (key > 0) energy[i - 1] = 0;
  };
  const add = (from, to, key) => {
    let sum = 0;
    for (let row = from; row < to; row++) sum += frames[row * KEYS + key];
    notes.push({
      pitch: key + LOWEST_MIDI,
      start: from * SECONDS_PER_FRAME,
      duration: (to - from) * SECONDS_PER_FRAME,
      velocity: Math.min(1, sum / (to - from)),
    });
  };

  // 1. Notes with a clear attack, latest first.
  for (let p = peaks.length - 1; p >= 0; p--) {
    const { row: from, key, strength } = peaks[p];
    if (strength <= onsetThreshold || from >= n - 1) continue;
    let row = from + 1;
    let quiet = 0;
    while (row < n - 1 && quiet < ENERGY_TOLERANCE) {
      quiet = energy[row * KEYS + key] < frameThreshold ? quiet + 1 : 0;
      row++;
    }
    row -= quiet;
    if (row - from <= minFrames) continue;
    for (let r = from; r < row; r++) clear(r, key);
    add(from, row, key);
  }

  // 2. Whatever loud energy is left: notes that swelled in without an attack.
  const candidates = [];
  for (let i = 0; i < energy.length; i++) if (energy[i] > frameThreshold) candidates.push(i);
  candidates.sort((a, b) => frames[b] - frames[a] || a - b);

  for (const i of candidates) {
    if (energy[i] === 0) continue; // already part of another note
    const mid = Math.floor(i / KEYS);
    const key = i % KEYS;
    energy[i] = 0;

    let row = mid + 1;
    let quiet = 0;
    while (row < n - 1 && quiet < ENERGY_TOLERANCE) {
      quiet = energy[row * KEYS + key] < frameThreshold ? quiet + 1 : 0;
      clear(row, key);
      row++;
    }
    const to = row - 1 - quiet;

    row = mid - 1;
    quiet = 0;
    while (row > 0 && quiet < ENERGY_TOLERANCE) {
      quiet = energy[row * KEYS + key] < frameThreshold ? quiet + 1 : 0;
      clear(row, key);
      row--;
    }
    const from = row + 1 + quiet;
    if (to - from > minFrames) add(from, to, key);
  }

  return notes.sort((a, b) => a.start - b.start || a.pitch - b.pitch);
}

const RESTRIKE_GAP = 0.08; // seconds
const OVERTONES = [12, 19, 24]; // semitones: octave, octave + fifth, two octaves

/**
 * Removes the model's two common mistakes, which the reference code leaves in:
 * held notes chopped into repeats, and faint echoes an octave away from a
 * louder note. Both show up as notes with a weak attack.
 */
export function cleanNotes(notes, onsets, { onsetThreshold = 0.5 } = {}) {
  const attack = (note) => {
    const row = Math.round(note.start / SECONDS_PER_FRAME);
    let strongest = 0;
    for (let r = Math.max(0, row - 2); r <= row + 2; r++) {
      strongest = Math.max(strongest, onsets[r * KEYS + note.pitch - LOWEST_MIDI] ?? 0);
    }
    return strongest;
  };

  // Join a note onto the one before it unless the key was clearly struck again.
  const restrike = onsetThreshold + 0.36 * (1 - onsetThreshold);
  const joined = [];
  const lastOnKey = new Map();
  for (const note of notes) {
    const previous = lastOnKey.get(note.pitch);
    const gap = previous && note.start - (previous.start + previous.duration);
    if (previous && gap < RESTRIKE_GAP && attack(note) < restrike) {
      previous.duration = Math.max(previous.duration, note.start + note.duration - previous.start);
      previous.velocity = Math.max(previous.velocity, note.velocity);
    } else {
      const copy = { ...note };
      joined.push(copy);
      lastOnKey.set(note.pitch, copy);
    }
  }

  const byPitch = new Map();
  for (const note of joined) {
    if (!byPitch.has(note.pitch)) byPitch.set(note.pitch, []);
    byPitch.get(note.pitch).push(note);
  }
  return joined.filter((note) => {
    if (attack(note) >= onsetThreshold) return true;
    return !OVERTONES.some((interval) => [note.pitch - interval, note.pitch + interval].some((pitch) =>
      byPitch.get(pitch)?.some((parent) =>
        parent.start < note.start + 0.1
        && parent.start + parent.duration > note.start + 0.03
        && note.velocity < 0.8 * parent.velocity)));
  });
}

/**
 * Some sounds are two tones at once: an 808 cowbell rings a fifth above itself
 * on every hit. If most notes in a part have the same shadow, it is the sound's
 * character and not a second note, so keep only the lower one.
 */
export function removeShadows(notes) {
  let kept = notes;
  for (const interval of [7, 12, 19, 24]) {
    const starts = new Map();
    for (const n of kept) {
      if (!starts.has(n.pitch)) starts.set(n.pitch, []);
      starts.get(n.pitch).push(n);
    }
    const shadows = new Set();
    for (const n of kept) {
      if (shadows.has(n)) continue;
      const shadow = starts.get(n.pitch + interval)?.find((m) => Math.abs(m.start - n.start) < 0.05);
      if (shadow) shadows.add(shadow);
    }
    const short = kept.filter((n) => n.duration < 0.6).length > 0.7 * kept.length;
    if (kept.length >= 8 && short && shadows.size > 0.6 * (kept.length - shadows.size)) {
      kept = kept.filter((n) => !shadows.has(n));
    }
  }
  return kept;
}
