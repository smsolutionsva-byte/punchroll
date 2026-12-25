import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { extractNotes, findOnsetPeaks, KEYS, SECONDS_PER_FRAME } from '../src/extract.js';

const { outputToNotesPoly } = createRequire(import.meta.url)('@spotify/basic-pitch/cjs/toMidi.js');

function rng(seed) {
  return () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
}

// Fake model output: noisy floor, decaying notes (some without an attack).
function fakeSong(seed, n) {
  const rand = rng(seed);
  const frames = new Float32Array(n * KEYS);
  const onsets = new Float32Array(n * KEYS);
  for (let i = 0; i < frames.length; i++) { frames[i] = rand() * 0.15; onsets[i] = rand() * 0.1; }
  for (let k = 0; k < n / 4; k++) {
    const key = Math.floor(rand() * KEYS), at = Math.floor(rand() * n), len = 3 + Math.floor(rand() * 60);
    const loud = 0.25 + rand() * 0.7;
    if (rand() < 0.7) onsets[at * KEYS + key] = 0.3 + rand() * 0.7;
    for (let r = at; r < Math.min(n, at + len); r++) {
      frames[r * KEYS + key] = Math.max(frames[r * KEYS + key], loud * (1 - (0.5 * (r - at)) / len) + rand() * 0.03);
    }
  }
  return { frames, onsets };
}
const rows = (flat) => Array.from({ length: flat.length / KEYS }, (_, r) => Array.from(flat.subarray(r * KEYS, (r + 1) * KEYS)));

test('finds the same notes as Spotify\'s reference implementation', () => {
  for (const [seed, onset, frame, min] of [[1, 0.5, 0.3, 5], [2, 0.5, 0.3, 11], [3, 0.3, 0.2, 5], [4, 0.7, 0.45, 8], [5, 0.9, 0.3, 5]]) {
    const { frames, onsets } = fakeSong(seed, 600);
    const expected = outputToNotesPoly(rows(frames), rows(onsets), onset, frame, min)
      .map((n) => `${n.pitchMidi}@${n.startFrame}+${n.durationFrames}`).sort();
    const actual = extractNotes(frames, findOnsetPeaks(frames, onsets), { onsetThreshold: onset, frameThreshold: frame, minFrames: min })
      .map((n) => `${n.pitch}@${Math.round(n.start / SECONDS_PER_FRAME)}+${Math.round(n.duration / SECONDS_PER_FRAME)}`).sort();
    assert.ok(expected.length > 20, 'fixture should contain notes');
    assert.deepEqual(actual, expected, `seed ${seed}`);
  }
});

test('handles silence', () => {
  const empty = new Float32Array(100 * KEYS);
  assert.deepEqual(extractNotes(empty, findOnsetPeaks(empty, empty)), []);
});

test('a five-minute song extracts quickly', () => {
  const { frames, onsets } = fakeSong(9, 26000);
  const t = performance.now();
  const notes = extractNotes(frames, findOnsetPeaks(frames, onsets));
  const ms = performance.now() - t;
  assert.ok(notes.length > 1000);
  assert.ok(ms < 3000, `took ${ms} ms`);
});
