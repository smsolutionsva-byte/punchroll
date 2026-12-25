import test from 'node:test';
import assert from 'node:assert/strict';
import { bassFeatures, findBass, shrinkBass } from '../src/bass.js';
import { CLAP, drumFeatures, findDrums, HAT, KICK } from '../src/drums.js';
import { removeShadows } from '../src/extract.js';
import { KITS, PITCHED } from '../src/synths.js';
import { findTempo } from '../src/tempo.js';

const RATE = 44100;
const at = (list, sound, seconds) => {
  const audio = new Float32Array(seconds * RATE);
  for (const [t, ...args] of list) sound(...args).forEach((v, i) => { const k = Math.round(t * RATE) + i; if (k < audio.length) audio[k] += v * 0.4; });
  return audio;
};

test('tells kick, clap and hi-hat apart', () => {
  const kit = KITS.kit808;
  const hits = [[0.5, KICK], [0.75, HAT], [1, CLAP], [1.25, HAT], [1.5, KICK], [1.75, HAT], [2, CLAP], [2.25, HAT]];
  const found = findDrums(drumFeatures(at(hits, (p) => kit[p](), 3), RATE), RATE);
  assert.deepEqual(found.map((n) => [Math.round(n.start * 20) / 20, n.pitch]), hits);
});

test('hears a repeated 808 as separate hits on the right pitch', () => {
  const line = [[0.2, 36], [0.7, 36], [1.2, 32], [1.7, 34]];
  const cut = (pitch) => PITCHED.bass808(pitch).slice(0, 0.42 * RATE);
  const found = findBass(bassFeatures(shrinkBass(at(line, cut, 3), RATE)));
  assert.deepEqual(found.map((n) => n.pitch), line.map(([, p]) => p));
  found.forEach((n, i) => assert.ok(Math.abs(n.start - line[i][0]) < 0.04));
});

test('finds the tempo, and admits when there is none', () => {
  const beat = (bpm) => Array.from({ length: 200 }, (_, i) => ({ start: 0.3 + (i * 60) / bpm / 4, velocity: i % 4 ? 0.5 : 1 }));
  assert.equal(findTempo(beat(130)), 130);
  assert.equal(findTempo(beat(92.5)), 92.5);
  let seed = 1;
  const loose = beat(130).map((n) => ({ ...n, start: n.start + ((seed = (seed * 16807) % 2147483647) / 2147483647) * 0.5 }));
  assert.equal(findTempo(loose.sort((a, b) => a.start - b.start)), null);
});

test('drops a cowbell\'s built-in fifth but keeps a melody with a few fifths', () => {
  const hit = (pitch, i) => ({ pitch, start: i * 0.3, duration: 0.2, velocity: 0.6 });
  const tune = [72, 72, 75, 74, 72, 70, 67, 72, 75, 79].map(hit);
  const bell = [...tune, ...tune.map((n) => ({ ...n, pitch: n.pitch + 7 }))].sort((a, b) => a.start - b.start || a.pitch - b.pitch);
  assert.equal(removeShadows(bell).length, tune.length);
  assert.equal(removeShadows([...tune, hit(79, 0), hit(79, 1)]).length, tune.length + 2);
});
