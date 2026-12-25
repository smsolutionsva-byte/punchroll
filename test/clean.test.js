import test from 'node:test';
import assert from 'node:assert/strict';
import { cleanNotes, KEYS, LOWEST_MIDI, SECONDS_PER_FRAME } from '../src/extract.js';

/** Notes given as [pitch, start, duration, velocity, attack strength]. */
function clean(list) {
  const onsets = new Float32Array(400 * KEYS);
  const notes = list.map(([pitch, start, duration, velocity, attack]) => {
    onsets[Math.round(start / SECONDS_PER_FRAME) * KEYS + pitch - LOWEST_MIDI] = attack;
    return { pitch, start, duration, velocity };
  });
  return cleanNotes(notes, onsets).map((n) => [n.pitch, n.start, Number(n.duration.toFixed(3))]);
}

test('joins a held note that was chopped in two', () => {
  assert.deepEqual(clean([[60, 0, 0.5, 0.6, 0.9], [60, 0.5, 0.5, 0.5, 0.55]]), [[60, 0, 1]]);
});
test('keeps a key that was really struck again', () => {
  assert.equal(clean([[60, 0, 0.5, 0.6, 0.9], [60, 0.5, 0.5, 0.6, 0.9]]).length, 2);
});
test('keeps a soft repeat after a silence', () => {
  assert.equal(clean([[60, 0, 0.5, 0.6, 0.9], [60, 1, 0.5, 0.6, 0.55]]).length, 2);
});
test('drops a faint echo an octave up, keeps an octave that was played', () => {
  assert.deepEqual(clean([[60, 0, 1, 0.8, 0.9], [72, 0, 0.8, 0.4, 0.2]]), [[60, 0, 1]]);
  assert.equal(clean([[60, 0, 1, 0.8, 0.9], [72, 0, 0.8, 0.5, 0.8]]).length, 2);
});
