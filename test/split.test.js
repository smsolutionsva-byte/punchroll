import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createHash } from 'node:crypto';
import { splitAudio, STEMS } from '../src/split/segments.js';
import { CpuEngine } from '../src/split/cpu.js';
import { addsUp } from '../src/split/separator.js';
import { describeNet } from '../src/split/net.js';
import { readWeights, weightsFor } from '../src/split/weights.js';

const read = (path) => { const b = fs.readFileSync(new URL(path, import.meta.url)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const noise = (seed = 1) => () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32 - 0.5;

test('segments join up without gaps, clicks or level changes', async () => {
  const n = 44100 * 24; // three segments
  const next = noise();
  const left = new Float32Array(n), right = new Float32Array(n);
  for (let i = 0; i < n; i++) { left[i] = 0.4 * Math.sin(i * 0.05) + 0.1 * next(); right[i] = 0.3 * Math.sin(i * 0.011) + 0.1 * next(); }
  let reached = 0, worst = 0;
  // A stand-in model: everything goes to "bass", nothing to the rest.
  const separate = async (l, r) => STEMS.map((s) => (s === 'bass' ? [l.slice(), r.slice()] : [new Float32Array(l.length), new Float32Array(l.length)]));
  await splitAudio([left, right], separate, ({ start, end, stems }) => {
    assert.equal(start, reached, 'pieces follow on without gaps');
    reached = end;
    for (let i = start; i < end; i++) {
      worst = Math.max(worst, Math.abs(stems.bass[0][i - start] - left[i]), Math.abs(stems.bass[1][i - start] - right[i]), Math.abs(stems.drums[0][i - start]));
    }
  });
  assert.equal(reached, n);
  assert.ok(worst < 0.01, `off by ${worst}`); // the song's own average is taken out, never put back
});

for (const build of ['engine', 'engine-fma']) {
  test(`${build}: audio survives the trip to spectrograms and back`, async () => {
    const engine = await CpuEngine.start({ records: [], bytes: read(`../src/split/${build}.wasm`), size: 1, audioOnly: true });
    const next = noise(7);
    const n = 485100;
    const left = Float32Array.from({ length: n }, next), right = Float32Array.from({ length: n }, next);
    const spectrum = engine.listen(left, right);
    const { stems } = engine;
    stems.fill(0);
    for (let i = 0; i < spectrum.length / 4; i++) stems.set(spectrum.subarray(4 * i, 4 * i + 4), 16 * i + 4); // into "bass"
    const [drums, bass] = engine.play(n);
    let worst = 0;
    for (let i = 0; i < n; i++) worst = Math.max(worst, Math.abs(bass[0][i] - left[i]), Math.abs(bass[1][i] - right[i]), Math.abs(drums[0][i]));
    assert.ok(worst < 1e-5, `off by ${worst}`);
  });
}

test('the weights are whole and fit the network', () => {
  const file = read('../public/model/scnet/scnet.bin');
  assert.equal(createHash('sha256').update(new Uint8Array(file)).digest('hex'), '364dbbb249198154221c852700ec759cd64dd1f5723e91a67231da6b22cbca61');
  const records = readWeights(file);
  const { layers } = describeNet();
  const used = weightsFor(layers, records);
  assert.equal(used.flat().length, records.length);
  layers.forEach((l, i) => {
    if (l.type !== 'conv') return;
    assert.equal(used[i][0].k, l.from * l.tapsF * l.tapsT);
    assert.equal(used[i][0].n, l.to);
  });
});

test('a wrong answer from the graphics card is caught', () => {
  const next = noise(3);
  const mix = Float32Array.from({ length: 44100 }, next);
  const split = (scale) => [0.4, 0.3, 0.2, 0.1].map((part) => [mix.map((v) => v * part * scale)]);
  assert.ok(addsUp(mix, split(1)));
  assert.ok(addsUp(mix, split(0.9)));
  assert.ok(!addsUp(mix, split(0)));
  assert.ok(!addsUp(mix, split(3)));
  assert.ok(!addsUp(mix, split(NaN)));
  assert.ok(addsUp(new Float32Array(44100), split(0).map(() => [new Float32Array(44100)])), 'silence is fine');
});
