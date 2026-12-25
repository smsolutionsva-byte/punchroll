// Repacks the published SCNet weights (scnet.int8.onnx) for the engines in
// src/split. Same weights, laid out as inputs x outputs, in the order they're used.
// The two fixed Fourier matrices are left out: src/split/net.js works them out.
//   node tools/pack-model.mjs tools/scnet.int8.onnx public/model/scnet/scnet.bin
import fs from 'node:fs';
import { readOnnx } from './onnx.mjs';

const [, , source, target] = process.argv;
const { nodes, tensors } = readOnnx(source);

// Weights are stored as small integers with one scale per output channel.
const weights = new Map([...tensors].map(([name, t]) => [name, { ...t, scale: null }]));
for (const { op, inputs, output } of nodes) {
  if (op === 'Cast' && weights.has(inputs[0])) weights.set(output, weights.get(inputs[0]));
  const [w, by] = inputs.map((name) => weights.get(name));
  if (op === 'Mul' && w?.type === 3 && by) weights.set(output, { ...w, scale: by.data });
}

const chunks = [];
let size = 0;
function store(array) {
  const at = size;
  const bytes = Buffer.from(array.buffer, array.byteOffset, array.byteLength);
  const padding = Buffer.alloc((4 - (bytes.length % 4)) % 4);
  chunks.push(bytes, padding);
  size += bytes.length + padding.length;
  return at;
}

const records = [];
/** @param from maps (input, output) to an index into the original weights */
function dense(kind, k, n, w, from, bias) {
  const packed = new w.data.constructor(k * n);
  for (let i = 0; i < k; i++) for (let j = 0; j < n; j++) packed[i * n + j] = w.data[from(i, j)];
  const type = w.data.constructor.name.replace('Array', '');
  records.push({ kind, k, n, type, at: store(packed), scale: w.scale && store(Float32Array.from(w.scale)), bias: store(Float32Array.from(bias)) });
}

for (let i = 0; i < nodes.length; i++) {
  const { op, inputs, output, attributes } = nodes[i];
  const w = weights.get(inputs[1]);
  if (op === 'Conv') {
    const bias = tensors.get(inputs[2]).data;
    const [out, into, ...kernel] = w.dims;
    if (attributes.group > 1) {
      dense('depth', kernel[0], out, w, (tap, c) => c * kernel[0] + tap, bias);
    } else if (nodes[i - 1].op === 'Tile') {
      // The input is the same channels twice over, so the two halves of the
      // kernel can be added up front: half the work, same answer.
      const half = into / 2, area = kernel[0] * kernel[1];
      const wide = w.type === 3 ? Int16Array : Float32Array;
      const data = new wide(out * half * area);
      for (let o = 0; o < out; o++) for (let c = 0; c < half; c++) for (let p = 0; p < area; p++) {
        data[(o * half + c) * area + p] = w.data[(o * into + c) * area + p] + w.data[(o * into + c + half) * area + p];
      }
      dense('conv', half * area, out, { ...w, data }, (at, o) => (o * half + (at % half)) * area + Math.floor(at / half), bias);
    } else {
      const area = kernel.reduce((a, b) => a * b);
      dense('conv', into * area, out, w, (at, o) => (o * into + (at % into)) * area + Math.floor(at / into), bias);
    }
  } else if (op === 'ConvTranspose') {
    const [into, out, taps] = w.dims;
    dense('conv', into * taps, out, w, (at, o) => ((at % into) * out + o) * taps + Math.floor(at / into), tensors.get(inputs[2]).data);
  } else if (op === 'LSTM') {
    const r = weights.get(inputs[2]), b = tensors.get(inputs[3]).data;
    const [, gates, into] = w.dims, hidden = gates / 4;
    for (const direction of [0, 1]) {
      const bias = Array.from({ length: gates }, (_, g) => b[direction * 2 * gates + g] + b[direction * 2 * gates + gates + g]);
      for (const [part, width] of [[w, into], [r, hidden]]) {
        const scale = part.scale.slice(direction * gates, (direction + 1) * gates);
        dense('lstm', width, gates, { ...part, scale }, (k, g) => (direction * gates + g) * width + k, part === w ? bias : []);
      }
    }
  } else if (op === 'MatMul' && nodes[i + 1].op === 'Add' && tensors.has(nodes[i + 1].inputs[0])) {
    dense('linear', ...w.dims, w, (k, n) => k * w.dims[1] + n, tensors.get(nodes[i + 1].inputs[0]).data);
  } else if (op === 'Mul' && tensors.has(inputs[1]) && nodes[i + 1].op === 'Add' && nodes[i + 1].inputs[0] === output && tensors.has(nodes[i + 1].inputs[1])) {
    const scale = tensors.get(inputs[1]).data, shift = tensors.get(nodes[i + 1].inputs[1]).data;
    records.push({ kind: 'norm', n: scale.length, at: store(scale), bias: store(shift) });
  }
}

const header = Buffer.from(JSON.stringify(records));
const lead = Buffer.alloc(4);
const gap = Buffer.alloc((4 - (header.length % 4)) % 4, ' ');
lead.writeUInt32LE(header.length + gap.length);
fs.writeFileSync(target, Buffer.concat([lead, header, gap, ...chunks]));
const kinds = {};
for (const r of records) kinds[r.kind] = (kinds[r.kind] ?? 0) + 1;
console.log(`${target}: ${(fs.statSync(target).size / 1e6).toFixed(1)} MB`, kinds);
