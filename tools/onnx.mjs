// Just enough of an ONNX reader to pull a graph's nodes and weights out.
import fs from 'node:fs';

function* fields(b, at, end) {
  const varint = () => {
    let value = 0n, shift = 0n;
    for (;;) {
      const byte = b[at++];
      value |= BigInt(byte & 127) << shift;
      if (byte < 128) return Number(BigInt.asIntN(64, value));
      shift += 7n;
    }
  };
  while (at < end) {
    const tag = varint();
    const id = tag >> 3, wire = tag & 7;
    if (wire === 0) yield { id, value: varint() };
    else {
      const size = wire === 2 ? varint() : wire === 5 ? 4 : 8;
      yield { id, from: at, to: at + size };
      at += size;
    }
  }
}

function halfToFloat(h) {
  const sign = h & 0x8000 ? -1 : 1, exponent = (h >> 10) & 31, fraction = h & 1023;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

/** @returns {{ nodes: object[], tensors: Map<string, {dims: number[], type: number, data: ArrayLike<number>}> }} */
export function readOnnx(path) {
  const b = fs.readFileSync(path);
  const text = (f) => b.toString('utf8', f.from, f.to);
  const all = (f) => [...fields(b, f.from, f.to)];
  const ints = (list, id) => list.filter((f) => f.id === id).flatMap((f) => {
    if (f.value !== undefined) return [f.value];
    const out = [];
    let at = f.from;
    while (at < f.to) {
      let value = 0n, shift = 0n, byte;
      do { byte = b[at++]; value |= BigInt(byte & 127) << shift; shift += 7n; } while (byte > 127);
      out.push(Number(BigInt.asIntN(64, value)));
    }
    return out;
  });
  const graph = all([...fields(b, 0, b.length)].find((f) => f.id === 7));

  const tensors = new Map();
  for (const f of graph.filter((g) => g.id === 5)) {
    const t = all(f);
    const type = t.find((x) => x.id === 2).value;
    const raw = t.find((x) => x.id === 9);
    let data;
    if (raw) {
      const bytes = b.buffer.slice(b.byteOffset + raw.from, b.byteOffset + raw.to);
      if (type === 1) data = new Float32Array(bytes);
      else if (type === 3) data = new Int8Array(bytes);
      else if (type === 7) data = Array.from(new BigInt64Array(bytes), Number);
      else if (type === 10) data = Float32Array.from(new Uint16Array(bytes), halfToFloat);
    } else data = ints(t, 7);
    tensors.set(text(t.find((x) => x.id === 8)), { dims: ints(t, 1), type, data });
  }

  const nodes = graph.filter((g) => g.id === 1).map((f) => {
    const n = all(f);
    const attributes = {};
    for (const a of n.filter((x) => x.id === 5).map(all)) {
      const list = ints(a, 8);
      attributes[text(a.find((x) => x.id === 1))] = list.length ? list : a.find((x) => x.id === 3)?.value;
    }
    return {
      op: text(n.find((x) => x.id === 4)),
      inputs: n.filter((x) => x.id === 1).map(text),
      output: text(n.find((x) => x.id === 2)),
      attributes,
    };
  });
  return { nodes, tensors };
}
