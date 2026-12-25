// Reads the weight file made by tools/pack-model.mjs.
const KINDS = { Int8: Int8Array, Int16: Int16Array, Float32: Float32Array };

/** @returns one record per set of weights; `data` is inputs x outputs */
export function readWeights(buffer) {
  const headerSize = new DataView(buffer).getUint32(0, true);
  const records = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headerSize)));
  const base = 4 + headerSize;
  const floats = (at, n) => new Float32Array(buffer, base + at, n);
  return records.map(({ kind, k, n, type, at, scale, bias }) => {
    if (kind === 'norm') return { kind, n, scale: floats(at, n), shift: floats(bias, n) };
    const raw = new KINDS[type](buffer, base + at, k * n);
    const by = scale === null ? null : floats(scale, n);
    const data = new Float32Array(k * n);
    for (let i = 0, p = 0; i < k; i++) for (let j = 0; j < n; j++, p++) data[p] = by ? raw[p] * by[j] : raw[p];
    return { kind, k, n, data, bias: floats(bias, n) };
  });
}

/** Weights one layer uses, taken from the running list. An LSTM uses a norm and four more. */
export function weightsFor(layers, records) {
  let next = 0;
  return layers.map((layer) => (layer.weights ?? []).map(() => records[next++]));
}
