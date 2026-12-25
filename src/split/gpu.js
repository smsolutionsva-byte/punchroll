// Runs the splitting network on the graphics card, through WebGPU. Same layers,
// weights and 32-bit precision as cpu.js, so the answers match.
import { describeNet, HALF, lifetimes, TIMES, waveTables } from './net.js';
import { weightsFor } from './weights.js';


const R = 4; // positions one shader invocation works on, sharing each weight it loads

export class GpuEngine {
  static async start({ records, slices = 4 }) {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter || adapter.info?.isFallbackAdapter) throw new Error('No graphics card to use');
    const net = describeNet();
    const biggest = 4 * Math.max(...Object.values(net.tensors).map(([a, b, c]) => a * b * c));
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: Math.max(biggest, 128 << 20),
        maxBufferSize: Math.max(biggest, 256 << 20),
      },
      requiredFeatures: adapter.features.has('timestamp-query') ? ['timestamp-query'] : [],
    });
    const engine = new GpuEngine();
    Object.assign(engine, { device, name: `GPU ${adapter.info?.vendor ?? ''} ${adapter.info?.architecture ?? ''}`.trim() });
    device.lost.then(({ message }) => { engine.lost = message || 'The graphics card stopped responding'; });
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');
    engine.tensors = placeTensors(device, net);
    engine.passes = await Promise.all(lower(device, net, records, engine.tensors, { slices }));
    const size = 4 * net.tensors.stems.reduce((a, b) => a * b);
    engine.landing = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    for (let i = 0; i < 2; i++) {
      const error = await device.popErrorScope();
      if (error) throw new Error(error.message);
    }
    return engine;
  }

  /** Spectrogram in, stems' spectrograms copied to `out`. */
  async run(spectrum, out) {
    const { device, landing } = this;
    device.queue.writeBuffer(this.tensors.spectrum, 0, spectrum);
    // Several small batches of work rather than one long one, so the rest of
    // the computer's screen keeps moving on slower graphics chips.
    let encoder = device.createCommandEncoder();
    let load = 0;
    for (const { pipeline, bind, count, weight } of this.passes) {
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bind);
      pass.dispatchWorkgroups(...count);
      pass.end();
      load += weight;
      if (load >= 1) { device.queue.submit([encoder.finish()]); encoder = device.createCommandEncoder(); load = 0; }
    }
    encoder.copyBufferToBuffer(this.tensors.stems, 0, landing, 0, landing.size);
    device.queue.submit([encoder.finish()]);
    await landing.mapAsync(GPUMapMode.READ);
    if (this.lost) throw new Error(this.lost);
    out.set(new Float32Array(landing.getMappedRange()));
    landing.unmap();
  }

  stop() { this.device.destroy(); }
}

/** One buffer per tensor, except that tensors never needed together share one. */
function placeTensors(device, net) {
  const floats = ([a, b, c]) => a * b * c;
  const list = lifetimes(net).sort((a, b) => floats(net.tensors[b.name]) - floats(net.tensors[a.name]));
  const buffers = [], at = {};
  for (const { name, first, last } of list) {
    let home = buffers.find(({ users }) => users.every((u) => u.last < first || u.first > last));
    if (!home) {
      home = { users: [], buffer: device.createBuffer({ size: 4 * floats(net.tensors[name]), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }) };
      buffers.push(home);
    }
    home.users.push({ first, last });
    at[name] = home.buffer;
  }
  return at;
}

function lower(device, { tensors, layers }, records, at, { slices }) {
  const pipelines = new Map();
  const passes = [];
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  const put = (...arrays) => {
    const buffer = device.createBuffer({ size: arrays.reduce((n, a) => n + a.byteLength, 0), usage });
    let offset = 0;
    for (const a of arrays) { device.queue.writeBuffer(buffer, offset, a); offset += a.byteLength; }
    return buffer;
  };
  const blank = (floats) => device.createBuffer({ size: 4 * floats, usage });

  /** @param buffers in binding order: { name: buffer }. A leading $ marks one that's written to */
  function pass(label, code, buffers, settings, count, weight = 0) {
    const names = Object.keys(buffers);
    const header = names.map((name, i) => {
      const plain = name.replace('$', '');
      return `@group(0) @binding(${i}) var<storage, ${name.startsWith('$') ? 'read_write' : 'read'}> ${plain}: array<${plain === 'stats' ? 'vec2f' : 'vec4f'}>;`;
    }).join('\n');
    const keys = Object.keys(settings);
    const source = `${header}
      ${keys.length ? `struct Settings { ${keys.map((k) => `${k}: i32,`).join(' ')} }
      @group(0) @binding(${names.length}) var<uniform> s: Settings;` : ''}
      ${code}`;
    if (!pipelines.has(source)) {
      pipelines.set(source, device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: source }), entryPoint: 'main' } }));
    }
    const bound = Object.values(buffers);
    if (keys.length) {
      const uniform = device.createBuffer({ size: Math.ceil(keys.length / 4) * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(uniform, 0, Int32Array.from(Object.values(settings)));
      bound.push(uniform);
    }
    passes.push(pipelines.get(source).then((pipeline) => ({
      pipeline, label, count, weight,
      bind: device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: bound.map((buffer, binding) => ({ binding, resource: { buffer } })),
      }),
    })));
  }

  const table = waveTables();
  const waves = new Float32Array(2 * HALF * HALF);
  for (let i = 0; i < HALF * HALF; i++) { waves[2 * i] = table.cos[i]; waves[2 * i + 1] = table.sin[i]; }
  const waveBuffer = put(waves, new Float32Array(2));
  const widest = 616 * TIMES * 16;
  const slim = blank(widest), smooth = blank(widest), stats = blank(2 * 2049), state = blank(2 * TIMES * 2 * 256);

  const measure = (x, row, rows, times, channels, together) => {
    pass('sums', shaders.sums(times, channels), { x, $stats: stats }, { row }, [rows]);
    pass('spread', shaders.spread(), { $stats: stats }, { rows, together: +together }, [Math.ceil(rows / 64)]);
  };

  const used = weightsFor(layers, records);
  layers.forEach((l, i) => {
    const [rows, times, channels] = tensors[l.x];
    const x = at[l.x], y = at[l.y], w = used[i];
    if (l.type === 'conv') {
      const { rowIn, rowsIn, rowOut, stride, pad } = l;
      const keep = l.gated ? l.to / 2 : l.to;
      const size = l.rowsOut * times * keep * l.from * l.tapsF * l.tapsT * (l.gated ? 2 : 1);
      pass(`conv ${l.from}>${l.to} ${l.tapsF}x${l.tapsT}`, shaders.dense({ from: l.from, to: l.to, tapsF: l.tapsF, tapsT: l.tapsT, up: l.up, gated: l.gated, times }),
        { x, $y: y, w: put(w[0].data), bias: put(w[0].bias) }, { rowIn, rowsIn, rowOut, rowsOut: l.rowsOut, stride, pad },
        spreadOut(keep, times, l.rowsOut), size / 4e9);
    } else if (l.type === 'block') {
      const [n1, mix, dw, n2, out] = w;
      const { row, rows: count, channels: c, hidden } = l;
      const flat = { rowIn: 0, rowsIn: count, rowOut: 0, rowsOut: count, stride: 1, pad: 0 };
      measure(x, row, count, times, c, false);
      pass('block mix', shaders.dense({ from: c, to: 2 * hidden, tapsF: 1, tapsT: 3, gated: true, norm: 'plain', times }),
        { x, $y: slim, w: put(mix.data), bias: put(mix.bias), stats, scale: put(n1.scale, n1.shift) }, { ...flat, rowIn: row }, spreadOut(hidden, times, count));
      pass('depth', shaders.depth(hidden, times), { x: slim, $y: smooth, w: put(dw.data, dw.bias) }, {}, [Math.ceil(hidden / 4 / 4), Math.ceil(times / 16), count]);
      measure(smooth, 0, count, times, hidden, false);
      pass('block out', shaders.dense({ from: hidden, to: c, tapsF: 1, tapsT: 1, norm: 'swish', onto: true, times }),
        { x: smooth, $y: x, w: put(out.data), bias: put(out.bias), stats, scale: put(n2.scale, n2.shift) }, { ...flat, rowOut: row }, spreadOut(c, times, count));
    } else if (l.type === 'gelu') {
      pass('gelu', shaders.gelu(), { $x: x }, { line: (times * channels) / 4 }, [Math.ceil((times * channels) / 4 / 64), rows], 0.05);
    } else if (l.type === 'add') {
      pass('add', shaders.add(), { $x: x, y }, { line: (times * channels) / 4 }, [Math.ceil((times * channels) / 4 / 64), rows]);
    } else if (l.type === 'lstm') {
      const [norm, ...gates] = w;
      measure(x, 0, rows, times, channels, true);
      const [length, sequences] = l.alongTime ? [times, rows] : [rows, times];
      const buffers = {
        x, $y: y, w: put(...gates.map((g) => g.data)), bias: put(gates[0].bias, gates[2].bias), stats, scale: put(norm.scale, norm.shift), $state: state,
      };
      const code = shaders.lstm({ c: channels, length, sequences, alongTime: l.alongTime });
      const each = Math.ceil(length / slices);
      for (let from = 0; from < length; from += each) {
        pass(`lstm ${channels} along ${l.alongTime ? 'time' : 'frequency'}`, code, buffers, { start: from, stop: Math.min(length, from + each) },
          [Math.ceil(sequences / R), 2], (each * sequences * channels * channels * 16) / 4e9);
      }
    } else if (l.type === 'linear') {
      const c = tensors[l.y][2];
      pass('linear', shaders.dense({ from: channels, to: c, tapsF: 1, tapsT: 1, onto: true, times }),
        { x, $y: y, w: put(w[0].data), bias: put(w[0].bias) }, { rowIn: 0, rowsIn: rows, rowOut: 0, rowsOut: rows, stride: 1, pad: 0 },
        spreadOut(c, times, rows), (rows * times * c * channels) / 4e9);
    } else if (l.type === 'toWaves') {
      pass('toWaves', shaders.toWaves(channels), { x, $y: y, w: waveBuffer }, {}, [channels / 4 / 8, Math.ceil(HALF / 8), rows], 0.2);
    } else if (l.type === 'fromWaves') {
      pass('fromWaves', shaders.fromWaves(channels / 2), { x, $y: y, w: waveBuffer }, {}, [channels / 8 / 8, Math.ceil(HALF / 8), rows], 0.2);
    }
  });
  return passes;
}

const spreadOut = (channels, times, rows) => [Math.ceil(channels / 4 / 4), Math.ceil(times / R / 16), rows];

const loop = (n, body) => Array.from({ length: n }, (_, i) => body(i)).join('\n');

const WAVE = `fn wave(i: u32, t: u32) -> vec2f {
      let n = i * ${HALF}u + t; let v = w[n / 2u]; return select(v.zw, v.xy, n % 2u == 0u);
    }`;

const shaders = {
  /** Mean and mean square of each row. */
  sums: (times, channels) => `
    const N = ${(times * channels) / 4}u;
    var<workgroup> parts: array<vec2f, 64>;
    @compute @workgroup_size(64) fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) i: u32) {
      let base = (u32(s.row) + id.x) * N;
      var sum = vec4f(); var squares = vec4f();
      for (var n = i; n < N; n += 64u) { let v = x[base + n]; sum += v; squares += v * v; }
      parts[i] = vec2f(dot(sum, vec4f(1)), dot(squares, vec4f(1)));
      workgroupBarrier();
      if (i == 0u) {
        var total = vec2f();
        for (var n = 0; n < 64; n++) { total += parts[n]; }
        stats[id.x] = total / f32(N * 4u);
      }
    }`,

  /** Turns those into what to subtract and multiply by, per row or for all rows together. */
  spread: () => `
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
      if (i32(id.x) >= s.rows) { return; }
      var v = stats[id.x];
      if (s.together == 1) {
        if (id.x > 0u) { return; }
        for (var r = 1; r < s.rows; r++) { v += stats[r]; }
        v /= f32(s.rows);
      }
      stats[id.x] = vec2f(v.x, 1 / sqrt(max(v.y - v.x * v.x, 0) + 1e-5));
    }`,

  /** Any layer where each output is a weighted sum of inputs at, or near, its position. */
  dense: ({ from, to, tapsF, tapsT, up, gated, norm, onto, times }) => {
    const parts = gated ? ['a', 'b'] : ['a'];
    const n = (gated ? to / 2 : to) / 4;
    const read = norm
      ? `let raw = (x[at] - stats[row].x) * stats[row].y; let v = raw * scale[c] + scale[${from / 4}u + c]; return ${norm === 'swish' ? 'v / (1 + exp(-v))' : 'v'};`
      : 'return x[at];';
    return `
    const C = ${from / 4}u; const N = ${to / 4}u; const TIMES = ${times};
    fn input(row: i32, t: i32, c: u32) -> vec4f {
      ${tapsT === 3 ? `if (t < 0 || t >= TIMES) { return vec4f(); }` : ''}
      let at = u32((row + s.rowIn) * TIMES + ${tapsT === 3 ? 't' : 'min(t, TIMES - 1)'}) * C + c;
      ${read}
    }
    @compute @workgroup_size(4, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
      let j = id.x; let t = i32(id.y) * ${R}; let f = i32(id.z);
      if (j >= ${n}u || t >= TIMES) { return; }
      ${loop(R, (r) => parts.map((p, g) => `var ${p}${r} = bias[j + ${g * n}u];`).join(' '))}
      for (var tap = 0; tap < ${tapsF}; tap++) {
        ${up ? `let at = f + s.pad - tap; if (at < 0 || at % s.stride != 0) { continue; } let row = at / s.stride;` : `let row = f * s.stride + tap - s.pad;`}
        if (row < 0 || row >= s.rowsIn) { continue; }
        for (var near = 0; near < ${tapsT}; near++) {
          for (var c = 0u; c < C; c++) {
            let k = ((u32(tap * ${tapsT} + near) * C + c) * 4) * N + j;
            ${parts.map((p, g) => `let ${p}w = mat4x4f(${[0, 1, 2, 3].map((q) => `w[k + ${q}u * N + ${g * n}u]`).join(', ')});`).join('\n')}
            ${loop(R, (r) => `{ let v = input(row, t + ${r} + near - ${(tapsT - 1) / 2}, c); ${parts.map((p) => `${p}${r} += ${p}w * v;`).join(' ')} }`)}
          }
        }
      }
      let out = u32((f + s.rowOut) * TIMES + t) * ${n}u + j;
      ${loop(R, (r) => `if (t + ${r} < TIMES) { y[out + ${r * n}u] ${onto ? '+=' : '='} a${r}${gated ? ` / (1 + exp(-b${r}))` : ''}; }`)}
    }`;
  },

  /** Each channel smoothed along time on its own. */
  depth: (channels, times) => `
    const C = ${channels / 4}u; const TIMES = ${times}u;
    @compute @workgroup_size(4, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
      if (id.x >= C || id.y >= TIMES) { return; }
      let at = (id.z * TIMES + id.y) * C + id.x;
      var v = w[3u * C + id.x] + x[at] * w[C + id.x];
      if (id.y > 0u) { v += x[at - C] * w[id.x]; }
      if (id.y < TIMES - 1u) { v += x[at + C] * w[2u * C + id.x]; }
      y[at] = v;
    }`,

  gelu: () => `
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
      if (i32(id.x) >= s.line) { return; }
      let at = id.y * u32(s.line) + id.x;
      let v = x[at];
      let z = abs(v) * 0.70710678;
      let t = 1 / (1 + 0.3275911 * z);
      let tail = 0.5 * exp(-z * z) * t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
      x[at] = v * select(1 - tail, tail, v < vec4f());
    }`,

  add: () => `
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
      if (i32(id.x) >= s.line) { return; }
      let at = id.y * u32(s.line) + id.x;
      x[at] += y[at];
    }`,

  /**
   * Whole sequences in one go: a workgroup takes a few neighbouring ones, each
   * invocation keeps four of the units, and they swap outputs after every step.
   * Long sequences are cut into several goes, with `state` carried between them.
   */
  lstm: ({ c, length, sequences, alongTime }) => {
    const each = Array.from({ length: R }, (_, r) => r);
    const gates = ['i', 'o', 'f', 'n'];
    return `
    const C = ${c / 4}u; const LENGTH = ${length}u; const SEQUENCES = ${sequences}u;
    var<workgroup> z: array<array<vec4f, ${c / 2}>, ${R}>;
    @compute @workgroup_size(${c / 4}) fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) j: u32) {
      let mean = stats[0].x; let lift = stats[0].y;
      let base = id.y * ${2 * c * c}u;
      ${each.map((r) => `let s${r} = min(id.x * ${R}u + ${r}u, SEQUENCES - 1u); let home${r} = ((id.y * SEQUENCES + s${r}) * C + j) * 2u;
        var cell${r} = vec4f(); if (s.start > 0) { cell${r} = state[home${r}]; z[${r}][C + j] = state[home${r} + 1u]; } else { z[${r}][C + j] = vec4f(); }`).join('\n')}
      for (var n = u32(s.start); n < u32(s.stop); n++) {
        let step = select(n, LENGTH - 1u - n, id.y == 1u);
        ${each.map((r) => `let at${r} = ${alongTime ? `s${r} * LENGTH + step` : `step * SEQUENCES + s${r}`}; z[${r}][j] = (x[at${r} * C + j] - mean) * lift * scale[j] + scale[C + j];`).join('\n')}
        workgroupBarrier();
        ${gates.map((g, q) => each.map((r) => `var ${g}${r} = bias[(id.y * 4u + ${q}u) * C + j];`).join(' ')).join('\n')}
        for (var k = 0u; k < 2u * C; k++) {
          let at = base + k * ${4 * c}u + j;
          ${each.map((r) => `let v${r} = z[${r}][k];`).join(' ')}
          ${gates.map((g, q) => `{ let m = mat4x4f(${[0, 1, 2, 3].map((p) => `w[at + ${p * c + (q * c) / 4}u]`).join(', ')}); ${each.map((r) => `${g}${r} += m * v${r};`).join(' ')} }`).join('\n')}
        }
        workgroupBarrier();
        ${each.map((r) => `{
          cell${r} = cell${r} / (1 + exp(-f${r})) + tanh(clamp(n${r}, vec4f(-20), vec4f(20))) / (1 + exp(-i${r}));
          let out = tanh(clamp(cell${r}, vec4f(-20), vec4f(20))) / (1 + exp(-o${r}));
          z[${r}][C + j] = out;
          y[(at${r} * 2u + id.y) * C + j] = out;
        }`).join('\n')}
      }
      ${each.map((r) => `state[home${r}] = cell${r}; state[home${r} + 1u] = z[${r}][C + j];`).join('\n')}
    }`;
  },

  /** Fourier transform along time. Pairing up t and -t halves the work. */
  toWaves: (channels) => `
    const C = ${channels / 4}u;
    @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
      if (id.x >= C || id.y >= ${HALF}u) { return; }
      let base = id.z * ${TIMES}u * C + id.x;
      var real = x[base] * wave(id.y, 0u).x; var imaginary = vec4f();
      for (var t = 1u; t < ${HALF - 1}u; t++) {
        let a = x[base + t * C]; let b = x[base + (${TIMES}u - t) * C]; let v = wave(id.y, t);
        real += (a + b) * v.x; imaginary += (a - b) * v.y;
      }
      real += x[base + ${HALF - 1}u * C] * wave(id.y, ${HALF - 1}u).x;
      let to = (id.z * ${HALF}u + id.y) * 2u * C + id.x;
      y[to] = real; y[to + C] = imaginary;
    }
    ${WAVE}`,

  fromWaves: (channels) => `
    const C = ${channels / 4}u;
    @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
      if (id.x >= C || id.y >= ${HALF}u) { return; }
      let base = id.z * ${HALF}u * 2u * C + id.x;
      var even = vec4f(); var odd = vec4f();
      for (var k = 0u; k < ${HALF}u; k++) {
        let twice = select(2., 1., k == 0u || k == ${HALF - 1}u); let v = wave(k, id.y) * twice;
        even += x[base + k * 2u * C] * v.x; odd += x[base + (k * 2u + 1u) * C] * v.y;
      }
      let to = id.z * ${TIMES}u * C + id.x;
      y[to + id.y * C] = even + odd;
      if (id.y > 0u && id.y < ${HALF - 1}u) { y[to + (${TIMES}u - id.y) * C] = even - odd; }
    }
    ${WAVE}`,
};
