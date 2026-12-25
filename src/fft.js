/** In-place complex FFT of a fixed power-of-two size. */
export function createFFT(size) {
  // Twiddles for each stage sit next to each other: stage `half` starts at `half`.
  const cos = new Float64Array(size);
  const sin = new Float64Array(size);
  for (let half = 1; half < size; half *= 2) {
    for (let k = 0; k < half; k++) {
      cos[half + k] = Math.cos((Math.PI * k) / half);
      sin[half + k] = -Math.sin((Math.PI * k) / half);
    }
  }
  const swap = new Uint32Array(size);
  const bits = Math.log2(size);
  for (let i = 0; i < size; i++) swap[i] = (swap[i >> 1] >> 1) | ((i & 1) << (bits - 1));

  function forward(re, im) {
    for (let i = 0; i < size; i++) {
      const j = swap[i];
      if (j > i) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    for (let half = 1; half < size; half *= 2) {
      for (let start = 0; start < size; start += 2 * half) {
        for (let k = 0; k < half; k++) {
          const a = start + k;
          const b = a + half;
          const c = cos[half + k];
          const s = sin[half + k];
          const xr = re[b] * c - im[b] * s;
          const xi = re[b] * s + im[b] * c;
          re[b] = re[a] - xr; im[b] = im[a] - xi;
          re[a] += xr; im[a] += xi;
        }
      }
    }
  }
  return {
    forward,
    /** Unscaled inverse: divide by the size to undo `forward`. */
    inverse: (re, im) => forward(im, re),
  };
}
