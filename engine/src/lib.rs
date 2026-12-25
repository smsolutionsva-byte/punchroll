//! The heavy maths behind the song splitter, for the CPU.
//!
//! Tensors are [frequency][time][channel], channels last. Every exported
//! function does one `chunk` of a layer; threads share a layer by taking chunks
//! until none are left (see src/split/crew.js). Nothing here keeps state, so
//! several instances can work on the same memory. `scratch` is private to a thread.
#![no_std]
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
use core::arch::wasm32::*;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unreachable()
}

type In = *const f32;
type Out = *mut f32;

const ROWS: usize = 48; // positions handled at a time, so they stay in cache

/// a * b + c. The relaxed build uses the CPU's fused multiply-add.
#[inline(always)]
fn madd(a: v128, b: v128, c: v128) -> v128 {
    #[cfg(target_feature = "relaxed-simd")]
    return f32x4_relaxed_madd(a, b, c);
    #[cfg(not(target_feature = "relaxed-simd"))]
    return f32x4_add(f32x4_mul(a, b), c);
}
#[inline(always)]
unsafe fn load(p: In) -> v128 {
    v128_load(p as *const v128)
}
#[inline(always)]
unsafe fn save(p: Out, x: v128) {
    v128_store(p as *mut v128, x)
}
#[inline(always)]
fn all(x: f32) -> v128 {
    f32x4_splat(x)
}

// ---- matrix product ----

/// c += a * b for `R` rows and 8 columns. Four rows keep everything in
/// registers, which measured fastest. `a` is packed: `R` values per step of k.
#[inline(always)]
unsafe fn kernel<const R: usize>(a: In, k: usize, b: In, c: Out, ldc: usize) {
    let mut lo = [all(0.0); R];
    let mut hi = [all(0.0); R];
    let mut pa = a;
    let mut pb = b;
    for _ in 0..k {
        let b0 = load(pb);
        let b1 = load(pb.add(4));
        for r in 0..R {
            let x = v128_load32_splat(pa.add(r) as *const u32);
            lo[r] = madd(x, b0, lo[r]);
            hi[r] = madd(x, b1, hi[r]);
        }
        pa = pa.add(R);
        pb = pb.add(8);
    }
    for r in 0..R {
        let p = c.add(r * ldc);
        save(p, f32x4_add(load(p), lo[r]));
        save(p.add(4), f32x4_add(load(p.add(4)), hi[r]));
    }
}
/// Rows of `a` woven together, so the kernel reads them in order.
unsafe fn weave(a: In, lda: usize, r: usize, k: usize, to: Out) {
    for row in 0..r {
        let from = a.add(row * lda);
        for i in 0..k { *to.add(i * r + row) = *from.add(i); }
    }
}

/// c += a * b, with a: m x k, and b: k x n in panels of 8 columns, `panel`
/// floats apart. `pack` has room for m x k.
#[inline(never)]
unsafe fn multiply(pack: Out, a: In, lda: usize, m: usize, k: usize, b: In, panel: usize, n: usize, c: Out, ldc: usize) {
    let whole = m / 4 * 4;
    for r in (0..whole).step_by(4) { weave(a.add(r * lda), lda, 4, k, pack.add(r * k)); }
    if whole < m { weave(a.add(whole * lda), lda, m - whole, k, pack.add(whole * k)); }
    for p in 0..n / 8 {
        let b = b.add(p * panel);
        let c = c.add(p * 8);
        for r in (0..whole).step_by(4) { kernel::<4>(pack.add(r * k), k, b, c.add(r * ldc), ldc); }
        let a = pack.add(whole * k);
        let c = c.add(whole * ldc);
        match m - whole {
            1 => kernel::<1>(a, k, b, c, ldc),
            2 => kernel::<2>(a, k, b, c, ldc),
            3 => kernel::<3>(a, k, b, c, ldc),
            _ => {}
        }
    }
}

unsafe fn fill(c: Out, ldc: usize, m: usize, bias: In, n: usize) {
    for r in 0..m {
        core::ptr::copy_nonoverlapping(bias, c.add(r * ldc), n);
    }
}

// ---- curves ----

#[inline(always)]
fn exp(x: v128) -> v128 {
    let x = f32x4_max(f32x4_min(x, all(87.0)), all(-87.0));
    let magic = all(12582912.0); // 1.5 * 2^23: adding it rounds to a whole number
    let t = madd(x, all(core::f32::consts::LOG2_E), magic);
    let n = f32x4_sub(t, magic);
    let r = madd(n, all(-0.693359375), x);
    let r = madd(n, all(2.12194440e-4), r);
    let mut y = all(1.9875691500e-4);
    for c in [1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1, 1.0, 1.0] {
        y = madd(y, r, all(c));
    }
    let power = i32x4_shl(i32x4_add(t, i32x4_splat(127)), 23);
    f32x4_mul(y, power)
}
#[inline(always)]
fn sigmoid(x: v128) -> v128 {
    f32x4_div(all(1.0), f32x4_add(all(1.0), exp(f32x4_neg(x))))
}
#[inline(always)]
fn tanh(x: v128) -> v128 {
    f32x4_sub(all(1.0), f32x4_div(all(2.0), f32x4_add(exp(f32x4_add(x, x)), all(1.0))))
}
/// x * (1 + erf(x / sqrt 2)) / 2, with erf from Abramowitz & Stegun 7.1.26.
#[inline(always)]
fn gelu(x: v128) -> v128 {
    let z = f32x4_mul(f32x4_abs(x), all(core::f32::consts::FRAC_1_SQRT_2));
    let t = f32x4_div(all(1.0), madd(z, all(0.3275911), all(1.0)));
    let mut y = all(1.061405429);
    for c in [-1.453152027, 1.421413741, -0.284496736, 0.254829592, 0.0] {
        y = madd(y, t, all(c));
    }
    let tail = f32x4_mul(f32x4_mul(y, exp(f32x4_neg(f32x4_mul(z, z)))), all(0.5));
    let negative = f32x4_lt(x, all(0.0));
    f32x4_mul(x, v128_bitselect(tail, f32x4_sub(all(1.0), tail), negative))
}

// ---- normalising ----

/// The sum and the sum of squares.
unsafe fn sums(x: In, n: usize) -> (f64, f64) {
    let (mut s0, mut s1, mut q0, mut q1) = (f64x2_splat(0.0), f64x2_splat(0.0), f64x2_splat(0.0), f64x2_splat(0.0));
    for i in (0..n).step_by(4) {
        let v = load(x.add(i));
        let a = f64x2_promote_low_f32x4(v);
        let b = f64x2_promote_low_f32x4(i64x2_shuffle::<1, 1>(v, v));
        s0 = f64x2_add(s0, a);
        s1 = f64x2_add(s1, b);
        q0 = f64x2_add(q0, f64x2_mul(a, a));
        q1 = f64x2_add(q1, f64x2_mul(b, b));
    }
    let (s, q) = (f64x2_add(s0, s1), f64x2_add(q0, q1));
    (
        f64x2_extract_lane::<0>(s) + f64x2_extract_lane::<1>(s),
        f64x2_extract_lane::<0>(q) + f64x2_extract_lane::<1>(q),
    )
}
/// What to subtract, then multiply by, for mean 0 and spread 1.
fn spread((sum, squares): (f64, f64), n: usize) -> (f32, f32) {
    let mean = sum / n as f64;
    let variance = squares / n as f64 - mean * mean;
    let root = f64x2_extract_lane::<0>(f64x2_sqrt(f64x2_splat(variance + 1e-5)));
    (mean as f32, (1.0 / root) as f32)
}

// ---- layers ----

/// One output row (a frequency) of a convolution over frequency and, when
/// `taps_t` is 3, time. `up` makes it a transposed one: stride s spreads rows
/// apart and `pad` rows are cut from the start. `gated` halves the channels.
#[no_mangle]
pub unsafe extern "C" fn conv(
    f: usize, scratch: Out, x: In, y: Out, w: In, bias: In,
    rows_in: usize, times: usize, c_in: usize, c_out: usize,
    taps_f: usize, taps_t: usize, stride: usize, pad: usize, up: usize, gated: usize,
) {
    let pack = scratch.add(ROWS * c_out);
    let line = times * c_in;
    let panel = taps_f * taps_t * c_in * 8;
    let keep = if gated == 1 { c_out / 2 } else { c_out };
    let y = y.add(f * times * keep);
    let mut t0 = 0;
    while t0 < times {
        let m = ROWS.min(times - t0);
        let (to, ld) = if gated == 1 { (scratch, c_out) } else { (y.add(t0 * keep), keep) };
        fill(to, ld, m, bias, c_out);
        for tap in 0..taps_f {
            let row = if up == 1 {
                let at = (f + pad) as isize - tap as isize;
                if at < 0 || at % stride as isize != 0 { continue; }
                at / stride as isize
            } else {
                (f * stride + tap) as isize - pad as isize
            };
            if row < 0 || row >= rows_in as isize { continue; }
            let a = x.add(row as usize * line + t0 * c_in);
            let b = w.add(tap * taps_t * c_in * 8);
            if taps_t == 1 {
                multiply(pack, a, c_in, m, c_in, b, panel, c_out, to, ld);
                continue;
            }
            // Each position reads itself and both neighbours, which sit side by
            // side in memory. The first and last have only one neighbour.
            let first = (t0 == 0) as usize;
            let last = (t0 + m == times) as usize;
            if first == 1 { multiply(pack, a, c_in, 1, 2 * c_in, b.add(c_in * 8), panel, c_out, to, ld); }
            multiply(pack, a.add(first * c_in).sub(c_in), c_in, m - first - last, 3 * c_in, b, panel, c_out, to.add(first * ld), ld);
            if last == 1 { multiply(pack, a.add((m - 2) * c_in), c_in, 1, 2 * c_in, b, panel, c_out, to.add((m - 1) * ld), ld); }
        }
        if gated == 1 { gate(to, y.add(t0 * keep), m, keep); }
        t0 += m;
    }
}

unsafe fn gate(from: In, to: Out, m: usize, keep: usize) {
    for t in 0..m {
        let a = from.add(t * 2 * keep);
        for c in (0..keep).step_by(4) {
            save(to.add(t * keep + c), f32x4_mul(load(a.add(c)), sigmoid(load(a.add(keep + c)))));
        }
    }
}

/// One frequency of a residual block along time:
/// normalise, convolve, gate, smooth each channel, normalise, swish, mix.
#[no_mangle]
pub unsafe extern "C" fn module(
    f: usize, scratch: Out, x: Out, times: usize, c: usize, hidden: usize,
    scale1: In, shift1: In, w1: In, b1: In, wd: In, bd: In, scale2: In, shift2: In, w2: In, b2: In,
) {
    let x = x.add(f * times * c);
    let normal = scratch;
    let wide = normal.add(times * c);
    let slim = wide.add(times * 2 * hidden);
    let pack = slim.add(times * hidden);
    normalise(x, normal, times, c, scale1, shift1, false);

    fill(wide, 2 * hidden, times, b1, 2 * hidden);
    let (panel, n) = (3 * c * 8, 2 * hidden);
    multiply(pack, normal, c, 1, 2 * c, w1.add(c * 8), panel, n, wide, n);
    let mut t = 1;
    while t < times - 1 {
        let m = ROWS.min(times - 1 - t);
        multiply(pack, normal.add((t - 1) * c), c, m, 3 * c, w1, panel, n, wide.add(t * n), n);
        t += m;
    }
    multiply(pack, normal.add((times - 2) * c), c, 1, 2 * c, w1, panel, n, wide.add((times - 1) * n), n);
    gate(wide, slim, times, hidden);

    for t in 0..times {
        for h in (0..hidden).step_by(4) {
            let at = slim.add(t * hidden + h);
            let mut y = madd(load(at), load(wd.add(hidden + h)), load(bd.add(h)));
            if t > 0 { y = madd(load(at.sub(hidden)), load(wd.add(h)), y); }
            if t < times - 1 { y = madd(load(at.add(hidden)), load(wd.add(2 * hidden + h)), y); }
            save(wide.add(t * hidden + h), y);
        }
    }
    normalise(wide, slim, times, hidden, scale2, shift2, true);
    for t in 0..times {
        for i in (0..c).step_by(4) {
            let p = x.add(t * c + i);
            save(p, f32x4_add(load(p), load(b2.add(i))));
        }
    }
    multiply(pack, slim, hidden, times, hidden, w2, hidden * 8, c, x, c);
}

unsafe fn normalise(x: In, y: Out, times: usize, c: usize, scale: In, shift: In, swish: bool) {
    let (mean, by) = spread(sums(x, times * c), times * c);
    for t in 0..times {
        for i in (0..c).step_by(4) {
            let v = f32x4_mul(f32x4_sub(load(x.add(t * c + i)), all(mean)), all(by));
            let v = madd(v, load(scale.add(i)), load(shift.add(i)));
            save(y.add(t * c + i), if swish { f32x4_mul(v, sigmoid(v)) } else { v });
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn activate(f: usize, _scratch: Out, x: Out, n: usize) {
    let x = x.add(f * n);
    for i in (0..n).step_by(4) { save(x.add(i), gelu(load(x.add(i)))); }
}

#[no_mangle]
pub unsafe extern "C" fn add(f: usize, _scratch: Out, x: Out, y: In, n: usize) {
    let (x, y) = (x.add(f * n), y.add(f * n));
    for i in (0..n).step_by(4) { save(x.add(i), f32x4_add(load(x.add(i)), load(y.add(i)))); }
}

/// Sums for `lstm`, which normalises over the whole tensor.
#[no_mangle]
pub unsafe extern "C" fn measure(f: usize, _scratch: Out, x: In, n: usize, stats: *mut f64) {
    let (sum, squares) = sums(x.add(f * n), n);
    *stats.add(2 * f) = sum;
    *stats.add(2 * f + 1) = squares;
}

/// One direction of an LSTM for up to `batch` neighbouring sequences. It runs
/// along frequency (`along_t` = 0) or time (1). Weights hold the input's and
/// then the previous output's rows; gates come out as input, output, forget, new.
#[no_mangle]
pub unsafe extern "C" fn lstm(
    chunk: usize, scratch: Out, x: In, y: Out, rows: usize, times: usize, c: usize, h: usize,
    w: In, bias: In, scale: In, shift: In, stats: *const f64, along_t: usize, batch: usize,
) {
    let (length, sequences) = if along_t == 1 { (times, rows) } else { (rows, times) };
    let blocks = sequences.div_ceil(batch);
    let (direction, first) = (chunk / blocks, chunk % blocks * batch);
    let m = batch.min(sequences - first);
    let k = c + h;
    let w = w.add(direction * k * 4 * h);
    let bias = bias.add(direction * 4 * h);

    let mut total = (0.0, 0.0);
    for f in 0..rows {
        total.0 += *stats.add(2 * f);
        total.1 += *stats.add(2 * f + 1);
    }
    let (mean, by) = spread(total, rows * times * c);

    let joined = scratch; // m x (input, previous output)
    let gates = joined.add(m * k);
    let cell = gates.add(m * 4 * h);
    let pack = cell.add(m * h);
    core::ptr::write_bytes(joined, 0, m * k);
    core::ptr::write_bytes(cell, 0, m * h);
    for i in 0..length {
        let step = if direction == 0 { i } else { length - 1 - i };
        let place = |r: usize| if along_t == 1 { (first + r) * times + step } else { step * times + first + r };
        for r in 0..m {
            let from = x.add(place(r) * c);
            let to = joined.add(r * k);
            for j in (0..c).step_by(4) {
                let v = f32x4_mul(f32x4_sub(load(from.add(j)), all(mean)), all(by));
                save(to.add(j), madd(v, load(scale.add(j)), load(shift.add(j))));
            }
        }
        fill(gates, 4 * h, m, bias, 4 * h);
        multiply(pack, joined, k, m, k, w, k * 8, 4 * h, gates, 4 * h);
        for r in 0..m {
            let g = gates.add(r * 4 * h);
            let state = cell.add(r * h);
            let previous = joined.add(r * k + c);
            let to = y.add(place(r) * 2 * h + direction * h);
            for j in (0..h).step_by(4) {
                let input = sigmoid(load(g.add(j)));
                let output = sigmoid(load(g.add(h + j)));
                let forget = sigmoid(load(g.add(2 * h + j)));
                let new = tanh(load(g.add(3 * h + j)));
                let s = madd(forget, load(state.add(j)), f32x4_mul(input, new));
                save(state.add(j), s);
                let out = f32x4_mul(output, tanh(s));
                save(previous.add(j), out);
                save(to.add(j), out);
            }
        }
    }
}

/// x += y * w + bias, for one frequency.
#[no_mangle]
pub unsafe extern "C" fn linear(f: usize, pack: Out, y: In, x: Out, times: usize, c_in: usize, c: usize, w: In, bias: In) {
    let (y, x) = (y.add(f * times * c_in), x.add(f * times * c));
    for t in 0..times {
        for i in (0..c).step_by(4) {
            let p = x.add(t * c + i);
            save(p, f32x4_add(load(p), load(bias.add(i))));
        }
    }
    let mut t = 0;
    while t < times {
        let m = ROWS.min(times - t);
        multiply(pack, y.add(t * c_in), c_in, m, c_in, w, c_in * 8, c, x.add(t * c), c);
        t += m;
    }
}

/// Fourier transform along time for one frequency: [times][c] to [half][2c],
/// real parts then imaginary. Pairing up t and -t halves the work.
#[no_mangle]
pub unsafe extern "C" fn to_waves(f: usize, scratch: Out, x: In, y: Out, times: usize, c: usize, cos: In, sin: In) {
    let half = times / 2 + 1;
    let (x, y) = (x.add(f * times * c), y.add(f * half * 2 * c));
    let (even, odd) = (scratch, scratch.add(half * c));
    let pack = scratch.add(2 * half * c);
    for p in 0..c / 8 {
        for t in 0..half {
            for i in [0, 4] {
                let a = load(x.add(t * c + p * 8 + i));
                let alone = t == 0 || t == half - 1;
                let b = if alone { all(0.0) } else { load(x.add((times - t) * c + p * 8 + i)) };
                let to = (p * half + t) * 8 + i;
                save(even.add(to), f32x4_add(a, b));
                save(odd.add(to), f32x4_sub(a, b));
            }
        }
    }
    core::ptr::write_bytes(y, 0, half * 2 * c);
    multiply(pack, cos, half, half, half, even, half * 8, c, y, 2 * c);
    multiply(pack, sin, half, half, half, odd, half * 8, c, y.add(c), 2 * c);
}

#[no_mangle]
pub unsafe extern "C" fn from_waves(f: usize, scratch: Out, y: In, x: Out, times: usize, c: usize, cos: In, sin: In) {
    let half = times / 2 + 1;
    let (y, x) = (y.add(f * half * 2 * c), x.add(f * times * c));
    let (real, imaginary) = (scratch, scratch.add(half * c));
    let (even, odd) = (scratch.add(2 * half * c), scratch.add(3 * half * c));
    let pack = scratch.add(4 * half * c);
    for p in 0..c / 8 {
        for k in 0..half {
            let twice = all(if k == 0 || k == half - 1 { 1.0 } else { 2.0 });
            for i in [0, 4] {
                let from = k * 2 * c + p * 8 + i;
                let to = (p * half + k) * 8 + i;
                save(real.add(to), f32x4_mul(load(y.add(from)), twice));
                save(imaginary.add(to), f32x4_mul(load(y.add(from + c)), twice));
            }
        }
    }
    core::ptr::write_bytes(even, 0, 2 * half * c);
    multiply(pack, cos, half, half, half, real, half * 8, c, even, c);
    multiply(pack, sin, half, half, half, imaginary, half * 8, c, odd, c);
    for t in 0..half {
        for i in (0..c).step_by(4) {
            let (a, b) = (load(even.add(t * c + i)), load(odd.add(t * c + i)));
            save(x.add(t * c + i), f32x4_add(a, b));
            if t > 0 && t < half - 1 { save(x.add((times - t) * c + i), f32x4_sub(a, b)); }
        }
    }
}

// ---- audio to spectrogram and back ----
// Four transforms run side by side, one per SIMD lane.

const SIZE: usize = 4096;
const HOP: usize = 1024;
const BINS: usize = SIZE / 2 + 1;

/// In place. `waves` has cos then -sin of pi k / half at [half + k].
unsafe fn fourier(re: *mut v128, im: *mut v128, waves: In) {
    let (cos, sin) = (waves, waves.add(SIZE));
    for i in 0..SIZE {
        let j = ((i as u32).reverse_bits() >> (32 - SIZE.trailing_zeros())) as usize;
        if j > i {
            core::ptr::swap(re.add(i), re.add(j));
            core::ptr::swap(im.add(i), im.add(j));
        }
    }
    let mut half = 1;
    while half < SIZE {
        for k in 0..half {
            let c = all(*cos.add(half + k));
            let s = all(*sin.add(half + k));
            let mut a = k;
            while a < SIZE {
                let b = a + half;
                let (rb, ib) = (*re.add(b), *im.add(b));
                let xr = f32x4_sub(f32x4_mul(rb, c), f32x4_mul(ib, s));
                let xi = madd(rb, s, f32x4_mul(ib, c));
                let (ra, ia) = (*re.add(a), *im.add(a));
                *re.add(b) = f32x4_sub(ra, xr);
                *im.add(b) = f32x4_sub(ia, xi);
                *re.add(a) = f32x4_add(ra, xr);
                *im.add(a) = f32x4_add(ia, xi);
                a += 2 * half;
            }
        }
        half *= 2;
    }
}

/// Four frames of [BINS][times][4]: left and right, real and imaginary.
/// Left and right go through one transform together, then get pulled apart.
#[no_mangle]
pub unsafe extern "C" fn to_spectrum(chunk: usize, scratch: Out, left: In, right: In, spec: Out, times: usize, waves: In) {
    let length = ((times - 1) * HOP) as isize;
    let re = scratch as *mut v128;
    let im = re.add(SIZE);
    for lane in 0..4 {
        let t = chunk * 4 + lane;
        for i in 0..SIZE {
            let mut at = (t * HOP + i) as isize - (SIZE / 2) as isize;
            if at < 0 { at = -at; }
            if at >= length { at = 2 * (length - 1) - at; }
            let inside = t < times;
            *scratch.add(4 * i + lane) = if inside { *left.offset(at) } else { 0.0 };
            *scratch.add(4 * (SIZE + i) + lane) = if inside { *right.offset(at) } else { 0.0 };
        }
    }
    fourier(re, im, waves);
    let by = all(0.5 / 64.0); // half of 1 / sqrt(SIZE)
    for f in 0..BINS {
        let g = (SIZE - f) % SIZE;
        let (rf, imf, rg, ig) = (*re.add(f), *im.add(f), *re.add(g), *im.add(g));
        let parts = [f32x4_add(rf, rg), f32x4_sub(imf, ig), f32x4_add(imf, ig), f32x4_sub(rg, rf)];
        let mut out = [0f32; 16];
        for p in 0..4 { save(out.as_mut_ptr().add(4 * p), f32x4_mul(parts[p], by)); }
        for lane in 0..4.min(times - chunk * 4) {
            let to = spec.add((f * times + chunk * 4 + lane) * 4);
            for p in 0..4 { *to.add(p) = out[4 * p + lane]; }
        }
    }
}

/// Adds `span` frames of [BINS][times][16] (four stems) to eight channels of
/// audio, `stride` floats apart. Frames overlap into the next chunk, so
/// neighbouring chunks mustn't run together: `parity` picks every other one.
#[no_mangle]
pub unsafe extern "C" fn from_spectrum(chunk: usize, scratch: Out, spec: In, audio: Out, stride: usize, times: usize, span: usize, parity: usize, waves: In) {
    let re = scratch as *mut v128;
    let im = re.add(SIZE);
    let start = (2 * chunk + parity) * span;
    let by = all(1.0 / 64.0);
    for t in start..times.min(start + span) {
        for f in 0..BINS {
            let at = spec.add((f * times + t) * 16);
            let (a, b, c, d) = (load(at), load(at.add(4)), load(at.add(8)), load(at.add(12)));
            let ab = i32x4_shuffle::<0, 4, 1, 5>(a, b);
            let cd = i32x4_shuffle::<0, 4, 1, 5>(c, d);
            let ab2 = i32x4_shuffle::<2, 6, 3, 7>(a, b);
            let cd2 = i32x4_shuffle::<2, 6, 3, 7>(c, d);
            let lr = i64x2_shuffle::<0, 2>(ab, cd);
            let rr = i64x2_shuffle::<0, 2>(ab2, cd2);
            let edge = f == 0 || f == SIZE / 2; // these two are purely real
            let li = if edge { all(0.0) } else { i64x2_shuffle::<1, 3>(ab, cd) };
            let ri = if edge { all(0.0) } else { i64x2_shuffle::<1, 3>(ab2, cd2) };
            *re.add(f) = f32x4_sub(lr, ri);
            *im.add(f) = f32x4_add(li, rr);
            if !edge {
                *re.add(SIZE - f) = f32x4_add(lr, ri);
                *im.add(SIZE - f) = f32x4_sub(rr, li);
            }
        }
        fourier(im, re, waves); // swapped: the inverse
        for (part, side) in [(re, 0), (im, 1)] {
            for i in (0..SIZE).step_by(4) {
                let (a, b, c, d) = (*part.add(i), *part.add(i + 1), *part.add(i + 2), *part.add(i + 3));
                let ab = i32x4_shuffle::<0, 4, 1, 5>(a, b);
                let cd = i32x4_shuffle::<0, 4, 1, 5>(c, d);
                let ab2 = i32x4_shuffle::<2, 6, 3, 7>(a, b);
                let cd2 = i32x4_shuffle::<2, 6, 3, 7>(c, d);
                let stems = [i64x2_shuffle::<0, 2>(ab, cd), i64x2_shuffle::<1, 3>(ab, cd), i64x2_shuffle::<0, 2>(ab2, cd2), i64x2_shuffle::<1, 3>(ab2, cd2)];
                for (s, v) in stems.into_iter().enumerate() {
                    let to = audio.add((2 * s + side) * stride + t * HOP + i);
                    save(to, madd(v, by, load(to)));
                }
            }
        }
    }
}
