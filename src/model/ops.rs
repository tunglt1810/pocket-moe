//! Float functions that more than one layer uses.

use crate::format::HIDDEN;
use crate::kernels::{Act, Matrix, quantize};
use crate::pool::{Parts, Pool};

/// A job of `linear` reads about this number of bytes.
const JOB_BYTES: usize = 128 << 10;
/// The activations of this number of tokens fit in the first processor cache.
const GROUP: usize = 8;
const NORM_EPS: f32 = 1e-6;
/// The rotation uses the first 64 values of each head.
const ROPE: usize = 32;
const ROPE_BASE: f32 = 10_000_000.0;

/// The compiler can use NEON for this version, but not for `f32::exp`.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = n.mul_add(2.121_944_4e-4, n.mul_add(-0.693_359_4, x));
    let p = r.mul_add(1.987_569_1e-4, 1.398_199_9e-3);
    let p = p.mul_add(r, 8.333_452e-3).mul_add(r, 4.166_579_6e-2).mul_add(r, 1.666_666_5e-1).mul_add(r, 0.5);
    let p = p.mul_add(r * r, r) + 1.0;
    p * f32::from_bits(((n as i32 + 127) << 23) as u32)
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert!(a.len() == b.len() && a.len() % 16 == 0);
    let mut sums = [0f32; 16];
    for (a, b) in a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0) {
        for i in 0..16 {
            sums[i] = a[i].mul_add(b[i], sums[i]);
        }
    }
    sums.iter().sum()
}

/// `out += x * scale`
#[inline(always)]
pub fn add_scaled(out: &mut [f32], x: &[f32], scale: f32) {
    for (o, x) in out.iter_mut().zip(x) {
        *o = x.mul_add(scale, *o);
    }
}

pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    x.iter_mut().for_each(|v| *v = exp(*v - max));
    let sum: f32 = x.iter().sum();
    x.iter_mut().for_each(|v| *v /= sum);
}

/// Normalizes each group of values. A group has the length of `weight`.
pub fn rms_norm(x: &mut [f32], group: usize, weight: &[f32]) {
    for (i, x) in x.chunks_exact_mut(group).enumerate() {
        let scale = (dot(x, x) / group as f32 + NORM_EPS).sqrt().recip();
        let weight = &weight[i * group % weight.len()..][..group];
        for (x, w) in x.iter_mut().zip(weight) {
            *x *= scale * w;
        }
    }
}

pub fn acts(pool: &Pool, tokens: usize, make: &(dyn Fn(usize) -> Act + Sync)) -> Vec<Act> {
    let mut out: Vec<Act> = (0..tokens).map(|_| Default::default()).collect();
    pool.chunks(&mut out, 1, &|t, out| out[0] = make(t));
    out
}

pub fn quantize_tokens(pool: &Pool, x: &[f32], cols: usize) -> Vec<Act> {
    acts(pool, x.len() / cols, &|t| quantize(&x[t * cols..][..cols]))
}

/// Multiplies the matrix with each token. The result has one row for each token.
pub fn linear(pool: &Pool, w: &Matrix, x: &[f32]) -> Vec<f32> {
    linear_acts(pool, w, &quantize_tokens(pool, x, w.cols()))
}

pub fn linear_acts(pool: &Pool, w: &Matrix, input: &[Act]) -> Vec<f32> {
    let xs: Vec<&Act> = input.iter().collect();
    let rows = w.rows();
    let each = (JOB_BYTES / w.row_bytes()).next_multiple_of(4).min(rows);
    let mut out = vec![0.0; rows * input.len()];
    let parts = Parts::new(&mut out);
    pool.run(rows.div_ceil(each), &|job| {
        let (first, last) = (job * each, rows.min((job + 1) * each));
        let part = w.part(first..last);
        for (i, xs) in xs.chunks(GROUP).enumerate() {
            let mut result = vec![0.0; (last - first) * xs.len()];
            part.multiply(xs, &mut result);
            for t in 0..xs.len() {
                // SAFETY: each job has its own rows.
                let out = unsafe { parts.get((i * GROUP + t) * rows + first, last - first) };
                out.iter_mut().zip(result.chunks(xs.len())).for_each(|(o, r)| *o = r[t]);
            }
        }
    });
    out
}

/// `linear` for the small matrices that the pack does not store in 8 bits.
pub fn linear_f32(pool: &Pool, w: &[f32], x: &[f32], cols: usize) -> Vec<f32> {
    let rows = w.len() / cols;
    let mut out = vec![0.0; x.len() / cols * rows];
    let each = (JOB_BYTES / 4 / cols).clamp(1, rows);
    // The rows of a token can need more than one job, because the router has 2 MB.
    let jobs = rows.div_ceil(each);
    let parts = Parts::new(&mut out);
    pool.run(x.len() / cols * jobs, &|job| {
        let (t, first) = (job / jobs, job % jobs * each);
        // SAFETY: each job has its own rows of one token.
        let out = unsafe { parts.get(t * rows + first, each.min(rows - first)) };
        for (o, w) in out.iter_mut().zip(w[first * cols..].chunks(cols)) {
            *o = dot(w, &x[t * cols..][..cols]);
        }
    });
    out
}

/// Puts the weights of one kernel position side by side.
pub fn conv_weights(w: &[f32]) -> Vec<f32> {
    (0..4).flat_map(|k| w.iter().skip(k).step_by(4)).copied().collect()
}

/// Convolution of each channel with the last tokens, then SiLU.
/// `history` has the `3 * dilation` tokens before `x`, and gets `x`. Then the caller uses `forget`.
pub fn causal_conv(pool: &Pool, weights: &[f32], history: &mut Vec<f32>, x: &[f32], dilation: usize) -> Vec<f32> {
    let width = weights.len() / 4;
    history.extend_from_slice(x);
    let mut out = vec![0.0; x.len()];
    pool.chunks(&mut out, width, &|t, out| {
        for (k, w) in weights.chunks(width).enumerate() {
            let x = &history[(t + k * dilation) * width..][..width];
            for ((o, w), x) in out.iter_mut().zip(w).zip(x) {
                *o = w.mul_add(*x, *o);
            }
        }
        out.iter_mut().for_each(|o| *o = silu(*o));
    });
    out
}

/// Removes the tokens after the first `kept` new tokens, and the old tokens that the convolution does not need.
pub fn forget(history: &mut Vec<f32>, width: usize, kept: usize, dilation: usize) {
    history.drain(..kept * width);
    history.truncate(3 * dilation * width);
}

pub struct Rope {
    cos: [f32; ROPE],
    sin: [f32; ROPE],
}

impl Rope {
    pub fn new(position: usize) -> Rope {
        let angle = |i: usize| position as f32 * ROPE_BASE.powf(-(i as f32) / ROPE as f32);
        Rope { cos: std::array::from_fn(|i| angle(i).cos()), sin: std::array::from_fn(|i| angle(i).sin()) }
    }

    pub fn apply(&self, head: &mut [f32]) {
        let (a, b) = head.split_at_mut(ROPE);
        for i in 0..ROPE {
            (a[i], b[i]) = (a[i] * self.cos[i] - b[i] * self.sin[i], b[i] * self.cos[i] + a[i] * self.sin[i]);
        }
    }
}

/// Adds the output of a block to each stream.
pub fn inject(pool: &Pool, streams: &mut [f32], block: &[f32], weights: &[f32]) {
    pool.chunks(streams, 4 * HIDDEN, &|t, streams| {
        for (s, stream) in streams.chunks_mut(HIDDEN).enumerate() {
            add_scaled(stream, &block[t * HIDDEN..][..HIDDEN], weights[4 * t + s]);
        }
    });
}
