//! Gated DeltaNet, the linear attention of 30 layers.

use super::ops::*;
use crate::format::{HIDDEN, Resident};
use crate::kernels::Matrix;
use crate::pool::{Parts, Pool};

const HEAD: usize = 128;
const HEADS: usize = 32;
/// Query and key head `i` serves the value heads `i` and `i + 16`.
const QK_HEADS: usize = HEADS / 2;
const VALUES: usize = HEADS * HEAD;
const QK: usize = VALUES / 2;

pub struct Gdn<'a> {
    /// Rows for the queries, the keys, the values, and the gates.
    qkvz: Matrix<'a>,
    /// Rows for `b`, then rows for `a`.
    ba: Matrix<'a>,
    out: Matrix<'a>,
    conv: Vec<f32>,
    rate: &'a [f32],
    bias: &'a [f32],
    norm: &'a [f32],
}

/// The change of the matrices by one token: the keys, the values, and the decay and `beta` of each head.
const CHANGE: usize = QK + VALUES + 2 * HEADS;

#[derive(Clone)]
pub struct GdnState {
    /// One matrix of 128 x 128 for each value head.
    pub(super) matrix: Vec<f32>,
    pub(super) conv: Vec<f32>,
    /// Changes that the matrices do not contain yet. The next pass applies them, because a pass must read
    /// and write all 63 MB of the matrices only one time.
    pub(super) changes: Vec<f32>,
}

impl GdnState {
    #[allow(clippy::new_without_default)]
    pub fn new() -> GdnState {
        GdnState { matrix: vec![0.0; HEADS * HEAD * HEAD], conv: vec![0.0; 3 * 2 * VALUES], changes: vec![] }
    }

    /// Keeps only the first tokens of a pass with `open`.
    pub(super) fn keep(&mut self, tokens: usize) {
        forget(&mut self.conv, 2 * VALUES, tokens, 1);
        self.changes.truncate(tokens * CHANGE);
    }
}

impl<'a> Gdn<'a> {
    pub fn new(r: &'a Resident, layer: usize) -> Gdn<'a> {
        let name = |n: &str| format!("blk.{layer}.{n}");
        Gdn {
            qkvz: r.matrix(&name("attn_qkv_gate.weight")),
            ba: r.matrix(&name("ssm_beta_alpha.weight")),
            out: r.matrix(&name("ssm_out.weight")),
            conv: conv_weights(r.f32(&name("ssm_conv1d.weight"))),
            rate: r.f32(&name("ssm_a")),
            bias: r.f32(&name("ssm_dt.bias")),
            norm: r.f32(&name("ssm_norm.weight")),
        }
    }

    /// After a pass with `open`, call `keep`.
    pub fn forward(&self, pool: &Pool, state: &mut GdnState, x: &[f32], open: bool) -> Vec<f32> {
        let input = quantize_tokens(pool, x, HIDDEN);
        let (qkvz, ba) = (linear_acts(pool, &self.qkvz, &input), linear_acts(pool, &self.ba, &input));
        let qkv: Vec<f32> = qkvz.chunks(3 * VALUES).flat_map(|row| &row[..2 * VALUES]).copied().collect();
        let mut qkv = causal_conv(pool, &self.conv, &mut state.conv, &qkv, 1);
        pool.chunks(&mut qkv, 2 * VALUES, &|_, row| {
            for (i, head) in row[..2 * QK].chunks_mut(HEAD).enumerate() {
                let scale = (dot(head, head) + 1e-6).sqrt().recip();
                let scale = if i * HEAD < QK { scale / (HEAD as f32).sqrt() } else { scale };
                head.iter_mut().for_each(|v| *v *= scale);
            }
        });

        let tokens = x.len() / HIDDEN;
        if !open {
            forget(&mut state.conv, 2 * VALUES, tokens, 1);
        }
        let mut changes = Vec::with_capacity(tokens * CHANGE);
        for (qkv, ba) in qkv.chunks(2 * VALUES).zip(ba.chunks(2 * HEADS)) {
            changes.extend(&qkv[QK..]);
            let (b, a) = ba.split_at(HEADS);
            changes.extend((0..HEADS).map(|h| (self.rate[h] * (a[h] + self.bias[h]).exp().ln_1p()).exp()));
            changes.extend(b.iter().map(|b| sigmoid(*b)));
        }
        let old = std::mem::take(&mut state.changes);
        let mut out = vec![0.0; tokens * VALUES];
        let parts = Parts::new(&mut out);
        pool.chunks(&mut state.matrix, HEAD * HEAD, &|h, matrix| {
            let mut matrix: &mut [[f32; HEAD]] = matrix.as_chunks_mut().0;
            for change in old.chunks(CHANGE) {
                step(matrix, change, h, &[0.0; HEAD], &mut [0.0; HEAD]);
            }
            let mut copy = [[0.0; HEAD]; HEAD];
            if open {
                copy.copy_from_slice(matrix);
                matrix = &mut copy;
            }
            for (t, change) in changes.chunks(CHANGE).enumerate() {
                let q = qkv[t * 2 * VALUES + h % QK_HEADS * HEAD..].first_chunk().unwrap();
                // SAFETY: each job has its own head.
                let out = unsafe { parts.get(t * VALUES + h * HEAD, HEAD) };
                step(matrix, change, h, q, out.first_chunk_mut().unwrap());
                let scale = (dot(out, out) / HEAD as f32 + 1e-6).sqrt().recip();
                for ((o, w), z) in out.iter_mut().zip(self.norm).zip(&qkvz[(3 * t + 2) * VALUES + h * HEAD..]) {
                    *o *= scale * w * sigmoid(*z);
                }
            }
        });
        if open {
            state.changes = changes;
        }
        linear(pool, &self.out, &out)
    }
}

/// Applies the change of one token to the matrix of head `h`, then reads the value at `q`.
fn step(matrix: &mut [[f32; HEAD]], change: &[f32], h: usize, q: &[f32; HEAD], out: &mut [f32; HEAD]) {
    let k: &[f32; HEAD] = change[h % QK_HEADS * HEAD..].first_chunk().unwrap();
    let v: &[f32; HEAD] = change[QK + h * HEAD..].first_chunk().unwrap();
    let (decay, beta) = (change[QK + VALUES + h], change[QK + VALUES + HEADS + h]);
    let mut delta = [0f32; HEAD];
    for (row, k) in matrix.iter().zip(k) {
        add_scaled(&mut delta, row, *k);
    }
    for (d, v) in delta.iter_mut().zip(v) {
        *d = (v - *d * decay) * beta;
    }
    for ((row, k), q) in matrix.iter_mut().zip(k).zip(q) {
        for i in 0..HEAD {
            row[i] = delta[i].mul_add(*k, row[i] * decay);
            out[i] = row[i].mul_add(*q, out[i]);
        }
    }
}
