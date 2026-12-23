//! Sparse attention. Each token uses at most 2,048 earlier tokens in blocks of 4, and the incomplete block.

use super::ops::*;
use crate::format::{HIDDEN, LAYERS, Resident};
use crate::kernels::{Matrix, from_f16, to_f16};
use crate::pool::Pool;
use std::cmp::Reverse;

const HEAD: usize = 256;
const HEADS: usize = 16;
/// The two key and value heads of one token.
const KV: usize = 2 * HEAD;
/// A job calculates this number of heads. They share one key head.
const JOB_HEADS: usize = 4;
const INDEX: usize = 128;
const INDEX_HEADS: usize = 4;
const BLOCK: usize = 4;
const MAX_BLOCKS: usize = 512;

pub struct Attention<'a> {
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    out: Matrix<'a>,
    q_norm: &'a [f32],
    k_norm: &'a [f32],
    /// The MTP layer has no index. There, each token uses all earlier tokens.
    index: Option<Index<'a>>,
}

struct Index<'a> {
    q: Matrix<'a>,
    k: Matrix<'a>,
    q_norm: &'a [f32],
    k_norm: &'a [f32],
}

/// Keys and values are f16, because they use most of the memory of a long chat.
pub struct AttentionState {
    keys: Vec<u16>,
    values: Vec<u16>,
    blocks: Vec<u16>,
    /// Sum of the index keys in the incomplete block.
    pub(super) tail: [f32; INDEX],
    /// `tail` after each token of a pass with `open`.
    tails: Vec<[f32; INDEX]>,
}

impl AttentionState {
    /// The keys, the values, and the index blocks of the first tokens.
    pub(super) fn cache(&mut self, tokens: usize) -> [&mut [u16]; 3] {
        let blocks = tokens / BLOCK * INDEX;
        [&mut self.keys[..tokens * KV], &mut self.values[..tokens * KV], &mut self.blocks[..blocks]]
    }

    pub fn new(context: usize) -> AttentionState {
        AttentionState {
            keys: vec![0; context * KV],
            values: vec![0; context * KV],
            blocks: vec![0; context / BLOCK * INDEX],
            tail: [0.0; INDEX],
            tails: vec![],
        }
    }

    /// Keeps only the first tokens of a pass with `open`. Later tokens replace the other parts of the state.
    pub(super) fn keep(&mut self, tokens: usize) {
        self.tail = self.tails[tokens - 1];
    }
}

impl<'a> Attention<'a> {
    pub fn new(r: &'a Resident, layer: usize) -> Attention<'a> {
        let name = |n: &str| format!("blk.{layer}.{n}.weight");
        Attention {
            q: r.matrix(&name("attn_q")),
            k: r.matrix(&name("attn_k")),
            v: r.matrix(&name("attn_v")),
            out: r.matrix(&name("attn_output")),
            q_norm: r.f32(&name("attn_q_norm")),
            k_norm: r.f32(&name("attn_k_norm")),
            index: (layer < LAYERS).then(|| Index {
                q: r.matrix(&name("indexer.q_proj")),
                k: r.matrix(&name("indexer.k_proj")),
                q_norm: r.f32(&name("indexer.q_norm")),
                k_norm: r.f32(&name("indexer.k_norm")),
            }),
        }
    }

    /// `first` is the position of the first token in `x`. After a pass with `open`, call `keep`.
    pub fn forward(&self, pool: &Pool, state: &mut AttentionState, first: usize, x: &[f32], open: bool) -> Vec<f32> {
        let input = quantize_tokens(pool, x, HIDDEN);
        let mut q = linear_acts(pool, &self.q, &input);
        let mut k = linear_acts(pool, &self.k, &input);
        let v = linear_acts(pool, &self.v, &input);
        // Each head has 256 query values, then 256 gate values.
        pool.chunks(&mut q, 2 * HEADS * HEAD, &|t, q| {
            let rope = Rope::new(first + t);
            for head in q.chunks_mut(2 * HEAD) {
                rms_norm(&mut head[..HEAD], HEAD, self.q_norm);
                rope.apply(head);
            }
        });
        pool.chunks(&mut k, KV, &|t, k| {
            let rope = Rope::new(first + t);
            rms_norm(k, HEAD, self.k_norm);
            k.chunks_mut(HEAD).for_each(|head| rope.apply(head));
        });
        to_f16(&k, &mut state.keys[first * KV..][..k.len()]);
        to_f16(&v, &mut state.values[first * KV..][..v.len()]);

        let selected = self.select(pool, state, first, x, open);
        let state = &*state;
        let mut out = vec![0.0; x.len() / HIDDEN * HEADS * HEAD];
        pool.chunks(&mut out, JOB_HEADS * HEAD, &|job, out| {
            let (t, group) = (job / (HEADS / JOB_HEADS), job % (HEADS / JOB_HEADS));
            let q = &q[(t * HEADS + group * JOB_HEADS) * 2 * HEAD..][..JOB_HEADS * 2 * HEAD];
            attend(state, group * JOB_HEADS / (HEADS / 2), &selected[t], q, out);
        });
        linear(pool, &self.out, &out)
    }

    /// Adds the tokens to the index, and returns the positions that each token uses.
    pub fn select(
        &self,
        pool: &Pool,
        state: &mut AttentionState,
        first: usize,
        x: &[f32],
        open: bool,
    ) -> Vec<Vec<u32>> {
        let Some(index) = &self.index else {
            return (0..x.len() / HIDDEN).map(|t| (0..=(first + t) as u32).collect()).collect();
        };
        state.tails.clear();
        let input = quantize_tokens(pool, x, HIDDEN);
        let (mut q, k) = (linear_acts(pool, &index.q, &input), linear_acts(pool, &index.k, &input));
        const WIDTH: usize = INDEX_HEADS * INDEX;
        for (t, (q, k)) in q.chunks_mut(WIDTH).zip(k.chunks(INDEX)).enumerate() {
            let position = first + t;
            let rope = Rope::new(position);
            rms_norm(q, INDEX, index.q_norm);
            q.chunks_mut(INDEX).for_each(|head| rope.apply(head));
            add_scaled(&mut state.tail, k, 1.0);
            if position % BLOCK == BLOCK - 1 {
                let mut mean = state.tail.map(|v| v / BLOCK as f32);
                rms_norm(&mut mean, INDEX, index.k_norm);
                Rope::new(position + 1 - BLOCK).apply(&mut mean);
                to_f16(&mean, &mut state.blocks[position / BLOCK * INDEX..][..INDEX]);
                state.tail = [0.0; INDEX];
            }
            if open {
                state.tails.push(state.tail);
            }
        }
        let mut selected = vec![vec![]; q.len() / WIDTH];
        pool.chunks(&mut selected, 1, &|t, selected| {
            let end = first + t + 1;
            let blocks = end / BLOCK;
            selected[0] = if blocks <= MAX_BLOCKS {
                (0..end as u32).collect()
            } else {
                let best = best_blocks(&state.blocks[..blocks * INDEX], &q[t * WIDTH..][..WIDTH]);
                let tail = (blocks * BLOCK) as u32..end as u32;
                best.into_iter().flat_map(|b| b * BLOCK as u32..(b + 1) * BLOCK as u32).chain(tail).collect()
            };
        });
        selected
    }
}

fn best_blocks(blocks: &[u16], q: &[f32]) -> Vec<u32> {
    let mut key = [0.0; INDEX];
    let mut scores: Vec<(f32, u32)> = (0..)
        .zip(blocks.chunks(INDEX))
        .map(|(b, half)| {
            from_f16(half, &mut key);
            (q.chunks(INDEX).map(|q| dot(q, &key).max(0.0)).sum(), b)
        })
        .collect();
    scores.select_nth_unstable_by(MAX_BLOCKS, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    scores.truncate(MAX_BLOCKS);
    // The processor loads the keys faster in this sequence.
    scores.sort_unstable_by_key(|(_, b)| Reverse(*b));
    scores.into_iter().map(|(_, b)| b).collect()
}

/// Calculates the heads of one job. They use the key head `kv`.
fn attend(state: &AttentionState, kv: usize, positions: &[u32], q: &[f32], out: &mut [f32]) {
    let mut half = [0.0; HEAD];
    let mut scores = vec![0.0; JOB_HEADS * positions.len()];
    for (i, p) in positions.iter().enumerate() {
        from_f16(&state.keys[*p as usize * KV + kv * HEAD..][..HEAD], &mut half);
        for (h, q) in q.chunks(2 * HEAD).enumerate() {
            scores[h * positions.len() + i] = dot(&q[..HEAD], &half) / (HEAD as f32).sqrt();
        }
    }
    scores.chunks_mut(positions.len()).for_each(softmax);
    for (i, p) in positions.iter().enumerate() {
        from_f16(&state.values[*p as usize * KV + kv * HEAD..][..HEAD], &mut half);
        for (h, out) in out.chunks_mut(HEAD).enumerate() {
            add_scaled(out, &half, scores[h * positions.len() + i]);
        }
    }
    for (out, q) in out.chunks_mut(HEAD).zip(q.chunks(2 * HEAD)) {
        out.iter_mut().zip(&q[HEAD..]).for_each(|(o, gate)| *o *= sigmoid(*gate));
    }
}
