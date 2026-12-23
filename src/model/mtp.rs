//! The MTP layer of Qwen4. From the streams of a token and the next token, it guesses the token after them.

use super::attention::{Attention, AttentionState};
use super::hyper::Hyper;
use super::moe::Moe;
use super::ops::*;
use crate::format::{HIDDEN, INNER, LAYERS, Resident};
use crate::kernels::{Act, Matrix};
use crate::pool::Pool;

const WIDTH: usize = 4 * HIDDEN;

pub struct Mtp<'a> {
    token_norm: &'a [f32],
    stream_norm: &'a [f32],
    /// Its input has the token, then one stream.
    join: Matrix<'a>,
    mixer_hyper: Hyper<'a>,
    mixer: Attention<'a>,
    moe_hyper: Hyper<'a>,
    moe: Moe<'a>,
    /// This layer has 4-bit experts that stay in memory. Each matrix has the rows of all experts.
    gate: Matrix<'a>,
    up: Matrix<'a>,
    down: Matrix<'a>,
    last_hyper: Hyper<'a>,
    /// The output head for the most frequent tokens only.
    head: Matrix<'a>,
    vocabulary: &'a [i64],
}

impl<'a> Mtp<'a> {
    pub fn new(r: &'a Resident) -> Mtp<'a> {
        let name = |n: &str| format!("blk.{LAYERS}.{n}");
        Mtp {
            token_norm: r.f32(&name("nextn.enorm.weight")),
            stream_norm: r.f32(&name("nextn.hnorm.weight")),
            join: r.matrix(&name("nextn.eh_proj.weight")),
            mixer_hyper: Hyper::new(r, &name("hc_attn")),
            mixer: Attention::new(r, LAYERS),
            moe_hyper: Hyper::new(r, &name("hc_ffn")),
            moe: Moe::new(r, LAYERS),
            gate: r.matrix(&name("ffn_gate_exps.weight")),
            up: r.matrix(&name("ffn_up_exps.weight")),
            down: r.matrix(&name("ffn_down_exps.weight")),
            last_hyper: Hyper::new(r, &name("nextn.hc_head")),
            head: r.matrix("draft_output.weight"),
            vocabulary: r.i64("draft_vocabulary"),
        }
    }

    /// Adds tokens to the attention cache, and returns the input of `finish`.
    /// `before` has the streams of the token before each token, and `first` is the position of the first one.
    pub fn read(
        &self,
        pool: &Pool,
        state: &mut AttentionState,
        first: usize,
        embedded: &[f32],
        before: &[f32],
    ) -> Vec<f32> {
        let mut pairs = vec![0.0; 2 * before.len()];
        pool.chunks(&mut pairs, 8 * HIDDEN, &|t, pairs| {
            for (s, pair) in pairs.chunks_mut(2 * HIDDEN).enumerate() {
                let (token, stream) = pair.split_at_mut(HIDDEN);
                token.copy_from_slice(&embedded[t * HIDDEN..][..HIDDEN]);
                rms_norm(token, HIDDEN, self.token_norm);
                stream.copy_from_slice(&before[t * WIDTH + s * HIDDEN..][..HIDDEN]);
                rms_norm(stream, HIDDEN, &self.stream_norm[s * HIDDEN..][..HIDDEN]);
            }
        });
        let mut streams = linear(pool, &self.join, &pairs);
        let (x, weights) = self.mixer_hyper.forward(pool, &streams);
        let out = self.mixer.forward(pool, state, first, &x, false);
        inject(pool, &mut streams, &out, &weights);
        streams
    }

    /// Completes the streams of one token. Returns the best next token and its probability.
    pub fn finish(&self, pool: &Pool, streams: &mut [f32]) -> (u32, f32) {
        let (x, weights) = self.moe_hyper.forward(pool, streams);
        let input = quantize_tokens(pool, &x, HIDDEN);
        let mut out = self.moe.shared(pool, &x, &input);
        for (e, users) in self.moe.users(pool, &x).iter().enumerate().filter(|(_, u)| !u.is_empty()) {
            let part = |w: &Matrix, input: &[Act]| {
                let rows = w.rows() / crate::format::EXPERTS;
                linear_acts(pool, &w.part(e * rows..(e + 1) * rows), input)
            };
            let (mut inner, up) = (part(&self.gate, &input), part(&self.up, &input));
            inner.iter_mut().zip(&up).for_each(|(g, u)| *g = silu(*g) * u);
            add_scaled(&mut out, &part(&self.down, &quantize_tokens(pool, &inner, INNER)), users[0].weight);
        }
        inject(pool, streams, &out, &weights);
        let mut scores = linear(pool, &self.head, &self.last_hyper.forward(pool, streams).0);
        let best = (0..scores.len()).max_by(|a, b| scores[*a].total_cmp(&scores[*b])).unwrap_or(0);
        softmax(&mut scores);
        (self.vocabulary[best] as u32, scores[best])
    }
}
