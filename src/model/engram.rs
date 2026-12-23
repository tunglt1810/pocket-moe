//! Adds features of token pairs and triples to all streams before layer 1.

use super::ops::*;
use crate::format::{ENGRAM_WIDTH, HIDDEN, Resident};
use crate::kernels::Matrix;
use crate::pool::Pool;
use crate::store::Store;
use crate::text::END_OF_TEXT;
use std::io;

const WIDTH: usize = 4 * HIDDEN;
const DILATION: usize = 3;

pub struct Engram<'a> {
    key: Matrix<'a>,
    value: Matrix<'a>,
    norm_key: &'a [f32],
    norm_query: &'a [f32],
    norm_conv: &'a [f32],
    conv: Vec<f32>,
    multipliers: &'a [i64],
    sizes: &'a [i64],
    offsets: &'a [i64],
}

#[derive(Clone)]
pub struct EngramState {
    /// The last token and the token before it. `END_OF_TEXT` replaces missing history.
    pub(super) last: [u32; 2],
    pub(super) conv: Vec<f32>,
}

impl EngramState {
    #[allow(clippy::new_without_default)]
    pub fn new() -> EngramState {
        EngramState { last: [END_OF_TEXT; 2], conv: vec![0.0; 3 * DILATION * WIDTH] }
    }

    /// Keeps only these tokens, the first ones of a pass.
    pub fn keep(&mut self, tokens: &[u32]) {
        tokens.iter().for_each(|t| self.last = [*t, self.last[0]]);
        forget(&mut self.conv, WIDTH, tokens.len(), DILATION);
    }
}

impl<'a> Engram<'a> {
    pub fn new(r: &'a Resident) -> Engram<'a> {
        let name = |n: &str| format!("blk.1.ple_{n}.weight");
        Engram {
            key: r.matrix(&name("key")),
            value: r.matrix(&name("value")),
            norm_key: r.f32(&name("norm_key")),
            norm_query: r.f32(&name("norm_query")),
            norm_conv: r.f32(&name("norm_conv")),
            conv: conv_weights(r.f32(&name("conv1d"))),
            multipliers: r.i64("ple.layer_multipliers"),
            sizes: r.i64("ple.head_vocab_sizes"),
            offsets: r.i64("ple.head_offsets"),
        }
    }

    /// The first 8 rows are for the pair, and the other 8 rows are for the triple.
    fn rows(&self, last: &mut [u32; 2], token: u32) -> impl Iterator<Item = u64> {
        let [one, two] = *last;
        let two = if one == END_OF_TEXT { END_OF_TEXT } else { two };
        *last = [token, one];
        let m = self.multipliers;
        let pair = (token as i64 * m[0]) ^ (one as i64 * m[1]);
        let triple = pair ^ (two as i64 * m[2]);
        let heads = self.sizes.iter().zip(self.offsets).enumerate();
        heads.map(move |(i, (size, offset))| ((if i < 8 { pair } else { triple }) % size + offset) as u64)
    }

    /// Returns the values to add to the streams. Then call `keep`.
    pub fn forward(
        &self,
        pool: &Pool,
        store: &Store,
        state: &mut EngramState,
        tokens: &[u32],
        streams: &[f32],
    ) -> io::Result<Vec<f32>> {
        let mut rows = Vec::with_capacity(tokens.len() * HIDDEN / ENGRAM_WIDTH);
        let mut last = state.last;
        tokens.iter().for_each(|t| rows.extend(self.rows(&mut last, *t)));
        let mut features = vec![0.0; tokens.len() * HIDDEN];
        store.engram_rows(&rows, &mut features)?;

        let input = quantize_tokens(pool, &features, HIDDEN);
        let (mut key, value) = (linear_acts(pool, &self.key, &input), linear_acts(pool, &self.value, &input));
        pool.chunks(&mut key, WIDTH, &|t, key| {
            rms_norm(key, HIDDEN, self.norm_key);
            let mut query = streams[t * WIDTH..][..WIDTH].to_vec();
            rms_norm(&mut query, HIDDEN, self.norm_query);
            for (key, query) in key.chunks_mut(HIDDEN).zip(query.chunks(HIDDEN)) {
                let gate = dot(key, query) / (HIDDEN as f32).sqrt();
                let gate = sigmoid(gate.abs().max(1e-6).sqrt().copysign(gate));
                key.iter_mut().zip(&value[t * HIDDEN..]).for_each(|(k, v)| *k = gate * v);
            }
        });
        let mut out = key;
        let mut normed = out.clone();
        pool.chunks(&mut normed, WIDTH, &|_, x| rms_norm(x, HIDDEN, self.norm_conv));
        let local = causal_conv(pool, &self.conv, &mut state.conv, &normed, DILATION);
        add_scaled(&mut out, &local, 1.0);
        Ok(out)
    }
}
