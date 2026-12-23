//! Gated mix of the four residual streams.

use super::ops::*;
use crate::format::{HIDDEN, Resident};
use crate::kernels::Matrix;
use crate::pool::Pool;

const WIDTH: usize = 4 * HIDDEN;
const LOW: usize = 256;
/// One token has work for four threads.
const PART: usize = HIDDEN / 4;

pub struct Hyper<'a> {
    norm: &'a [f32],
    /// 256 rows for the mix, then four rows for the weights that add the output of the block.
    /// The last mixer of the model and of the MTP layer has no block after it, so it has no such rows.
    down: Matrix<'a>,
    up: Matrix<'a>,
}

impl<'a> Hyper<'a> {
    pub fn new(r: &'a Resident, name: &str) -> Hyper<'a> {
        let down = if name.ends_with("attn") || name.ends_with("ffn") { "down_inject" } else { "down" };
        Hyper {
            norm: r.f32(&format!("{name}_norm.weight")),
            down: r.matrix(&format!("{name}_{down}.weight")),
            up: r.matrix(&format!("{name}_up.weight")),
        }
    }

    /// Returns the input of the block, and four weights for each token to add the output of the block.
    pub fn forward(&self, pool: &Pool, streams: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut normed = streams.to_vec();
        pool.chunks(&mut normed, WIDTH, &|_, x| rms_norm(x, HIDDEN, self.norm));
        let (mut low, mut weights) = (vec![], vec![]);
        for row in linear(pool, &self.down, &normed).chunks(self.down.rows()) {
            low.extend(row[..LOW].iter().map(|v| silu(v / 4.0)));
            weights.extend(row[LOW..].iter().map(|v| 2.0 * sigmoid(v / 4.0)));
        }
        let mix = linear(pool, &self.up, &low);
        let mut out = vec![0.0; streams.len() / 4];
        pool.chunks(&mut out, PART, &|job, out| {
            let (t, first) = (job * PART / HIDDEN, job * PART % HIDDEN);
            let streams = normed[t * WIDTH..][..WIDTH].chunks(HIDDEN);
            for (x, mix) in streams.zip(mix[t * WIDTH..][..WIDTH].chunks(HIDDEN)) {
                for ((o, x), m) in out.iter_mut().zip(&x[first..]).zip(&mix[first..]) {
                    *o += 0.25 * x * sigmoid(*m);
                }
            }
        });
        (out, weights)
    }
}
