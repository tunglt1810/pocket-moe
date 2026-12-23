//! The router, the shared expert, and the sum of the experts of each token.

use super::ops::*;
use crate::format::{EXPERTS, GATE_BYTES, HIDDEN, INNER, Resident};
use crate::kernels::{Act, BOOKS, Matrix, book_row_bytes, book_rows, quantize};
use crate::pool::{Parts, Pool};
use crate::store::Store;
use std::io;

/// Experts for each token.
const USED: usize = 8;
/// With more guesses, the reads of wrong experts cost more time than the correct guesses save.
const GUESSES: usize = 6;
/// An expert has 16 jobs for the gate and up matrices, and 16 jobs for the down matrix.
const JOBS: usize = 16;
const GATE_ROWS: usize = 2 * INNER / JOBS;
const DOWN_ROWS: usize = HIDDEN / JOBS;

pub struct Moe<'a> {
    router: &'a [f32],
    shared_gate: &'a [f32],
    gate: Matrix<'a>,
    up: Matrix<'a>,
    down: Matrix<'a>,
}

/// A token that uses an expert.
pub struct User {
    pub token: usize,
    /// Position of the result in the output.
    pub place: usize,
    pub weight: f32,
}

impl<'a> Moe<'a> {
    pub fn new(r: &'a Resident, layer: usize) -> Moe<'a> {
        let name = |n: &str| format!("blk.{layer}.ffn_{n}.weight");
        Moe {
            router: r.f32(&name("gate_inp")),
            shared_gate: r.f32(&name("gate_inp_shexp")),
            gate: r.matrix(&name("gate_shexp")),
            up: r.matrix(&name("up_shexp")),
            down: r.matrix(&name("down_shexp")),
        }
    }

    /// The experts that the router selects for an input that is almost the input of `forward`.
    pub fn guess(&self, pool: &Pool, x: &[f32]) -> Vec<usize> {
        best(&linear_f32(pool, self.router, x, HIDDEN), GUESSES)
    }

    /// The tokens that use each expert.
    pub fn users(&self, pool: &Pool, x: &[f32]) -> Vec<Vec<User>> {
        let mut users: Vec<Vec<User>> = (0..EXPERTS).map(|_| vec![]).collect();
        for (t, scores) in linear_f32(pool, self.router, x, HIDDEN).chunks(EXPERTS).enumerate() {
            for (i, (e, weight)) in route(scores, USED).enumerate() {
                users[e].push(User { token: t, place: t * USED + i, weight });
            }
        }
        users
    }

    /// The output of the shared expert.
    pub fn shared(&self, pool: &Pool, x: &[f32], input: &[Act]) -> Vec<f32> {
        let mut inner = linear_acts(pool, &self.gate, input);
        let up = linear_acts(pool, &self.up, input);
        inner.iter_mut().zip(&up).for_each(|(g, u)| *g = silu(*g) * u);
        let mut out = linear(pool, &self.down, &inner);
        let gates = linear_f32(pool, self.shared_gate, x, HIDDEN);
        for (out, gate) in out.chunks_mut(HIDDEN).zip(gates) {
            let gate = sigmoid(gate);
            out.iter_mut().for_each(|v| *v *= gate);
        }
        out
    }

    pub fn forward(&self, pool: &Pool, store: &Store, layer: usize, x: &[f32]) -> io::Result<Vec<f32>> {
        let users = self.users(pool, x);
        let wanted: Vec<u8> = (0..=255).filter(|e| !users[*e as usize].is_empty()).collect();
        let wanted = store.begin(layer, &wanted);
        let input = quantize_tokens(pool, x, HIDDEN);
        let mut out = self.shared(pool, x, &input);

        // The experts arrive in any order. The sum has a fixed order, so equal input gives equal output.
        let mut terms = vec![0.0; USED * out.len()];
        store.finish(wanted, &mut |arrived| {
            let batch: Vec<_> = arrived.iter().map(|(e, weights)| (*weights, &users[*e as usize][..])).collect();
            experts(pool, &batch, &input, &mut terms);
        })?;
        pool.chunks(&mut out, HIDDEN, &|t, out| {
            terms[t * USED * HIDDEN..][..USED * HIDDEN].chunks(HIDDEN).for_each(|term| add_scaled(out, term, 1.0));
        });
        Ok(out)
    }
}

/// Writes the output of each expert for all its tokens. One parallel step has the jobs of all experts.
pub fn experts(pool: &Pool, batch: &[(&[u8], &[User])], input: &[Act], out: &mut [f32]) {
    /// The rows of one job from a matrix with its books at the start.
    fn rows(matrix: &[u8], cols: usize, job: usize, count: usize) -> (&[u8; BOOKS], &[u8]) {
        let (books, rows) = matrix.split_first_chunk().expect("the matrix has books");
        let size = count * book_row_bytes(cols);
        (books, &rows[job * size..][..size])
    }
    // The first of the positions of an expert in a list with one entry for each user.
    let first: Vec<usize> =
        batch.iter().scan(0, |n, (_, users)| Some(std::mem::replace(n, *n + users.len()))).collect();
    let users: usize = batch.iter().map(|(_, users)| users.len()).sum();

    // For each user, 512 gate values and 512 up values.
    let mut pairs = vec![0.0; users * 2 * INNER];
    let parts = Parts::new(&mut pairs);
    pool.run(batch.len() * JOBS, &|job| {
        let (e, job) = (job / JOBS, job % JOBS);
        let (weights, users) = batch[e];
        let (up, part) = (job / (JOBS / 2), job % (JOBS / 2));
        let (books, rows) = rows(&weights[up * GATE_BYTES..][..GATE_BYTES], HIDDEN, part, GATE_ROWS);
        let xs: Vec<&Act> = users.iter().map(|u| &input[u.token]).collect();
        let mut result = vec![0.0; GATE_ROWS * xs.len()];
        book_rows(books, rows, HIDDEN, &xs, &mut result);
        for u in 0..users.len() {
            // SAFETY: each job has its own rows, and each user has its own place.
            let out = unsafe { parts.get((first[e] + u) * 2 * INNER + job * GATE_ROWS, GATE_ROWS) };
            out.iter_mut().zip(result.chunks(xs.len())).for_each(|(o, r)| *o = r[u]);
        }
    });
    let inner = acts(pool, users, &|u| {
        let (gate, up) = pairs[u * 2 * INNER..][..2 * INNER].split_at(INNER);
        quantize(&std::array::from_fn::<f32, INNER, _>(|i| silu(gate[i]) * up[i]))
    });
    let parts = Parts::new(out);
    pool.run(batch.len() * JOBS, &|job| {
        let (e, job) = (job / JOBS, job % JOBS);
        let (weights, users) = batch[e];
        let (books, rows) = rows(&weights[2 * GATE_BYTES..], INNER, job, DOWN_ROWS);
        let xs: Vec<&Act> = inner[first[e]..][..users.len()].iter().collect();
        let mut result = vec![0.0; DOWN_ROWS * xs.len()];
        book_rows(books, rows, INNER, &xs, &mut result);
        for (u, user) in users.iter().enumerate() {
            // SAFETY: as above.
            let out = unsafe { parts.get(user.place * HIDDEN + job * DOWN_ROWS, DOWN_ROWS) };
            out.iter_mut().zip(result.chunks(xs.len())).for_each(|(o, r)| *o = r[u] * user.weight);
        }
    });
}

fn best(scores: &[f32], count: usize) -> Vec<usize> {
    let mut best: Vec<usize> = (0..scores.len()).collect();
    best.select_nth_unstable_by(count, |a, b| scores[*b].total_cmp(&scores[*a]));
    best.truncate(count);
    best
}

/// The best experts and their weights, which add to 1.
fn route(scores: &[f32], used: usize) -> impl Iterator<Item = (usize, f32)> {
    let best = best(scores, used);
    let mut weights: Vec<f32> = best.iter().map(|e| scores[*e]).collect();
    softmax(&mut weights);
    best.into_iter().zip(weights)
}
