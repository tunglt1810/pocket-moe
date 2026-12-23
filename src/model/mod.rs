//! The layers of Qwen4 and their state.

pub mod attention;
pub mod engram;
pub mod gdn;
pub mod hyper;
pub mod moe;
pub mod mtp;
pub mod ops;
mod state;

pub use state::{Snapshot, State};

use crate::format::{EXPERTS, HIDDEN, LAYERS, ModelFile, Resident, VOCAB};
use crate::kernels::Matrix;
use crate::pool::Pool;
use crate::store::{Store, StoreStats};
use attention::{Attention, AttentionState};
use engram::{Engram, EngramState};
use gdn::{Gdn, GdnState};
use hyper::Hyper;
use moe::Moe;
use mtp::Mtp;
use ops::{inject, linear};
use state::{Draft, MixerState, Pass, Queue};
use std::io::{self, Error, ErrorKind};
use std::path::Path;

const COMPUTE_THREADS: usize = 4;
const READER_THREADS: usize = 4;
const ENGRAM_LAYER: usize = 1;
/// More tokens than this use almost all experts of a layer.
const PREFETCH_TOKENS: usize = 100;
/// Tokens that the MTP layer reads together. The first guess of a reply must not wait for the full prompt.
const QUEUE: usize = 16;
const MAX_GUESSES: usize = 7;
/// A pass must read more experts from flash for each guess, so an uncertain guess makes the reply slower.
const LIKELY: f32 = 0.7;
/// After a guess with a lower probability, the next guess is usually wrong.
const SURE: f32 = 0.8;

enum Mixer<'a> {
    Linear(Gdn<'a>),
    Sparse(Attention<'a>),
}

struct Layer<'a> {
    mixer_hyper: Hyper<'a>,
    mixer: Mixer<'a>,
    moe_hyper: Hyper<'a>,
    moe: Moe<'a>,
}

pub enum Logits {
    Last,
    All,
}

pub struct Model {
    layers: Vec<Layer<'static>>,
    engram: Engram<'static>,
    last_hyper: Hyper<'static>,
    head: Matrix<'static>,
    mtp: Mtp<'static>,
    pub store: Store,
    pool: Pool,
    context: usize,
    revision: String,
}

impl Model {
    /// The weights stay in memory until the process ends.
    pub fn open(path: &Path, context: usize, cache_bytes: usize) -> io::Result<Model> {
        let file = ModelFile::open(path)?;
        let r: &'static Resident = Box::leak(Box::new(file.load_resident()?));
        let layer = |i| Layer {
            mixer_hyper: Hyper::new(r, &format!("blk.{i}.hc_attn")),
            mixer: if i % 4 == 3 { Mixer::Sparse(Attention::new(r, i)) } else { Mixer::Linear(Gdn::new(r, i)) },
            moe_hyper: Hyper::new(r, &format!("blk.{i}.hc_ffn")),
            moe: Moe::new(r, i),
        };
        Ok(Model {
            layers: (0..LAYERS).map(layer).collect(),
            engram: Engram::new(r),
            last_hyper: Hyper::new(r, "output_hc"),
            head: r.matrix("output.weight"),
            mtp: Mtp::new(r),
            store: Store::new(&file, cache_bytes, READER_THREADS)?,
            pool: Pool::new(COMPUTE_THREADS),
            context,
            revision: file.header.revision,
        })
    }

    pub fn new_state(&self) -> State {
        let mixer = |l: &Layer| match l.mixer {
            Mixer::Linear(_) => MixerState::Linear(GdnState::new()),
            Mixer::Sparse(_) => MixerState::Sparse(AttentionState::new(self.context)),
        };
        let draft = Draft { cache: AttentionState::new(self.context), queue: Queue::new() };
        State {
            tokens: 0,
            mixers: self.layers.iter().map(mixer).collect(),
            engram: EngramState::new(),
            draft,
            pass: None,
        }
    }

    pub fn context(&self) -> usize {
        self.context
    }

    pub fn stats(&self) -> StoreStats {
        self.store.stats()
    }

    /// Adds the tokens to the state. Do not use the state again after a read error.
    pub fn forward(&self, state: &mut State, tokens: &[u32], logits: Logits) -> io::Result<Vec<f32>> {
        state.settle();
        let (streams, logits) = self.pass(state, tokens, logits, false)?;
        state.tokens += tokens.len();
        state.engram.keep(tokens);
        state.draft.queue.add(tokens, &streams);
        if state.draft.queue.tokens.len() >= QUEUE {
            self.follow(state)?;
        }
        Ok(logits)
    }

    /// Adds one token of a reply, and returns the logits after it. The same pass also reads guesses of the next
    /// tokens. If a guess is correct, the call for this token is free.
    pub fn next(&self, state: &mut State, token: u32) -> io::Result<Vec<f32>> {
        if let Some(logits) = state.confirm(token) {
            return Ok(logits);
        }
        state.settle();
        let mut tokens = vec![token];
        tokens.extend(self.guess(state, token)?);
        if tokens.len() == 1 {
            return self.forward(state, &tokens, Logits::Last);
        }
        let (streams, logits) = self.pass(state, &tokens, Logits::All, true)?;
        state.pass = Some(Pass { tokens, confirmed: 0, streams, logits });
        Ok(state.confirm(token).expect("the pass has the token"))
    }

    /// The tokens that probably come after `token`.
    fn guess(&self, state: &mut State, token: u32) -> io::Result<Vec<u32>> {
        let most = MAX_GUESSES.min(self.context.saturating_sub(state.tokens + 1));
        if most == 0 {
            return Ok(vec![]);
        }
        state.draft.queue.tokens.push(token);
        let mut streams = self.read_queue(state, state.tokens + 1)?;
        streams.drain(..streams.len() - 4 * HIDDEN);
        let cache = &mut state.draft.cache;
        let mut guesses = vec![];
        loop {
            let (guess, probability) = self.mtp.finish(&self.pool, &mut streams);
            if probability >= LIKELY {
                guesses.push(guess);
            }
            if probability < SURE || guesses.len() == most {
                break;
            }
            let mut embedded = vec![0.0; HIDDEN];
            self.store.embeddings(&[guess], &mut embedded)?;
            streams = self.mtp.read(&self.pool, cache, state.tokens + guesses.len(), &embedded, &streams);
        }
        Ok(guesses)
    }

    /// Lets the MTP layer read all tokens of the state.
    fn follow(&self, state: &mut State) -> io::Result<()> {
        let last = state.draft.queue.tokens.len() * 4 * HIDDEN;
        if last > 0 {
            let streams = state.draft.queue.streams.split_off(last);
            self.read_queue(state, state.tokens)?;
            state.draft.queue.streams = streams;
        }
        Ok(())
    }

    /// `end` is the position after the last token of the queue.
    fn read_queue(&self, state: &mut State, end: usize) -> io::Result<Vec<f32>> {
        let Draft { cache, queue } = &mut state.draft;
        let (tokens, streams) = (std::mem::take(&mut queue.tokens), std::mem::take(&mut queue.streams));
        let mut embedded = vec![0.0; tokens.len() * HIDDEN];
        self.store.embeddings(&tokens, &mut embedded)?;
        Ok(self.mtp.read(&self.pool, cache, end - tokens.len(), &embedded, &streams))
    }

    /// Returns the streams and the logits. With `open`, the state can later remove some of the tokens.
    fn pass(&self, state: &mut State, tokens: &[u32], logits: Logits, open: bool) -> io::Result<(Vec<f32>, Vec<f32>)> {
        if state.tokens + tokens.len() > self.context {
            return Err(Error::new(ErrorKind::InvalidInput, "the chat is longer than the context"));
        }
        if tokens.iter().any(|t| *t as usize >= VOCAB) {
            return Err(Error::new(ErrorKind::InvalidInput, "the token is not in the vocabulary"));
        }
        let mut embedded = vec![0.0; tokens.len() * HIDDEN];
        self.store.embeddings(tokens, &mut embedded)?;
        let mut streams: Vec<f32> = embedded.chunks(HIDDEN).flat_map(|e| [e; 4]).flatten().copied().collect();
        for layer in 0..LAYERS {
            if tokens.len() > PREFETCH_TOKENS && layer + 1 < LAYERS {
                self.store.prefetch(layer + 1, 0..EXPERTS);
            }
            self.layer(state, layer, tokens, &mut streams, open)?;
        }
        let first = match logits {
            Logits::Last => streams.len() - 4 * HIDDEN,
            Logits::All => 0,
        };
        let (last, _) = self.last_hyper.forward(&self.pool, &streams[first..]);
        let logits = linear(&self.pool, &self.head, &last);
        Ok((streams, logits))
    }

    pub fn layer(
        &self,
        state: &mut State,
        index: usize,
        tokens: &[u32],
        streams: &mut [f32],
        open: bool,
    ) -> io::Result<()> {
        let (pool, layer) = (&self.pool, &self.layers[index]);
        if index == ENGRAM_LAYER {
            let features = self.engram.forward(pool, &self.store, &mut state.engram, tokens, streams)?;
            ops::add_scaled(streams, &features, 1.0);
        }
        let (x, weights) = layer.mixer_hyper.forward(pool, streams);
        if tokens.len() == 1 {
            // The mixer changes the streams only a little, so flash can work at the same time.
            let (x, _) = layer.moe_hyper.forward(pool, streams);
            self.store.prefetch(index, layer.moe.guess(pool, &x).into_iter());
        }
        let out = match (&layer.mixer, &mut state.mixers[index]) {
            (Mixer::Linear(part), MixerState::Linear(s)) => part.forward(pool, s, &x, open),
            (Mixer::Sparse(part), MixerState::Sparse(s)) => part.forward(pool, s, state.tokens, &x, open),
            _ => unreachable!("`new_state` makes the state from the same layers"),
        };
        inject(pool, streams, &out, &weights);
        let (x, weights) = layer.moe_hyper.forward(pool, streams);
        let out = layer.moe.forward(pool, &self.store, index, &x)?;
        inject(pool, streams, &out, &weights);
        Ok(())
    }
}
