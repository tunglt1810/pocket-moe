//! The state of a chat, snapshots of it, and its file.

use super::Model;
use super::attention::AttentionState;
use super::engram::EngramState;
use super::gdn::GdnState;
use crate::format::{HIDDEN, VOCAB};
use crate::text::END_OF_TEXT;
use std::io::{self, Error, ErrorKind, Write};
use std::path::Path;

const WIDTH: usize = 4 * HIDDEN;

/// Change the number when the arithmetic of the model changes, because an old state is then wrong.
const MAGIC: &[u8; 8] = b"PMSTATE1";

pub(super) enum MixerState {
    Linear(GdnState),
    Sparse(AttentionState),
}

pub struct State {
    pub(super) tokens: usize,
    pub(super) mixers: Vec<MixerState>,
    pub(super) engram: EngramState,
    pub(super) draft: Draft,
    pub(super) pass: Option<Pass>,
}

/// The state of the MTP layer.
pub(super) struct Draft {
    pub(super) cache: AttentionState,
    pub(super) queue: Queue,
}

/// Tokens that the MTP layer must read.
#[derive(Clone)]
pub(super) struct Queue {
    pub(super) tokens: Vec<u32>,
    /// The streams of the token before each token, and of the last token.
    /// Empty if the layer already has the next token.
    pub(super) streams: Vec<f32>,
}

impl Queue {
    pub(super) fn new() -> Queue {
        Queue { tokens: vec![], streams: vec![0.0; WIDTH] }
    }

    pub(super) fn add(&mut self, tokens: &[u32], streams: &[f32]) {
        self.tokens.extend(&tokens[self.streams.is_empty() as usize..]);
        self.streams.extend(streams);
    }
}

/// A pass that read a token of the reply and then guesses. The reply did not confirm all guesses yet.
pub(super) struct Pass {
    pub(super) tokens: Vec<u32>,
    pub(super) confirmed: usize,
    pub(super) streams: Vec<f32>,
    pub(super) logits: Vec<f32>,
}

/// All of a state except the attention cache, which later tokens do not change.
pub struct Snapshot {
    tokens: usize,
    linear: Vec<GdnState>,
    tails: Vec<[f32; 128]>,
    engram: EngramState,
    draft: Queue,
}

impl Snapshot {
    pub fn tokens(&self) -> usize {
        self.tokens
    }
}

impl State {
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// If `token` is the next guess, confirms it and returns the logits after it.
    pub(super) fn confirm(&mut self, token: u32) -> Option<Vec<f32>> {
        let pass = self.pass.as_mut().filter(|p| p.tokens.get(p.confirmed) == Some(&token))?;
        pass.confirmed += 1;
        self.tokens += 1;
        Some(pass.logits[(pass.confirmed - 1) * VOCAB..][..VOCAB].to_vec())
    }

    /// Removes the guesses that the reply did not confirm.
    pub(super) fn settle(&mut self) {
        let Some(pass) = self.pass.take() else { return };
        for mixer in &mut self.mixers {
            match mixer {
                MixerState::Linear(s) => s.keep(pass.confirmed),
                MixerState::Sparse(s) => s.keep(pass.confirmed),
            }
        }
        let tokens = &pass.tokens[..pass.confirmed];
        self.engram.keep(tokens);
        self.draft.queue.add(tokens, &pass.streams[..pass.confirmed * WIDTH]);
    }

    pub fn snapshot(&mut self) -> Snapshot {
        self.settle();
        let (mut linear, mut tails) = (vec![], vec![]);
        for mixer in &self.mixers {
            match mixer {
                MixerState::Linear(s) => linear.push(s.clone()),
                MixerState::Sparse(s) => tails.push(s.tail),
            }
        }
        let draft = self.draft.queue.clone();
        Snapshot { tokens: self.tokens, linear, tails, engram: self.engram.clone(), draft }
    }

    /// Correct only if the tokens before the snapshot did not change after it.
    pub fn restore(&mut self, snapshot: &Snapshot) {
        let (mut linear, mut tails) = (snapshot.linear.iter(), snapshot.tails.iter());
        for mixer in &mut self.mixers {
            match mixer {
                MixerState::Linear(s) => s.clone_from(linear.next().expect("a snapshot has all layers")),
                MixerState::Sparse(s) => s.tail = *tails.next().expect("a snapshot has all layers"),
            }
        }
        self.engram = snapshot.engram.clone();
        self.draft.queue = snapshot.draft.clone();
        self.pass = None;
        self.tokens = snapshot.tokens;
    }

    /// Copies the attention cache for the first tokens. Then `restore` can use a snapshot of the other state.
    pub fn copy_cache(&mut self, other: &mut State, tokens: usize) {
        let copy = |to: &mut AttentionState, from: &mut AttentionState| {
            to.cache(tokens).into_iter().zip(from.cache(tokens)).for_each(|(to, from)| to.copy_from_slice(from));
        };
        for mixers in self.mixers.iter_mut().zip(&mut other.mixers) {
            if let (MixerState::Sparse(to), MixerState::Sparse(from)) = mixers {
                copy(to, from);
            }
        }
        copy(&mut self.draft.cache, &mut other.draft.cache);
    }

    pub fn clear(&mut self) {
        for mixer in &mut self.mixers {
            match mixer {
                MixerState::Linear(s) => *s = GdnState::new(),
                MixerState::Sparse(s) => s.tail = [0.0; 128],
            }
        }
        self.engram = EngramState::new();
        self.draft.queue = Queue::new();
        self.pass = None;
        self.tokens = 0;
    }

    /// Gives `f32` and `u16` parts in a fixed order to the functions.
    fn visit(
        &mut self,
        tokens: usize,
        floats: &mut dyn FnMut(&mut [f32]) -> io::Result<()>,
        halves: &mut dyn FnMut(&mut [u16]) -> io::Result<()>,
    ) -> io::Result<()> {
        for mixer in &mut self.mixers {
            match mixer {
                MixerState::Linear(s) => {
                    floats(&mut s.matrix)?;
                    floats(&mut s.conv)?;
                }
                MixerState::Sparse(s) => {
                    floats(&mut s.tail)?;
                    s.cache(tokens).into_iter().try_for_each(&mut *halves)?;
                }
            }
        }
        let draft = &mut self.draft;
        draft.cache.cache(tokens).into_iter().try_for_each(&mut *halves)?;
        floats(&mut draft.queue.streams)?;
        floats(&mut self.engram.conv)
    }
}

impl Model {
    fn state_header(&self, tokens: &[u32]) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend((self.revision.len() as u32).to_le_bytes());
        out.extend(self.revision.as_bytes());
        out.extend((tokens.len() as u32).to_le_bytes());
        out.extend(tokens.iter().flat_map(|t| t.to_le_bytes()));
        out
    }

    /// `tokens` are all tokens of the state. The last ones must be from `forward`.
    pub fn save_state(&self, state: &mut State, tokens: &[u32], path: &Path) -> io::Result<()> {
        assert!(state.tokens == tokens.len() && state.pass.is_none());
        self.follow(state)?;
        let out = std::cell::RefCell::new(self.state_header(tokens));
        state.visit(
            tokens.len(),
            &mut |v| Ok(out.borrow_mut().extend(v.iter().flat_map(|v| v.to_le_bytes()))),
            &mut |v| Ok(out.borrow_mut().extend(v.iter().flat_map(|v| v.to_le_bytes()))),
        )?;
        let mut out = out.into_inner();
        out.extend(checksum(&out).to_le_bytes());
        let partial = path.with_extension("partial");
        let mut file = std::fs::File::create(&partial)?;
        file.write_all(&out)?;
        file.sync_all()?;
        std::fs::rename(partial, path)
    }

    /// Loads a file of `save_state` and returns its tokens. After an error, the state is empty.
    pub fn load_state(&self, state: &mut State, path: &Path) -> io::Result<Vec<u32>> {
        let result = self.read_state(state, &std::fs::read(path)?);
        if result.is_err() {
            state.clear();
        }
        result
    }

    fn read_state(&self, state: &mut State, bytes: &[u8]) -> io::Result<Vec<u32>> {
        let damaged = || Error::new(ErrorKind::InvalidData, "the file is damaged or is for another model");
        let (bytes, sum) = bytes.split_last_chunk().ok_or_else(damaged)?;
        if u64::from_le_bytes(*sum) != checksum(bytes) {
            return Err(damaged());
        }
        let start = self.state_header(&[]).len();
        let count = bytes.get(start - 4..start).ok_or_else(damaged)?;
        let count = u32::from_le_bytes(count.try_into().unwrap()) as usize;
        let words = bytes.get(start..start + 4 * count).ok_or_else(damaged)?;
        let tokens: Vec<u32> = words.as_chunks().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        if tokens.is_empty() || count > self.context || !bytes.starts_with(&self.state_header(&tokens)) {
            return Err(damaged());
        }
        let rest = std::cell::Cell::new(&bytes[start + 4 * count..]);
        let take = |len: usize| {
            let (part, after) = rest.get().split_at_checked(len).ok_or_else(damaged)?;
            rest.set(after);
            Ok::<_, Error>(part)
        };
        state.visit(
            count,
            &mut |v| {
                let part = take(4 * v.len())?.as_chunks().0;
                v.iter_mut().zip(part).for_each(|(v, b)| *v = f32::from_le_bytes(*b));
                Ok(())
            },
            &mut |v| {
                let part = take(2 * v.len())?.as_chunks().0;
                v.iter_mut().zip(part).for_each(|(v, b)| *v = u16::from_le_bytes(*b));
                Ok(())
            },
        )?;
        if !rest.get().is_empty() {
            return Err(damaged());
        }
        state.engram.last = [tokens[count - 1], if count > 1 { tokens[count - 2] } else { END_OF_TEXT }];
        state.tokens = count;
        Ok(tokens)
    }
}

/// FNV-1a.
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |sum, b| (sum ^ *b as u64).wrapping_mul(0x100_0000_01b3))
}
