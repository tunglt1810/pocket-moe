//! Makes replies, and keeps snapshots so that a new request reads only new tokens.

use crate::model::{Logits, Model, Snapshot, State};
use crate::text::{END_OF_TEXT, IM_END, Part, Prompt, ReplyParser};
use std::io::{self, Error, ErrorKind};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const BATCH: usize = 512;
/// The system prompt, the last message, and the last reply.
const SNAPSHOTS: usize = 3;
/// The model reads a shorter system prompt again in a few seconds, so a file is not worth 66 MB of writes.
const MIN_SAVED_TOKENS: usize = 256;

pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub max_tokens: usize,
    pub stop: Vec<String>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Finish {
    Stop,
    Length,
    ToolCalls,
    Cancelled,
}

pub struct Reply {
    pub finish: Finish,
    pub prompt_tokens: usize,
    /// Prompt tokens that came from a snapshot.
    pub cached_tokens: usize,
    pub reply_tokens: usize,
    /// The time of the first token of the reply.
    pub start: Instant,
}

struct Chat {
    state: State,
    /// Tokens in the attention cache. A snapshot is valid for the first part of these tokens.
    tokens: Vec<u32>,
    /// In the order of their length. Chats with the same system prompt share its snapshot.
    snapshots: Vec<Arc<Snapshot>>,
}

impl Chat {
    /// The longest snapshot that agrees with the prompt.
    fn best(&self, prompt: &[u32]) -> Option<&Arc<Snapshot>> {
        let equal = self.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        // The model must read at least one token to make logits.
        let limit = equal.min(prompt.len() - 1);
        self.snapshots.iter().rfind(|s| s.tokens() <= limit)
    }

    /// Goes back to the longest snapshot that agrees with the prompt. Returns its number of tokens.
    fn restore(&mut self, prompt: &[u32]) -> usize {
        match self.best(prompt).cloned() {
            Some(snapshot) => self.state.restore(&snapshot),
            None => self.state.clear(),
        }
        self.tokens.truncate(self.state.tokens());
        // Later snapshots become invalid when the model reads new tokens.
        self.snapshots.retain(|s| s.tokens() <= self.tokens.len());
        self.tokens.len()
    }

    fn read(&mut self, model: &Model, tokens: &[u32]) -> io::Result<Vec<f32>> {
        let logits = model.forward(&mut self.state, tokens, Logits::Last)?;
        self.tokens.extend(tokens);
        Ok(logits)
    }

    fn snapshot(&mut self) {
        if self.snapshots.last().is_some_and(|s| s.tokens() == self.tokens.len()) {
            return;
        }
        if self.snapshots.len() == SNAPSHOTS {
            self.snapshots.remove(1);
        }
        self.snapshots.push(Arc::new(self.state.snapshot()));
    }
}

pub struct Generator {
    model: Model,
    /// The chat of the last request is at the end.
    chats: Vec<Chat>,
    max_chats: usize,
    saved: Option<PathBuf>,
    random: u64,
}

impl Generator {
    /// `saved` is the file for the state after the system prompt.
    pub fn new(model: Model, max_chats: usize, saved: Option<PathBuf>) -> Generator {
        let mut state = model.new_state();
        let loaded = saved.as_ref().and_then(|path| model.load_state(&mut state, path).ok());
        let chat = loaded.map(|tokens| Chat { snapshots: vec![Arc::new(state.snapshot())], tokens, state });
        let time = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |t| t.as_nanos());
        Generator { model, chats: chat.into_iter().collect(), max_chats, saved, random: time as u64 | 1 }
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    pub fn into_model(self) -> Model {
        self.model
    }

    /// Removes all chats.
    pub fn forget(&mut self) {
        self.chats.clear();
    }

    /// The next new chat replaces the chat of the last reply, not an older one.
    pub fn replace_last_first(&mut self) {
        if let Some(chat) = self.chats.pop() {
            self.chats.insert(0, chat);
        }
    }

    /// Calls `emit` with each part of the reply, and with an empty text after each batch of the prompt
    /// and after each token that completes no part. So `emit` can always stop the reply.
    pub fn run(
        &mut self,
        prompt: &Prompt,
        parser: &mut ReplyParser,
        sampling: &Sampling,
        emit: &mut dyn FnMut(Part) -> ControlFlow<()>,
    ) -> io::Result<Reply> {
        let (total, context) = (prompt.tokens.len(), self.model.context());
        if total >= context {
            let message = format!("the prompt has {total} tokens, and the context has {context}");
            return Err(Error::new(ErrorKind::InvalidInput, message));
        }
        let mut chat = self.take_chat(prompt);
        let result = self.reply(&mut chat, prompt, parser, sampling, emit);
        self.chats.push(chat);
        result
    }

    /// Takes the chat that this prompt continues, or makes a new one.
    fn take_chat(&mut self, prompt: &Prompt) -> Chat {
        let reuse = |(i, chat): (usize, &Chat)| chat.best(&prompt.tokens).map(|s| (s.tokens(), i));
        let found = self.chats.iter().enumerate().filter_map(reuse).max();
        let full = self.chats.len() >= self.max_chats;
        if let Some((tokens, i)) = found {
            // Two chats can have equal system prompts. Then the other chat must keep its history.
            let same = tokens > prompt.system_end || tokens == self.chats[i].tokens.len();
            if same || (full && i == 0) {
                return self.chats.remove(i);
            }
        }
        let mut chat = if full {
            self.chats.remove(0)
        } else {
            Chat { state: self.model.new_state(), tokens: vec![], snapshots: vec![] }
        };
        chat.tokens.clear();
        chat.snapshots.clear();
        if let Some((_, i)) = found {
            let other = &mut self.chats[i - full as usize];
            let snapshot = other.best(&prompt.tokens).expect("`found` has a snapshot").clone();
            chat.state.copy_cache(&mut other.state, snapshot.tokens());
            chat.tokens.extend(&other.tokens[..snapshot.tokens()]);
            chat.snapshots.push(snapshot);
        }
        chat
    }

    fn reply(
        &mut self,
        chat: &mut Chat,
        prompt: &Prompt,
        parser: &mut ReplyParser,
        sampling: &Sampling,
        emit: &mut dyn FnMut(Part) -> ControlFlow<()>,
    ) -> io::Result<Reply> {
        let (total, context) = (prompt.tokens.len(), self.model.context());
        let cached_tokens = chat.restore(&prompt.tokens);
        let mut reply = Reply {
            finish: Finish::Cancelled,
            prompt_tokens: total,
            cached_tokens,
            reply_tokens: 0,
            start: Instant::now(),
        };
        let mut logits = vec![];
        while chat.tokens.len() < total {
            let start = chat.tokens.len();
            let limits = [prompt.system_end, prompt.message_end, total];
            let next = limits.into_iter().filter(|l| *l > start).min().unwrap_or(total).min(start + BATCH);
            logits = chat.read(&self.model, &prompt.tokens[start..next])?;
            if next == prompt.system_end {
                // A request that stopped in the system prompt left a shorter snapshot. In the first place, it would
                // make `snapshot` remove the one of the full system prompt.
                chat.snapshots.clear();
                chat.snapshot();
                self.save(chat);
            } else if next == prompt.message_end {
                chat.snapshot();
            }
            if emit(Part::Text(String::new())).is_break() {
                // A client with a short timeout sends the same prompt again. It must not start from zero each time.
                chat.snapshot();
                return Ok(reply);
            }
        }

        let mut filter = StopFilter::new(&sampling.stop);
        let mut called = false;
        reply.start = Instant::now();
        reply.finish = loop {
            let token = pick(&logits, sampling, self.random());
            if token == IM_END || token == END_OF_TEXT {
                break Finish::Stop;
            }
            reply.reply_tokens += 1;
            let mut parts = parser.push(token);
            if parts.is_empty() {
                parts.push(Part::Text(String::new()));
            }
            for part in parts {
                let (part, stop) = match part {
                    Part::Text(text) => {
                        let (text, stop) = filter.push(&text);
                        (Part::Text(text), stop)
                    }
                    Part::ToolCall { .. } => {
                        called = true;
                        (part, false)
                    }
                    Part::Thinking(_) => (part, false),
                };
                if emit(part).is_break() {
                    return Ok(reply);
                }
                if stop {
                    reply.finish = Finish::Stop;
                    chat.snapshot();
                    return Ok(reply);
                }
            }
            if reply.reply_tokens >= sampling.max_tokens || chat.tokens.len() + 1 >= context {
                break Finish::Length;
            }
            chat.tokens.push(token);
            logits = self.model.next(&mut chat.state, token)?;
        };
        for part in parser.finish() {
            let part = if let Part::Text(text) = part { Part::Text(filter.push(&text).0) } else { part };
            let _ = emit(part);
        }
        let _ = emit(Part::Text(filter.finish()));
        if called && reply.finish == Finish::Stop {
            reply.finish = Finish::ToolCalls;
        }
        chat.snapshot();
        Ok(reply)
    }

    fn save(&self, chat: &mut Chat) {
        let Some(path) = self.saved.as_ref().filter(|_| chat.tokens.len() >= MIN_SAVED_TOKENS) else { return };
        if let Err(e) = self.model.save_state(&mut chat.state, &chat.tokens, path) {
            eprintln!("warning: cannot save the system prompt: {e}");
        }
    }

    /// A number from 0 to 1, without 1.
    fn random(&mut self) -> f32 {
        self.random ^= self.random << 13;
        self.random ^= self.random >> 7;
        self.random ^= self.random << 17;
        (self.random >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Selects a token. `random` is from 0 to 1, without 1.
pub fn pick(logits: &[f32], s: &Sampling, random: f32) -> u32 {
    let order = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]);
    let mut best: Vec<u32> = (0..logits.len() as u32).collect();
    let keep = if s.temperature <= 0.0 { 1 } else { s.top_k };
    if keep > 0 && keep < best.len() {
        best.select_nth_unstable_by(keep - 1, order);
        best.truncate(keep);
    }
    best.sort_unstable_by(order);
    if best.len() == 1 {
        return best[0];
    }
    let top = logits[best[0] as usize];
    let weight = |t: &u32| ((logits[*t as usize] - top) / s.temperature).exp() as f64;
    let sum: f64 = best.iter().map(weight).sum();
    let mut kept = 0.0;
    let count = best.iter().take_while(|t| {
        let more = kept == 0.0 || kept < s.top_p as f64 * sum;
        kept += if more { weight(t) } else { 0.0 };
        more
    });
    best.truncate(count.count());
    let mut left = random as f64 * kept;
    for token in &best {
        left -= weight(token);
        if left < 0.0 {
            return *token;
        }
    }
    best[best.len() - 1]
}

/// Ends the text before the first stop string. It holds text that can be the start of a stop string.
pub struct StopFilter<'a> {
    stop: &'a [String],
    held: String,
}

impl<'a> StopFilter<'a> {
    pub fn new(stop: &'a [String]) -> StopFilter<'a> {
        StopFilter { stop, held: String::new() }
    }

    /// Returns the text that is safe to send, and true after a stop string.
    pub fn push(&mut self, text: &str) -> (String, bool) {
        self.held.push_str(text);
        if let Some(at) = self.stop.iter().filter_map(|s| self.held.find(s.as_str())).min() {
            self.held.truncate(at);
            return (std::mem::take(&mut self.held), true);
        }
        let starts = self.held.char_indices().map(|(i, _)| i);
        let hold = starts.clone().find(|i| self.stop.iter().any(|s| s.starts_with(&self.held[*i..])));
        let rest = self.held.split_off(hold.unwrap_or(self.held.len()));
        (std::mem::replace(&mut self.held, rest), false)
    }

    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}
