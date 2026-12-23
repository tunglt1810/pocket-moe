//! `GET /status`: numbers that show whether the server works.

use crate::generate::{Finish, Reply};
use serde_json::{Value, json};
use std::io::{self, ErrorKind};
use std::time::Instant;

/// The numbers behind `GET /status`. They contain no text of a chat.
#[derive(Default)]
pub(super) struct Status {
    pub(super) waiting: usize,
    pub(super) work: Option<Work>,
    replies: u64,
    errors: u64,
    tokens: usize,
    last: Option<Last>,
}

pub(super) struct Work {
    pub(super) progress: Instant,
    /// The time of the first text of the reply.
    pub(super) writing: Option<Instant>,
    /// The parts after that time. The generator sends about one part for each token.
    pub(super) parts: usize,
}

struct Last {
    end: Instant,
    tokens: usize,
    speed: f64,
}

impl Status {
    pub(super) fn json(&self) -> Value {
        let state = match &self.work {
            None => "idle",
            Some(Work { writing: None, .. }) => "reading",
            Some(_) => "writing",
        };
        json!({
            "state": state,
            "seconds_without_progress": self.work.as_ref().map_or(0, |w| w.progress.elapsed().as_secs()),
            "waiting": self.waiting,
            "replies": self.replies,
            "errors": self.errors,
            "total_tokens": self.tokens,
            "reply": self.work.as_ref().and_then(|w| w.writing.map(|start| json!({
                "tokens": w.parts,
                "tokens_per_second": speed(w.parts, start),
            }))),
            "last_reply": self.last.as_ref().map(|l| json!({
                "seconds_ago": l.end.elapsed().as_secs(),
                "tokens": l.tokens,
                "tokens_per_second": l.speed,
            })),
        })
    }

    pub(super) fn end(&mut self, result: &io::Result<Reply>) {
        self.work = None;
        match result {
            Ok(reply) if reply.finish != Finish::Cancelled => {
                self.replies += 1;
                self.tokens += reply.reply_tokens;
                self.last = Some(Last {
                    end: Instant::now(),
                    tokens: reply.reply_tokens,
                    speed: speed(reply.reply_tokens, reply.start),
                });
            }
            Err(e) if e.kind() != ErrorKind::InvalidInput => self.errors += 1,
            _ => {}
        }
    }
}

/// `start` is the time of the first token, so that token does not count.
fn speed(tokens: usize, start: Instant) -> f64 {
    tokens.saturating_sub(1) as f64 / start.elapsed().as_secs_f64().max(1e-3)
}
