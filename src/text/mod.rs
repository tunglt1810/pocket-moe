//! Tokenizer, chat template, and reply parser.

mod reply;
mod template;

pub use reply::{Part, ReplyParser};
pub use template::{Message, Prompt, Thinking};

use serde_json::{Value, json};
use std::collections::HashMap;
use tokenizers::Tokenizer;

pub const END_OF_TEXT: u32 = 248_044;
pub const IM_END: u32 = 248_046;
const TOOL_CALL: u32 = 248_058;
const TOOL_CALL_END: u32 = 248_059;
const THINK_END: u32 = 248_069;

pub struct Text {
    tokenizer: Tokenizer,
    control: HashMap<u32, String>,
    /// The byte that each character of a vocabulary entry represents.
    bytes: HashMap<char, u8>,
}

impl Text {
    /// Loads `tokenizer.json`. The tokenizer does not get the control tokens,
    /// so text from a user can never become a control token.
    pub fn new(json: &[u8]) -> Result<Text, String> {
        let mut v: Value = serde_json::from_slice(json).map_err(|e| e.to_string())?;
        let added = std::mem::replace(&mut v["added_tokens"], json!([]));
        let control = added.as_array().into_iter().flatten();
        let control = control.filter_map(|t| Some((t["id"].as_u64()? as u32, t["content"].as_str()?.to_string())));
        let tokenizer = Tokenizer::from_bytes(v.to_string()).map_err(|e| e.to_string())?;
        Ok(Text { tokenizer, control: control.collect(), bytes: byte_characters() })
    }

    /// Control tokens in `text` stay normal text.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode_fast(text, false).expect("BPE has a token for each byte").get_ids().to_vec()
    }

    fn token_bytes(&self, token: u32) -> Vec<u8> {
        if let Some(control) = self.control.get(&token) {
            return control.clone().into_bytes();
        }
        let entry = self.tokenizer.id_to_token(token).unwrap_or_default();
        entry.chars().filter_map(|c| self.bytes.get(&c).copied()).collect()
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        let bytes: Vec<u8> = tokens.iter().flat_map(|t| self.token_bytes(*t)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// The character table of GPT-2: printable bytes are themselves, and the others follow from 256.
fn byte_characters() -> HashMap<char, u8> {
    let mut next = 256;
    (0..=255u8)
        .map(|b| match b {
            b'!'..=b'~' | 0xa1..=0xac | 0xae.. => (b as char, b),
            _ => {
                next += 1;
                (char::from_u32(next - 1).unwrap(), b)
            }
        })
        .collect()
}
