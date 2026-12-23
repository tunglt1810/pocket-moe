//! `POST /v1/chat/completions`: the options of a request, and the reply in the OpenAI format.

use super::http::{Failure, check_client, error_json, send, send_event, start_stream};
use super::{Chat, Event, MODEL};
use crate::generate::{Finish, Sampling};
use crate::text::{Message, Part, Thinking};
use serde_json::{Value, json};
use std::io::{self, ErrorKind, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// How often a waiting connection checks that its client is still there.
const CHECK: Duration = Duration::from_millis(500);

pub(super) struct Options {
    pub(super) chat: Chat,
    pub(super) stream: bool,
    pub(super) usage: bool,
}

impl Options {
    pub(super) fn parse(body: &[u8]) -> Result<Options, String> {
        let v: Value = serde_json::from_slice(body).map_err(|e| format!("the body is not correct JSON: {e}"))?;
        let messages =
            v["messages"].as_array().filter(|m| !m.is_empty()).ok_or("`messages` must be a list with messages")?;
        let tools = match &v["tools"] {
            Value::Null => vec![],
            Value::Array(tools) => tools.clone(),
            _ => return Err("`tools` must be a list".into()),
        };
        let number = |name: &str, default: f64, max: f64| match &v[name] {
            Value::Null => Ok(default as f32),
            n => n
                .as_f64()
                .filter(|n| (0.0..=max).contains(n))
                .map(|n| n as f32)
                .ok_or(format!("`{name}` must be from 0 to {max}")),
        };
        let count = |name: &str, min: u64| match &v[name] {
            Value::Null => Ok(None),
            n => n
                .as_u64()
                .filter(|n| *n >= min)
                .map(|n| Some(n as usize))
                .ok_or(format!("`{name}` must be {min} or more")),
        };
        let stop = match &v["stop"] {
            Value::Null => vec![],
            Value::String(s) => vec![s.clone()],
            Value::Array(list) => list
                .iter()
                .map(|s| s.as_str().map(Into::into))
                .collect::<Option<_>>()
                .ok_or("`stop` must have strings")?,
            _ => return Err("`stop` must be a string or a list of strings".into()),
        };
        let mut thinking = v["chat_template_kwargs"].clone();
        if thinking["reasoning_effort"].is_null() && !v["reasoning_effort"].is_null() {
            thinking =
                json!({"enable_thinking": thinking["enable_thinking"], "reasoning_effort": v["reasoning_effort"]});
        }
        Ok(Options {
            chat: Chat {
                messages: messages.iter().map(Message::from_json).collect::<Result<_, _>>()?,
                tools,
                thinking: Thinking::from_options(&thinking)?,
                sampling: Sampling {
                    temperature: number("temperature", 1.0, 2.0)?,
                    top_p: number("top_p", 0.95, 1.0)?,
                    top_k: count("top_k", 0)?.unwrap_or(20),
                    max_tokens: count("max_completion_tokens", 1)?.or(count("max_tokens", 1)?).unwrap_or(usize::MAX),
                    stop: stop.into_iter().filter(|s: &String| !s.is_empty()).collect(),
                },
                keep: v["keep_chat"] != false,
            },
            stream: v["stream"] == true,
            usage: v["stream_options"]["include_usage"] == true,
        })
    }
}

/// Waits for the next event. An error means that the client is gone.
fn next(stream: &TcpStream, events: &Receiver<Event>) -> io::Result<Event> {
    loop {
        match events.recv_timeout(CHECK) {
            Ok(event) => return Ok(event),
            Err(RecvTimeoutError::Disconnected) => return Err(ErrorKind::BrokenPipe.into()),
            Err(RecvTimeoutError::Timeout) => check_client(stream)?,
        }
    }
}

pub(super) fn reply(
    stream: &mut TcpStream,
    events: Receiver<Event>,
    streamed: bool,
    usage: bool,
) -> Result<(), Failure> {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_secs());
    let id = format!("{created:x}-{:x}", COUNT.fetch_add(1, Relaxed));
    let kind = if streamed { "chat.completion.chunk" } else { "chat.completion" };
    let answer = |key: &str, value: Value, finish: Value| {
        let choice = json!({"index": 0, key: value, "finish_reason": finish});
        json!({"id": format!("chatcmpl-{id}"), "object": kind, "created": created, "model": MODEL, "choices": [choice]})
    };
    let (mut content, mut reasoning, mut calls) = (String::new(), String::new(), vec![]);
    let mut started = false;
    loop {
        let event = next(stream, &events)?;
        if streamed && !started && matches!(event, Event::Part(_) | Event::End(Ok(_))) {
            start_stream(stream)?;
            send_event(stream, &answer("delta", json!({"role": "assistant", "content": ""}), Value::Null))?;
            started = true;
        }
        match event {
            Event::Start => check_client(stream)?,
            Event::Part(Part::Text(text)) if text.is_empty() => {
                if streamed {
                    stream.write_all(b": reading\n\n")?;
                } else {
                    check_client(stream)?;
                }
            }
            Event::Part(part) => {
                let delta = match part {
                    Part::Text(text) => {
                        content.push_str(&text);
                        json!({"content": text})
                    }
                    Part::Thinking(text) => {
                        reasoning.push_str(&text);
                        json!({"reasoning_content": text})
                    }
                    Part::ToolCall { name, arguments } => {
                        let function = json!({"name": name, "arguments": arguments.to_string()});
                        let call_id = format!("call_{id}-{}", calls.len());
                        let mut call = json!({"id": call_id, "type": "function", "function": function});
                        calls.push(call.clone());
                        call["index"] = json!(calls.len() - 1);
                        json!({"tool_calls": [call]})
                    }
                };
                if !streamed {
                    check_client(stream)?;
                    continue;
                }
                send_event(stream, &answer("delta", delta, Value::Null))?;
            }
            Event::End(Err(e)) if !started => {
                let status = if e.kind() == ErrorKind::InvalidInput { 400 } else { 500 };
                return Err(Failure::Refused(status, e.to_string()));
            }
            Event::End(Err(e)) => {
                send_event(stream, &error_json(500, &e.to_string()))?;
                return Ok(());
            }
            Event::End(Ok(end)) => {
                let finish = match end.finish {
                    Finish::Stop | Finish::Cancelled => "stop",
                    Finish::Length => "length",
                    Finish::ToolCalls => "tool_calls",
                };
                let tokens = json!({
                    "prompt_tokens": end.prompt_tokens,
                    "completion_tokens": end.reply_tokens,
                    "total_tokens": end.prompt_tokens + end.reply_tokens,
                    "prompt_tokens_details": {"cached_tokens": end.cached_tokens},
                });
                if !streamed {
                    let mut message = json!({"role": "assistant", "content": content});
                    if !reasoning.is_empty() {
                        message["reasoning_content"] = json!(reasoning);
                    }
                    if !calls.is_empty() {
                        message["tool_calls"] = json!(calls);
                    }
                    let mut body = answer("message", message, json!(finish));
                    body["usage"] = tokens;
                    send(stream, 200, "application/json", body.to_string().as_bytes())?;
                    return Ok(());
                }
                send_event(stream, &answer("delta", json!({}), json!(finish)))?;
                if usage {
                    let mut last = answer("delta", json!({}), Value::Null);
                    last["choices"] = json!([]);
                    last["usage"] = tokens;
                    send_event(stream, &last)?;
                }
                stream.write_all(b"data: [DONE]\n\n")?;
                return Ok(());
            }
        }
    }
}
