//! Requests to the engine

use serde_json::{Value, json};
use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Duration;
use ureq::Agent;

/// The engine can have other requests before this one.
const LIMIT: Duration = Duration::from_secs(20 * 60);

pub struct Model {
    agent: Agent,
    /// Such as `http://127.0.0.1:8765`
    server: String,
}

#[derive(Debug, Default)]
pub struct Reply {
    pub text: String,
    /// Tool calls in the form that the engine reads in a later request
    pub calls: Vec<Value>,
    /// Tokens of the request and the reply
    pub tokens: u64,
    /// The reply has the maximum length, so its end is missing.
    pub cut: bool,
    pub stopped: bool,
}

impl Model {
    pub fn new(agent: Agent, server: &str) -> Model {
        Model { agent, server: server.trim_end_matches('/').into() }
    }

    /// Calls `show` with each new part of the text. `stop` stops the engine too.
    pub fn ask(
        &self,
        messages: &[Value],
        tools: &Value,
        max_tokens: usize,
        stop: &AtomicBool,
        show: &mut dyn FnMut(&str),
    ) -> Result<Reply, String> {
        let body = json!({
            "messages": messages, "tools": tools, "temperature": 0, "max_tokens": max_tokens, "stream": true,
            "stream_options": {"include_usage": true}, "chat_template_kwargs": {"enable_thinking": false},
        });
        let url = format!("{}/v1/chat/completions", self.server);
        let request = self.agent.post(&url).config().timeout_global(Some(LIMIT)).build();
        let request = request.header("Content-Type", "application/json");
        let mut answer = request.send(body.to_string()).map_err(|e| e.to_string())?;
        if answer.status() != 200 {
            let text = answer.body_mut().read_to_string().unwrap_or_default();
            let error = serde_json::from_str::<Value>(&text).unwrap_or_default();
            let reason = error["error"]["message"].as_str().unwrap_or("no reason");
            return Err(format!("status {}: {reason}", answer.status()));
        }
        let mut reply = Reply::default();
        for line in BufReader::new(answer.into_body().into_reader()).lines() {
            if stop.load(Relaxed) {
                reply.stopped = true;
                return Ok(reply);
            }
            let line = line.map_err(|e| e.to_string())?;
            let Some(event) = line.strip_prefix("data: ") else { continue };
            if event == "[DONE]" {
                return Ok(reply);
            }
            let event: Value = serde_json::from_str(event).map_err(|e| e.to_string())?;
            if let Some(reason) = event["error"]["message"].as_str() {
                return Err(reason.into());
            }
            if let Some(tokens) = event["usage"]["total_tokens"].as_u64() {
                reply.tokens = tokens;
            }
            let choice = &event["choices"][0];
            if let Some(text) = choice["delta"]["content"].as_str().filter(|t| !t.is_empty()) {
                reply.text.push_str(text);
                show(text);
            }
            for call in choice["delta"]["tool_calls"].as_array().into_iter().flatten() {
                let mut call = call.clone();
                call.as_object_mut().map(|call| call.remove("index"));
                reply.calls.push(call);
            }
            reply.cut |= choice["finish_reason"] == "length";
        }
        Err("the engine stopped during the reply".into())
    }

    /// The answer to `GET /status`
    pub fn status(&self) -> Option<Value> {
        let request = self.agent.get(format!("{}/status", self.server));
        let mut answer = request.config().timeout_global(Some(Duration::from_secs(5))).build().call().ok()?;
        serde_json::from_str(&answer.body_mut().read_to_string().ok()?).ok()
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::telegram::tests::server;

    /// The text of a stream with these choices, as the engine sends it
    pub fn stream(deltas: &[Value], finish: &str) -> String {
        let mut out = String::from(": reading\n\n");
        for delta in deltas {
            out += &format!("data: {}\n\n", json!({"choices": [{"delta": delta, "finish_reason": null}]}));
        }
        out += &format!("data: {}\n\n", json!({"choices": [{"delta": {}, "finish_reason": finish}]}));
        out + &format!("data: {}\n\ndata: [DONE]\n\n", json!({"choices": [], "usage": {"total_tokens": 99}}))
    }

    fn ask(answer: (u16, String), stop: bool) -> (Result<Reply, String>, Vec<String>) {
        let (address, _requests) = server(move |_, _| answer.clone());
        let mut parts = vec![];
        let model = Model::new(crate::net::agent(vec![]), &address);
        let reply = model.ask(&[], &json!([]), 9, &AtomicBool::new(stop), &mut |t| parts.push(t.to_string()));
        (reply, parts)
    }

    #[test]
    fn reads_text_and_calls() {
        let call = json!({"index": 0, "id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}});
        let deltas = [
            json!({"content": ""}),
            json!({"content": "One "}),
            json!({"content": "tô."}),
            json!({"tool_calls": [call]}),
        ];
        let (reply, parts) = ask((200, stream(&deltas, "tool_calls")), false);
        let reply = reply.unwrap();
        assert_eq!((reply.text.as_str(), reply.tokens, reply.cut), ("One tô.", 99, false));
        assert_eq!(parts, ["One ", "tô."]);
        assert_eq!(reply.calls, [json!({"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}})]);
        assert!(ask((200, stream(&[], "length")), false).0.unwrap().cut);
    }

    #[test]
    fn stops() {
        let (reply, parts) = ask((200, stream(&[json!({"content": "One"})], "stop")), true);
        assert!(reply.unwrap().stopped && parts.is_empty());
    }

    #[test]
    fn errors_have_a_reason() {
        let error = json!({"error": {"message": "the prompt has 9 tokens"}}).to_string();
        assert_eq!(ask((400, error.clone()), false).0.unwrap_err(), "status 400 Bad Request: the prompt has 9 tokens");
        assert_eq!(ask((200, format!("data: {error}\n\n")), false).0.unwrap_err(), "the prompt has 9 tokens");
        assert_eq!(ask((200, ": reading\n\n".into()), false).0.unwrap_err(), "the engine stopped during the reply");
        assert!(ask((0, String::new()), false).0.is_err());
    }
}
