//! The chat template of the model, for text messages.

use super::Text;
use serde::Serialize;
use serde_json::{Value, json};
use std::io;

const CONTROL: [(&str, u32); 6] = [
    ("<|im_start|>", 248_045),
    ("<|im_end|>", super::IM_END),
    ("<tool_call>", super::TOOL_CALL),
    ("</tool_call>", super::TOOL_CALL_END),
    ("<think>", 248_068),
    ("</think>", super::THINK_END),
];
const TOOLS_START: &str = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
    You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_END: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
    <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n\
    </function>\n</tool_call>";

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Thinking {
    Off,
    Low,
    High,
    XHigh,
}

impl Thinking {
    /// Reads `enable_thinking` and `reasoning_effort`.
    pub fn from_options(options: &Value) -> Result<Thinking, String> {
        let effort = match &options["reasoning_effort"] {
            Value::Null => None,
            v => Some(match v.as_str() {
                Some("off") => Thinking::Off,
                Some("low") => Thinking::Low,
                Some("high") => Thinking::High,
                Some("xhigh") => Thinking::XHigh,
                _ => return Err("`reasoning_effort` must be off, low, high, or xhigh".into()),
            }),
        };
        match (&options["enable_thinking"], effort) {
            (Value::Null, effort) => Ok(effort.unwrap_or(Thinking::High)),
            (Value::Bool(true), effort) if effort != Some(Thinking::Off) => Ok(effort.unwrap_or(Thinking::High)),
            (Value::Bool(false), None | Some(Thinking::Off)) => Ok(Thinking::Off),
            (Value::Bool(_), _) => Err("`enable_thinking` and `reasoning_effort` do not agree".into()),
            _ => Err("`enable_thinking` must be true or false".into()),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Thinking::Off => "off",
            Thinking::Low => "low",
            Thinking::High => "high",
            Thinking::XHigh => "xhigh",
        }
    }
}

pub struct Message {
    pub role: String,
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
}

pub struct ToolCall {
    id: Option<String>,
    name: String,
    arguments: serde_json::Map<String, Value>,
}

fn text_of(content: &Value) -> Result<String, String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text.clone()),
        Value::Array(parts) => parts
            .iter()
            .map(|part| match part {
                Value::String(text) => Ok(text.as_str()),
                _ if part["type"] == "text" => Ok(part["text"].as_str().unwrap_or_default()),
                _ => Err("the model accepts only text content".to_string()),
            })
            .collect(),
        _ => Err("`content` must be text or a list of text parts".into()),
    }
}

impl Message {
    pub fn from_json(v: &Value) -> Result<Message, String> {
        let role = v["role"].as_str().ok_or("each message must have a `role`")?;
        let reasoning = v.get("reasoning_content").unwrap_or(&v["reasoning"]);
        let calls = v["tool_calls"].as_array().into_iter().flatten();
        Ok(Message {
            role: if role == "developer" { "system" } else { role }.into(),
            content: text_of(&v["content"])?,
            reasoning: text_of(reasoning)?,
            tool_calls: calls.map(ToolCall::from_json).collect::<Result<_, _>>()?,
            tool_call_id: v["tool_call_id"].as_str().map(Into::into),
        })
    }
}

impl ToolCall {
    /// API clients send `arguments` as a string that contains JSON.
    fn from_json(v: &Value) -> Result<ToolCall, String> {
        let function = v.get("function").unwrap_or(v);
        let arguments = match &function["arguments"] {
            Value::Null => json!({}),
            Value::String(text) if text.trim().is_empty() => json!({}),
            Value::String(text) => serde_json::from_str(text).unwrap_or_default(),
            other => other.clone(),
        };
        let Value::Object(arguments) = arguments else {
            return Err("the `arguments` of a tool call must be a JSON object".into());
        };
        let name = function["name"].as_str().ok_or("each tool call must have a `name`")?;
        Ok(ToolCall { id: v["id"].as_str().map(Into::into), name: name.into(), arguments })
    }
}

pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Number of tokens before the first message that is not a system message.
    pub system_end: usize,
    /// Number of tokens before the start of the reply.
    pub message_end: usize,
}

/// Collects text until the next control token, because the tokenizer must see the whole text at once.
struct Writer<'a> {
    text: &'a Text,
    tokens: Vec<u32>,
    pending: String,
}

impl Writer<'_> {
    fn flush(&mut self) -> usize {
        self.tokens.extend(self.text.encode(&self.pending));
        self.pending.clear();
        self.tokens.len()
    }

    /// Writes a part of the template. Control tokens apply here.
    fn template(&mut self, mut part: &str) {
        while let Some((at, name, id)) =
            CONTROL.iter().filter_map(|(name, id)| Some((part.find(name)?, *name, *id))).min()
        {
            self.pending.push_str(&part[..at]);
            self.flush();
            self.tokens.push(id);
            part = &part[at + name.len()..];
        }
        self.pending.push_str(part);
    }

    /// Writes text from a user, a tool, or the model.
    fn data(&mut self, text: &str) {
        self.pending.push_str(text);
    }
}

impl Text {
    pub fn render(&self, messages: &[Message], tools: &[Value], thinking: Thinking) -> Result<Prompt, String> {
        if messages.is_empty() {
            return Err("`messages` is empty".into());
        }
        let mut w = Writer { text: self, tokens: vec![], pending: String::new() };
        w.template("<|im_start|>system\nReasoning effort is set to ");
        w.template(thinking.name());
        w.template(".");
        if !tools.is_empty() {
            w.template(TOOLS_START);
            for tool in tools {
                let function = tool.get("function").unwrap_or(tool);
                let complete = tool["type"] == "function" && tool.get("function").is_some();
                let tool = if complete { tool.clone() } else { json!({"type": "function", "function": function}) };
                w.data(&python_json(&tool));
                w.data("\n");
            }
            w.template(TOOLS_END);
        }
        w.template("<|im_end|>\n");
        let mut system_end = None;
        for message in in_call_order(messages) {
            if message.role != "system" && system_end.is_none() {
                system_end = Some(w.flush());
            }
            write_message(&mut w, message)?;
        }
        let message_end = w.flush();
        w.template("<|im_start|>assistant\n<think>");
        if thinking == Thinking::Off {
            w.template("</think>");
        }
        Ok(Prompt { system_end: system_end.unwrap_or(message_end), message_end, tokens: w.tokens })
    }
}

fn write_message(w: &mut Writer, message: &Message) -> Result<(), String> {
    match message.role.as_str() {
        role @ ("system" | "user") => {
            w.template("<|im_start|>");
            w.data(role);
            w.data("\n");
            w.data(&message.content);
            w.template("<|im_end|>\n");
        }
        "assistant" => {
            w.template("<|im_start|>assistant\n<think>");
            w.data(message.reasoning.trim());
            w.template("</think>");
            w.data(message.content.trim());
            for call in &message.tool_calls {
                w.template("<tool_call>\n<function=");
                w.data(&call.name);
                w.data(">\n");
                for (name, value) in &call.arguments {
                    let value = value.as_str().map_or_else(|| python_json(value), Into::into);
                    w.data(&format!("<parameter={name}>\n{value}\n</parameter>\n"));
                }
                w.template("</function>\n</tool_call>");
            }
            w.template("<|im_end|>\n");
        }
        "tool" => {
            w.template("<|im_start|>tool\n");
            w.data(&message.content);
            w.template("\n<|im_end|>\n");
        }
        role => return Err(format!("the role {role:?} is not supported")),
    }
    Ok(())
}

/// Puts the tool results in the order of the calls, if each result has the ID of a call.
fn in_call_order(messages: &[Message]) -> Vec<&Message> {
    let mut calls: Vec<Option<&str>> = vec![];
    let mut out = vec![];
    for run in messages.chunk_by(|a, b| a.role == "tool" && b.role == "tool") {
        let mut run: Vec<&Message> = run.iter().collect();
        if run[0].role == "assistant" {
            calls = run[0].tool_calls.iter().map(|c| c.id.as_deref()).collect();
        }
        let position = |m: &Message| calls.iter().position(|c| c.is_some() && *c == m.tool_call_id.as_deref());
        if run[0].role == "tool" && run.iter().all(|m| position(m).is_some()) {
            run.sort_by_key(|m| position(m));
        }
        out.extend(run);
    }
    out
}

/// JSON with the spaces of `json.dumps` in Python, because the model learned this form.
fn python_json(value: &Value) -> String {
    struct Spaces;
    impl serde_json::ser::Formatter for Spaces {
        fn begin_array_value<W: ?Sized + io::Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
            w.write_all(if first { b"" } else { b", " })
        }
        fn begin_object_key<W: ?Sized + io::Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
            w.write_all(if first { b"" } else { b", " })
        }
        fn begin_object_value<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
            w.write_all(b": ")
        }
    }
    let mut out = vec![];
    value.serialize(&mut serde_json::Serializer::with_formatter(&mut out, Spaces)).expect("a Vec accepts all bytes");
    String::from_utf8(out).expect("JSON is UTF-8")
}
