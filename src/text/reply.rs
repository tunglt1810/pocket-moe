//! Splits the tokens of a reply into thinking, text, and tool calls.

use super::{THINK_END, TOOL_CALL, TOOL_CALL_END, Text};
use serde_json::{Map, Value};

#[derive(Clone, PartialEq, Debug)]
pub enum Part {
    Thinking(String),
    Text(String),
    ToolCall { name: String, arguments: Value },
}

#[derive(PartialEq)]
enum Mode {
    Thinking,
    Text,
    ToolCall,
}

pub struct ReplyParser<'a> {
    text: &'a Text,
    tools: &'a [Value],
    mode: Mode,
    /// Bytes of an incomplete character, or the whole tool call until its end.
    bytes: Vec<u8>,
}

impl<'a> ReplyParser<'a> {
    pub fn new(text: &'a Text, tools: &'a [Value], thinking: bool) -> ReplyParser<'a> {
        let mode = if thinking { Mode::Thinking } else { Mode::Text };
        ReplyParser { text, tools, mode, bytes: vec![] }
    }

    pub fn push(&mut self, token: u32) -> Vec<Part> {
        match (&self.mode, token) {
            (Mode::Thinking, THINK_END) => self.change(Mode::Text),
            (Mode::Text, TOOL_CALL) => self.change(Mode::ToolCall),
            (Mode::ToolCall, TOOL_CALL_END) => {
                let body = String::from_utf8_lossy(&self.bytes);
                if let Some(call) = parse_call(&body, self.tools) {
                    self.bytes.clear();
                    self.mode = Mode::Text;
                    return vec![call];
                }
                self.bytes.extend(self.text.token_bytes(token));
                self.change(Mode::Text)
            }
            _ => {
                self.bytes.extend(self.text.token_bytes(token));
                if self.mode == Mode::ToolCall {
                    return vec![];
                }
                let rest = self.bytes.split_off(complete(&self.bytes));
                let bytes = std::mem::replace(&mut self.bytes, rest);
                self.part(&bytes)
            }
        }
    }

    /// Returns the text that waited for more tokens, without an incomplete character at its end.
    pub fn finish(&mut self) -> Vec<Part> {
        self.change(Mode::Text)
    }

    fn change(&mut self, mode: Mode) -> Vec<Part> {
        let rest = std::mem::take(&mut self.bytes);
        let parts = self.part(&rest[..complete(&rest)]);
        self.mode = mode;
        parts
    }

    fn part(&self, bytes: &[u8]) -> Vec<Part> {
        let text = String::from_utf8_lossy(bytes).into_owned();
        match self.mode {
            Mode::ToolCall => vec![Part::Text(format!("<tool_call>{text}"))],
            _ if text.is_empty() => vec![],
            Mode::Thinking => vec![Part::Thinking(text)],
            Mode::Text => vec![Part::Text(text)],
        }
    }
}

/// The length without an incomplete character at the end.
fn complete(bytes: &[u8]) -> usize {
    match std::str::from_utf8(bytes) {
        Err(e) if e.error_len().is_none() => e.valid_up_to(),
        _ => bytes.len(),
    }
}

fn parse_call(body: &str, tools: &[Value]) -> Option<Part> {
    let (name, mut rest) = body.trim().strip_prefix("<function=")?.split_once('>')?;
    let functions = tools.iter().map(|t| t.get("function").unwrap_or(t));
    let types = functions.filter(|f| f["name"] == name).map(|f| &f["parameters"]["properties"]).next();
    let mut arguments = Map::new();
    while let Some(parameter) = rest.trim_start().strip_prefix("<parameter=") {
        let (key, after) = parameter.split_once('>')?;
        let (value, after) = after.split_once("</parameter>")?;
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        arguments.insert(key.into(), typed(value, types.map_or(&Value::Null, |t| &t[key])));
        rest = after;
    }
    (rest.trim() == "</function>").then(|| Part::ToolCall { name: name.into(), arguments: Value::Object(arguments) })
}

/// The model writes all values as text. The tool tells which of them are strings.
fn typed(value: &str, schema: &Value) -> Value {
    let string = || Value::String(value.into());
    if permits_string(schema) { string() } else { serde_json::from_str(value).unwrap_or_else(|_| string()) }
}

fn permits_string(schema: &Value) -> bool {
    let any = |list: &Value, test: fn(&Value) -> bool| list.as_array().is_some_and(|list| list.iter().any(test));
    let kind = &schema["type"];
    kind == "string"
        || any(kind, |kind| kind == "string")
        || any(&schema["anyOf"], permits_string)
        || any(&schema["oneOf"], permits_string)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_string_that_can_be_null_stays_a_string() {
        let text = json!({"type": "string"});
        let properties = json!({"id": {"anyOf": [text, {"type": "null"}]}, "code": {"oneOf": [text]},
            "count": {"anyOf": [{"type": "integer"}, {"type": "null"}]}});
        let tools = [json!({"type": "function", "function": {"name": "f", "parameters": {"properties": properties}}})];
        let value = |key: &str| format!("<parameter={key}>\n7\n</parameter>\n");
        let body = format!("<function=f>\n{}{}{}</function>", value("id"), value("code"), value("count"));
        let arguments = json!({"id": "7", "code": "7", "count": 7});
        assert_eq!(parse_call(&body, &tools), Some(Part::ToolCall { name: "f".into(), arguments }));
    }
}
