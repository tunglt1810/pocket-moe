//! The parts of the Telegram Bot API that the bot uses: https://core.telegram.org/bots/api

use serde::Deserialize;
use serde_json::{Value, json};
use std::fmt;
use std::thread::sleep;
use std::time::Duration;
use ureq::Agent;

/// Telegram keeps the connection open for this time if there is no message.
const POLL: u64 = 50;
/// The limit of Telegram is 4,096 characters.
const MAX_TEXT: usize = 4000;
const MAX_WAIT: u64 = 60;

pub struct Telegram {
    agent: Agent,
    server: String,
    token: String,
}

#[derive(Debug, PartialEq)]
pub enum Failure {
    /// Telegram did not accept the request. A second try has the same result.
    Refused(String),
    /// Seconds until the next try is permitted
    Limit(u64),
    /// No answer, or an answer that is not from Telegram
    Network(String),
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Failure::Refused(text) => write!(f, "Telegram refused the request: {text}"),
            Failure::Limit(seconds) => write!(f, "Telegram asks to wait {seconds} s"),
            Failure::Network(text) => write!(f, "no connection to Telegram: {text}"),
        }
    }
}

#[derive(Deserialize, Debug)]
pub struct Update {
    pub update_id: i64,
    pub message: Option<Message>,
    pub callback_query: Option<Press>,
    /// The owner pushed Stop during a partial reply.
    pub stopped_message_generation: Option<Value>,
}

#[derive(Deserialize, Debug)]
pub struct Message {
    pub message_id: i64,
    pub from: Option<User>,
    pub chat: Chat,
    pub text: Option<String>,
    pub reply_to_message: Option<Box<Message>>,
}

#[derive(Deserialize, Debug)]
pub struct User {
    pub id: i64,
}

#[derive(Deserialize, Debug)]
pub struct Chat {
    pub id: i64,
    #[serde(rename = "type")]
    pub kind: String,
}

/// A push of a button
#[derive(Deserialize, Debug)]
pub struct Press {
    pub id: String,
    pub from: User,
    pub message: Option<Message>,
    pub data: Option<String>,
}

/// Rows of buttons. Each button has a text and the data that comes back, with a maximum of 64 bytes.
pub type Buttons = Vec<Vec<(String, String)>>;

pub enum Extra {
    None,
    Buttons(Buttons),
    /// The app opens the field for a reply to this message.
    AskReply,
}

impl Telegram {
    /// `server` is `https://api.telegram.org`, except in tests.
    pub fn new(agent: Agent, server: &str, token: &str) -> Telegram {
        Telegram { agent, server: server.into(), token: token.trim().into() }
    }

    fn call(&self, method: &str, body: Value, seconds: u64) -> Result<Value, Failure> {
        let url = format!("{}/bot{}/{method}", self.server, self.token);
        // The address contains the token, and some errors contain the address.
        let network = |e: ureq::Error| Failure::Network(e.to_string().replace(&self.token, "<token>"));
        let request = self.agent.post(&url).config().timeout_global(Some(Duration::from_secs(seconds))).build();
        let request = request.header("Content-Type", "application/json");
        let mut answer = request.send(body.to_string()).map_err(network)?;
        let text = answer.body_mut().read_to_string().map_err(network)?;
        let Ok(mut answer) = serde_json::from_str::<Value>(&text) else {
            return Err(Failure::Network(format!("the answer has status {} and no JSON", answer.status())));
        };
        if answer["ok"] == true {
            return Ok(answer["result"].take());
        }
        if let Some(wait) = answer["parameters"]["retry_after"].as_u64() {
            return Err(Failure::Limit(wait));
        }
        let text = answer["description"].as_str().unwrap_or("no reason");
        match answer["error_code"].as_u64() {
            Some(500..) | None => Err(Failure::Network(text.into())),
            _ => Err(Failure::Refused(text.into())),
        }
    }

    /// The name of the bot, without `@`
    pub fn name(&self) -> Result<String, Failure> {
        let me = self.call("getMe", json!({}), 20)?;
        me["username"].as_str().map(Into::into).ok_or(Failure::Network("getMe has no name".into()))
    }

    /// Waits for updates from `offset`. Telegram then forgets all updates before `offset`.
    pub fn updates(&self, offset: i64) -> Result<Vec<Update>, Failure> {
        let types = ["message", "callback_query", "stopped_message_generation"];
        let body = json!({"offset": offset, "timeout": POLL, "allowed_updates": types});
        let updates = self.call("getUpdates", body, POLL + 15)?;
        let Value::Array(updates) = updates else { return Err(Failure::Network("the updates are not a list".into())) };
        // One update in an unknown form must not stop all later ones.
        let read = |update: Value| {
            let id = update["update_id"].as_i64()?;
            let empty = Update { update_id: id, message: None, callback_query: None, stopped_message_generation: None };
            Some(serde_json::from_value(update).unwrap_or(empty))
        };
        Ok(updates.into_iter().filter_map(read).collect())
    }

    /// Sends a text of any length, and returns the ID of the last message.
    pub fn send(&self, chat: i64, text: &str, extra: &Extra) -> Result<i64, Failure> {
        let parts = split(text);
        let mut id = 0;
        for (i, part) in parts.iter().enumerate() {
            let mut body = json!({"chat_id": chat, "text": part, "link_preview_options": {"is_disabled": true}});
            if i + 1 == parts.len() {
                match extra {
                    Extra::None => {}
                    Extra::Buttons(rows) => body["reply_markup"] = keyboard(rows),
                    Extra::AskReply => body["reply_markup"] = json!({"force_reply": true}),
                }
            }
            let mut sent = self.call("sendMessage", body.clone(), 20);
            if let Err(Failure::Limit(wait @ ..=MAX_WAIT)) = sent {
                sleep(Duration::from_secs(wait));
                sent = self.call("sendMessage", body, 20);
            }
            id = sent?["message_id"].as_i64().unwrap_or(0);
        }
        Ok(id)
    }

    /// Changes a message of the bot. `rows` replaces its buttons.
    pub fn edit(&self, chat: i64, message: i64, text: &str, rows: &Buttons) -> Result<(), Failure> {
        let text = split(text).swap_remove(0);
        let body = json!({"chat_id": chat, "message_id": message, "text": text, "reply_markup": keyboard(rows)});
        self.call("editMessageText", body, 20).map(drop)
    }

    /// Shows a part of a reply. It disappears after 30 seconds. An empty text shows that the bot thinks.
    pub fn draft(&self, chat: i64, id: i64, text: &str) -> Result<(), Failure> {
        // The end is the new part.
        let text = split(text).pop().unwrap_or_default();
        let body = json!({"chat_id": chat, "draft_id": id, "text": text, "can_stop": true});
        self.call("sendMessageDraft", body, 10).map(drop)
    }

    /// The app shows a progress bar on a button until this call.
    pub fn answer(&self, press: &str) -> Result<(), Failure> {
        self.call("answerCallbackQuery", json!({"callback_query_id": press}), 20).map(drop)
    }
}

fn keyboard(rows: &Buttons) -> Value {
    let row = |row: &Vec<(String, String)>| -> Value {
        row.iter().map(|(text, data)| json!({"text": text, "callback_data": data})).collect()
    };
    json!({"inline_keyboard": rows.iter().map(row).collect::<Value>()})
}

/// Divides a text at the end of a line or a word. The result has one part or more.
fn split(text: &str) -> Vec<String> {
    let mut parts = vec![];
    let mut rest = text;
    loop {
        // Telegram counts some characters, such as an emoji, as two.
        let mut size = 0;
        let end = rest.char_indices().find(|(_, c)| {
            size += c.len_utf16();
            size > MAX_TEXT
        });
        let Some((end, _)) = end else { break };
        let part = &rest[..end];
        let cut = part.rfind('\n').or(part.rfind(' ')).filter(|cut| *cut > end / 2).unwrap_or(end);
        parts.push(rest[..cut].to_string());
        rest = rest[cut..].trim_start();
    }
    if parts.is_empty() || !rest.is_empty() {
        parts.push(rest.into());
    }
    parts
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc::{Receiver, channel};
    use std::thread;

    pub const TOKEN: &str = "123:secret";

    /// A server that gives each request to `answer` as a path and a body, and sends its status and text.
    /// The receiver gets all requests.
    pub fn server(
        mut answer: impl FnMut(&str, &Value) -> (u16, String) + Send + 'static,
    ) -> (String, Receiver<(String, Value)>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let (log, requests) = channel();
        thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = BufReader::new(stream.unwrap());
                let (mut line, mut size) = (String::new(), 0);
                stream.read_line(&mut line).unwrap();
                let path = line.split(' ').nth(1).unwrap_or("").to_string();
                loop {
                    let mut line = String::new();
                    stream.read_line(&mut line).unwrap();
                    if let Some(n) = line.to_lowercase().strip_prefix("content-length:") {
                        size = n.trim().parse().unwrap();
                    }
                    if line.trim().is_empty() {
                        break;
                    }
                }
                let mut body = vec![0; size];
                stream.read_exact(&mut body).unwrap();
                let body = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let (status, text) = answer(&path, &body);
                let _ = log.send((path, body));
                if status != 0 {
                    let head =
                        format!("HTTP/1.1 {status} X\r\nConnection: close\r\nContent-Length: {}\r\n\r\n", text.len());
                    let _ = stream.get_mut().write_all((head + &text).as_bytes());
                }
            }
        });
        (address, requests)
    }

    pub fn ok(result: Value) -> (u16, String) {
        (200, json!({"ok": true, "result": result}).to_string())
    }

    fn telegram(server: &str) -> Telegram {
        Telegram::new(crate::net::agent(vec![]), server, TOKEN)
    }

    #[test]
    fn sends_text_and_buttons() {
        let (address, requests) = server(|_, _| ok(json!({"message_id": 5})));
        let rows = vec![vec![("Confirm".into(), "yes:7".into()), ("Cancel".into(), "no:7".into())]];
        assert_eq!(telegram(&address).send(42, "Hello", &Extra::Buttons(rows)), Ok(5));
        let (path, body) = requests.recv().unwrap();
        assert_eq!(path, "/bot123:secret/sendMessage");
        assert_eq!((&body["chat_id"], &body["text"]), (&json!(42), &json!("Hello")));
        let buttons =
            json!([[{"text": "Confirm", "callback_data": "yes:7"}, {"text": "Cancel", "callback_data": "no:7"}]]);
        assert_eq!(body["reply_markup"]["inline_keyboard"], buttons);
    }

    #[test]
    fn long_text_becomes_several_messages() {
        let (address, requests) = server(|_, _| ok(json!({"message_id": 5})));
        let text = "👋 word ".repeat(1500);
        telegram(&address).send(42, &text, &Extra::AskReply).unwrap();
        let sent: Vec<Value> = requests.try_iter().map(|(_, body)| body).collect();
        assert_eq!(sent.len(), 3);
        assert!(sent.iter().all(|b| b["text"].as_str().unwrap().encode_utf16().count() <= MAX_TEXT));
        let all: Vec<&str> = sent.iter().map(|b| b["text"].as_str().unwrap().trim()).collect();
        assert_eq!(all.join(" "), text.trim());
        assert_eq!(sent.iter().filter(|b| b["reply_markup"] != Value::Null).count(), 1);
    }

    #[test]
    fn splits_text_without_spaces() {
        let parts = split(&"é".repeat(9000));
        assert_eq!(parts.iter().map(|p| p.chars().count()).collect::<Vec<_>>(), [4000, 4000, 1000]);
        assert_eq!(split(""), [""]);
    }

    #[test]
    fn waits_after_a_limit() {
        let mut calls = 0;
        let (address, _requests) = server(move |_, _| {
            calls += 1;
            if calls == 1 {
                let text =
                    json!({"ok": false, "error_code": 429, "description": "x", "parameters": {"retry_after": 1}});
                return (429, text.to_string());
            }
            ok(json!({"message_id": 6}))
        });
        assert_eq!(telegram(&address).send(42, "Hello", &Extra::None), Ok(6));
    }

    #[test]
    fn errors_do_not_show_the_token() {
        let refused = json!({"ok": false, "error_code": 403, "description": "Forbidden: bot was blocked by the user"});
        for (status, text) in [(403, refused.to_string()), (502, "<html>".into()), (0, String::new())] {
            let (address, _requests) = server(move |_, _| (status, text.clone()));
            let error = telegram(&address).send(42, "Hello", &Extra::None).unwrap_err();
            assert_eq!(matches!(error, Failure::Refused(_)), status == 403, "{error}");
            assert!(!error.to_string().contains("secret"), "{error}");
        }
        let error = telegram("http://127.0.0.1:1").send(42, "Hello", &Extra::None).unwrap_err();
        assert!(matches!(error, Failure::Network(_)) && !error.to_string().contains("secret"), "{error}");
    }

    #[test]
    fn reads_updates() {
        let (address, requests) = server(|_, _| {
            ok(json!([
                {"update_id": 7, "message": {"message_id": 1, "from": {"id": 42, "is_bot": false}, "text": "Hi",
                    "chat": {"id": 42, "type": "private"}, "date": 1, "reply_to_message":
                        {"message_id": 9, "chat": {"id": 42, "type": "private"}, "text": "Question"}}},
                {"update_id": 8, "message": {"chat": "a new form"}},
                {"update_id": 9, "callback_query": {"id": "p", "from": {"id": 42}, "data": "yes:7", "chat_instance": "1"}},
                {"update_id": 10, "stopped_message_generation": {}},
            ]))
        });
        let updates = telegram(&address).updates(7).unwrap();
        assert_eq!(updates.iter().map(|u| u.update_id).collect::<Vec<_>>(), [7, 8, 9, 10]);
        let message = updates[0].message.as_ref().unwrap();
        assert_eq!(message.text.as_deref(), Some("Hi"));
        assert_eq!(message.reply_to_message.as_ref().unwrap().message_id, 9);
        assert!(updates[1].message.is_none());
        assert_eq!(updates[2].callback_query.as_ref().unwrap().data.as_deref(), Some("yes:7"));
        assert!(updates[3].stopped_message_generation.is_some());
        assert_eq!(requests.recv().unwrap().1["offset"], 7);
    }
}
