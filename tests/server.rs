use pocket_moe::generate::{Finish, Reply};
use pocket_moe::server::{Chat, Config, check_address, serve};
use pocket_moe::text::Part;
use serde_json::{Value, json};
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::ops::ControlFlow;
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

struct Server {
    port: u16,
    /// Messages from the fake generator.
    log: Mutex<Receiver<String>>,
}

/// The last message selects what this generator does.
fn fake(log: &Sender<String>, chat: &Chat, emit: &mut dyn FnMut(Part) -> ControlFlow<()>) -> io::Result<Reply> {
    let (start, text) = (Instant::now(), |t: &str| Part::Text(t.into()));
    let mut finish = Finish::Stop;
    let question = chat.messages.last().unwrap().content.as_str();
    log.send(format!("start {question}")).unwrap();
    let parts = match question {
        "long" => {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "the prompt has 9 tokens, and the context has 8"));
        }
        "broken" => return Err(io::Error::other("flash error")),
        "tool" => {
            assert_eq!(chat.tools.len(), 1);
            finish = Finish::ToolCalls;
            let arguments = json!({"city": "Lisbon"});
            vec![text("Wait."), Part::ToolCall { name: "get_weather".into(), arguments }]
        }
        "only a call" => {
            finish = Finish::ToolCalls;
            std::thread::sleep(Duration::from_millis(200));
            vec![Part::ToolCall { name: "check_mail".into(), arguments: json!({}) }]
        }
        "slow" => {
            while emit(text("x")).is_continue() {
                std::thread::sleep(Duration::from_millis(5));
            }
            log.send("cancelled".into()).unwrap();
            finish = Finish::Cancelled;
            vec![]
        }
        "reading" => {
            while emit(text("")).is_continue() {
                std::thread::sleep(Duration::from_millis(5));
            }
            finish = Finish::Cancelled;
            vec![]
        }
        "settings" => {
            let s = &chat.sampling;
            vec![text(&format!(
                "{} {} {} {} {:?} {:?} {}",
                s.temperature, s.top_p, s.top_k, s.max_tokens, s.stop, chat.thinking, chat.keep
            ))]
        }
        _ => vec![Part::Thinking("Hmm. ".into()), text(""), text("Xin "), text("chào \"bạn\" 👋")],
    };
    for part in parts {
        let _ = emit(part);
    }
    log.send(format!("end {question}")).unwrap();
    Ok(Reply { finish, cached_tokens: 3, reply_tokens: 5, prompt_tokens: 10, start })
}

fn start(key: Option<&str>) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let config = Config { api_key: key.map(Into::into) };
    let (send, log) = channel();
    std::thread::spawn(move || serve(listener, config, &mut |chat, emit| fake(&send, chat, emit)));
    Server { port, log: Mutex::new(log) }
}

impl Server {
    fn open(&self, request: &str) -> TcpStream {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        stream
    }

    fn send(&self, request: &str) -> (u16, String) {
        let mut answer = String::new();
        self.open(request).read_to_string(&mut answer).unwrap();
        let (head, body) = answer.split_once("\r\n\r\n").unwrap();
        (head.split(' ').nth(1).unwrap().parse().unwrap(), body.into())
    }

    fn post(&self, body: &str) -> (u16, String) {
        self.send(&post(body, ""))
    }

    fn ask(&self, question: &str) -> Value {
        let (status, body) = self.post(&question_body(question, false));
        assert_eq!(status, 200, "{body}");
        serde_json::from_str(&body).unwrap()
    }

    fn wait_for(&self, message: &str) {
        let log = self.log.lock().unwrap();
        while log.recv_timeout(Duration::from_secs(10)).expect(message) != message {}
    }
}

fn post(body: &str, headers: &str) -> String {
    let length = body.len();
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:1\r\nContent-Type: application/json\r\n\
         Content-Length: {length}\r\n{headers}\r\n{body}"
    )
}

fn question_body(question: &str, stream: bool) -> String {
    let tools = json!([{"type": "function", "function": {"name": "get_weather"}}]);
    json!({"messages": [{"role": "user", "content": question}], "stream": stream, "tools": tools}).to_string()
}

fn events(body: &str) -> Vec<Value> {
    let data: Vec<&str> = body.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
    assert_eq!(data.last(), Some(&"[DONE]"), "{body}");
    data[..data.len() - 1].iter().map(|d| serde_json::from_str(d).unwrap()).collect()
}

#[test]
fn stream_and_full_reply_have_equal_text() {
    let server = start(None);
    let full = server.ask("hello");
    let message = &full["choices"][0]["message"];
    assert_eq!(message["content"], "Xin chào \"bạn\" 👋");
    assert_eq!(full["choices"][0]["finish_reason"], "stop");
    assert_eq!(full["usage"]["prompt_tokens"], 10);
    assert_eq!(full["usage"]["completion_tokens"], 5);
    assert_eq!(full["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
    let (status, body) = server.post(&question_body("hello", true));
    assert_eq!(status, 200);
    let events = events(&body);
    let text = |key: &str| events.iter().filter_map(|e| e["choices"][0]["delta"][key].as_str()).collect::<String>();
    assert_eq!(message["content"], text("content"));
    assert_eq!(message["reasoning_content"], text("reasoning_content"));
    assert_eq!(text("role"), "assistant");
    assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "stop");
}

#[test]
fn thinking_goes_to_reasoning_content() {
    let message = &start(None).ask("hello")["choices"][0]["message"];
    assert_eq!(message["reasoning_content"], "Hmm. ");
    assert!(!message["content"].as_str().unwrap().contains("Hmm"));
}

#[test]
fn tool_calls_use_openai_shape() {
    let server = start(None);
    let full = server.ask("tool");
    let call = &full["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(call["type"], "function");
    assert_eq!(call["function"], json!({"name": "get_weather", "arguments": "{\"city\":\"Lisbon\"}"}));
    assert!(!call["id"].as_str().unwrap().is_empty());
    assert_eq!(full["choices"][0]["finish_reason"], "tool_calls");
    let events = events(&server.post(&question_body("tool", true)).1);
    let deltas: Vec<&Value> =
        events.iter().map(|e| &e["choices"][0]["delta"]["tool_calls"][0]).filter(|c| !c.is_null()).collect();
    assert_eq!(deltas.len(), 1);
    assert_eq!(deltas[0]["index"], 0);
    assert_eq!(deltas[0]["function"], call["function"]);
    assert_ne!(deltas[0]["id"], call["id"], "each call has its own ID");
}

#[test]
fn long_prompt_returns_400() {
    let server = start(None);
    for stream in [false, true] {
        let (status, body) = server.post(&question_body("long", stream));
        assert_eq!(status, 400);
        let error: Value = serde_json::from_str(&body).unwrap();
        assert!(error["error"]["message"].as_str().unwrap().contains("context"), "{body}");
    }
    assert_eq!(server.post(&question_body("broken", false)).0, 500);
}

#[test]
fn bad_json_returns_400() {
    let server = start(None);
    let image = r#"{"messages":[{"role":"user","content":[{"type":"image_url"}]}]}"#;
    let message = r#""messages":[{"role":"user","content":"hello"}]"#;
    for body in ["", "{", "[]", "{}", r#"{"messages":[]}"#, r#"{"messages":"x"}"#, image] {
        assert_eq!(server.post(body).0, 400, "{body}");
    }
    for field in [
        r#""temperature":"x""#,
        r#""temperature":-1"#,
        r#""max_tokens":0"#,
        r#""top_p":2"#,
        r#""stop":5"#,
        r#""tools":{}"#,
    ] {
        assert_eq!(server.post(&format!("{{{message},{field}}}")).0, 400, "{field}");
    }
    assert_eq!(server.post(&format!("{{{message}}}")).0, 200);
}

#[test]
fn settings_have_the_defaults_of_the_model_card() {
    let server = start(None);
    let text = |v: Value| v["choices"][0]["message"]["content"].as_str().unwrap().to_string();
    assert_eq!(text(server.ask("settings")), format!("1 0.95 20 {} [] High true", usize::MAX));
    let body = json!({"messages": [{"role": "user", "content": "settings"}], "temperature": 0.5, "top_p": 0.5, "top_k": 7,
        "max_completion_tokens": 9, "stop": "END", "keep_chat": false, "chat_template_kwargs": {"enable_thinking": false}});
    let (_, body) = server.post(&body.to_string());
    assert_eq!(text(serde_json::from_str(&body).unwrap()), "0.5 0.5 7 9 [\"END\"] Off false");
}

#[test]
fn disconnect_cancels_and_next_request_works() {
    let server = start(None);
    for stream in [true, false] {
        let client = server.open(&post(&question_body("slow", stream), ""));
        server.wait_for("start slow");
        drop(client);
        server.wait_for("cancelled");
        server.ask("hello");
    }
}

#[test]
fn stream_starts_while_the_prompt_is_read() {
    let server = start(None);
    let mut client = server.open(&post(&question_body("reading", true), ""));
    client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let mut answer = String::new();
    while !answer.contains(": reading") {
        let mut part = [0; 512];
        let count = client.read(&mut part).expect("the server sends data before the reply");
        assert!(count > 0, "{answer}");
        answer.push_str(std::str::from_utf8(&part[..count]).unwrap());
    }
    assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
}

#[test]
fn second_request_waits() {
    let server = start(None);
    let first = server.open(&post(&question_body("slow", true), ""));
    server.wait_for("start slow");
    let mut second = server.open(&post(&question_body("hello", false), ""));
    assert_eq!(server.send("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n").0, 200, "other paths do not wait");
    assert!(server.log.lock().unwrap().recv_timeout(Duration::from_millis(200)).is_err(), "one request at a time");
    drop(first);
    let mut answer = String::new();
    second.read_to_string(&mut answer).unwrap();
    assert!(answer.contains("Xin"), "{answer}");
}

#[test]
fn public_address_without_key_is_refused() {
    assert!(check_address("127.0.0.1", None).is_ok());
    assert!(check_address("localhost", None).is_ok());
    assert!(check_address("0.0.0.0", None).is_err());
    assert!(check_address("192.168.1.5", Some("")).is_err());
    assert!(check_address("0.0.0.0", Some("secret")).is_ok());
}

#[test]
fn wrong_key_returns_401() {
    let server = start(Some("secret"));
    let body = question_body("hello", false);
    for header in
        ["", "Authorization: Bearer wrong\r\n", "Authorization: secret\r\n", "Authorization: Bearer secret2\r\n"]
    {
        assert_eq!(server.send(&post(&body, header)).0, 401, "{header}");
    }
    assert_eq!(server.send(&post(&body, "authorization: Bearer secret\r\n")).0, 200);
    assert_eq!(server.send("GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n").0, 401);
}

#[test]
fn web_pages_cannot_use_the_local_api() {
    let server = start(None);
    let request = post(&question_body("hello", false), "");
    assert_eq!(server.send(&request.replace("application/json", "text/plain")).0, 415);
    assert_eq!(server.send(&request.replace("127.0.0.1:1", "evil.example")).0, 403);
    assert_eq!(server.send(&request.replace("127.0.0.1:1", "100.80.1.2.evil.example:80")).0, 403);
    assert_eq!(server.send(&request.replace("Host: 127.0.0.1:1\r\n", "")).0, 403);
    assert_eq!(server.send(&request.replace("127.0.0.1:1", "chat:8765")).0, 403, "a Wi-Fi network can fake it");
    for host in ["LOCALHOST:8765", "100.80.1.2:8765", "[::1]:8765"] {
        assert_eq!(server.send(&request.replace("127.0.0.1:1", host)).0, 200, "{host}");
    }
}

#[test]
fn bad_http_does_not_stop_the_server() {
    let server = start(None);
    assert_eq!(server.send("GET /nothing HTTP/1.1\r\nHost: localhost\r\n\r\n").0, 404);
    assert_eq!(server.send("GET /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n").0, 405);
    assert_eq!(server.send("hello\r\n\r\n").0, 400);
    let huge = post("", "").replace("Content-Length: 0", "Content-Length: 99999999999");
    assert_eq!(server.send(&huge).0, 413);
    assert_eq!(server.send(&format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(40_000))).0, 431);
    server.ask("hello");
}

#[test]
fn chat_page_is_one_local_file() {
    for server in [start(None), start(Some("secret"))] {
        let (status, page) = server.send("GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(status, 200, "the page needs no key");
        assert!(page.starts_with("<!doctype html>"));
        assert!(!page.contains("http://") && !page.contains("https://"));
        assert!(!page.contains("innerHTML"), "the text of the model must not become HTML");
    }
}

#[test]
fn status_shows_work_and_the_last_reply() {
    let server = start(None);
    let status = || -> Value {
        let (code, body) = server.send("GET /status HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(code, 200, "{body}");
        serde_json::from_str(&body).unwrap()
    };
    let until = |state: &str| {
        for _ in 0..200 {
            if status()["state"] == state {
                return status();
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        panic!("no {state}: {}", status());
    };
    let s = status();
    assert_eq!((&s["state"], &s["replies"], &s["last_reply"]), (&json!("idle"), &json!(0), &Value::Null));

    server.ask("hello");
    let s = until("idle");
    assert_eq!((&s["replies"], &s["errors"]), (&json!(1), &json!(0)));
    assert_eq!((&s["last_reply"]["tokens"], &s["last_reply"]["seconds_ago"]), (&json!(5), &json!(0)));
    assert!(s["last_reply"]["tokens_per_second"].as_f64().unwrap() > 0.0, "{s}");
    assert_eq!((&s["total_tokens"], &s["reply"]), (&json!(5), &Value::Null));

    // The only part of this reply comes after its last token.
    server.ask("only a call");
    let speed = until("idle")["last_reply"]["tokens_per_second"].as_f64().unwrap();
    assert!(speed <= 20.0, "4 tokens in 0.2 seconds are not {speed} tokens/s");

    assert_eq!(server.post(&question_body("broken", false)).0, 500);
    assert_eq!(server.post(&question_body("long", false)).0, 400);
    let s = until("idle");
    assert_eq!((&s["replies"], &s["errors"]), (&json!(2), &json!(1)), "a bad request is not a server error");

    let reading = server.open(&post(&question_body("reading", true), ""));
    assert_eq!(until("reading")["seconds_without_progress"], 0);
    let waiting = server.open(&post(&question_body("slow", true), ""));
    while status()["waiting"] != 1 {
        std::thread::sleep(Duration::from_millis(20));
    }
    drop(reading);
    assert_eq!(until("writing")["waiting"], 0);
    std::thread::sleep(Duration::from_millis(50));
    let reply = &status()["reply"];
    assert!(reply["tokens"].as_u64().unwrap() > 1 && reply["tokens_per_second"].as_f64().unwrap() > 1.0, "{reply}");
    drop(waiting);
    assert_eq!(until("idle")["replies"], 2, "a cancelled reply does not count");
}
