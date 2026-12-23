//! The HTTP API. One thread makes all replies, and each connection has a thread that waits for its reply.

mod chat;
mod http;
mod status;

use crate::generate::{Reply, Sampling};
use crate::text::{Message, Part, Thinking};
use chat::{Options, reply};
use http::{Failure, Request, check_host, read_body, read_head, send, send_error};
use serde_json::{Value, json};
use status::{Status, Work};
use std::io;
use std::net::{IpAddr, TcpListener, TcpStream};
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MODEL: &str = "qwen4-35b-a3b";
const MAX_CONNECTIONS: usize = 32;
const TIMEOUT: Duration = Duration::from_secs(30);
pub struct Config {
    pub api_key: Option<String>,
}

/// One chat request.
pub struct Chat {
    pub messages: Vec<Message>,
    pub tools: Vec<Value>,
    pub thinking: Thinking,
    pub sampling: Sampling,
    /// `false` for a single request that no other request continues.
    pub keep: bool,
}

pub type Generate<'a> = dyn FnMut(&Chat, &mut dyn FnMut(Part) -> ControlFlow<()>) -> io::Result<Reply> + 'a;

enum Event {
    /// The request left the queue. The generator can still refuse it.
    Start,
    Part(Part),
    End(io::Result<Reply>),
}

struct Job {
    chat: Chat,
    events: Sender<Event>,
}

/// Another computer can reach all addresses that are not loopback addresses.
pub fn check_address(host: &str, api_key: Option<&str>) -> Result<(), String> {
    let local = host == "localhost" || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback());
    if local || api_key.is_some_and(|k| !k.is_empty()) {
        return Ok(());
    }
    Err(format!("other computers can reach {host}. Set --api-key, or use the host 127.0.0.1"))
}

/// Accepts requests until the process ends. `generate` runs on the thread that calls this function.
pub fn serve(listener: TcpListener, config: Config, generate: &mut Generate) {
    let (jobs, queue) = channel::<Job>();
    let config = Arc::new(config);
    let status = Arc::new(Mutex::new(Status::default()));
    let shared = status.clone();
    std::thread::spawn(move || accept(&listener, &config, &jobs, &shared));
    for Job { chat, events } in queue {
        status.lock().unwrap().waiting -= 1;
        // The client can be gone after a long time in the queue.
        if events.send(Event::Start).is_err() {
            continue;
        }
        status.lock().unwrap().work = Some(Work { progress: Instant::now(), writing: None, parts: 0 });
        let end = generate(&chat, &mut |part| {
            if let Some(work) = &mut status.lock().unwrap().work {
                work.progress = Instant::now();
                if !matches!(&part, Part::Text(text) if text.is_empty()) {
                    work.writing.get_or_insert(work.progress);
                }
                work.parts += work.writing.is_some() as usize;
            }
            match events.send(Event::Part(part)) {
                Ok(()) => ControlFlow::Continue(()),
                Err(_) => ControlFlow::Break(()),
            }
        });
        status.lock().unwrap().end(&end);
        let _ = events.send(Event::End(end));
    }
}

fn accept(listener: &TcpListener, config: &Arc<Config>, jobs: &Sender<Job>, status: &Arc<Mutex<Status>>) {
    let active = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else {
            // For example, too many open files. Other connections can end in this time.
            std::thread::sleep(Duration::from_millis(100));
            continue;
        };
        if active.load(Relaxed) >= MAX_CONNECTIONS {
            let _ = send_error(&mut stream, 503, "too many connections");
            continue;
        }
        active.fetch_add(1, Relaxed);
        let (active, config, jobs, status) = (active.clone(), config.clone(), jobs.clone(), status.clone());
        std::thread::spawn(move || {
            // A write error means that the client is gone, so nobody can read a message about it.
            let _ = connection(&mut stream, &config, &jobs, &status);
            active.fetch_sub(1, Relaxed);
        });
    }
}

fn connection(stream: &mut TcpStream, config: &Config, jobs: &Sender<Job>, status: &Mutex<Status>) -> io::Result<()> {
    stream.set_read_timeout(Some(TIMEOUT))?;
    stream.set_write_timeout(Some(TIMEOUT))?;
    stream.set_nodelay(true)?;
    match respond(stream, config, jobs, status) {
        Err(Failure::Refused(status, message)) => send_error(stream, status, &message),
        Err(Failure::Gone(e)) => Err(e),
        Ok(()) => Ok(()),
    }
}

fn respond(stream: &mut TcpStream, config: &Config, jobs: &Sender<Job>, status: &Mutex<Status>) -> Result<(), Failure> {
    let request = read_head(stream)?;
    authorize(&request, config)?;
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/") => send(stream, 200, "text/html; charset=utf-8", page().as_bytes())?,
        ("GET", "/status") => {
            let body = status.lock().unwrap().json().to_string();
            send(stream, 200, "application/json", body.as_bytes())?;
        }
        ("GET", "/v1/models") => {
            let model = json!({"id": MODEL, "object": "model", "created": 0, "owned_by": "Qwen"});
            send(stream, 200, "application/json", json!({"object": "list", "data": [model]}).to_string().as_bytes())?;
        }
        ("POST", "/v1/chat/completions") => {
            let body = read_body(stream, &request)?;
            let options = Options::parse(&body).map_err(|message| Failure::Refused(400, message))?;
            let (events, results) = channel();
            status.lock().unwrap().waiting += 1;
            let _ = jobs.send(Job { chat: options.chat, events });
            reply(stream, results, options.stream, options.usage)?;
        }
        (_, "/" | "/status" | "/v1/models" | "/v1/chat/completions") => {
            return Err(Failure::Refused(405, "this method is not available".into()));
        }
        _ => return Err(Failure::Refused(404, "this path does not exist".into())),
    }
    Ok(())
}

fn page() -> String {
    include_str!("chat.html")
        .replace("/*style*/", include_str!("page.css"))
        .replace("/*markdown*/", include_str!("markdown.js"))
}

fn authorize(request: &Request, config: &Config) -> Result<(), Failure> {
    let Some(key) = config.api_key.as_deref().filter(|k| !k.is_empty()) else {
        return check_host(request);
    };
    if !request.path.starts_with("/v1/") {
        return Ok(());
    }
    let given = request.header("authorization").strip_prefix("Bearer ").unwrap_or_default().as_bytes();
    // The time must not depend on the number of correct characters.
    let different = given.iter().zip(key.as_bytes()).fold(given.len() ^ key.len(), |d, (a, b)| d | (a ^ b) as usize);
    if different == 0 { Ok(()) } else { Err(Failure::Refused(401, "the API key is wrong".into())) }
}
