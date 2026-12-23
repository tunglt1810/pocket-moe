//! The web page of the bot. The owner opens it through Tailscale, so its text does not go through Telegram.

// The engine has the same small HTTP server. The package of the engine has large dependencies, so use only this file.
#[path = "../../src/server/http.rs"]
#[allow(dead_code)]
mod http;

use crate::bot::{Bot, now};
use crate::store::Store;
use crate::telegram::Buttons;
use http::{Failure, check_host, read_body, read_head, send, send_error};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io;
use std::net::{TcpListener, TcpStream};
use std::sync::{Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const FILE: &str = "page.json";
const MAX_ENTRIES: usize = 200;
/// A longer text takes minutes to read.
const MAX_TEXT: usize = 8000;
const TIMEOUT: Duration = Duration::from_secs(30);
/// The browser asks again after this time without a change.
const WAIT: Duration = Duration::from_secs(25);

/// One message on the page
#[derive(Serialize, Deserialize, Clone, Default)]
#[serde(default)]
pub struct Entry {
    pub id: i64,
    /// The last change
    #[serde(skip)]
    pub version: i64,
    pub time: i64,
    /// The owner wrote it.
    pub mine: bool,
    pub text: String,
    pub buttons: Buttons,
    /// A check-in that has no answer
    pub question: Option<String>,
}

struct Log {
    /// Increases with each change. After a restart, it continues above all older values, because it starts with the time.
    version: i64,
    entries: Vec<Entry>,
    /// The part of the reply that the model wrote until now
    draft: String,
    /// The time when the owner sent the message that has no reply
    since: Option<Instant>,
}

pub struct Page {
    log: Mutex<Log>,
    changed: Condvar,
    store: Store,
}

impl Page {
    pub fn open(store: Store) -> io::Result<Page> {
        let mut entries: Vec<Entry> = store.read(FILE)?.unwrap_or_default();
        let version = entries.iter().map(|e| e.id + 1).fold(now() * 1000, i64::max);
        entries.iter_mut().for_each(|e| e.version = version);
        let restarted = !entries.is_empty();
        let log = Mutex::new(Log { version, entries, draft: String::new(), since: None });
        let page = Page { log, changed: Condvar::new(), store };
        if restarted {
            page.say("(I started again, so I no longer know the text above.)");
        }
        Ok(page)
    }

    fn update<T>(&self, change: impl FnOnce(&mut Log) -> T) -> T {
        let mut log = self.log.lock().unwrap();
        log.version += 1;
        let out = change(&mut log);
        self.changed.notify_all();
        out
    }

    fn save(&self, log: &Log) {
        if let Err(e) = self.store.write(FILE, &log.entries) {
            eprintln!("cannot save the page: {e}");
        }
    }

    pub fn add(&self, entry: Entry) {
        self.update(|log| {
            log.entries.push(Entry { id: log.version, version: log.version, time: now(), ..entry });
            let old = log.entries.len().saturating_sub(MAX_ENTRIES);
            log.entries.drain(..old);
            self.save(log);
        });
    }

    pub fn say(&self, text: &str) {
        self.add(Entry { text: text.into(), ..Entry::default() });
    }

    fn edit(&self, id: i64, text: String, buttons: Buttons) {
        self.update(|log| {
            let version = log.version;
            if let Some(entry) = log.entries.iter_mut().find(|e| e.id == id) {
                *entry = Entry { version, text, buttons, question: None, ..entry.clone() };
                self.save(log);
            }
        });
    }

    pub fn clear(&self) {
        self.update(|log| {
            log.entries.clear();
            (log.draft, log.since) = (String::new(), None);
            self.save(log);
        });
    }

    /// Permits one message without a reply. Returns `false` if there is one.
    fn begin(&self) -> bool {
        self.update(|log| log.since.is_none() && log.since.replace(Instant::now()).is_none())
    }

    /// Removes the draft. The page shows this together with the next message, so the text does not disappear for a moment.
    pub fn end(&self) {
        let mut log = self.log.lock().unwrap();
        (log.draft, log.since) = (String::new(), None);
    }

    pub fn draft(&self, part: &str) {
        self.update(|log| log.draft.push_str(part));
    }

    /// Waits for a change after the version `after`, and returns the messages that are different.
    fn state(&self, after: i64, wait: Duration) -> Value {
        let log = self.log.lock().unwrap();
        let (log, _) = self.changed.wait_timeout_while(log, wait, |log| log.version == after).unwrap();
        let changed: Vec<&Entry> = log.entries.iter().filter(|e| e.version > after).collect();
        json!({
            "version": log.version,
            // The page removes all older messages.
            "first": log.entries.first().map_or(log.version, |e| e.id),
            "messages": changed,
            "draft": log.draft,
            "busy": log.since.map(|since| since.elapsed().as_secs()),
        })
    }
}

pub fn serve(bot: &Bot, listener: &TcpListener) {
    thread::scope(|scope| {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else {
                thread::sleep(Duration::from_millis(100));
                continue;
            };
            scope.spawn(move || {
                let result = match respond(bot, &mut stream) {
                    Err(Failure::Refused(status, message)) => send_error(&mut stream, status, &message),
                    Err(Failure::Gone(e)) => Err(e),
                    Ok(answer) => send(&mut stream, 200, "application/json", answer.to_string().as_bytes()),
                };
                // The browser closed the connection, so nobody can read a message about it.
                drop(result);
            });
        }
    });
}

fn html() -> String {
    include_str!("page.html")
        .replace("/*style*/", include_str!("../../src/server/page.css"))
        .replace("/*markdown*/", include_str!("../../src/server/markdown.js"))
}

fn respond(bot: &Bot, stream: &mut TcpStream) -> Result<Value, Failure> {
    let refused = |status, text: &str| Failure::Refused(status, text.into());
    stream.set_read_timeout(Some(TIMEOUT))?;
    stream.set_write_timeout(Some(TIMEOUT))?;
    let request = read_head(stream)?;
    check_host(&request)?;
    if (request.method.as_str(), request.path.as_str()) == ("GET", "/") {
        send(stream, 200, "text/html; charset=utf-8", html().as_bytes())?;
        return Err(Failure::Gone(io::ErrorKind::ConnectionAborted.into()));
    }
    if request.method != "POST" {
        return Err(refused(404, "this path does not exist"));
    }
    let body: Value =
        serde_json::from_slice(&read_body(stream, &request)?).map_err(|_| refused(400, "the body is not JSON"))?;
    let text = body["text"].as_str().unwrap_or("").trim();
    if text.chars().count() > MAX_TEXT {
        return Err(refused(413, &format!("the text has more than {MAX_TEXT} characters")));
    }
    let id = body["id"].as_i64().unwrap_or(0);
    match request.path.as_str() {
        "/state" => return Ok(bot.page.state(body["after"].as_i64().unwrap_or(0), WAIT)),
        "/send" if text.is_empty() => return Err(refused(400, "the text is missing")),
        "/send" => bot.page_message(text).map_err(|e| refused(409, e))?,
        "/stop" => bot.stop_page(),
        "/press" => {
            let (text, buttons) = bot.act(body["data"].as_str().unwrap_or(""));
            bot.page.edit(id, text, buttons);
        }
        "/answer" => {
            let entry = bot.page.log.lock().unwrap().entries.iter().find(|e| e.id == id).cloned();
            let question = entry.and_then(|e| e.question).ok_or(refused(409, "this question has an answer"))?;
            if text.is_empty() {
                return Err(refused(400, "the text is missing"));
            }
            bot.save_answer(&question, text).map_err(|e| Failure::Refused(500, e))?;
            bot.page.edit(id, format!("❓ {question}\n\nAnswer: {text}"), vec![]);
        }
        _ => return Err(refused(404, "this path does not exist")),
    }
    Ok(json!({}))
}

impl Bot {
    fn page_message(&self, text: &str) -> Result<(), &'static str> {
        let mine = || self.page.add(Entry { mine: true, text: text.into(), ..Entry::default() });
        if text.starts_with('/') {
            if text != "/new" {
                mine();
            }
            self.command(crate::bot::Place::Page, text);
            return Ok(());
        }
        if !self.page.begin() {
            return Err("the bot did not complete its last reply");
        }
        mine();
        self.start_page_reply(text);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bot::Place;
    use crate::bot::tests::{Other, other, test_bot};
    use crate::chat::run;
    use crate::jobs::{Kind, Phase};
    use crate::model::tests::stream;
    use crate::schedule::Schedule;
    use crate::telegram::tests::server;
    use std::sync::Arc;

    /// Starts the page of a bot. The function sends a request to it and returns the status and the answer.
    fn open(bot: Bot) -> (Arc<Bot>, impl Fn(&str, Value) -> (u16, Value)) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let bot = Arc::new(bot);
        let shared = bot.clone();
        thread::spawn(move || serve(&shared, &listener));
        let agent = crate::net::agent(vec![]);
        let post = move |path: &str, body: Value| {
            let request = agent.post(format!("http://{address}{path}")).header("Content-Type", "application/json");
            let mut answer = request.send(body.to_string()).unwrap();
            let text = answer.body_mut().read_to_string().unwrap();
            (answer.status().as_u16(), serde_json::from_str(&text).unwrap())
        };
        (bot, post)
    }

    fn texts(state: &Value) -> Vec<&str> {
        state["messages"].as_array().unwrap().iter().map(|m| m["text"].as_str().unwrap()).collect()
    }

    fn say(text: &str) -> String {
        stream(&[json!({"content": text})], "stop")
    }

    /// A bot without Telegram whose engine sends these answers
    fn without_telegram(name: &str, answers: Vec<String>) -> (Bot, Other) {
        let mut answers = answers.into_iter();
        let (engine, _requests) = server(move |_, _| answers.next().map_or((500, String::new()), |a| (200, a)));
        let other = other(name);
        let mut bot = other.bot(&engine);
        bot.telegram = None;
        (bot, other)
    }

    #[test]
    fn works_without_telegram() {
        let (bot, mut other) = without_telegram("page_without_telegram", vec![say("Hello Lan.")]);
        let (bot, post) = open(bot);
        assert_eq!(post("/send", json!({"text": "Hi"})).0, 200);
        let (_, state) = post("/state", json!({"after": 0}));
        assert_eq!((texts(&state), state["busy"].is_u64()), (vec!["Hi"], true));
        assert_eq!(post("/send", json!({"text": "Again"})).0, 409, "one message at a time");
        run(&bot, other.close());
        let (_, state) = post("/state", json!({"after": state["version"]}));
        assert_eq!((texts(&state), &state["busy"]), (vec!["Hello Lan."], &Value::Null));
        assert_eq!(state["messages"][0]["mine"], false);
    }

    #[test]
    fn a_job_and_its_buttons_work() {
        let (bot, _other) = without_telegram("page_job", vec![]);
        let (bot, post) = open(bot);
        post("/send", json!({"text": "/remind daily 07:00 drink"}));
        post("/send", json!({"text": "/jobs"}));
        let (_, state) = post("/state", json!({"after": 0}));
        assert!(texts(&state)[1].starts_with("Saved. Reminder: drink"));
        let list = state["messages"].as_array().unwrap().last().unwrap();
        assert_eq!(list["buttons"][0][1], json!(["Delete #1", "delete:1"]));
        post("/press", json!({"id": list["id"], "data": "delete:1"}));
        assert!(bot.state().jobs.is_empty());
        let (_, state) = post("/state", json!({"after": state["version"]}));
        assert!(texts(&state)[0].starts_with("There are no jobs"));
        assert_eq!((state["messages"].as_array().unwrap().len(), &state["messages"][0]["id"]), (1, &list["id"]));
    }

    #[test]
    fn a_checkin_keeps_the_answer() {
        let (bot, _other) = without_telegram("page_checkin", vec![]);
        let (bot, post) = open(bot);
        let schedule = Schedule::parse("daily 21:00").unwrap();
        let job = bot.add_job(Kind::Checkin, schedule, "Done today?", Phase::Active).unwrap();
        bot.run_due_jobs(job.next).unwrap();
        let (_, state) = post("/state", json!({"after": 0}));
        assert_eq!(state["messages"][0]["question"], "Done today?");
        let answer = json!({"id": state["messages"][0]["id"], "text": "The page"});
        assert_eq!(post("/answer", answer.clone()).0, 200);
        assert_eq!(post("/answer", answer).0, 409);
        let (_, state) = post("/state", json!({"after": state["version"]}));
        assert!(texts(&state)[0].ends_with("Answer: The page"));
    }

    #[test]
    fn a_job_goes_to_both_places() {
        let (bot, other) = test_bot("page_both_places");
        let job = bot.add_job(Kind::Remind, Schedule::parse("every 1h").unwrap(), "drink", Phase::Active).unwrap();
        bot.run_due_jobs(job.next).unwrap();
        assert_eq!(other.texts(), ["⏰ drink"]);
        assert_eq!(texts(&bot.page.state(0, Duration::ZERO)), ["⏰ drink"]);
    }

    #[test]
    fn telegram_does_not_get_the_text_of_the_page() {
        let mut answers = vec![say("Private reply."), say("Reply.")].into_iter();
        let (engine, requests) = server(move |_, _| (200, answers.next().unwrap()));
        let mut other = other("page_is_private");
        let bot = other.bot(&engine);
        bot.change(|state| state.owner = Some(crate::bot::tests::OWNER));
        bot.page_message("Private question").unwrap();
        bot.command(Place::Page, "/jobs");
        bot.send_work(crate::chat::Work::Text(Place::Telegram, "Hi".into()));
        run(&bot, other.close());
        assert!(!format!("{:?}", other.sent()).contains("rivate"));
        assert!(!requests.try_iter().last().unwrap().1.to_string().contains("rivate"), "each place has its history");
    }

    #[test]
    fn a_new_chat_removes_the_message_that_waits() {
        let (engine, requests) = server(move |_, _| (200, say("1")));
        let mut other = other("page_new_chat");
        let bot = other.bot(&engine);
        bot.change(|state| state.owner = Some(crate::bot::tests::OWNER));
        bot.page_message("old").unwrap();
        bot.page_message("/new").unwrap();
        bot.send_work(crate::chat::Work::Text(Place::Telegram, "Hi".into()));
        run(&bot, other.close());
        let state = bot.page.state(0, Duration::ZERO);
        assert_eq!((texts(&state).len(), &state["first"], &state["busy"]), (0, &state["version"], &Value::Null));
        let sent: Vec<Value> = requests.try_iter().map(|(_, body)| body).collect();
        assert_eq!(sent.len(), 1);
        assert!(sent[0]["messages"][1]["content"].as_str().unwrap().ends_with("] Hi"));
    }

    #[test]
    fn stop_works_before_the_reply_starts() {
        let (bot, mut other) = without_telegram("page_stop", vec![say("A long story")]);
        let (bot, post) = open(bot);
        post("/send", json!({"text": "Write a story"}));
        post("/stop", json!({}));
        run(&bot, other.close());
        assert_eq!(texts(&post("/state", json!({"after": 0})).1), ["Write a story", "(stopped)"]);
    }

    #[test]
    fn a_restart_keeps_the_messages() {
        let (bot, other) = test_bot("page_restart");
        bot.page.say("⏰ drink");
        let before = bot.page.state(0, Duration::ZERO);
        let bot = other.restart(bot);
        let state = bot.page.state(before["version"].as_i64().unwrap(), Duration::ZERO);
        assert_eq!(texts(&state), ["⏰ drink", "(I started again, so I no longer know the text above.)"]);
        assert_eq!(state["messages"][0]["id"], before["messages"][0]["id"]);
        for n in 0..MAX_ENTRIES {
            bot.page.say(&n.to_string());
        }
        assert_eq!(texts(&bot.page.state(0, Duration::ZERO)).len(), MAX_ENTRIES);
    }

    #[test]
    fn waits_for_a_change() {
        let (bot, _other) = test_bot("page_waits");
        let version = bot.page.state(0, Duration::ZERO)["version"].as_i64().unwrap();
        let start = Instant::now();
        assert!(texts(&bot.page.state(version, Duration::from_millis(50))).is_empty());
        assert!(start.elapsed() >= Duration::from_millis(50));
        thread::scope(|scope| {
            scope.spawn(|| {
                thread::sleep(Duration::from_millis(20));
                bot.page.draft("One");
            });
            assert_eq!(bot.page.state(version, Duration::from_secs(10))["draft"], "One");
        });
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn other_web_pages_have_no_access() {
        let (bot, _other) = without_telegram("page_access", vec![]);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        thread::spawn(move || serve(&bot, &listener));
        let status = |host: &str, kind: &str| {
            let agent = crate::net::agent(vec![]);
            let request = agent.post(format!("http://{address}/send")).header("Host", host);
            request.header("Content-Type", kind).send(r#"{"text": "/jobs"}"#).unwrap().status().as_u16()
        };
        assert_eq!(status("100.80.1.2:8766", "application/json"), 200);
        assert_eq!(status("example.com:8766", "application/json"), 403);
        assert_eq!(status("100.80.1.2:8766", "text/plain"), 415);
    }

    #[test]
    fn refuses_incorrect_requests() {
        let (bot, _other) = without_telegram("page_incorrect", vec![]);
        let (_bot, post) = open(bot);
        assert_eq!(post("/send", json!({"text": " "})).0, 400);
        assert_eq!(post("/send", json!({"text": "é".repeat(MAX_TEXT + 1)})).0, 413);
        assert_eq!(post("/nothing", json!({})).0, 404);
        assert_eq!(post("/press", json!({"id": 1, "data": "delete:9"})).0, 200, "an old button does nothing");
    }

    #[test]
    fn the_page_is_complete() {
        let html = html();
        assert!(!html.contains("/*style*/") && !html.contains("/*markdown*/"));
        assert!(html.contains("function markdown("));
    }
}
