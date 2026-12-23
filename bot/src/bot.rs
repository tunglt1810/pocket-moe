//! The state of the bot, its owner, and its commands

use crate::chat::Work;
use crate::jobs::{Job, Kind, Phase};
use crate::model::Model;
use crate::page::{Entry, Page};
use crate::schedule::Schedule;
use crate::store::Store;
use crate::telegram::{Buttons, Extra, Failure, Message, Press, Telegram, Update};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs::read_to_string;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::Sender;
use std::sync::{Mutex, MutexGuard};
use std::thread::sleep;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const STATE: &str = "state.json";
/// About 300 tokens. All notes are in each request to the model.
const MAX_NOTES: usize = 1200;
const HELP: &str = "Write to me, or use a command:
/remind 18:00 call Lan
/remind daily 07:00 take the medicine
/checkin weekdays 21:00 What did you complete today?
/jobs: show, pause, and delete jobs
/notes: show and delete notes
/status: state of the phone and the engine
/new: start a new conversation

A time can be 18:00, 20m, 2h, 2027-01-31 18:00, daily 07:00, weekdays 08:15, weekly mon,fri 18:00, or every 2h.";

/// Where the owner writes. Each place has its own conversation.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Place {
    Telegram,
    Page,
}

#[derive(Serialize, Deserialize, Default)]
#[serde(default)]
pub struct State {
    /// The Telegram ID of the only person who gets answers
    pub owner: Option<i64>,
    /// The first person who sends this code is the owner.
    code: Option<String>,
    /// The first Telegram update that the bot did not see
    pub offset: i64,
    last_id: u32,
    pub jobs: Vec<Job>,
    pub notes: Vec<(u32, String)>,
    /// Message IDs and texts of the last check-ins
    pub questions: Vec<(i64, String)>,
}

impl State {
    pub fn new_id(&mut self) -> u32 {
        self.last_id += 1;
        self.last_id
    }
}

pub struct Bot {
    /// `None` if the owner did not save a key.
    pub telegram: Option<Telegram>,
    pub page: Page,
    pub model: Model,
    /// Local time minus UTC in seconds
    pub offset: i32,
    /// Stops the reply for each place
    stops: [AtomicBool; 2],
    store: Store,
    /// The last save of the state failed, and the owner knows it.
    unsaved: AtomicBool,
    state: Mutex<State>,
    work: Sender<Work>,
}

pub fn now() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_secs() as i64)
}

impl Bot {
    pub fn new(
        telegram: Option<Telegram>,
        model: Model,
        offset: i32,
        store: Store,
        work: Sender<Work>,
    ) -> io::Result<Bot> {
        let state = Mutex::new(store.read(STATE)?.unwrap_or_default());
        Ok(Bot {
            telegram,
            page: Page::open(store.clone())?,
            model,
            offset,
            stops: Default::default(),
            store,
            unsaved: AtomicBool::new(false),
            state,
            work,
        })
    }

    pub fn stop(&self, place: Place) -> &AtomicBool {
        &self.stops[place as usize]
    }

    /// Do not call Telegram or the model while you hold this.
    pub fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap()
    }

    /// Changes the state and saves it. If this is not possible, the owner gets one warning.
    pub fn change<T>(&self, change: impl FnOnce(&mut State) -> T) -> T {
        let mut state = self.state();
        let out = change(&mut state);
        let result = self.store.write(STATE, &*state);
        drop(state);
        let known = self.unsaved.swap(result.is_err(), Relaxed);
        if let Err(e) = result {
            eprintln!("cannot save the state: {e}");
            if !known {
                self.tell(&format!("⚠️ I cannot save changes, so a restart loses them: {e}"));
            }
        }
        out
    }

    /// The code that connects the owner. `None` if there is an owner.
    pub fn code(&self) -> io::Result<Option<String>> {
        if self.state().owner.is_some() {
            return Ok(None);
        }
        if self.state().code.is_none() {
            let mut bytes = [0; 16];
            io::Read::read_exact(&mut std::fs::File::open("/dev/urandom")?, &mut bytes)?;
            let code = bytes.iter().map(|b| format!("{b:02x}")).collect();
            self.change(|state| state.code = Some(code));
        }
        Ok(self.state().code.clone())
    }

    /// Sends a message to all places.
    pub fn tell(&self, text: &str) {
        self.say(Place::Page, text, Extra::None);
        self.say(Place::Telegram, text, Extra::None);
    }

    /// Sends a message to the owner. After a network error or a limit, it tries again, because a reply can take a
    /// minute of work.
    /// The log gets an error without the text.
    pub fn say(&self, place: Place, text: &str, extra: Extra) {
        if place == Place::Page {
            let buttons = if let Extra::Buttons(buttons) = extra { buttons } else { vec![] };
            return self.page.add(Entry { text: text.into(), buttons, ..Entry::default() });
        }
        let (Some(telegram), Some(owner)) = (&self.telegram, self.state().owner) else { return };
        for wait in [2, 10, 30, 0] {
            let (e, wait) = match telegram.send(owner, text, &extra) {
                Err(e @ Failure::Network(_)) if wait > 0 => (e, wait),
                Err(Failure::Limit(seconds)) if wait > 0 => (Failure::Limit(seconds), seconds),
                Err(e) => return eprintln!("cannot send a message: {e}"),
                Ok(_) => return,
            };
            eprintln!("{e}. Next try in {wait} s");
            sleep(Duration::from_secs(wait));
        }
    }

    pub fn handle(&self, update: Update) {
        // A crash must not bring the same update again and again.
        self.change(|state| state.offset = update.update_id + 1);
        if update.stopped_message_generation.is_some() {
            self.stop(Place::Telegram).store(true, Relaxed);
        }
        if let Some(message) = update.message {
            self.message(message);
        }
        if let Some(press) = update.callback_query {
            self.press(press);
        }
    }

    fn message(&self, message: Message) {
        let (Some(from), "private") = (&message.from, message.chat.kind.as_str()) else { return };
        let text = message.text.as_deref().unwrap_or("").trim();
        let owner = self.state().owner;
        if owner.is_none() && self.connect(from.id, text) {
            return self.say(Place::Telegram, &format!("Hello! Only you can use this bot.\n\n{HELP}"), Extra::None);
        }
        if owner != Some(from.id) {
            return;
        }
        if text.is_empty() {
            return self.say(Place::Telegram, "I can only read text.", Extra::None);
        }
        if text.starts_with('/') {
            // After a check-in, the app makes the next message a reply, also if it is a command.
            return self.command(Place::Telegram, text);
        }
        let question = message.reply_to_message.and_then(|m| {
            self.state().questions.iter().find(|(id, _)| *id == m.message_id).map(|(_, text)| text.clone())
        });
        if let Some(question) = question {
            let result = self.save_answer(&question, text).map(|()| "Saved.".to_string());
            return self.say(Place::Telegram, &result.unwrap_or_else(|e| e), Extra::None);
        }
        self.send_work(Work::Text(Place::Telegram, text.into()))
    }

    pub fn start_page_reply(&self, text: &str) {
        // The owner can push Stop before the reply starts, so the start of the reply does not change this.
        self.stop(Place::Page).store(false, Relaxed);
        self.send_work(Work::Text(Place::Page, text.into()));
    }

    pub fn stop_page(&self) {
        self.stop(Place::Page).store(true, Relaxed);
    }

    fn connect(&self, id: i64, text: &str) -> bool {
        let code = text.strip_prefix("/start ").map(|code| code.trim().to_string());
        if code.is_none() || code != self.state().code {
            return false;
        }
        self.change(|state| (state.owner, state.code) = (Some(id), None));
        true
    }

    pub fn save_answer(&self, question: &str, answer: &str) -> Result<(), String> {
        let line = json!({"time": now(), "question": question, "answer": answer});
        self.store.append("checkins.jsonl", &line).map_err(|e| format!("I could not save the answer: {e}"))
    }

    pub fn send_work(&self, work: Work) {
        // The other end lives as long as the program.
        let _ = self.work.send(work);
    }

    pub fn command(&self, place: Place, text: &str) {
        let (name, rest) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
        match name {
            "/remind" => self.job_command(place, Kind::Remind, rest),
            "/checkin" => self.job_command(place, Kind::Checkin, rest),
            "/jobs" => {
                let (text, buttons) = self.show_jobs();
                self.say(place, &text, Extra::Buttons(buttons));
            }
            "/notes" => {
                let (text, buttons) = self.show_notes();
                self.say(place, &text, Extra::Buttons(buttons));
            }
            "/status" => self.say(place, &self.show_status(), Extra::None),
            "/new" => {
                self.stop(place).store(true, Relaxed);
                self.send_work(Work::New(place));
                // The page becomes empty.
                if place == Place::Telegram {
                    self.say(place, "This is a new conversation.", Extra::None);
                }
            }
            _ => self.say(place, HELP, Extra::None),
        }
    }

    fn job_command(&self, place: Place, kind: Kind, text: &str) {
        let job = Schedule::parse_command(text, now(), self.offset)
            .and_then(|(schedule, text)| self.add_job(kind, schedule, text, Phase::Active));
        match job {
            Ok(job) => self.say(place, &format!("Saved. {}", job.show(self.offset)), Extra::None),
            Err(e) => self.say(place, &e, Extra::None),
        }
    }

    pub fn add_note(&self, text: &str) -> Result<u32, String> {
        let text = text.trim();
        self.change(|state| {
            let size: usize = state.notes.iter().map(|(_, note)| note.chars().count()).sum();
            if text.is_empty() || size + text.chars().count() > MAX_NOTES {
                return Err(format!("The notes can have {MAX_NOTES} characters together. Delete one in /notes."));
            }
            let id = state.new_id();
            state.notes.push((id, text.into()));
            Ok(id)
        })
    }

    fn show_notes(&self) -> (String, Buttons) {
        let state = self.state();
        if state.notes.is_empty() {
            return ("There are no notes. Example: Remember that I prefer short answers.".into(), vec![]);
        }
        let text: Vec<String> = state.notes.iter().map(|(id, note)| format!("#{id} {note}")).collect();
        let row = |(id, _): &(u32, String)| vec![(format!("Delete #{id}"), format!("forget:{id}"))];
        (text.join("\n"), state.notes.iter().map(row).collect())
    }

    fn show_status(&self) -> String {
        let mut out = vec![];
        match self.model.status() {
            Some(status) => {
                let speed = status["last_reply"]["tokens_per_second"].as_f64();
                let speed = speed.map_or(String::new(), |s| format!(", last reply {s:.1} tokens/s"));
                out.push(format!("Engine: {}{speed}", status["state"].as_str().unwrap_or("unknown")));
            }
            None => out.push("Engine: no answer".into()),
        }
        if let (Some(battery), Some(heat)) = (battery(), heat()) {
            out.push(format!("Battery: {battery}%, {heat} °C"));
        }
        let jobs = self.state().jobs.iter().filter(|job| job.phase == Phase::Active).count();
        out.push(format!("Active jobs: {jobs}"));
        out.join("\n")
    }

    fn press(&self, press: Press) {
        let Some(telegram) = self.telegram.as_ref().filter(|_| self.state().owner == Some(press.from.id)) else {
            return;
        };
        let (text, buttons) = self.act(press.data.as_deref().unwrap_or(""));
        let mut result = telegram.answer(&press.id);
        if let Some(message) = press.message {
            result = result.and(telegram.edit(message.chat.id, message.message_id, &text, &buttons));
        }
        if let Err(e) = result {
            eprintln!("cannot answer a button: {e}");
        }
    }

    /// Does the action of a button. The owner sees the result in the message with the button.
    pub fn act(&self, data: &str) -> (String, Buttons) {
        let (action, id) = data.split_once(':').unwrap_or((data, ""));
        let id: u32 = id.parse().unwrap_or(0);
        match action {
            "forget" => {
                self.change(|state| state.notes.retain(|(note, _)| *note != id));
                self.show_notes()
            }
            "confirm" | "cancel" => match self.change_job(action, id) {
                Ok(Some(job)) => (format!("Saved. {}", job.show(self.offset)), vec![]),
                Ok(None) => ("Cancelled.".into(), vec![]),
                Err(e) => (e, vec![]),
            },
            _ => {
                let result = self.change_job(action, id);
                let (text, buttons) = self.show_jobs();
                (result.err().map_or(String::new(), |e| e + "\n\n") + &text, buttons)
            }
        }
    }
}

fn power(name: &str) -> Option<i64> {
    read_to_string(format!("/sys/class/power_supply/battery/{name}")).ok()?.trim().parse().ok()
}

pub fn battery() -> Option<i64> {
    power("capacity")
}

pub fn heat() -> Option<i64> {
    power("temp").map(|heat| heat / 10)
}

/// The charger drivers can report no input while the boot script limits the charge. So this reads the USB port.
pub fn plugged_in() -> Option<bool> {
    let port = "/sys/class/typec/port0";
    let role = read_to_string(format!("{port}/power_role")).ok()?;
    let cable = Path::new(&format!("{port}-partner")).exists() && role.contains("[sink]");
    let wireless = read_to_string("/sys/class/power_supply/wireless/online").is_ok_and(|s| s.trim() != "0");
    Some(cable || wireless)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::net::agent;
    use crate::store::tests::folder;
    use crate::telegram::tests::{TOKEN, ok, server};
    use serde_json::Value;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::mpsc::{Receiver, channel};

    pub const OWNER: i64 = 42;

    /// The other side of a bot in a test
    pub struct Other {
        address: String,
        requests: Receiver<(String, Value)>,
        fail: Arc<AtomicBool>,
        dir: PathBuf,
        pub work: Receiver<Work>,
        sender: Sender<Work>,
    }

    impl Other {
        /// The requests since the last call as a method and a body
        pub fn sent(&self) -> Vec<(String, Value)> {
            let method = |path: String| path.rsplit('/').next().unwrap().to_string();
            self.requests.try_iter().map(|(path, body)| (method(path), body)).collect()
        }

        /// The texts of the new messages since the last call
        pub fn texts(&self) -> Vec<String> {
            let messages = self.sent().into_iter().filter(|(method, _)| method == "sendMessage");
            messages.map(|(_, body)| body["text"].as_str().unwrap().into()).collect()
        }

        pub fn fail(&self, fail: bool) {
            self.fail.store(fail, Relaxed);
        }

        pub fn bot(&self, engine: &str) -> Bot {
            let telegram = Telegram::new(agent(vec![]), &self.address, TOKEN);
            let model = Model::new(agent(vec![]), engine);
            Bot::new(Some(telegram), model, 0, Store::new(&self.dir), self.sender.clone()).unwrap()
        }

        /// The work of the bot, which ends after the last message
        pub fn close(&mut self) -> Receiver<Work> {
            let (sender, work) = channel();
            for work in self.work.try_iter() {
                sender.send(work).unwrap();
            }
            work
        }

        pub fn restart(&self, bot: Bot) -> Bot {
            drop(bot);
            self.bot("http://127.0.0.1:1")
        }
    }

    pub fn other(name: &str) -> Other {
        let fail = Arc::new(AtomicBool::new(false));
        let failed = fail.clone();
        let mut id = 0;
        let (address, requests) = server(move |_, _| {
            if failed.load(Relaxed) {
                return (502, String::new());
            }
            id += 1;
            ok(json!({"message_id": id, "username": "test_bot"}))
        });
        let (sender, work) = channel();
        Other { address, requests, fail, dir: folder(name), work, sender }
    }

    /// A bot with an owner and without an engine
    pub fn test_bot(name: &str) -> (Bot, Other) {
        let other = other(name);
        let bot = other.bot("http://127.0.0.1:1");
        bot.change(|state| state.owner = Some(OWNER));
        (bot, other)
    }

    fn text(from: i64, kind: &str, text: &str) -> Update {
        let chat = json!({"id": from, "type": kind});
        let message = json!({"message_id": 1, "from": {"id": from}, "chat": chat, "text": text});
        serde_json::from_value(json!({"update_id": 7, "message": message})).unwrap()
    }

    fn press(from: i64, data: &str) -> Update {
        let message = json!({"message_id": 1, "chat": {"id": from, "type": "private"}, "text": "x"});
        let press = json!({"id": "p", "from": {"id": from}, "data": data, "message": message});
        serde_json::from_value(json!({"update_id": 8, "callback_query": press})).unwrap()
    }

    #[test]
    fn only_the_code_connects_the_owner() {
        let other = other("only_the_code_connects");
        let bot = other.bot("http://127.0.0.1:1");
        let code = bot.code().unwrap().unwrap();
        assert_eq!((code.len(), bot.code().unwrap()), (32, Some(code.clone())));
        let start = format!("/start {code}");
        for (from, kind, message) in
            [(1, "private", "/start"), (1, "private", "/start x"), (1, "private", "hi"), (1, "group", &start)]
        {
            bot.handle(text(from, kind, message));
        }
        assert_eq!((bot.state().owner, other.sent().len()), (None, 0));

        bot.handle(text(OWNER, "private", &start));
        assert_eq!((bot.state().owner, other.texts().len()), (Some(OWNER), 1));
        assert_eq!(bot.code().unwrap(), None);
        // The code works one time.
        bot.handle(text(1, "private", &start));
        assert_eq!((bot.state().owner, other.sent().len()), (Some(OWNER), 0));
        assert_eq!(other.restart(bot).state().owner, Some(OWNER));
    }

    #[test]
    fn other_persons_get_no_answer() {
        let (bot, other) = test_bot("other_persons");
        bot.add_job(Kind::Remind, Schedule::parse("daily 07:00").unwrap(), "x", Phase::Active).unwrap();
        bot.handle(text(1, "private", "/jobs"));
        bot.handle(text(1, "private", "Hello"));
        bot.handle(text(OWNER, "group", "Hello"));
        bot.handle(press(1, "delete:1"));
        assert_eq!((other.sent().len(), other.work.try_iter().count(), bot.state().jobs.len()), (0, 0, 1));
    }

    #[test]
    fn commands_make_and_change_jobs() {
        let (bot, other) = test_bot("commands_make_jobs");
        bot.handle(text(OWNER, "private", "/remind daily 07:00 drink"));
        assert!(other.texts()[0].starts_with("Saved. Reminder: drink\ndaily 07:00, next: "));
        bot.handle(text(OWNER, "private", "/remind drink"));
        assert!(other.texts()[0].starts_with("Use a time such as"));
        bot.handle(text(OWNER, "private", "/jobs"));
        let sent = other.sent();
        assert_eq!(sent[0].1["reply_markup"]["inline_keyboard"][0][0]["callback_data"], "pause:1");

        bot.handle(press(OWNER, "pause:1"));
        let methods: Vec<String> = other.sent().into_iter().map(|(method, _)| method).collect();
        assert_eq!(methods, ["answerCallbackQuery", "editMessageText"]);
        assert_eq!(bot.state().jobs[0].phase, Phase::Paused);
        for data in ["delete:1", "delete:1", "delete:", "", "x:y:z"] {
            bot.handle(press(OWNER, data));
        }
        assert!(bot.state().jobs.is_empty());
        assert_eq!(other.restart(bot).state().offset, 9);
    }

    #[test]
    fn a_reply_to_a_checkin_is_saved() {
        let (bot, other) = test_bot("a_reply_to_a_checkin");
        bot.change(|state| state.questions.push((5, "Done today?".into())));
        let mut update = text(OWNER, "private", "The report");
        let chat = json!({"id": OWNER, "type": "private"});
        let question = serde_json::from_value(json!({"message_id": 5, "chat": chat})).unwrap();
        update.message.as_mut().unwrap().reply_to_message = Some(Box::new(question));
        bot.handle(update);
        assert_eq!(other.texts(), ["Saved."]);
        assert_eq!(other.work.try_iter().count(), 0);
        let line: Value = serde_json::from_str(&read_to_string(other.dir.join("checkins.jsonl")).unwrap()).unwrap();
        assert_eq!((&line["question"], &line["answer"]), (&json!("Done today?"), &json!("The report")));
    }

    #[test]
    fn a_short_network_error_does_not_lose_a_message() {
        let (bot, other) = test_bot("a_short_network_error");
        other.fail(true);
        std::thread::scope(|scope| {
            let fail = &other.fail;
            scope.spawn(|| {
                sleep(Duration::from_millis(500));
                fail.store(false, Relaxed);
            });
            bot.say(Place::Telegram, "Hello", Extra::None);
        });
        assert_eq!(other.texts(), ["Hello", "Hello"]);
    }

    #[test]
    fn a_limit_of_telegram_does_not_lose_a_message() {
        let mut other = other("a_limit_of_telegram");
        let mut calls = 0;
        (other.address, other.requests) = server(move |_, _| {
            calls += 1;
            if calls <= 2 {
                return (429, json!({"ok": false, "error_code": 429, "parameters": {"retry_after": 1}}).to_string());
            }
            ok(json!({"message_id": 1}))
        });
        let bot = other.bot("http://127.0.0.1:1");
        bot.change(|state| state.owner = Some(OWNER));
        bot.say(Place::Telegram, "Hello", Extra::None);
        assert_eq!(other.texts(), ["Hello", "Hello", "Hello"]);
    }

    #[test]
    fn the_owner_knows_that_the_state_is_not_saved() {
        let (bot, other) = test_bot("the_state_is_not_saved");
        std::fs::remove_dir_all(&other.dir).unwrap();
        bot.handle(text(OWNER, "private", "/remind daily 07:00 drink"));
        let warnings = |texts: Vec<String>| texts.iter().filter(|text| text.contains("cannot save changes")).count();
        assert_eq!(warnings(other.texts()), 1);
        std::fs::create_dir(&other.dir).unwrap();
        bot.handle(text(OWNER, "private", "/jobs"));
        assert_eq!(warnings(other.texts()), 0);
        std::fs::remove_dir_all(&other.dir).unwrap();
        bot.handle(text(OWNER, "private", "/jobs"));
        assert_eq!(warnings(other.texts()), 1, "a new problem gives a new warning");
    }

    #[test]
    fn a_command_is_not_an_answer_to_a_checkin() {
        let (bot, other) = test_bot("a_command_is_not_an_answer");
        bot.change(|state| state.questions.push((5, "Done today?".into())));
        let mut update = text(OWNER, "private", "/jobs");
        let chat = json!({"id": OWNER, "type": "private"});
        let question = serde_json::from_value(json!({"message_id": 5, "chat": chat})).unwrap();
        update.message.as_mut().unwrap().reply_to_message = Some(Box::new(question));
        bot.handle(update);
        assert!(other.texts()[0].starts_with("There are no jobs"));
        assert!(!other.dir.join("checkins.jsonl").exists());
    }

    #[test]
    fn notes_have_a_limit() {
        let (bot, other) = test_bot("notes_have_a_limit");
        let id = bot.add_note(&"é".repeat(1000)).unwrap();
        assert!(bot.add_note(&"é".repeat(201)).is_err() && bot.add_note(" ").is_err());
        bot.handle(press(OWNER, &format!("forget:{id}")));
        assert!(bot.state().notes.is_empty());
        bot.handle(text(OWNER, "private", "/status"));
        assert!(other.texts().last().unwrap().starts_with("Engine: no answer"));
    }
}
