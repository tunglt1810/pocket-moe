//! The conversation with the model, and its tools

use crate::bot::{Bot, Place, now};
use crate::jobs::{Kind, Phase};
use crate::schedule::{Schedule, stamp};
use crate::telegram::{Extra, Failure, Telegram};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::Receiver;
use std::thread;
use std::time::{Duration, Instant};

/// A conversation ends after this time without a message.
const PAUSE: i64 = 2 * 3600;
const KEPT_MESSAGES: usize = 4;
/// Time between two partial texts
const DRAFT: Duration = Duration::from_millis(1500);
/// Telegram removes a partial text after 30 seconds.
const REPEAT: Duration = Duration::from_secs(20);

pub enum Work {
    Text(Place, String),
    /// Starts a new conversation.
    New(Place),
}

impl Place {
    /// Tokens of one reply
    fn max_reply(self) -> usize {
        match self {
            Place::Telegram => 400,
            Place::Page => 1500,
        }
    }

    /// Above this number of tokens, the bot removes the older messages.
    fn max_tokens(self) -> u64 {
        match self {
            Place::Telegram => 3000,
            Place::Page => 8000,
        }
    }
}

#[derive(Default)]
pub struct Conversation {
    messages: Vec<Value>,
    last: i64,
}

impl Conversation {
    /// Removes the older messages. The first one that stays is from the owner.
    fn shorten(&mut self) {
        let start = self.messages.len().saturating_sub(KEPT_MESSAGES);
        let first = self.messages[start..].iter().position(|m| m["role"] == "user");
        self.messages.drain(..first.map_or(self.messages.len(), |first| start + first));
    }
}

/// Answers the messages of the owner one after the other. `Work::New` also removes the messages of its place that wait.
pub fn run(bot: &Bot, work: Receiver<Work>) {
    let mut conversations = [Conversation::default(), Conversation::default()];
    let mut waiting: VecDeque<(Place, String)> = VecDeque::new();
    let add = |work, waiting: &mut VecDeque<(Place, String)>, conversations: &mut [Conversation; 2]| match work {
        Work::Text(place, text) => waiting.push_back((place, text)),
        Work::New(place) => {
            waiting.retain(|(other, _)| *other != place);
            conversations[place as usize] = Conversation::default();
            if place == Place::Page {
                bot.page.clear();
            }
        }
    };
    loop {
        if waiting.is_empty() {
            let Ok(work) = work.recv() else { return };
            add(work, &mut waiting, &mut conversations);
        }
        work.try_iter().for_each(|work| add(work, &mut waiting, &mut conversations));
        if let Some((place, text)) = waiting.pop_front() {
            bot.reply(place, &mut conversations[place as usize], &text, now());
        }
    }
}

/// The engine reads a system prompt only one time, so it must not change during a conversation.
fn system(notes: &[(u32, String)]) -> Value {
    let mut text = include_str!("../prompt/system.txt").trim().to_string();
    if !notes.is_empty() {
        text += "\n\nNotes about the owner:";
        notes.iter().for_each(|(_, note)| text += &format!("\n- {note}"));
    }
    json!({"role": "system", "content": text})
}

/// The tools that exist now
fn tools() -> Value {
    let all: Value = serde_json::from_str(include_str!("../prompt/tools.json")).expect("the file is correct");
    let ready = |tool: &&Value| ["create_job", "save_note"].map(Value::from).contains(&tool["function"]["name"]);
    all.as_array().into_iter().flatten().filter(ready).cloned().collect()
}

impl Bot {
    pub fn reply(&self, place: Place, conversation: &mut Conversation, text: &str, now: i64) {
        if place == Place::Telegram {
            // A late Stop for the last reply must not stop this one.
            self.stop(place).store(false, Relaxed);
        }
        // The page shows the old messages, so the owner decides there when a conversation ends.
        if place == Place::Telegram && now - conversation.last > PAUSE {
            conversation.messages.clear();
        }
        conversation.last = now;
        if conversation.messages.is_empty() {
            conversation.messages.push(system(&self.state().notes));
        }
        let count = conversation.messages.len();
        conversation.messages.push(json!({"role": "user", "content": format!("{} {text}", stamp(now, self.offset))}));

        let reply = match self.ask_with_draft(place, &conversation.messages) {
            Ok(reply) => reply,
            Err(e) => {
                eprintln!("the engine gave no reply: {e}");
                conversation.messages.truncate(count);
                return self.say(place, "The engine gives no reply now. Send the message again later.", Extra::None);
            }
        };
        // A tool call without its end stays in the text.
        if reply.text.contains("<tool_call>") {
            conversation.messages.truncate(count);
            return self.say(
                place,
                "I could not complete that. Use a shorter text, or a command from /help.",
                Extra::None,
            );
        }
        let mut message = json!({"role": "assistant", "content": reply.text});
        let mut text = reply.text.trim().to_string();
        if reply.stopped {
            text += " (stopped)";
        } else if reply.cut {
            text += "…\n(The reply reached its limit. Ask me to continue.)";
        }
        if !text.trim().is_empty() {
            self.say(place, text.trim(), Extra::None);
        }
        // One message permits one tool call.
        let Some(call) = reply.calls.into_iter().next() else {
            if text.is_empty() {
                self.say(place, "I have no answer to that.", Extra::None);
            }
            conversation.messages.push(message);
            return self.limit(place, conversation, reply.tokens);
        };
        let result = self.use_tool(place, &call["function"]);
        let id = call["id"].clone();
        message["tool_calls"] = json!([call]);
        conversation.messages.push(message);
        conversation.messages.push(json!({"role": "tool", "tool_call_id": id, "content": result}));
        self.limit(place, conversation, reply.tokens);
    }

    fn limit(&self, place: Place, conversation: &mut Conversation, tokens: u64) {
        if tokens > place.max_tokens() {
            let system = conversation.messages[0].clone();
            conversation.shorten();
            conversation.messages.insert(0, system);
            self.say(
                place,
                "(This conversation is long, so I forgot its start. My next reply takes longer.)",
                Extra::None,
            );
        }
    }

    /// Does the action, tells the owner, and returns the result for the model.
    fn use_tool(&self, place: Place, function: &Value) -> &'static str {
        let arguments = function["arguments"].as_str().and_then(|text| serde_json::from_str::<Value>(text).ok());
        let arguments = arguments.unwrap_or_default();
        let text = arguments["text"].as_str().unwrap_or("");
        let result = match function["name"].as_str() {
            Some("save_note") => self.add_note(text).map(|id| {
                let buttons = vec![vec![("Delete".into(), format!("forget:{id}"))]];
                self.say(place, &format!("Note: {}", text.trim()), Extra::Buttons(buttons));
                "The note is saved."
            }),
            Some("create_job") => {
                let kind = match arguments["kind"].as_str() {
                    Some("remind") => Ok(Kind::Remind),
                    Some("checkin") => Ok(Kind::Checkin),
                    Some("report" | "watch") => Err("Reports and page watches are not available now.".to_string()),
                    _ => Err("I did not understand the kind of job.".to_string()),
                };
                let time = arguments["schedule"].as_str().unwrap_or("");
                // The model sometimes adds the minutes incorrectly, so it writes only the delay.
                let delay = time.strip_prefix("in ").and_then(|t| Schedule::parse_command(t, now(), self.offset).ok());
                let schedule = match delay {
                    Some((schedule, "")) => Ok(schedule),
                    _ => Schedule::parse(time),
                };
                let job = kind.and_then(|kind| self.add_job(kind, schedule?, text, Phase::New));
                job.map(|job| {
                    let button = |name: &str| (name.to_string(), format!("{}:{}", name.to_lowercase(), job.id));
                    self.say(
                        place,
                        &job.show(self.offset),
                        Extra::Buttons(vec![vec![button("Confirm"), button("Cancel")]]),
                    );
                    "The owner sees the job and can confirm it."
                })
            }
            _ => Err("I selected a tool that does not exist.".into()),
        };
        result.unwrap_or_else(|e| {
            self.say(place, &format!("I could not do that. {e}"), Extra::None);
            "This was not possible. The owner knows the reason."
        })
    }

    /// Shows the text while the model writes it.
    fn ask_with_draft(&self, place: Place, messages: &[Value]) -> Result<crate::model::Reply, String> {
        let ask =
            |show: &mut dyn FnMut(&str)| self.model.ask(messages, &tools(), place.max_reply(), self.stop(place), show);
        if place == Place::Page {
            let reply = ask(&mut |part| self.page.draft(part));
            self.page.end();
            return reply;
        }
        let owner = self.state().owner.ok_or("the bot has no owner")?;
        let telegram = self.telegram.as_ref().ok_or("the bot has no key")?;
        let (text, done) = (Mutex::new(String::new()), AtomicBool::new(false));
        thread::scope(|scope| {
            let draft = scope.spawn(|| show_draft(telegram, owner, &text, &done));
            let reply = ask(&mut |part| text.lock().unwrap().push_str(part));
            done.store(true, Relaxed);
            draft.thread().unpark();
            reply
        })
    }
}

fn show_draft(telegram: &Telegram, owner: i64, text: &Mutex<String>, done: &AtomicBool) {
    let id = now();
    let (mut last, mut time) = (None, Instant::now());
    while !done.load(Relaxed) {
        let text = text.lock().unwrap().clone();
        let mut wait = DRAFT;
        if last.as_ref() != Some(&text) || time.elapsed() > REPEAT {
            match telegram.draft(owner, id, &text) {
                Err(Failure::Limit(seconds)) => wait = Duration::from_secs(seconds),
                Err(e @ Failure::Refused(_)) => return eprintln!("cannot show a partial reply: {e}"),
                _ => (last, time) = (Some(text), Instant::now()),
            }
        }
        thread::park_timeout(wait);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bot::tests::{OWNER, other};
    use crate::model::tests::stream;
    use crate::telegram::tests::server;
    use std::sync::mpsc::Receiver;

    /// A bot whose engine sends these answers one after the other. The receiver gets the requests to the engine.
    fn setup(name: &str, answers: Vec<String>) -> (Bot, crate::bot::tests::Other, Receiver<(String, Value)>) {
        let other = other(name);
        let mut answers = answers.into_iter();
        let (engine, requests) = server(move |_, _| answers.next().map_or((500, String::new()), |a| (200, a)));
        let bot = other.bot(&engine);
        bot.change(|state| state.owner = Some(OWNER));
        (bot, other, requests)
    }

    fn say(text: &str) -> String {
        stream(&[json!({"content": text})], "stop")
    }

    fn call(name: &str, arguments: &str) -> Value {
        json!({"index": 0, "id": "c1", "type": "function", "function": {"name": name, "arguments": arguments}})
    }

    fn use_tool(call: Value) -> String {
        stream(&[json!({"tool_calls": [call]})], "tool_calls")
    }

    const PLACE: Place = Place::Telegram;
    const JOB: &str = r#"{"kind": "remind", "schedule": "daily 07:00", "text": "drink"}"#;

    #[test]
    fn a_conversation_has_a_constant_start() {
        let (bot, other, requests) = setup("a_conversation", vec![say("Hi."), say("Lan."), say("New.")]);
        bot.add_note("I am Lan").unwrap();
        let mut c = Conversation::default();
        bot.reply(PLACE, &mut c, "Hello", 1_798_000_000);
        bot.add_note("I like tea").unwrap();
        bot.reply(PLACE, &mut c, "Who am I?", 1_798_000_060);
        assert_eq!(other.texts(), ["Hi.", "Lan."]);
        let (first, second) = (requests.recv().unwrap().1, requests.recv().unwrap().1);
        let (first, second) = (first["messages"].as_array().unwrap(), second["messages"].as_array().unwrap());
        assert_eq!(first[1]["content"], "[Wednesday 2026-12-23 04:26] Hello");
        assert!(first[0]["content"].as_str().unwrap().ends_with("Notes about the owner:\n- I am Lan"));
        assert_eq!((second.len(), &second[..2]), (4, &first[..]));

        bot.reply(PLACE, &mut c, "Hello", 1_798_000_060 + PAUSE + 1);
        let third = requests.recv().unwrap().1;
        assert_eq!(third["messages"].as_array().unwrap().len(), 2);
        assert!(third["messages"][0]["content"].as_str().unwrap().contains("I like tea"));
    }

    #[test]
    fn a_new_conversation_removes_the_messages_before_it() {
        let (bot, other, requests) = setup("a_new_conversation", vec![say("1"), say("2")]);
        let (sender, work) = std::sync::mpsc::channel();
        for work in [Work::Text(PLACE, "old".into()), Work::New(PLACE), Work::Text(PLACE, "new".into())] {
            sender.send(work).unwrap();
        }
        drop(sender);
        run(&bot, work);
        assert_eq!(other.texts(), ["1"]);
        let messages = requests.recv().unwrap().1["messages"].clone();
        assert!(messages[1]["content"].as_str().unwrap().ends_with("] new"), "{messages}");
    }

    #[test]
    fn a_job_of_the_model_needs_the_owner() {
        let (bot, other, requests) = setup("a_job_of_the_model", vec![use_tool(call("create_job", JOB)), say("Yes.")]);
        let mut c = Conversation::default();
        bot.reply(PLACE, &mut c, "Remind me", now());
        let sent = other.sent();
        let card = sent.iter().find(|(method, _)| method == "sendMessage").unwrap();
        assert_eq!(card.1["reply_markup"]["inline_keyboard"][0][0]["callback_data"], "confirm:1");
        assert_eq!(bot.state().jobs[0].phase, Phase::New);
        bot.reply(PLACE, &mut c, "Thanks", now());
        let messages = requests.try_iter().last().unwrap().1["messages"].clone();
        assert_eq!((&messages[2]["tool_calls"][0]["id"], &messages[3]["role"]), (&json!("c1"), &json!("tool")));
    }

    #[test]
    fn the_program_adds_the_delay_of_a_job() {
        let job = |schedule: &str| use_tool(call("create_job", &JOB.replace("daily 07:00", schedule)));
        let (bot, other, _requests) = setup("the_delay_of_a_job", vec![job("in 45m"), job("in 1h 30m")]);
        let mut c = Conversation::default();
        let start = now();
        bot.reply(PLACE, &mut c, "x", start);
        let next = bot.state().jobs[0].next;
        assert!((start + 2700..=now() + 2700).contains(&next), "{} seconds", next - start);
        bot.reply(PLACE, &mut c, "x", now());
        assert_eq!(bot.state().jobs.len(), 1, "a part of the delay must not get lost");
        assert!(other.texts().last().unwrap().starts_with("I could not"));
    }

    #[test]
    fn incorrect_calls_do_nothing() {
        let two = stream(
            &[json!({"tool_calls": [call("save_note", r#"{"text": "a"}"#), call("save_note", r#"{"text": "b"}"#)]})],
            "tool_calls",
        );
        let (bot, other, _requests) = setup(
            "incorrect_calls",
            vec![
                use_tool(call("create_job", "{")),
                use_tool(call("create_job", &JOB.replace("daily", "sometimes"))),
                use_tool(call("create_job", &JOB.replace("remind", "report"))),
                use_tool(call("delete_all", "{}")),
                say("<tool_call>\n<function=create_job>"),
                two,
            ],
        );
        let mut c = Conversation::default();
        for _ in 0..5 {
            bot.reply(PLACE, &mut c, "x", now());
        }
        let texts = other.texts();
        assert_eq!(texts.len(), 5);
        assert!(texts.iter().all(|text| text.starts_with("I could not")), "{texts:?}");
        assert!(bot.state().jobs.is_empty() && bot.state().notes.is_empty());
        bot.reply(PLACE, &mut c, "x", now());
        assert_eq!(bot.state().notes, [(1, "a".to_string())]);
    }

    #[test]
    fn a_stopped_engine_does_not_change_the_conversation() {
        let (bot, other, _requests) = setup("a_stopped_engine", vec![say("Hi.")]);
        let mut c = Conversation::default();
        bot.reply(PLACE, &mut c, "Hello", now());
        let before = c.messages.clone();
        bot.reply(PLACE, &mut c, "Again", now());
        assert_eq!(c.messages, before);
        assert!(other.texts()[1].starts_with("The engine gives no reply"));
    }

    /// Start the engine first: `pocket-moe serve model.pmoe --port 8770`
    #[test]
    #[ignore = "needs the engine with the model"]
    fn works_with_the_engine() {
        let other = other("works_with_the_engine");
        let bot = other.bot("http://127.0.0.1:8770");
        bot.change(|state| state.owner = Some(OWNER));
        let mut c = Conversation::default();
        bot.reply(PLACE, &mut c, "Remind me every day at 7 to drink water", now());
        assert_eq!(bot.state().jobs[0].schedule.to_string(), "daily 07:00");
        bot.reply(PLACE, &mut c, "Thanks! What did I ask you to remind me of?", now());
        let sent = other.sent();
        assert!(sent.iter().any(|(method, _)| method == "sendMessageDraft"));
        let last = sent.last().unwrap().1["text"].as_str().unwrap().to_lowercase();
        assert!(last.contains("water"), "{last}");

        thread::scope(|scope| {
            scope.spawn(|| {
                thread::sleep(Duration::from_secs(3));
                bot.stop(Place::Telegram).store(true, Relaxed);
            });
            bot.reply(PLACE, &mut c, "Write a story of 300 words.", now());
        });
        assert!(other.texts().last().unwrap().ends_with("(stopped)"));
        thread::sleep(Duration::from_secs(1));
        assert_eq!(bot.model.status().unwrap()["state"], "idle");
    }

    #[test]
    fn a_long_conversation_loses_its_start() {
        let long = say("Hi.").replace("\"total_tokens\":99", "\"total_tokens\":3001");
        let (bot, other, _requests) = setup(
            "a_long_conversation",
            vec![say("1"), say("2"), use_tool(call("save_note", r#"{"text": "a"}"#)), long],
        );
        let mut c = Conversation::default();
        for text in ["a", "b", "c", "d"] {
            bot.reply(PLACE, &mut c, text, now());
        }
        let roles: Vec<&str> = c.messages.iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(roles, ["system", "user", "assistant"]);
        assert!(other.texts().last().unwrap().contains("I forgot its start"));
    }
}
