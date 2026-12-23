//! Reminders and check-ins. A job does not use the model.

use crate::bot::{Bot, now};
use crate::page::Entry;
use crate::schedule::{Schedule, format_time};
use crate::telegram::{Buttons, Extra, Failure, Telegram};
use serde::{Deserialize, Serialize};

/// A job that starts later than this shows its planned time.
const LATE: i64 = 5 * 60;
const MAX_TEXT: usize = 1000;
const MAX_JOBS: usize = 50;
/// The bot knows the answers to this number of check-ins.
const QUESTIONS: usize = 20;

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Remind,
    Checkin,
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    /// The owner did not confirm it.
    New,
    Active,
    Paused,
}

#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
pub struct Job {
    pub id: u32,
    pub kind: Kind,
    pub schedule: Schedule,
    pub text: String,
    pub phase: Phase,
    pub next: i64,
}

impl Job {
    pub fn show(&self, offset: i32) -> String {
        let kind = match self.kind {
            Kind::Remind => "Reminder",
            Kind::Checkin => "Check-in",
        };
        let next = match self.phase {
            Phase::Paused => "paused".into(),
            _ => format!("next: {}", format_time(self.next, offset)),
        };
        match self.schedule {
            Schedule::Once(_) => format!("{kind}: {}\n{next}", self.text),
            _ => format!("{kind}: {}\n{}, {next}", self.text, self.schedule),
        }
    }
}

impl Bot {
    /// Adds a job. A new job that the owner did not confirm replaces an older one.
    pub fn add_job(&self, kind: Kind, schedule: Schedule, text: &str, phase: Phase) -> Result<Job, String> {
        let text = text.trim();
        if text.is_empty() {
            return Err("The text is missing.".into());
        }
        if text.chars().count() > MAX_TEXT {
            return Err(format!("The text has more than {MAX_TEXT} characters."));
        }
        let next = schedule.next(now(), self.offset).ok_or("This time is over.")?;
        self.change(|state| {
            if phase == Phase::New {
                state.jobs.retain(|job| job.phase != Phase::New);
            }
            if state.jobs.iter().filter(|job| job.phase != Phase::New).count() >= MAX_JOBS {
                return Err(format!("There are {MAX_JOBS} jobs. Delete one first."));
            }
            let job = Job { id: state.new_id(), kind, schedule, text: text.into(), phase, next };
            state.jobs.push(job.clone());
            Ok(job)
        })
    }

    /// Changes a job after a push of a button. Returns the text for the owner.
    pub fn change_job(&self, action: &str, id: u32) -> Result<Option<Job>, String> {
        let offset = self.offset;
        self.change(|state| {
            let Some(place) = state.jobs.iter().position(|job| job.id == id) else {
                return Err("This job is no longer there.".into());
            };
            let job = &mut state.jobs[place];
            match (action, job.phase) {
                ("delete", _) | ("cancel", Phase::New) => {
                    state.jobs.remove(place);
                    return Ok(None);
                }
                ("confirm", Phase::New) | ("resume", Phase::Paused) => {
                    job.next = job.schedule.next(now(), offset).ok_or("This time is over.")?;
                    job.phase = Phase::Active;
                }
                ("pause", Phase::Active) => job.phase = Phase::Paused,
                // The owner pushed an old button.
                _ => {}
            }
            Ok(Some(job.clone()))
        })
    }

    /// All jobs in one message with their buttons
    pub fn show_jobs(&self) -> (String, Buttons) {
        let state = self.state();
        let jobs: Vec<&Job> = state.jobs.iter().filter(|job| job.phase != Phase::New).collect();
        if jobs.is_empty() {
            return ("There are no jobs. Example: /remind 18:00 call Lan".into(), vec![]);
        }
        let text: Vec<String> = jobs.iter().map(|job| format!("#{} {}", job.id, job.show(self.offset))).collect();
        let row = |job: &&Job| {
            let change = if job.phase == Phase::Paused { "Resume" } else { "Pause" };
            [change, "Delete"].map(|n| (format!("{n} #{}", job.id), format!("{}:{}", n.to_lowercase(), job.id))).into()
        };
        (text.join("\n\n"), jobs.iter().map(row).collect())
    }

    /// Sends the jobs whose time is over. After an error, the job stays due.
    /// A crash after the message and before the save sends it again, which is better than no reminder.
    pub fn run_due_jobs(&self, now: i64) -> Result<(), Failure> {
        let telegram = self.telegram.as_ref().zip(self.state().owner);
        let due = |job: &&Job| job.phase == Phase::Active && job.next <= now;
        let jobs: Vec<Job> = self.state().jobs.iter().filter(due).cloned().collect();
        for job in jobs {
            let (sign, hint, extra) = match job.kind {
                Kind::Remind => ("⏰", "", Extra::None),
                Kind::Checkin => ("❓", "\n(Reply to this message to keep the answer.)", Extra::AskReply),
            };
            let late = match now - job.next > LATE {
                true => format!("\n(planned for {})", format_time(job.next, self.offset)),
                false => String::new(),
            };
            let send = |(telegram, owner): (&Telegram, i64)| {
                telegram.send(owner, &format!("{sign} {}{hint}{late}", job.text), &extra)
            };
            let message = telegram.map(send).transpose()?;
            let question = (job.kind == Kind::Checkin).then(|| job.text.clone());
            self.page.add(Entry { text: format!("{sign} {}{late}", job.text), question, ..Entry::default() });
            self.change(|state| {
                if let (Kind::Checkin, Some(message)) = (job.kind, message) {
                    state.questions.push((message, job.text.clone()));
                    let old = state.questions.len().saturating_sub(QUESTIONS);
                    state.questions.drain(..old);
                }
                let Some(place) = state.jobs.iter().position(|j| j.id == job.id) else { return };
                match job.schedule.next(now, self.offset) {
                    Some(next) => state.jobs[place].next = next,
                    None => drop(state.jobs.remove(place)),
                }
            });
        }
        Ok(())
    }
}

/// Values of the phone. `None` means that the value is not available.
#[derive(Clone, Copy, Default)]
pub struct Health {
    pub battery: Option<i64>,
    /// °C
    pub heat: Option<i64>,
    /// The cable or a wireless charger supplies the phone.
    pub power: Option<bool>,
    pub engine: bool,
}

/// Finds the start and the end of problems.
#[derive(Default)]
pub struct Alarm {
    low: bool,
    hot: bool,
    /// The time of the first missing answer of the engine
    silent: Option<i64>,
    stopped: bool,
    /// The time of the first check without power
    unplugged: Option<i64>,
    no_power: bool,
}

impl Alarm {
    const SILENT: i64 = 5 * 60;
    const NO_POWER: i64 = 2 * 60;

    /// The limits for the end of a problem are different, so a value near the limit does not repeat the message.
    pub fn check(&mut self, health: Health, now: i64) -> Vec<String> {
        let mut out = vec![];
        if let Some(battery) = health.battery {
            if !self.low && battery < 30 {
                self.low = true;
                out.push(format!("⚠️ The battery of the phone is at {battery}%. Check the cable."));
            } else if self.low && battery >= 40 {
                self.low = false;
                out.push(format!("✅ The battery is at {battery}% again."));
            }
        }
        if let Some(heat) = health.heat {
            if !self.hot && heat > 45 {
                self.hot = true;
                out.push(format!("⚠️ The battery of the phone has {heat} °C. Put it in a cooler place."));
            } else if self.hot && heat <= 40 {
                self.hot = false;
                out.push(format!("✅ The battery has {heat} °C again."));
            }
        }
        if health.power == Some(false) {
            if now - *self.unplugged.get_or_insert(now) >= Alarm::NO_POWER && !self.no_power {
                self.no_power = true;
                let battery = health.battery.map_or(String::new(), |b| format!(" The battery is at {b}%."));
                out.push(format!("⚠️ The phone has no power from the charger.{battery} Check the cable."));
            }
        } else {
            self.unplugged = None;
            if self.no_power {
                self.no_power = false;
                out.push("✅ The phone has power again.".into());
            }
        }
        if health.engine {
            self.silent = None;
            if self.stopped {
                self.stopped = false;
                out.push("✅ The engine answers again.".into());
            }
        } else if now - *self.silent.get_or_insert(now) >= Alarm::SILENT && !self.stopped {
            self.stopped = true;
            out.push("⚠️ The engine does not answer. Reminders continue to work.".into());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bot::tests::{OWNER, test_bot};
    use serde_json::json;

    fn every(text: &str) -> Schedule {
        Schedule::parse(text).unwrap()
    }

    #[test]
    fn sends_a_job_one_time() {
        let (bot, telegram) = test_bot("sends_a_job_one_time");
        let job = bot.add_job(Kind::Remind, every("every 2h"), " drink ", Phase::Active).unwrap();
        bot.run_due_jobs(job.next - 1).unwrap();
        assert!(telegram.sent().is_empty());
        bot.run_due_jobs(job.next).unwrap();
        bot.run_due_jobs(job.next + 1).unwrap();
        assert_eq!(telegram.texts(), ["⏰ drink"]);
        assert_eq!(bot.state().jobs[0].next, job.next + 7200);
    }

    #[test]
    fn sends_a_missed_job_one_time_after_a_restart() {
        let (bot, telegram) = test_bot("sends_a_missed_job");
        let job = bot.add_job(Kind::Remind, every("every 1h"), "drink", Phase::Active).unwrap();
        let bot = telegram.restart(bot);
        bot.run_due_jobs(job.next + 5 * 3600 + 60).unwrap();
        bot.run_due_jobs(job.next + 5 * 3600 + 61).unwrap();
        let texts = telegram.texts();
        assert_eq!(texts.len(), 1);
        assert!(texts[0].starts_with("⏰ drink\n(planned for "), "{}", texts[0]);
    }

    #[test]
    fn an_error_keeps_the_job() {
        let (bot, telegram) = test_bot("an_error_keeps_the_job");
        let time = format_time(now() + 120, 0);
        let one = bot.add_job(Kind::Remind, every(&format!("once {}", &time[4..])), "one", Phase::Active).unwrap();
        bot.add_job(Kind::Remind, every(&format!("once {}", &time[4..])), "two", Phase::Active).unwrap();
        telegram.fail(true);
        assert!(bot.run_due_jobs(one.next).is_err());
        assert_eq!(bot.state().jobs.len(), 2);
        telegram.fail(false);
        telegram.sent();
        bot.run_due_jobs(one.next).unwrap();
        assert_eq!(telegram.texts(), ["⏰ one", "⏰ two"]);
        assert!(bot.state().jobs.is_empty());
    }

    #[test]
    fn new_and_paused_jobs_do_not_run() {
        let (bot, telegram) = test_bot("new_and_paused_jobs");
        let old = bot.add_job(Kind::Remind, every("every 1h"), "old", Phase::New).unwrap();
        let job = bot.add_job(Kind::Remind, every("every 1h"), "x", Phase::New).unwrap();
        assert!(bot.change_job("confirm", old.id).is_err());
        bot.run_due_jobs(job.next).unwrap();
        assert_eq!(bot.change_job("confirm", job.id).unwrap().unwrap().phase, Phase::Active);
        assert_eq!(bot.change_job("pause", job.id).unwrap().unwrap().phase, Phase::Paused);
        bot.run_due_jobs(job.next + 9999).unwrap();
        assert!(telegram.sent().is_empty());
        // An old Cancel button must not delete a job that the owner confirmed.
        assert!(bot.change_job("cancel", job.id).unwrap().is_some());
        assert_eq!(bot.change_job("delete", job.id), Ok(None));
        assert!(bot.state().jobs.is_empty());
    }

    #[test]
    fn a_command_keeps_the_job_that_waits_for_the_owner() {
        let (bot, _telegram) = test_bot("a_command_keeps_the_job");
        let job = bot.add_job(Kind::Remind, every("every 1h"), "x", Phase::New).unwrap();
        bot.add_job(Kind::Remind, every("every 1h"), "y", Phase::Active).unwrap();
        assert_eq!(bot.change_job("confirm", job.id).unwrap().unwrap().phase, Phase::Active);
        assert_eq!(bot.state().jobs.len(), 2);
    }

    #[test]
    fn a_checkin_asks_for_a_reply() {
        let (bot, telegram) = test_bot("a_checkin_asks");
        let job = bot.add_job(Kind::Checkin, every("daily 21:00"), "Done today?", Phase::Active).unwrap();
        bot.run_due_jobs(job.next).unwrap();
        let sent = telegram.sent();
        assert_eq!((&sent[0].1["chat_id"], &sent[0].1["reply_markup"]), (&json!(OWNER), &json!({"force_reply": true})));
        assert_eq!(bot.state().questions, [(1, "Done today?".to_string())]);
    }

    #[test]
    fn refuses_incorrect_jobs() {
        let (bot, _telegram) = test_bot("refuses_incorrect_jobs");
        assert!(bot.add_job(Kind::Remind, every("daily 07:00"), "  ", Phase::Active).is_err());
        assert!(bot.add_job(Kind::Remind, every("daily 07:00"), &"é".repeat(1001), Phase::Active).is_err());
        assert_eq!(
            bot.add_job(Kind::Remind, every("once 2020-01-01 07:00"), "x", Phase::New).unwrap_err(),
            "This time is over."
        );
    }

    #[test]
    fn each_problem_gives_two_messages() {
        let mut alarm = Alarm::default();
        let good = Health { battery: Some(80), heat: Some(30), power: Some(true), engine: true };
        assert!(alarm.check(good, 0).is_empty());
        for (battery, count) in [(30, 0), (29, 1), (28, 0), (31, 0), (29, 0), (40, 1), (39, 0)] {
            assert_eq!(alarm.check(Health { battery: Some(battery), ..good }, 0).len(), count, "{battery}%");
        }
        for (heat, count) in [(45, 0), (46, 1), (44, 0), (46, 0), (40, 1)] {
            assert_eq!(alarm.check(Health { heat: Some(heat), ..good }, 0).len(), count, "{heat} °C");
        }
        for (time, engine, count) in [
            (0, false, 0),
            (60, true, 0),
            (100, false, 0),
            (399, false, 0),
            (400, false, 1),
            (500, false, 0),
            (600, true, 1),
            (660, true, 0),
        ] {
            assert_eq!(alarm.check(Health { engine, ..good }, time).len(), count, "{time} s");
        }
        for (time, power, count) in [
            (1000, false, 0),
            (1060, true, 0),
            (1100, false, 0),
            (1219, false, 0),
            (1220, false, 1),
            (1300, false, 0),
            (1360, true, 1),
            (1420, true, 0),
        ] {
            assert_eq!(alarm.check(Health { power: Some(power), ..good }, time).len(), count, "{time} s");
        }
        assert!(alarm.check(Health { engine: true, ..Health::default() }, 1500).is_empty());
    }
}
