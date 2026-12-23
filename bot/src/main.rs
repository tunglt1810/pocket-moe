mod bot;
mod chat;
mod jobs;
mod model;
mod net;
mod page;
mod schedule;
mod store;
mod telegram;

use bot::{Bot, now};
use jobs::{Alarm, Health};
use serde::Deserialize;
use std::fs::read_to_string;
use std::io::{Error, ErrorKind};
use std::net::{IpAddr, SocketAddr, TcpListener};
use std::path::Path;
use std::process::ExitCode;
use std::sync::mpsc::channel;
use std::thread;
use std::time::Duration;

/// Tailscale sends the connections of the other devices to this address.
const PAGE: &str = "127.0.0.1:8766";

/// `config.json`
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    /// Local time minus UTC, such as `+07:00`
    utc_offset: String,
    name_servers: Vec<IpAddr>,
    engine: String,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            utc_offset: "+00:00".into(),
            name_servers: vec![[1, 1, 1, 1].into(), [8, 8, 8, 8].into()],
            engine: "http://127.0.0.1:8765".into(),
        }
    }
}

/// Checks the jobs each second and the phone each minute.
fn watch(bot: &Bot) {
    let mut alarm = Alarm::default();
    let mut try_again = 0;
    let mut second = 0u64;
    loop {
        if now() >= try_again
            && let Err(e) = bot.run_due_jobs(now())
        {
            eprintln!("cannot send a job: {e}");
            try_again = now() + 30;
        }
        if second.is_multiple_of(60) {
            let health = Health {
                battery: bot::battery(),
                heat: bot::heat(),
                power: bot::plugged_in(),
                engine: bot.model.status().is_some(),
            };
            alarm.check(health, now()).iter().for_each(|text| bot.tell(text));
        }
        second += 1;
        thread::sleep(Duration::from_secs(1));
    }
}

fn run(dir: &Path) -> std::io::Result<()> {
    let invalid = |text: String| Error::new(ErrorKind::InvalidData, text);
    let store = store::Store::new(dir);
    let config: Config = store.read("config.json")?.unwrap_or_default();
    let key = match read_to_string(dir.join("telegram.key")) {
        Err(e) if e.kind() == ErrorKind::NotFound => None,
        key => Some(key.map_err(|e| Error::new(e.kind(), format!("telegram.key: {e}")))?),
    };
    let offset = schedule::parse_offset(&config.utc_offset).ok_or(invalid("utc_offset is not correct".into()))?;
    // Only one bot can have this port, so a second one stops here and does not take messages from the first.
    let page = TcpListener::bind(PAGE).map_err(|e| Error::new(e.kind(), format!("{PAGE}: {e}")))?;
    let agent = net::agent(config.name_servers.iter().map(|ip| SocketAddr::new(*ip, 53)).collect());
    let telegram = key.map(|key| telegram::Telegram::new(agent.clone(), "https://api.telegram.org", &key));
    let (sender, work) = channel();
    let bot = Bot::new(telegram, model::Model::new(agent, &config.engine), offset, store, sender)?;

    thread::scope(|scope| {
        scope.spawn(|| watch(&bot));
        scope.spawn(|| chat::run(&bot, work));
        scope.spawn(|| page::serve(&bot, &page));
        let Some(telegram) = &bot.telegram else { return };
        let mut link = bot.code().unwrap_or_else(|e| {
            eprintln!("cannot make the code for the owner: {e}");
            None
        });
        loop {
            if let Some(code) = &link
                && let Ok(name) = telegram.name()
            {
                println!("To connect the owner, open https://t.me/{name}?start={code}");
                link = None;
            }
            let from = bot.state().offset;
            match telegram.updates(from) {
                Ok(updates) => updates.into_iter().for_each(|update| bot.handle(update)),
                Err(e) => {
                    eprintln!("cannot get messages: {e}");
                    thread::sleep(Duration::from_secs(10));
                }
            }
        }
    });
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir] = &args[..] else {
        eprintln!("usage: pocket-bot <folder>");
        return ExitCode::from(2);
    };
    let Err(e) = run(Path::new(dir)) else { return ExitCode::SUCCESS };
    eprintln!("error: {e}");
    ExitCode::FAILURE
}
