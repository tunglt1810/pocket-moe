mod common;

use common::{MODEL, Reference};
use pocket_moe::generate::{Finish, Generator, Sampling, StopFilter, pick};
use pocket_moe::model::{Logits, Model};
use pocket_moe::text::{Message, Part, ReplyParser, Text, Thinking};
use serde_json::json;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};

fn text() -> &'static Text {
    static TEXT: OnceLock<Text> = OnceLock::new();
    TEXT.get_or_init(|| Text::new(&std::fs::read(".tmp/pack/tokenizer.json").unwrap()).unwrap())
}

fn saved(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(name)
}

/// All tests share one model, because it needs 4 GB.
fn generator() -> MutexGuard<'static, Generator> {
    static GENERATOR: OnceLock<Mutex<Generator>> = OnceLock::new();
    let new = || {
        let path = saved("shared.state");
        let _ = std::fs::remove_file(&path);
        Mutex::new(Generator::new(Model::open(MODEL.as_ref(), 4096, 1_500_000_000).unwrap(), 3, Some(path)))
    };
    GENERATOR.get_or_init(new).lock().unwrap_or_else(|e| e.into_inner())
}

fn greedy(max_tokens: usize) -> Sampling {
    Sampling { temperature: 0.0, top_p: 1.0, top_k: 0, max_tokens, stop: vec![] }
}

fn messages(system: &str, rest: &[(&str, &str)]) -> Vec<Message> {
    let all = [("system", system)].into_iter().chain(rest.iter().copied());
    all.map(|(role, content)| Message::from_json(&json!({"role": role, "content": content})).unwrap()).collect()
}

struct Run {
    text: String,
    cached: usize,
    prompt: usize,
    finish: Finish,
}

fn run(g: &mut Generator, system: &str, rest: &[(&str, &str)], sampling: &Sampling) -> Run {
    let prompt = text().render(&messages(system, rest), &[], Thinking::Off).unwrap();
    let mut out = String::new();
    let mut parser = ReplyParser::new(text(), &[], false);
    let reply = g
        .run(&prompt, &mut parser, sampling, &mut |part| {
            if let Part::Text(t) = part {
                out.push_str(&t);
            }
            ControlFlow::Continue(())
        })
        .unwrap();
    Run { text: out, cached: reply.cached_tokens, prompt: prompt.tokens.len(), finish: reply.finish }
}

const SYSTEM: &str = "Answer with one short sentence.";

#[test]
fn pick_follows_the_settings() {
    let logits = [1.0, 5.0, 4.9, -2.0, 0.0];
    let s = |temperature, top_p, top_k| Sampling { temperature, top_p, top_k, max_tokens: 1, stop: vec![] };
    assert_eq!(pick(&logits, &s(0.0, 1.0, 0), 0.99), 1);
    assert_eq!(pick(&logits, &s(1.0, 1.0, 1), 0.99), 1);
    assert_eq!(pick(&logits, &s(1.0, 0.1, 0), 0.99), 1);
    assert_eq!(pick(&logits, &s(1.0, 1.0, 2), 0.99), 2);
    assert_eq!(pick(&logits, &s(1.0, 0.0, 0), 0.5), 1, "one token always remains");
    assert_eq!(pick(&logits, &s(1.0, 1.0, 0), 0.999_999), 3);
    assert_eq!(pick(&logits, &s(0.01, 1.0, 0), 0.9), 1);
}

#[test]
fn stop_text_is_found_across_parts() {
    let stop: Vec<String> = vec!["END".into(), "xyz".into()];
    let mut f = StopFilter::new(&stop);
    assert_eq!(f.push("abcE"), ("abc".to_string(), false));
    assert_eq!(f.push("N"), (String::new(), false));
    assert_eq!(f.push("x EN"), ("ENx ".to_string(), false));
    assert_eq!(f.push("D tail"), (String::new(), true));
    let mut f = StopFilter::new(&stop[..1]);
    assert_eq!(f.push("chào E"), ("chào ".to_string(), false));
    assert_eq!(f.finish(), "E");
    let mut f = StopFilter::new(&[]);
    assert_eq!(f.push("abc"), ("abc".to_string(), false));
}

#[test]
#[ignore = "needs the model file and the reference"]
fn restored_snapshot_gives_equal_logits() {
    let g = generator();
    let model = g.model();
    let tokens = Reference::open("vi_chat").u32("tokens");
    // 131 tokens leave an incomplete block of 3 in the attention index.
    let (first, rest) = tokens[..200].split_at(131);
    let mut state = model.new_state();
    model.forward(&mut state, first, Logits::Last).unwrap();
    let snapshot = state.snapshot();
    let want = model.forward(&mut state, rest, Logits::Last).unwrap();
    model.forward(&mut state, &[1, 2, 3, 4, 5], Logits::Last).unwrap();
    state.restore(&snapshot);
    assert_eq!(state.tokens(), 131);
    assert!(model.forward(&mut state, rest, Logits::Last).unwrap() == want);
}

#[test]
#[ignore = "needs the model file and the reference"]
fn second_request_reads_only_new_tokens() {
    let mut g = generator();
    let first = run(&mut g, SYSTEM, &[("user", "What is the capital of Vietnam?")], &greedy(24));
    assert!(first.text.contains("Hanoi"), "{}", first.text);
    assert_eq!(first.finish, Finish::Stop);
    let again =
        [("user", "What is the capital of Vietnam?"), ("assistant", first.text.as_str()), ("user", "And of France?")];
    let second = run(&mut g, SYSTEM, &again, &greedy(24));
    assert!(second.text.contains("Paris"), "{}", second.text);
    assert!(second.cached > first.prompt, "{} of {} tokens came from a snapshot", second.cached, second.prompt);
}

#[test]
#[ignore = "needs the model file and the reference"]
fn changed_history_keeps_only_equal_tokens() {
    let mut g = generator();
    run(&mut g, SYSTEM, &[("user", "My name is Lan. Say hello to me.")], &greedy(16));
    let changed = [("user", "My name is Minh. What is my name?")];
    let after = run(&mut g, SYSTEM, &changed, &greedy(16));
    assert!(after.text.contains("Minh") && !after.text.contains("Lan"), "{}", after.text);
    let system = text().render(&messages(SYSTEM, &changed), &[], Thinking::Off).unwrap().system_end;
    assert_eq!(after.cached, system, "only the system prompt is equal");
    g.forget();
    let fresh = run(&mut g, SYSTEM, &changed, &greedy(16));
    assert_eq!((fresh.cached, fresh.text), (0, after.text));
}

#[test]
#[ignore = "needs the model file and the reference"]
fn chats_do_not_remove_each_other() {
    let mut g = generator();
    g.forget();
    let home = "Answer with one short sentence. The user lives in Da Nang.";
    let where_ = [("user", "Where do I live?")];
    let name = [("user", "My name is Lan. Say hello to me.")];
    let france = [("user", "What is the capital of France?")];
    let first = run(&mut g, home, &name, &greedy(16));
    let second = run(&mut g, "Answer in one word.", &france, &greedy(8));

    let third = run(&mut g, home, &where_, &greedy(16));
    let system = text().render(&messages(home, &where_), &[], Thinking::Off).unwrap().system_end;
    assert_eq!(third.cached, system, "a new chat uses the system prompt of another chat");

    let more = [name[0], ("assistant", first.text.as_str()), ("user", "What is my name?")];
    let again = run(&mut g, home, &more, &greedy(16));
    assert!(again.cached > first.prompt, "{} of {} tokens", again.cached, again.prompt);
    assert!(again.text.contains("Lan"), "{}", again.text);

    // The generator holds 3 chats, and the second one had no request for the longest time.
    run(&mut g, "Answer with a number.", &[("user", "1 + 1?")], &greedy(4));
    let more = [where_[0], ("assistant", third.text.as_str()), ("user", "Thanks.")];
    assert!(run(&mut g, home, &more, &greedy(4)).cached > third.prompt);
    let again = run(&mut g, "Answer in one word.", &france, &greedy(8));
    assert_eq!((again.cached, again.text), (0, second.text));

    g.forget();
    assert_eq!(run(&mut g, home, &where_, &greedy(16)).text, third.text);
}

#[test]
#[ignore = "needs the model file and the reference"]
fn single_requests_do_not_remove_a_chat() {
    let mut g = generator();
    g.forget();
    let name = [("user", "My name is Lan. Say hello to me.")];
    let first = run(&mut g, "Answer with one short sentence.", &name, &greedy(16));
    for email in ["Lunch on Friday?", "Your bill is ready.", "Hello.", "The meeting moved."] {
        run(&mut g, "Summarize the email in three words.", &[("user", email)], &greedy(4));
        g.replace_last_first();
    }
    let more = [name[0], ("assistant", first.text.as_str()), ("user", "What is my name?")];
    let again = run(&mut g, "Answer with one short sentence.", &more, &greedy(16));
    assert!(again.cached > first.prompt, "{} of {} tokens", again.cached, again.prompt);
}

#[test]
#[ignore = "needs the model file and the reference"]
fn cancel_during_prompt_stops_after_batch() {
    let mut g = generator();
    let long = "one two three four five six seven eight nine ten. ".repeat(200);
    let prompt = text().render(&messages("Count.", &[("user", &long)]), &[], Thinking::Off).unwrap();
    assert!(prompt.tokens.len() > 1500);
    let mut calls = 0;
    let mut parser = ReplyParser::new(text(), &[], false);
    let reply = g
        .run(&prompt, &mut parser, &greedy(5), &mut |_| {
            calls += 1;
            if calls == 2 { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
        })
        .unwrap();
    assert_eq!((reply.finish, calls), (Finish::Cancelled, 2));
    let again = g.run(&prompt, &mut parser, &greedy(1), &mut |_| ControlFlow::Continue(())).unwrap();
    assert!(again.cached_tokens >= 512, "a second try continues: {}", again.cached_tokens);
    let next = run(&mut g, SYSTEM, &[("user", "Say yes.")], &greedy(8));
    assert!(next.text.to_lowercase().contains("yes"), "{}", next.text);
}

#[test]
#[ignore = "needs the model file and the reference"]
fn cancel_in_the_system_prompt_keeps_its_later_snapshot() {
    let mut g = generator();
    g.forget();
    let system = "one two three four five six seven eight nine ten. ".repeat(100);
    let prompt = text().render(&messages(&system, &[("user", "Hi")]), &[], Thinking::Off).unwrap();
    assert!(prompt.system_end > 512);
    let mut parser = ReplyParser::new(text(), &[], false);
    g.run(&prompt, &mut parser, &greedy(1), &mut |_| ControlFlow::Break(())).unwrap();
    run(&mut g, &system, &[("user", "Hi")], &greedy(4));
    assert_eq!(run(&mut g, &system, &[("user", "Bye")], &greedy(4)).cached, prompt.system_end);
}

#[test]
#[ignore = "needs the model file and the reference"]
fn client_can_cancel_during_a_tool_call() {
    let mut g = generator();
    let city = json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]});
    let tools = [json!({"type": "function", "function": {"name": "get_weather", "parameters": city}})];
    let question = [("user", "Use get_weather for Lisbon.")];
    let prompt = text().render(&messages("Use the tools.", &question), &tools, Thinking::Off).unwrap();
    let mut parser = ReplyParser::new(text(), &tools, false);
    let mut reply_calls = 0;
    let reply = g
        .run(&prompt, &mut parser, &greedy(60), &mut |_| {
            reply_calls += 1;
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(reply.finish, Finish::ToolCalls);
    assert!(reply_calls >= reply.reply_tokens, "{reply_calls} checks for {} tokens", reply.reply_tokens);
}

#[test]
#[ignore = "needs the model file and the reference"]
fn limits_end_the_reply() {
    let mut g = generator();
    let question = [("user", "Count from 1 to 20 with commas.")];
    let short = run(&mut g, "Follow the instructions.", &question, &greedy(4));
    assert_eq!(short.finish, Finish::Length);
    let stopped =
        run(&mut g, "Follow the instructions.", &question, &Sampling { stop: vec!["7".into()], ..greedy(60) });
    assert_eq!(stopped.finish, Finish::Stop);
    assert!(stopped.text.contains('6') && !stopped.text.contains('7'), "{}", stopped.text);
    let long = "word ".repeat(5000);
    let prompt = text().render(&messages("x", &[("user", &long)]), &[], Thinking::Off).unwrap();
    let mut parser = ReplyParser::new(text(), &[], false);
    let error = g.run(&prompt, &mut parser, &greedy(4), &mut |_| ControlFlow::Continue(())).err().unwrap();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
}

#[test]
#[ignore = "needs the model file and the reference"]
fn system_prompt_survives_a_restart() {
    let path = saved("restart.state");
    let _ = std::fs::remove_file(&path);
    let system = format!("{SYSTEM} {}", "The user lives in Da Nang and likes short answers. ".repeat(40));
    let ask = [("user", "Where do I live?")];
    let mut g = Generator::new(Model::open(MODEL.as_ref(), 4096, 500_000_000).unwrap(), 1, Some(path.clone()));
    let before = run(&mut g, &system, &ask, &greedy(12));
    assert_eq!(before.cached, 0);
    let mut g = Generator::new(g.into_model(), 1, Some(path.clone()));
    let after = run(&mut g, &system, &ask, &greedy(12));
    assert!(after.cached > 256);
    assert_eq!(after.text, before.text);

    let bytes = std::fs::read(&path).unwrap();
    let mut zeros = bytes.clone();
    zeros[bytes.len() / 4..].fill(0);
    for damaged in [&bytes[..bytes.len() - 1], &zeros] {
        std::fs::write(&path, damaged).unwrap();
        g = Generator::new(g.into_model(), 1, Some(path.clone()));
        assert_eq!(run(&mut g, &system, &ask, &greedy(12)).cached, 0, "a damaged file has no effect");
    }
}
