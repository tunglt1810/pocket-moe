mod common;

use common::{MODEL, Reference, relative_error};
use pocket_moe::format::{HIDDEN, VOCAB};
use pocket_moe::model::{Logits, Model};
use std::sync::OnceLock;

const BATCH: usize = 512;
const PROMPTS: [&str; 7] = ["en_code", "en_notes", "en_think", "vi_chat", "vi_explain", "vi_history", "vi_tool"];

fn model() -> &'static Model {
    static MODEL_FILE: OnceLock<Model> = OnceLock::new();
    MODEL_FILE.get_or_init(|| Model::open(MODEL.as_ref(), 8192, 1_500_000_000).unwrap())
}

/// Mean KL divergence from the reference, and the part of the tokens that have the same best next token.
fn compare(got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let log_softmax = |x: &[f32]| -> Vec<f64> {
        let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum: f64 = x.iter().map(|v| (*v as f64 - max).exp()).sum();
        x.iter().map(|v| *v as f64 - max - sum.ln()).collect()
    };
    let best = |x: &[f32]| (0..x.len()).max_by(|a, b| x[*a].total_cmp(&x[*b]));
    let (mut kl, mut same) = (0.0, 0);
    for (got, want) in got.chunks(VOCAB).zip(want.chunks(VOCAB)) {
        let (p, q) = (log_softmax(want), log_softmax(got));
        kl += p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum::<f64>();
        same += (best(got) == best(want)) as usize;
    }
    let tokens = (got.len() / VOCAB) as f64;
    (kl / tokens, same as f64 / tokens)
}

fn check_logits(names: &[&str], max_kl: f64, min_same: f64) {
    let model = model();
    let (mut kl, mut same, mut count) = (0.0, 0.0, 0.0);
    for name in names {
        // The phone does not have the memory for more than one reference.
        let (tokens, correct) = {
            let reference = Reference::open(name);
            (reference.u32("tokens"), reference.f32("logits"))
        };
        let mut state = model.new_state();
        let mut logits = vec![];
        for batch in tokens.chunks(BATCH) {
            logits.extend(model.forward(&mut state, batch, Logits::All).unwrap());
            logits.drain(..logits.len().saturating_sub(correct.len()));
        }
        let (one_kl, one_same) = compare(&logits, &correct);
        println!("{name}: KL {one_kl:.5}, same best token {one_same:.4}");
        let tokens = (correct.len() / VOCAB) as f64;
        kl += one_kl * tokens;
        same += one_same * tokens;
        count += tokens;
    }
    let (kl, same) = (kl / count, same / count);
    println!("all: KL {kl:.5}, same best token {same:.4}");
    assert!(kl <= max_kl && same >= min_same, "KL {kl}, same best token {same}");
}

#[test]
#[ignore = "needs the model file and the reference"]
fn each_layer_matches_reference() {
    let model = model();
    let reference = Reference::open("vi_chat");
    let tokens = reference.u32("tokens");
    let mut state = model.new_state();
    let mut worst = (0.0, 0);
    for layer in 0..40 {
        let mut x = reference.f32(&format!("hidden.{layer}"));
        assert_eq!(x.len(), tokens.len() * 4 * HIDDEN);
        model.layer(&mut state, layer, &tokens, &mut x, false).unwrap();
        let error = relative_error(&x, &reference.f32(&format!("hidden.{}", layer + 1)));
        println!("layer {layer}: {error:.5}");
        worst = if error > worst.0 { (error, layer) } else { worst };
    }
    assert!(worst.0 <= 0.02, "layer {} has the relative error {}", worst.1, worst.0);
}

#[test]
#[ignore = "needs the model file and the reference"]
fn logits_match_reference() {
    check_logits(&PROMPTS, 0.01, 0.97);
}

#[test]
#[ignore = "needs the model file and the reference"]
fn long_chat_matches_reference() {
    // The reference with bf16 arithmetic has a KL divergence of 0.037 from the float32 reference here.
    check_logits(&["long_doc"], 0.02, 0.95);
}

#[test]
#[ignore = "needs the model file and the reference"]
fn tokens_one_by_one_give_the_same_logits() {
    let model = model();
    let tokens = &Reference::open("vi_chat").u32("tokens")[..40];
    let batch = model.forward(&mut model.new_state(), tokens, Logits::All).unwrap();
    let mut state = model.new_state();
    let each: Vec<f32> = tokens.iter().flat_map(|t| model.forward(&mut state, &[*t], Logits::Last).unwrap()).collect();
    let (kl, _) = compare(&each, &batch);
    assert!(kl <= 1e-5, "KL {kl}");
}

#[test]
#[ignore = "needs the model file and the reference"]
fn too_many_tokens_is_an_error() {
    let model = Model::open(MODEL.as_ref(), 16, 500_000_000).unwrap();
    let mut state = model.new_state();
    assert!(model.forward(&mut state, &[1; 17], Logits::Last).is_err());
    assert!(model.forward(&mut state, &[VOCAB as u32], Logits::Last).is_err());
    assert_eq!(state.tokens(), 0);
    assert!(model.forward(&mut state, &[1; 16], Logits::Last).is_ok());
    assert!(model.forward(&mut state, &[1], Logits::Last).is_err());
}

#[test]
#[ignore = "needs the model file and the reference"]
fn guesses_do_not_change_the_reply() {
    let model = model();
    let tokens = &Reference::open("en_code").u32("tokens")[..120];
    let best = |logits: &[f32]| (0..VOCAB).max_by(|a, b| logits[*a].total_cmp(&logits[*b])).unwrap() as u32;
    // `next` with guesses, `forward` without guesses, and a chat that goes back to a snapshot in an open pass.
    let mut state = model.new_state();
    let start = model.forward(&mut state, tokens, Logits::Last).unwrap();
    let before = state.snapshot();
    let run = |state: &mut _, next: &dyn Fn(&mut _, u32) -> Vec<f32>| {
        let (mut token, mut all, mut reply) = (best(&start), vec![], vec![]);
        for _ in 0..24 {
            reply.push(token);
            let logits = next(state, token);
            token = best(&logits);
            all.extend(logits);
        }
        (reply, all)
    };
    let guessed = run(&mut state, &|s, t| model.next(s, t).unwrap());
    state.restore(&before);
    let again = run(&mut state, &|s, t| model.next(s, t).unwrap());
    state.restore(&before);
    let plain = run(&mut state, &|s, t| model.forward(s, &[t], Logits::Last).unwrap());
    assert_eq!(guessed.0, plain.0);
    assert_eq!(again.0, plain.0);
    let (kl, _) = compare(&guessed.1, &plain.1);
    assert!(kl <= 1e-5, "KL {kl}");
}
