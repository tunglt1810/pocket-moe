mod common;

use common::{Reference, model_file, relative_error};
use pocket_moe::format::{HIDDEN, Resident};
use pocket_moe::kernels::{f16_to_f32, from_f16, to_f16};
use pocket_moe::model::attention::{Attention, AttentionState};
use pocket_moe::model::engram::{Engram, EngramState};
use pocket_moe::model::gdn::{Gdn, GdnState};
use pocket_moe::model::hyper::Hyper;
use pocket_moe::model::ops;
use pocket_moe::pool::Pool;
use pocket_moe::store::{MIN_EXPERTS, Store};
use std::sync::OnceLock;

const CONTEXT: usize = 8192;
const LIMIT: f64 = 0.02;

struct Setup {
    resident: Resident,
    store: Store,
    pool: Pool,
}

fn setup() -> &'static Setup {
    static SETUP: OnceLock<Setup> = OnceLock::new();
    SETUP.get_or_init(|| {
        let file = model_file();
        let store = Store::new(&file, MIN_EXPERTS * pocket_moe::format::EXPERT_BYTES, 4).unwrap();
        Setup { resident: file.load_resident().unwrap(), store, pool: Pool::new(4) }
    })
}

/// Runs a part for all tokens in one call and for 64 tokens one by one.
fn check(name: &str, width: usize, run: &mut dyn FnMut(bool, usize, &[f32]) -> Vec<f32>) {
    let reference = Reference::open("vi_chat");
    let (x, want) = (reference.f32(&format!("{name}.in")), reference.f32(&format!("{name}.out")));
    let batch = run(true, 0, &x);
    let error = relative_error(&batch, &want);
    assert!(error <= LIMIT, "{name}: relative error {error}");
    println!("{name}: relative error {error:.5}");
    let each: Vec<f32> = x.chunks(width).take(64).enumerate().flat_map(|(t, x)| run(t == 0, t, x)).collect();
    let error = relative_error(&each, &batch[..each.len()]);
    assert!(error <= 1e-4, "{name}: one by one differs from the batch by {error}");
}

#[test]
fn fast_functions_are_exact() {
    for i in -8000..8000 {
        let x = i as f32 * 0.01;
        assert!((ops::exp(x) / x.exp() - 1.0).abs() < 1e-5 * (1.0 + x.abs() / 10.0), "exp({x})");
        assert!((ops::sigmoid(x) - 1.0 / (1.0 + (-x).exp())).abs() < 1e-6, "sigmoid({x})");
    }
    assert_eq!(ops::exp(f32::NEG_INFINITY).min(1e-37), ops::exp(-1000.0));
    let x: Vec<f32> = (0..128).map(|i| (i as f32 - 60.0) * 0.37).collect();
    let (mut half, mut back) = (vec![0; 128], vec![0.0; 128]);
    to_f16(&x, &mut half);
    from_f16(&half, &mut back);
    for i in 0..128 {
        assert_eq!(back[i], f16_to_f32(half[i].to_le_bytes()));
        assert!((back[i] - x[i]).abs() <= x[i].abs() / 2048.0);
    }
}

#[test]
#[ignore = "needs the model file and the reference"]
fn gated_delta_net_matches_reference() {
    let s = setup();
    for layer in [0, 1] {
        let part = Gdn::new(&s.resident, layer);
        let mut state = GdnState::new();
        check(&format!("part.{layer}.linear_attn"), HIDDEN, &mut |new, _, x| {
            if new {
                state = GdnState::new();
            }
            part.forward(&s.pool, &mut state, x, false)
        });
    }
}

#[test]
#[ignore = "needs the model file and the reference"]
fn attention_matches_reference() {
    let s = setup();
    let part = Attention::new(&s.resident, 3);
    let mut state = AttentionState::new(CONTEXT);
    check("part.3.self_attn", HIDDEN, &mut |new, t, x| {
        if new {
            state = AttentionState::new(CONTEXT);
        }
        part.forward(&s.pool, &mut state, t, x, false)
    });
}

#[test]
#[ignore = "needs the model file and the reference"]
fn hyper_connections_match_reference() {
    let s = setup();
    for (name, own) in [
        ("0.attn_hyper_connection", "blk.0.hc_attn"),
        ("0.mlp_hyper_connection", "blk.0.hc_ffn"),
        ("3.attn_hyper_connection", "blk.3.hc_attn"),
    ] {
        let part = Hyper::new(&s.resident, own);
        check(&format!("part.{name}"), 4 * HIDDEN, &mut |_, _, x| part.forward(&s.pool, x).0);
        let reference = Reference::open("vi_chat");
        let (_, weights) = part.forward(&s.pool, &reference.f32(&format!("part.{name}.in")));
        let error = relative_error(&weights, &reference.f32(&format!("part.{name}.weights")));
        assert!(error <= LIMIT, "{name}: weights differ by {error}");
    }
}

#[test]
#[ignore = "needs the model file and the reference"]
fn engram_matches_reference() {
    let s = setup();
    let part = Engram::new(&s.resident);
    let tokens = Reference::open("vi_chat").u32("tokens");
    let mut state = EngramState::new();
    check("part.1.ple", 4 * HIDDEN, &mut |new, t, x| {
        if new {
            state = EngramState::new();
        }
        let tokens = &tokens[t..t + x.len() / (4 * HIDDEN)];
        let out = part.forward(&s.pool, &s.store, &mut state, tokens, x).unwrap();
        state.keep(tokens);
        out
    });
}

#[test]
#[ignore = "needs the model file and the reference"]
fn sparse_attention_selects_the_same_tokens() {
    let s = setup();
    let reference = Reference::open("long_doc");
    let x = reference.f32("part.3.self_attn.in");
    let want = reference.i32("part.3.selected");
    let tokens = x.len() / HIDDEN;
    assert!(tokens > 4096);
    let part = Attention::new(&s.resident, 3);
    let mut state = AttentionState::new(CONTEXT);
    let got: Vec<Vec<u32>> = x
        .chunks(512 * HIDDEN)
        .enumerate()
        .flat_map(|(i, x)| part.select(&s.pool, &mut state, i * 512, x, false))
        .collect();
    let width = want.len() / tokens;
    let (mut same, mut total) = (0, 0);
    for (t, (got, want)) in got.iter().zip(want.chunks(width)).enumerate() {
        let want: std::collections::HashSet<u32> = want.iter().filter(|p| **p >= 0).map(|p| *p as u32).collect();
        let both = got.iter().filter(|p| want.contains(p)).count();
        assert_eq!(got.len(), want.len(), "token {t}");
        if t < 2048 {
            assert_eq!(both, want.len(), "token {t} uses all earlier tokens");
        } else {
            (same, total) = (same + both, total + want.len());
        }
    }
    let part = same as f64 / total as f64;
    println!("selected tokens in common: {part:.4}");
    assert!(part >= 0.98, "only {part} of the selected tokens agree");
}
