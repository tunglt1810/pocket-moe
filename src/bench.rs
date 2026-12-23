//! Speed measurements for the phone.

use crate::format::{EXPERT_BYTES, HIDDEN};
use crate::kernels::{Act, LINEAR, Matrix, Q4, Q4_BLOCK, Q4_COLS, quantize};
use crate::model::moe::{User, experts};
use crate::model::ops::linear_acts;
use crate::model::{Logits, Model};
use crate::pool::Pool;
use std::io;
use std::time::Instant;

const LAYERS: usize = 40;
const EXPERTS: usize = 8;
const SHARED_GB: f64 = 1.3;
/// Number of tokens that `model` makes.
const REPLY: usize = 64;

/// Measures the kernels with random weights that are too large for the processor cache.
pub fn kernels() {
    let pool = Pool::new(4);
    let mut seed = 1u64;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let words: Vec<u64> = (0..LAYERS * EXPERTS * EXPERT_BYTES / 8).map(|_| random()).collect();
    let weights: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let input: Vec<Act> =
        (0..4).map(|_| quantize(&(0..HIDDEN).map(|_| random() as i64 as f32).collect::<Vec<_>>())).collect();

    let four_rows = HIDDEN / Q4_COLS * Q4_BLOCK;
    let blocks = &weights[..weights.len() / four_rows * four_rows];
    let w = Matrix::Q4(Q4 { blocks, cols: HIDDEN, levels: &LINEAR });
    let mut out = vec![0.0; 4 * EXPERTS * HIDDEN];
    for tokens in [1, 2, 4] {
        let seconds = median(&mut || drop(linear_acts(&pool, &w, &input[..tokens])));
        let shared = seconds * SHARED_GB * 1e9 / blocks.len() as f64;
        // Each token has its own experts, which is the slowest case.
        let users: Vec<[User; 1]> =
            (0..tokens * EXPERTS).map(|i| [User { token: i / EXPERTS, place: i, weight: 1.0 }]).collect();
        let seconds = median(&mut || {
            for layer in 0..LAYERS {
                let weights = |i: usize| &weights[(layer * EXPERTS + i * 41) % (LAYERS * EXPERTS) * EXPERT_BYTES..];
                let batch: Vec<_> =
                    users.iter().enumerate().map(|(i, u)| (&weights(i)[..EXPERT_BYTES], &u[..])).collect();
                experts(&pool, &batch, &input, &mut out);
            }
        });
        println!("{tokens} tokens: shared weights {:.0} ms, experts {:.0} ms", shared * 1e3, seconds * 1e3);
    }
}

fn median(run: &mut dyn FnMut()) -> f64 {
    let mut times: Vec<f64> = (0..9)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed().as_secs_f64()
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[4]
}

/// Reads each token file as a prompt, then makes 64 tokens. A token file has one token ID in each line.
pub fn model(model: &Model, files: &[String]) -> io::Result<()> {
    println!("start: {}", phone_state());
    for path in files {
        let tokens: Vec<u32> = std::fs::read_to_string(path)?.lines().filter_map(|l| l.trim().parse().ok()).collect();
        let Some((last, prompt)) = tokens.split_last() else { continue };
        let mut state = model.new_state();
        let (before, start) = (model.stats(), Instant::now());
        for batch in prompt.chunks(512) {
            model.forward(&mut state, batch, Logits::Last)?;
        }
        let prompt_speed = prompt.len() as f64 / start.elapsed().as_secs_f64();
        let (middle, start) = (model.stats(), Instant::now());
        let (mut token, mut passes) = (*last, 0);
        for _ in 0..REPLY {
            let calls = Instant::now();
            let logits = model.next(&mut state, token)?;
            passes += (calls.elapsed().as_millis() > 30) as usize;
            token = (0..logits.len()).max_by(|a, b| logits[*a].total_cmp(&logits[*b])).unwrap_or(0) as u32;
        }
        let speed = REPLY as f64 / start.elapsed().as_secs_f64();
        let after = model.stats();
        let (hits, misses) = (after.hits - middle.hits, after.misses - middle.misses);
        println!(
            "{path}: prompt {} tokens, {prompt_speed:.1} tokens/s, {:.1} GB read | reply {speed:.2} tokens/s in {passes} passes, hits {:.1}%, {:.0} MB read for each token",
            prompt.len(),
            (middle.bytes_read - before.bytes_read) as f64 / 1e9,
            100.0 * hits as f64 / (hits + misses) as f64,
            (after.bytes_read - middle.bytes_read) as f64 / 1e6 / REPLY as f64,
        );
        println!("  {}", phone_state());
    }
    Ok(())
}

/// Swap use, page faults that read flash, clock limits, and temperature. Empty on a Mac.
fn phone_state() -> String {
    let read = |path: &str| std::fs::read_to_string(path).unwrap_or_default();
    let status = read("/proc/self/status");
    let field = |name: &str| {
        status.lines().find(|l| l.starts_with(name)).map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
    };
    let faults = read("/proc/self/stat").rsplit(')').next().and_then(|s| s.split_whitespace().nth(9).map(Into::into));
    let clock =
        |core: usize| read(&format!("/sys/devices/system/cpu/cpu{core}/cpufreq/scaling_max_freq")).trim().to_string();
    format!(
        "{} {} major faults {} clock limits {} {}",
        field("VmRSS").unwrap_or_default(),
        field("VmSwap").unwrap_or_default(),
        faults.unwrap_or_else(|| "?".to_string()),
        clock(4),
        clock(7),
    )
}
