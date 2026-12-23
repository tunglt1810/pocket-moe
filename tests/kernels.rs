use pocket_moe::kernels::{self, Act, BOOKS, CURVED, LINEAR, Matrix, Q4, Q8, book_row_bytes, quantize, scalar};
use pocket_moe::pack::interleave;
use pocket_moe::pool::Pool;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn float(&mut self) -> f32 {
        (self.next() % 20001) as f32 / 10000.0 - 1.0
    }
}

fn acts(r: &mut Random, tokens: usize, cols: usize) -> Vec<Act> {
    (0..tokens).map(|_| quantize(&(0..cols).map(|_| r.float()).collect::<Vec<_>>())).collect()
}

/// The correct products, `[row * tokens + token]`.
fn products(rows: &[Vec<f32>], xs: &[Act]) -> Vec<f32> {
    let value = |x: &Act, i: usize| x.q[i] as f64 * x.scales[i / 256] as f64;
    let product = |w: &[f32], x: &Act| w.iter().enumerate().map(|(i, w)| *w as f64 * value(x, i)).sum::<f64>() as f32;
    rows.iter().flat_map(|w| xs.iter().map(move |x| product(w, x))).collect()
}

fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len());
    let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(size > 0.0, "{what}");
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= size * 1e-5), "{what}");
}

#[test]
fn book_rows_equal_the_plain_version() {
    let mut r = Random(2);
    for (cols, rows) in [(512, 7), (2048, 5)] {
        for tokens in [1, 2, 3, 4, 7] {
            let books: [u8; BOOKS] = std::array::from_fn(|_| r.next() as u8);
            let mut bytes: Vec<u8> = (0..rows * book_row_bytes(cols)).map(|_| (r.next() >> 9) as u8).collect();
            let rows = bytes.chunks_mut(book_row_bytes(cols)).enumerate();
            let rows = rows.map(|(i, row)| {
                row[..2].copy_from_slice(&[i as u8, 0x2c]); // about 2^-4 as f16
                scalar::book_row(&books, row, cols)
            });
            let rows: Vec<_> = rows.collect();
            let xs = acts(&mut r, tokens, cols);
            let mut out = vec![0.0; rows.len() * tokens];
            kernels::book_rows(&books, &bytes, cols, &xs.iter().collect::<Vec<_>>(), &mut out);
            assert_close(&out, &products(&rows, &xs), &format!("cols {cols} tokens {tokens}"));
        }
    }
}

#[test]
fn book_row_has_the_published_layout() {
    // Weight 17 of chunk 1 uses the second part of book 3, the low half of byte 1, and the factor 1 + 2.
    let (mut books, mut row) = ([0; BOOKS], vec![0; book_row_bytes(512)]);
    books[3 * 32 + 16 + 5] = 7;
    row[..2].copy_from_slice(&[0, 0x38]); // 0.5 as f16
    row[2 + 1] = 3 << 4 | 2;
    row[2 + 8 + 16 + 1] = 5;
    let weights = scalar::book_row(&books, &row, 512);
    assert_eq!(weights[64 + 17], 7.0 * 3.0 * 0.5);
    assert_eq!(weights.iter().filter(|w| **w != 0.0).count(), 1);
}

#[test]
fn q4_rows_equal_the_plain_version() {
    let mut r = Random(6);
    let (rows, cols) = (12, 512);
    let mut source: Vec<u8> = (0..rows * cols / 32 * 18).map(|_| (r.next() >> 9) as u8).collect();
    source.chunks_mut(18).enumerate().for_each(|(i, b)| b[..2].copy_from_slice(&[i as u8, 0x2c]));
    let blocks = interleave(&source, cols);
    for levels in [&LINEAR, &CURVED] {
        let w = Q4 { blocks: &blocks, cols, levels };
        let plain: Vec<_> = (0..rows).map(|row| scalar::q4_row(&w, row)).collect();
        let published: Vec<f32> = source
            .chunks(18)
            .flat_map(|b| {
                let mut out = [0.0; 32];
                pocket_moe::store::unpack_nibbles(b, levels, &mut out);
                out
            })
            .collect();
        assert_eq!(plain.concat(), published);
        for tokens in [1, 2, 3, 4, 7] {
            let xs = acts(&mut r, tokens, cols);
            // The last 8 rows: a part of a matrix is also correct.
            let mut out = vec![0.0; 8 * tokens];
            let w = Matrix::Q4(Q4 { blocks: &blocks, cols, levels });
            assert_eq!(w.rows(), rows);
            w.part(4..12).multiply(&xs.iter().collect::<Vec<_>>(), &mut out);
            assert_close(&out, &products(&plain[4..], &xs), &format!("tokens {tokens}"));
        }
    }
}

#[test]
fn q8_rows_neon_equals_scalar() {
    let mut r = Random(3);
    for tokens in [1, 2, 17] {
        let (rows, cols) = (6, 512);
        let codes: Vec<i8> = (0..rows * cols).map(|_| (r.next() % 255) as i32 as u8 as i8).collect();
        let scales: Vec<f32> = (0..rows * cols / 128).map(|_| r.float()).collect();
        let w = Q8 { codes: &codes, scales: &scales, cols };
        let xs = acts(&mut r, tokens, cols);
        let refs: Vec<&Act> = xs.iter().collect();
        let (mut a, mut b) = (vec![0.0; rows * tokens], vec![0.0; rows * tokens]);
        kernels::q8_rows(&w, &refs, &mut a);
        scalar::q8_rows(&w, &refs, &mut b);
        assert_eq!(a, b, "tokens {tokens}");
    }
}

#[test]
fn quantize_keeps_values_within_half_a_step() {
    let mut r = Random(4);
    let mut x: Vec<f32> = (0..512).map(|_| r.float()).collect();
    x[256..].fill(0.0);
    let act = quantize(&x);
    assert_eq!(act.scales.len(), 2);
    for (i, v) in x.iter().enumerate() {
        let scale = act.scales[i / 256];
        assert!((act.q[i] as f32 * scale - v).abs() <= scale * 0.5001);
    }
}

#[test]
fn pool_runs_each_job_one_time() {
    let pool = Pool::new(4);
    for jobs in [0, 1, 3, 100] {
        let counts: Vec<AtomicUsize> = (0..jobs).map(|_| AtomicUsize::new(0)).collect();
        pool.run(jobs, &|i| {
            counts[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(counts.iter().all(|c| c.load(Ordering::Relaxed) == 1));
    }
}
