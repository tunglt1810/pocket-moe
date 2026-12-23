//! Integer kernels for the codebook experts and the 4-bit and 8-bit shared weights.

use std::arch::aarch64::*;
use std::ops::Range;

pub const ACT_BLOCK: usize = 256;
pub const Q8_BLOCK: usize = 128;
/// 16 books of 2 x 16 weights at the start of each expert matrix.
pub const BOOKS: usize = 512;
/// Four f16 scales, then the codes of 32 weights for each of four rows.
pub const Q4_BLOCK: usize = 72;
pub const Q4_COLS: usize = 32;

pub const LINEAR: [i8; 16] = [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7];
/// The levels of the GGUF type IQ4_NL.
pub const CURVED: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// 8-bit weights, stored row by row, with one scale for each block of 128.
pub struct Q8<'a> {
    pub codes: &'a [i8],
    pub scales: &'a [f32],
    pub cols: usize,
}

/// 4-bit weights. A block has four rows side by side, so one instruction makes four results.
/// Byte `8 + 16 * k + 4 * row + j` has weight `4 * k + j` in its low half, and weight `16 + 4 * k + j` in its high half.
pub struct Q4<'a> {
    pub blocks: &'a [u8],
    pub cols: usize,
    pub levels: &'static [i8; 16],
}

pub enum Matrix<'a> {
    Q8(Q8<'a>),
    Q4(Q4<'a>),
}

impl Matrix<'_> {
    pub fn cols(&self) -> usize {
        match self {
            Matrix::Q8(w) => w.cols,
            Matrix::Q4(w) => w.cols,
        }
    }

    pub fn row_bytes(&self) -> usize {
        match self {
            Matrix::Q8(w) => w.cols,
            Matrix::Q4(w) => w.cols / Q4_COLS * Q4_BLOCK / 4,
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Matrix::Q8(w) => w.codes.len() / w.cols,
            Matrix::Q4(w) => w.blocks.len() / self.row_bytes(),
        }
    }

    /// Some of the rows. The range starts and ends at a multiple of 4.
    pub fn part(&self, rows: Range<usize>) -> Matrix<'_> {
        assert!(rows.start % 4 == 0 && rows.end % 4 == 0);
        let part = |size: usize| rows.start * size..rows.end * size;
        match self {
            Matrix::Q8(w) => {
                Matrix::Q8(Q8 { codes: &w.codes[part(w.cols)], scales: &w.scales[part(w.cols / Q8_BLOCK)], ..*w })
            }
            Matrix::Q4(w) => Matrix::Q4(Q4 { blocks: &w.blocks[part(self.row_bytes())], ..*w }),
        }
    }

    /// Multiplies the rows with each token. `out[row * tokens + token]` gets the result.
    pub fn multiply(&self, xs: &[&Act], out: &mut [f32]) {
        match self {
            Matrix::Q8(w) => q8_rows(w, xs, out),
            Matrix::Q4(w) => q4_rows(w, xs, out),
        }
    }
}

/// 8-bit activations with one scale for each block of 256.
#[derive(Default)]
pub struct Act {
    pub q: Vec<i8>,
    pub scales: Vec<f32>,
}

pub fn f16_to_f32(bytes: [u8; 2]) -> f32 {
    let h = u16::from_le_bytes(bytes) as u32;
    let (sign, exp, frac) = ((h >> 15) << 31, (h >> 10) & 31, h & 0x3ff);
    match exp {
        0 => f32::from_bits(sign | (frac as f32 * 2f32.powi(-24)).to_bits()),
        31 => f32::from_bits(sign | 0x7f80_0000 | (frac << 13)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13)),
    }
}

pub fn quantize(x: &[f32]) -> Act {
    let mut act = Act { q: vec![0; x.len()], scales: Vec::with_capacity(x.len().div_ceil(ACT_BLOCK)) };
    for (src, dst) in x.chunks(ACT_BLOCK).zip(act.q.chunks_mut(ACT_BLOCK)) {
        let max = src.iter().fold(0f32, |m, v| m.max(v.abs()));
        let inverse = if max > 0.0 { 127.0 / max } else { 0.0 };
        for (s, d) in src.iter().zip(dst) {
            *d = (s * inverse).round() as i8;
        }
        act.scales.push(max / 127.0);
    }
    act
}

pub fn to_f16(x: &[f32], out: &mut [u16]) {
    assert!(x.len() == out.len() && x.len() % 4 == 0);
    for (x, out) in x.as_chunks::<4>().0.iter().zip(out.as_chunks_mut::<4>().0) {
        // SAFETY: both arrays have 4 items, and all aarch64 processors have this instruction.
        unsafe { vst1_u16(out.as_mut_ptr(), vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(x.as_ptr())))) }
    }
}

pub fn from_f16(x: &[u16], out: &mut [f32]) {
    assert!(x.len() == out.len() && x.len() % 4 == 0);
    for (x, out) in x.as_chunks::<4>().0.iter().zip(out.as_chunks_mut::<4>().0) {
        // SAFETY: both arrays have 4 items, and all aarch64 processors have this instruction.
        unsafe { vst1q_f32(out.as_mut_ptr(), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x.as_ptr())))) }
    }
}

/// An f16 scale, a byte for each 64 weights with the factor (low half) and the book (high half), and the codes.
pub const fn book_row_bytes(cols: usize) -> usize {
    2 + cols / 64 + cols / 4
}

/// Multiplies rows of a codebook matrix with each token. `out[row * tokens + token]` gets the result.
pub fn book_rows(books: &[u8; BOOKS], rows: &[u8], cols: usize, xs: &[&Act], out: &mut [f32]) {
    let size = book_row_bytes(cols);
    assert!(cols % ACT_BLOCK == 0 && xs.iter().all(|x| x.q.len() == cols && x.scales.len() == cols / ACT_BLOCK));
    assert!(rows.len() % size == 0 && rows.len() / size * xs.len() == out.len());
    for (row, out) in rows.chunks_exact(size).zip(out.chunks_exact_mut(xs.len())) {
        for (xs, out) in xs.chunks(4).zip(out.chunks_mut(4)) {
            // SAFETY: all supported targets have SDOT, and the lengths are correct.
            unsafe {
                match xs.len() {
                    1 => book_row::<1>(books, row, cols, xs, out),
                    2 => book_row::<2>(books, row, cols, xs, out),
                    3 => book_row::<3>(books, row, cols, xs, out),
                    _ => book_row::<4>(books, row, cols, xs, out),
                }
            }
        }
    }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn book_row<const N: usize>(books: &[u8; BOOKS], row: &[u8], cols: usize, xs: &[&Act], out: &mut [f32]) {
    unsafe {
        let (choices, codes) = (row.as_ptr().add(2), row.as_ptr().add(2 + cols / 64));
        let scale = f16_to_f32([row[0], row[1]]);
        let mut total = [0.0; N];
        for b in 0..cols / ACT_BLOCK {
            let mut acc = [vdupq_n_s32(0); N];
            for c in 4 * b..4 * b + 4 {
                let choice = *choices.add(c);
                let book = vld1q_s8_x2(books.as_ptr().add((choice >> 4) as usize * 32).cast());
                let code = vld1q_u8(codes.add(16 * c));
                let (low, high) = (vandq_u8(code, vdupq_n_u8(15)), vshrq_n_u8::<4>(code));
                let w = [
                    vqtbl1q_s8(book.0, low),
                    vqtbl1q_s8(book.1, low),
                    vqtbl1q_s8(book.0, high),
                    vqtbl1q_s8(book.1, high),
                ];
                let factor = (choice & 15) as i32 + 1;
                for n in 0..N {
                    let x = vld1q_s8_x4(xs[n].q.as_ptr().add(64 * c));
                    let sum = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w[0], x.0), w[1], x.1);
                    let sum = vdotq_s32(vdotq_s32(sum, w[2], x.2), w[3], x.3);
                    acc[n] = vmlaq_n_s32(acc[n], sum, factor);
                }
            }
            for n in 0..N {
                total[n] += vaddvq_s32(acc[n]) as f32 * (scale * xs[n].scales[b]);
            }
        }
        out.copy_from_slice(&total);
    }
}

/// Multiplies 4-bit rows with each token. `out[row * tokens + token]` gets the result.
pub fn q4_rows(w: &Q4, xs: &[&Act], out: &mut [f32]) {
    let (size, tokens) = (w.cols / Q4_COLS * Q4_BLOCK, xs.len());
    assert!(w.cols % ACT_BLOCK == 0 && w.blocks.len() % size == 0);
    assert!(xs.iter().all(|x| x.q.len() == w.cols && x.scales.len() == w.cols / ACT_BLOCK));
    assert!(w.blocks.len() / size * 4 * tokens == out.len());
    for (four, out) in w.blocks.chunks_exact(size).zip(out.chunks_exact_mut(4 * tokens)) {
        for (i, xs) in xs.chunks(4).enumerate() {
            let mut result = [[0.0; 4]; 4];
            // SAFETY: all supported targets have SDOT, and the lengths are correct.
            unsafe {
                match xs.len() {
                    1 => q4_four::<1>(four, w, xs, &mut result),
                    2 => q4_four::<2>(four, w, xs, &mut result),
                    3 => q4_four::<3>(four, w, xs, &mut result),
                    _ => q4_four::<4>(four, w, xs, &mut result),
                }
            }
            for (n, result) in result[..xs.len()].iter().enumerate() {
                for (row, value) in result.iter().enumerate() {
                    out[row * tokens + 4 * i + n] = *value;
                }
            }
        }
    }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn q4_four<const N: usize>(four: &[u8], w: &Q4, xs: &[&Act], out: &mut [[f32; 4]; 4]) {
    unsafe {
        let levels = vld1q_s8(w.levels.as_ptr());
        let mut total = [vdupq_n_f32(0.0); N];
        for b in 0..w.cols / ACT_BLOCK {
            let mut part = [vdupq_n_f32(0.0); N];
            for c in 8 * b..8 * b + 8 {
                let block = four.as_ptr().add(c * Q4_BLOCK);
                let scale = vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(block)));
                let codes = vld1q_u8_x4(block.add(8));
                let low = |v| vqtbl1q_s8(levels, vandq_u8(v, vdupq_n_u8(15)));
                let high = |v| vqtbl1q_s8(levels, vshrq_n_u8::<4>(v));
                let a = [low(codes.0), low(codes.1), low(codes.2), low(codes.3)];
                let z = [high(codes.0), high(codes.1), high(codes.2), high(codes.3)];
                for n in 0..N {
                    let x = vld1q_s8_x2(xs[n].q.as_ptr().add(Q4_COLS * c));
                    let s = vdotq_laneq_s32::<0>(vdupq_n_s32(0), a[0], x.0);
                    let s = vdotq_laneq_s32::<1>(s, a[1], x.0);
                    let s = vdotq_laneq_s32::<2>(s, a[2], x.0);
                    let s = vdotq_laneq_s32::<3>(s, a[3], x.0);
                    let t = vdotq_laneq_s32::<0>(vdupq_n_s32(0), z[0], x.1);
                    let t = vdotq_laneq_s32::<1>(t, z[1], x.1);
                    let t = vdotq_laneq_s32::<2>(t, z[2], x.1);
                    let t = vdotq_laneq_s32::<3>(t, z[3], x.1);
                    part[n] = vfmaq_f32(part[n], vcvtq_f32_s32(vaddq_s32(s, t)), scale);
                }
            }
            for n in 0..N {
                total[n] = vfmaq_n_f32(total[n], part[n], xs[n].scales[b]);
            }
        }
        for n in 0..N {
            vst1q_f32(out[n].as_mut_ptr(), total[n]);
        }
    }
}

/// Multiplies 8-bit rows with each token. `out[row * tokens + token]` gets the result.
pub fn q8_rows(w: &Q8, xs: &[&Act], out: &mut [f32]) {
    let blocks = w.cols / Q8_BLOCK;
    assert!(w.cols % Q8_BLOCK == 0 && w.scales.len() * Q8_BLOCK == w.codes.len());
    assert!(xs.iter().all(|x| x.q.len() == w.cols) && out.len() * w.cols == w.codes.len() * xs.len());
    let rows = w.codes.chunks_exact(w.cols).zip(w.scales.chunks_exact(blocks));
    for ((codes, scales), out) in rows.zip(out.chunks_exact_mut(xs.len())) {
        out.fill(0.0);
        for (b, (codes, scale)) in codes.as_chunks::<Q8_BLOCK>().0.iter().zip(scales).enumerate() {
            let block = |i: usize| xs[i].q[b * Q8_BLOCK..].first_chunk::<Q8_BLOCK>().unwrap();
            if let [first, second] = xs {
                // SAFETY: all supported targets have SDOT.
                let sums = unsafe { dot128x2(codes, block(0), block(1)) };
                out[0] += sums[0] as f32 * (scale * first.scales[b / 2]);
                out[1] += sums[1] as f32 * (scale * second.scales[b / 2]);
                continue;
            }
            let fours = xs.len() / 4 * 4;
            for i in (0..fours).step_by(4) {
                // SAFETY: all supported targets have SDOT.
                let sums = unsafe { dot128x4(codes, [block(i), block(i + 1), block(i + 2), block(i + 3)]) };
                for (j, sum) in sums.iter().enumerate() {
                    out[i + j] += *sum as f32 * (scale * xs[i + j].scales[b / 2]);
                }
            }
            for i in fours..xs.len() {
                // SAFETY: as above.
                let sum = unsafe { dot128(codes, block(i)) };
                out[i] += sum as f32 * (scale * xs[i].scales[b / 2]);
            }
        }
    }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn dot128(a: &[i8; Q8_BLOCK], b: &[i8; Q8_BLOCK]) -> i32 {
    unsafe {
        let mut acc = [vdupq_n_s32(0); 4];
        for i in 0..8 {
            acc[i % 4] = vdotq_s32(acc[i % 4], vld1q_s8(a.as_ptr().add(16 * i)), vld1q_s8(b.as_ptr().add(16 * i)));
        }
        vaddvq_s32(vaddq_s32(vaddq_s32(acc[0], acc[1]), vaddq_s32(acc[2], acc[3])))
    }
}

/// `dot128` for the two activations of one token. It reads the weights only one time.
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot128x2(a: &[i8; Q8_BLOCK], x: &[i8; Q8_BLOCK], y: &[i8; Q8_BLOCK]) -> [i32; 2] {
    unsafe {
        let mut acc = [vdupq_n_s32(0); 4];
        for i in 0..8 {
            let a = vld1q_s8(a.as_ptr().add(16 * i));
            acc[i % 2] = vdotq_s32(acc[i % 2], a, vld1q_s8(x.as_ptr().add(16 * i)));
            acc[2 + i % 2] = vdotq_s32(acc[2 + i % 2], a, vld1q_s8(y.as_ptr().add(16 * i)));
        }
        let (x, y) = (vaddq_s32(acc[0], acc[1]), vaddq_s32(acc[2], acc[3]));
        std::mem::transmute(vadd_s32(
            vpadd_s32(vget_low_s32(x), vget_low_s32(y)),
            vpadd_s32(vget_high_s32(x), vget_high_s32(y)),
        ))
    }
}

/// `dot128` for four tokens. It reads the weights only one time.
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot128x4(a: &[i8; Q8_BLOCK], b: [&[i8; Q8_BLOCK]; 4]) -> [i32; 4] {
    unsafe {
        let mut acc = [vdupq_n_s32(0); 4];
        for i in 0..8 {
            let a = vld1q_s8(a.as_ptr().add(16 * i));
            for (acc, b) in acc.iter_mut().zip(b) {
                *acc = vdotq_s32(*acc, a, vld1q_s8(b.as_ptr().add(16 * i)));
            }
        }
        std::mem::transmute(vpaddq_s32(vpaddq_s32(acc[0], acc[1]), vpaddq_s32(acc[2], acc[3])))
    }
}

/// Plain versions that define the correct result for the tests.
pub mod scalar {
    use super::*;

    /// The weights of one row of a codebook matrix.
    pub fn book_row(books: &[u8; BOOKS], row: &[u8], cols: usize) -> Vec<f32> {
        let scale = f16_to_f32([row[0], row[1]]);
        let weight = |i: usize| {
            let (choice, byte) = (row[2 + i / 64], row[2 + cols / 64 + i / 64 * 16 + i % 16]);
            let code = if i % 64 < 32 { byte & 15 } else { byte >> 4 };
            let level = books[(choice >> 4) as usize * 32 + i / 16 % 2 * 16 + code as usize] as i8;
            level as f32 * (choice & 15).saturating_add(1) as f32 * scale
        };
        (0..cols).map(weight).collect()
    }

    /// The weights of one row of a 4-bit matrix.
    pub fn q4_row(w: &Q4, row: usize) -> Vec<f32> {
        let four = &w.blocks[row / 4 * (w.cols / Q4_COLS * Q4_BLOCK)..];
        let weight = |i: usize| {
            let block = &four[i / Q4_COLS * Q4_BLOCK..];
            let byte = block[8 + i % 16 / 4 * 16 + row % 4 * 4 + i % 4];
            let code = if i % 32 < 16 { byte & 15 } else { byte >> 4 };
            w.levels[code as usize] as f32 * f16_to_f32([block[row % 4 * 2], block[row % 4 * 2 + 1]])
        };
        (0..w.cols).map(weight).collect()
    }

    pub fn q8_rows(w: &Q8, xs: &[&Act], out: &mut [f32]) {
        out.fill(0.0);
        for (i, codes) in w.codes.chunks_exact(Q8_BLOCK).enumerate() {
            let (row, b) = (i / (w.cols / Q8_BLOCK), i % (w.cols / Q8_BLOCK));
            for (t, x) in xs.iter().enumerate() {
                let sum: i32 = codes.iter().zip(&x.q[b * Q8_BLOCK..]).map(|(w, x)| *w as i32 * *x as i32).sum();
                out[row * xs.len() + t] += sum as f32 * (w.scales[i] * x.scales[b / 2]);
            }
        }
    }
}
