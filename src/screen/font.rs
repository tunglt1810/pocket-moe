//! A font with 5 x 7 squares for each character.

#[rustfmt::skip]
const LETTERS: [[u8; 7]; 26] = [
    [0x0e,0x11,0x11,0x1f,0x11,0x11,0x11], [0x1e,0x11,0x11,0x1e,0x11,0x11,0x1e],
    [0x0e,0x11,0x10,0x10,0x10,0x11,0x0e], [0x1e,0x11,0x11,0x11,0x11,0x11,0x1e],
    [0x1f,0x10,0x10,0x1e,0x10,0x10,0x1f], [0x1f,0x10,0x10,0x1e,0x10,0x10,0x10],
    [0x0e,0x11,0x10,0x17,0x11,0x11,0x0f], [0x11,0x11,0x11,0x1f,0x11,0x11,0x11],
    [0x0e,0x04,0x04,0x04,0x04,0x04,0x0e], [0x07,0x02,0x02,0x02,0x02,0x12,0x0c],
    [0x11,0x12,0x14,0x18,0x14,0x12,0x11], [0x10,0x10,0x10,0x10,0x10,0x10,0x1f],
    [0x11,0x1b,0x15,0x15,0x11,0x11,0x11], [0x11,0x11,0x19,0x15,0x13,0x11,0x11],
    [0x0e,0x11,0x11,0x11,0x11,0x11,0x0e], [0x1e,0x11,0x11,0x1e,0x10,0x10,0x10],
    [0x0e,0x11,0x11,0x11,0x15,0x12,0x0d], [0x1e,0x11,0x11,0x1e,0x14,0x12,0x11],
    [0x0f,0x10,0x10,0x0e,0x01,0x01,0x1e], [0x1f,0x04,0x04,0x04,0x04,0x04,0x04],
    [0x11,0x11,0x11,0x11,0x11,0x11,0x0e], [0x11,0x11,0x11,0x11,0x11,0x0a,0x04],
    [0x11,0x11,0x11,0x15,0x15,0x15,0x0a], [0x11,0x11,0x0a,0x04,0x0a,0x11,0x11],
    [0x11,0x11,0x11,0x0a,0x04,0x04,0x04], [0x1f,0x01,0x02,0x04,0x08,0x10,0x1f],
];
#[rustfmt::skip]
const DIGITS: [[u8; 7]; 10] = [
    [0x0e,0x11,0x13,0x15,0x19,0x11,0x0e], [0x04,0x0c,0x04,0x04,0x04,0x04,0x0e],
    [0x0e,0x11,0x01,0x02,0x04,0x08,0x1f], [0x1f,0x02,0x04,0x02,0x01,0x11,0x0e],
    [0x02,0x06,0x0a,0x12,0x1f,0x02,0x02], [0x1f,0x10,0x1e,0x01,0x01,0x11,0x0e],
    [0x06,0x08,0x10,0x1e,0x11,0x11,0x0e], [0x1f,0x01,0x02,0x04,0x08,0x08,0x08],
    [0x0e,0x11,0x11,0x0e,0x11,0x11,0x0e], [0x0e,0x11,0x11,0x0f,0x01,0x02,0x0c],
];

const FRAME: u32 = 0x909090;

pub(super) type Icon = [&'static [u8; 12]; 12];

#[rustfmt::skip]
pub(super) const BOLT: Icon = [
    b".......##...",
    b"......##....",
    b".....##.....",
    b"....###.....",
    b"...###......",
    b"..########..",
    b"..########..",
    b"......###...",
    b".....###....",
    b".....##.....",
    b"....##......",
    b"...##.......",
];
#[rustfmt::skip]
pub(super) const PLUG: Icon = [
    b"...##..##...",
    b"...##..##...",
    b"...##..##...",
    b".##########.",
    b".##########.",
    b".##########.",
    b".##########.",
    b"..########..",
    b"...######...",
    b".....##.....",
    b".....##.....",
    b".....##.....",
];

fn glyph(c: char) -> [u8; 7] {
    match c {
        'A'..='Z' => LETTERS[c as usize - 'A' as usize],
        '0'..='9' => DIGITS[c as usize - '0' as usize],
        '.' => [0, 0, 0, 0, 0, 0x0c, 0x0c],
        ':' => [0, 0x0c, 0x0c, 0, 0x0c, 0x0c, 0],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '°' => [0x06, 0x09, 0x09, 0x06, 0, 0, 0],
        '-' => [0, 0, 0, 0x0e, 0, 0, 0],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        _ => [0; 7],
    }
}

/// `pixels` has rows of `stride` pixels. Each character uses a cell of 6 x 8 squares of `scale` pixels.
pub(super) fn draw(pixels: &mut [u32], stride: usize, (x, y): (usize, usize), scale: usize, color: u32, text: &str) {
    for (i, c) in text.chars().enumerate() {
        for (row, bits) in glyph(c).into_iter().enumerate() {
            for column in (0..5).filter(|column| bits >> (4 - column) & 1 == 1) {
                let left = x + (i * 6 + column) * scale;
                for line in 0..scale {
                    let start = (y + row * scale + line) * stride + left;
                    pixels[start..start + scale].fill(color);
                }
            }
        }
    }
}

/// The width of the battery with its tip.
pub(super) const BATTERY: usize = 30 * CELL;
/// Side of the squares of the battery and its symbol.
const CELL: usize = 5;

/// A battery that is full to `level` percent, with the symbol in its center. It has the height of the symbol.
pub(super) fn draw_battery(
    pixels: &mut [u32],
    stride: usize,
    (x, y): (usize, usize),
    level: usize,
    color: u32,
    symbol: Option<&Icon>,
) {
    let mut fill = |left: usize, top: usize, width: usize, height: usize, color: u32| {
        for row in y + top..y + top + height {
            pixels[row * stride + x + left..][..width].fill(color);
        }
    };
    let (width, height) = (27 * CELL, 12 * CELL);
    fill(CELL, 0, width - 2 * CELL, CELL, FRAME);
    fill(CELL, height - CELL, width - 2 * CELL, CELL, FRAME);
    fill(0, CELL, CELL, height - 2 * CELL, FRAME);
    fill(width - CELL, CELL, CELL, height - 2 * CELL, FRAME);
    fill(width + CELL, 4 * CELL, CELL, 4 * CELL, FRAME);
    fill(2 * CELL, 2 * CELL, (width - 4 * CELL) * level.min(100) / 100, height - 4 * CELL, color);

    let Some(symbol) = symbol else { return };
    let squares = || (0..12 * 12).map(|i| (i / 12, i % 12)).filter(|(row, column)| symbol[*row][*column] == b'#');
    let left = width / 2 - 6 * CELL;
    // The dark edge keeps the symbol clear on a full battery.
    for (row, column) in squares() {
        let (top, bottom) = ((row * CELL).saturating_sub(CELL), ((row + 2) * CELL).min(height));
        fill(left + column * CELL - CELL, top, 3 * CELL, bottom - top, 0);
    }
    for (row, column) in squares() {
        fill(left + column * CELL, row * CELL, CELL, CELL, 0xffffff);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_scaled_letters_at_the_position() {
        let (stride, height) = (40, 20);
        let mut pixels = vec![0; stride * height];
        draw(&mut pixels, stride, (3, 2), 2, 7, " L");
        let on: Vec<_> = (0..pixels.len()).filter(|&i| pixels[i] == 7).map(|i| (i % stride, i / stride)).collect();
        assert_eq!(on.iter().map(|p| p.0).min(), Some(3 + 12));
        assert_eq!(on.iter().map(|p| p.0).max(), Some(3 + 12 + 9));
        assert_eq!((on.first().unwrap().1, on.last().unwrap().1), (2, 2 + 13));
        assert_eq!(on.len(), (6 + 5) * 4);
    }

    #[test]
    fn battery_is_full_to_its_level() {
        let filled = |level, symbol| {
            let mut pixels = vec![0; 200 * 60];
            draw_battery(&mut pixels, 200, (3, 0), level, 7, symbol);
            pixels.iter().filter(|p| **p == 7).count()
        };
        assert_eq!((filled(0, None), filled(50, None), filled(100, None)), (0, 57 * 40, 115 * 40));
        assert_eq!(filled(900, None), filled(100, None));
        assert!(filled(100, Some(&BOLT)) < filled(100, None));
    }
}
