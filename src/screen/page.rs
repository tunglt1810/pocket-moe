//! The layout and the words of the page.

use super::font::{self, BATTERY, BOLT, Icon, PLUG, draw_battery};
use serde_json::Value;
use std::collections::VecDeque;

const WHITE: u32 = 0xd0d0d0;
const GREY: u32 = 0x909090;
const GREEN: u32 = 0x00c060;
const RED: u32 = 0xe03030;
const BLUE: u32 = 0x4090ff;

const WIDTH: usize = 832;
const MARGIN: usize = 30;
/// The space that the content uses, so that the page can move on the screen.
pub(super) const HEIGHT: usize = 1700;
pub(super) const SHIFT: usize = 24;

/// The values of one second.
#[derive(Default)]
pub(super) struct Values {
    /// The answer to `GET /status`.
    pub(super) status: Option<Value>,
    /// Percent of the processor time for each of the last seconds.
    pub(super) load: VecDeque<u64>,
    pub(super) clock_ghz: f64,
    pub(super) cpu_heat: u64,
    pub(super) battery: Battery,
    pub(super) free_gb: f64,
    /// Seconds since the start of the phone.
    pub(super) up: u64,
    pub(super) online: bool,
    pub(super) wifi: Option<String>,
    pub(super) tailscale: Option<String>,
}

#[derive(Default)]
pub(super) struct Battery {
    pub(super) percent: u64,
    pub(super) heat: f64,
    pub(super) plugged: bool,
    pub(super) charging: bool,
}

impl Battery {
    /// The symbol on the battery and the color of its content.
    fn look(&self) -> (Option<&'static Icon>, u32) {
        match (self.plugged, self.charging) {
            (true, true) => (Some(&BOLT), GREEN),
            (true, false) => (Some(&PLUG), GREEN),
            (false, _) => (None, if self.percent > 20 { WHITE } else { RED }),
        }
    }
}

fn duration(seconds: u64) -> String {
    match seconds {
        0..60 => format!("{seconds} S"),
        60..3600 => format!("{} MIN", seconds / 60),
        3600..86400 => format!("{}H {}M", seconds / 3600, seconds / 60 % 60),
        _ => format!("{}D {}H", seconds / 86400, seconds / 3600 % 24),
    }
}

/// The large word, its color, and the two lines below it.
fn report(status: Option<&Value>) -> (&'static str, u32, [String; 2]) {
    let Some(s) = status else {
        return ("OFFLINE", RED, ["SERVER DOES NOT ANSWER".into(), String::new()]);
    };
    let quiet = s["seconds_without_progress"].as_u64().unwrap_or(0);
    let reply =
        |r: &Value| format!("{} TOKENS AT {:.1}/S", r["tokens"], r["tokens_per_second"].as_f64().unwrap_or(0.0));
    // A hot phone reads a group of 512 prompt tokens in about 2 minutes and reports nothing in that time.
    if quiet >= 300 {
        return ("STUCK", RED, [format!("NO PROGRESS FOR {}", duration(quiet)), String::new()]);
    }
    let last = &s["last_reply"];
    match (s["state"].as_str(), last["seconds_ago"].as_u64()) {
        (Some("reading"), _) => ("READING", BLUE, [format!("LAST PROGRESS {} AGO", duration(quiet)), String::new()]),
        (Some("writing"), _) => ("WRITING", BLUE, [reply(&s["reply"]), String::new()]),
        (_, Some(ago)) => ("READY", GREEN, [format!("LAST REPLY {} AGO", duration(ago)), reply(last)]),
        _ => ("READY", GREEN, ["NO REPLY YET".into(), String::new()]),
    }
}

/// Groups of rows. A row has a name, a value, and the color of the value.
fn rows(v: &Values) -> [Vec<(&'static str, String, u32)>; 3] {
    let count = |name: &str| v.status.as_ref().and_then(|s| s[name].as_u64());
    let shown = |name: &str| count(name).map_or("UNKNOWN".into(), |n| n.to_string());
    let address = |a: &Option<String>| a.clone().map_or(("NONE".into(), RED), |a| (a, WHITE));
    let (wifi, tailscale) = (address(&v.wifi), address(&v.tailscale));
    let internet = if v.online { ("OK", GREEN) } else { ("NONE", RED) };
    [
        vec![
            ("CPU TEMP", format!("{} °C", v.cpu_heat), WHITE),
            ("BATTERY TEMP", format!("{:.0} °C", v.battery.heat), WHITE),
            ("FREE MEMORY", format!("{:.1} GB", v.free_gb), WHITE),
            ("RUNNING FOR", duration(v.up), WHITE),
        ],
        vec![
            ("REPLIES", shown("replies"), WHITE),
            ("TOKENS", shown("total_tokens"), WHITE),
            ("WAITING", shown("waiting"), WHITE),
            ("ERRORS", shown("errors"), if count("errors").unwrap_or(0) > 0 { RED } else { WHITE }),
        ],
        vec![("INTERNET", internet.0.into(), internet.1), ("WIFI", wifi.0, wifi.1), ("TAIL", tailscale.0, tailscale.1)],
    ]
}

/// Draws the page with its top at `(x, y)`.
pub(super) fn draw(pixels: &mut [u32], stride: usize, (x, y): (usize, usize), v: &Values) {
    let (left, right) = (x + MARGIN, WIDTH - SHIFT + x - MARGIN);
    let mut text = |y: usize, scale: usize, color: u32, text: &str| {
        font::draw(pixels, stride, (left, y), scale, color, text);
    };
    let (word, color, lines) = report(v.status.as_ref());
    text(y + 130, 17, color, word);
    text(y + 290, 5, WHITE, &lines[0]);
    text(y + 350, 5, WHITE, &lines[1]);
    text(y + 1600, 5, GREY, "HOLD VOLUME DOWN FOR 3S");
    text(y + 1655, 5, GREY, "TO OPEN ANDROID");

    // A row draws its name on the left and its value on the right.
    let mut row = |right: usize, y: usize, name: &str, value: &str, color: u32| {
        font::draw(pixels, stride, (left, y), 6, GREY, name);
        font::draw(pixels, stride, (right + 6 - value.chars().count() * 36, y), 6, color, value);
    };
    row(right - BATTERY - 20, y + 10, "POCKET-MOE", &format!("{}%", v.battery.percent), WHITE);
    row(right, y + 460, "CPU", &format!("{}% {:.1} GHZ", v.load.back().unwrap_or(&0), v.clock_ghz), WHITE);
    let mut line = y + 720;
    for group in rows(v) {
        for (name, value, color) in group {
            row(right, line, name, &value, color);
            line += 70;
        }
        line += 30;
    }

    let (symbol, color) = v.battery.look();
    draw_battery(pixels, stride, (right - BATTERY, y), v.battery.percent as usize, color, symbol);
    for (i, percent) in v.load.iter().enumerate() {
        let height = 4 + *percent as usize * 7 / 5;
        for row in y + 670 - height..y + 670 {
            pixels[row * stride + left + i * 7..][..5].fill(BLUE);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn report_shows_a_server_that_hangs() {
        let status = |state: &str, quiet: u64| json!({"state": state, "seconds_without_progress": quiet});
        assert_eq!(report(None).0, "OFFLINE");
        assert_eq!(report(Some(&status("idle", 0))).0, "READY");
        assert_eq!(report(Some(&status("reading", 130))).0, "READING");
        assert_eq!(report(Some(&status("writing", 300))).0, "STUCK");
    }

    #[test]
    fn report_shows_the_reply_that_the_server_writes() {
        let status = json!({"state": "writing", "reply": {"tokens": 45, "tokens_per_second": 3.44}});
        assert_eq!(report(Some(&status)).2, ["45 TOKENS AT 3.4/S", ""]);
    }

    #[test]
    fn battery_shows_a_cable_that_does_not_charge() {
        let look = |plugged, charging, percent| Battery { plugged, charging, percent, heat: 0.0 }.look();
        assert_eq!(look(true, true, 50), (Some(&BOLT), GREEN));
        assert_eq!(look(true, false, 80), (Some(&PLUG), GREEN));
        assert_eq!(look(false, false, 21), (None, WHITE));
        assert_eq!(look(false, false, 20), (None, RED));
    }

    #[test]
    fn page_fits_on_the_screen() {
        let last = |ago: u64| json!({"seconds_ago": ago, "tokens": 16384, "tokens_per_second": 5.87});
        let long = json!({"state": "idle", "seconds_without_progress": 0, "waiting": 31, "replies": 99999, "errors": 9999,
            "last_reply": last(86399), "total_tokens": 99999999});
        let writing = json!({"state": "writing", "reply": {"tokens": 45, "tokens_per_second": 5.44}, "waiting": 0,
            "replies": 12, "errors": 0, "total_tokens": 5120});
        let battery = |percent, plugged, charging| Battery { percent, heat: 24.6, plugged, charging };
        let cases = [
            ("ready", Some(long), battery(80, true, false)),
            ("writing", Some(writing), battery(45, true, true)),
            ("offline", None, battery(15, false, false)),
        ];
        for (name, status, battery) in cases {
            let up = status.is_some();
            let values = Values {
                status,
                battery,
                load: (0..super::super::system::Load::SECONDS as u64).map(|i| 20 + i * i * 7 % 61).collect(),
                clock_ghz: 2.84,
                cpu_heat: 45,
                free_gb: 1.5,
                up: 863999,
                online: up,
                wifi: up.then(|| "192.168.100.100".into()),
                tailscale: up.then(|| "100.100.100.100".into()),
            };
            let mut pixels = vec![0; WIDTH * (HEIGHT + 60)];
            draw(&mut pixels, WIDTH, (SHIFT, 30), &values);
            let lit = |(i, p): (usize, &u32)| (*p != 0).then_some((i % WIDTH, i / WIDTH));
            let lit: Vec<_> = pixels.iter().enumerate().filter_map(lit).collect();
            assert!(lit.iter().all(|(x, y)| (50..808).contains(x) && (30..30 + HEIGHT).contains(y)), "{name}");
            for (name, value, _) in rows(&values).into_iter().flatten() {
                assert!(name.len() + value.chars().count() <= 19, "{name} {value}");
            }
        }
    }
}
