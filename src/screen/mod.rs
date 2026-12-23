//! Shows the state of the server on the outer screen.

mod display;
mod font;
mod page;
mod system;

use display::Display;
use page::{Battery, HEIGHT, SHIFT, Values};
use std::fs::read_to_string;
use std::io;
use std::thread::sleep;
use std::time::Duration;
use system::{Load, address, cpu_heat, free_memory, internet, number, plugged_in, server_status};

/// Runs until an error. Android must not use the screen.
pub fn run(port: u16) -> io::Result<()> {
    let mut display = Display::open()?;
    let (mut values, mut load) = (Values::default(), Load::default());
    for second in 0usize.. {
        if second % 2 == 0 {
            values.status = server_status(port);
        }
        if second % 30 == 0 {
            values.online = internet();
        }
        load.add(&read_to_string("/proc/stat").unwrap_or_default());
        values.load = load.history.clone();
        values.clock_ghz = number("/sys/devices/system/cpu/cpufreq/policy7/scaling_cur_freq").unwrap_or(0) as f64 / 1e6;
        values.cpu_heat = cpu_heat().unwrap_or(0);
        values.battery = Battery {
            percent: number("/sys/class/power_supply/battery/capacity").unwrap_or(0),
            heat: number("/sys/class/power_supply/battery/temp").unwrap_or(0) as f64 / 10.0,
            plugged: plugged_in(),
            charging: read_to_string("/sys/class/power_supply/battery/status").is_ok_and(|s| s.trim() == "Charging"),
        };
        values.free_gb = free_memory().unwrap_or(0) as f64 / 1e6;
        values.up = number("/proc/uptime").unwrap_or(0);
        values.wifi = address();
        // The boot script writes this file while Tailscale is connected.
        values.tailscale = read_to_string("tailscale.ip").ok().map(|ip| ip.trim().into());
        // The page moves each minute, because an OLED screen keeps a picture that does not move.
        let minute = second / 60;
        let top = 60 + minute * 97 % (2268 - HEIGHT - 120);
        display.show(|pixels, stride| page::draw(pixels, stride, (minute * 7 % SHIFT, top), &values))?;
        sleep(Duration::from_secs(1));
    }
    Ok(())
}
