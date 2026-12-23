//! The values that the screen shows: the server, the network, and the sensors of the phone.

use serde_json::Value;
use std::collections::VecDeque;
use std::fs::read_to_string;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, UdpSocket};
use std::time::Duration;

/// The answer to `GET /status`. `None` means that the server does not answer.
pub(super) fn server_status(port: u16) -> Option<Value> {
    let limit = Duration::from_secs(3);
    let mut stream = TcpStream::connect_timeout(&SocketAddr::from(([127, 0, 0, 1], port)), limit).ok()?;
    stream.set_read_timeout(Some(limit)).ok()?;
    stream.write_all(b"GET /status HTTP/1.1\r\nHost: localhost\r\n\r\n").ok()?;
    let mut answer = String::new();
    stream.read_to_string(&mut answer).ok()?;
    serde_json::from_str(answer.split_once("\r\n\r\n")?.1).ok()
}

pub(super) fn internet() -> bool {
    let limit = Duration::from_secs(3);
    TcpStream::connect_timeout(&SocketAddr::from(([1, 1, 1, 1], 443)), limit).is_ok()
}

pub(super) fn address() -> Option<String> {
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("1.1.1.1:53").ok()?;
    Some(socket.local_addr().ok()?.ip().to_string())
}

pub(super) fn number(path: &str) -> Option<u64> {
    read_to_string(path).ok()?.split(['.', ' ', '\n']).next()?.parse().ok()
}

pub(super) fn free_memory() -> Option<u64> {
    let info = read_to_string("/proc/meminfo").ok()?;
    info.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.split_whitespace().next()?.parse().ok()
}

/// The charger drivers can report no input while the boot script limits the charge. So this reads the USB port.
pub(super) fn plugged_in() -> bool {
    let port = "/sys/class/typec/port0";
    let cable = std::path::Path::new(&format!("{port}-partner")).exists()
        && read_to_string(format!("{port}/power_role")).is_ok_and(|role| role.contains("[sink]"));
    cable || number("/sys/class/power_supply/wireless/online").unwrap_or(0) > 0
}

#[derive(Default)]
pub(super) struct Load {
    /// Busy time and total time of the processor at the last read.
    last: (u64, u64),
    /// Percent of each second.
    pub(super) history: VecDeque<u64>,
}

impl Load {
    pub(super) const SECONDS: usize = 107;

    /// Adds the time since the last call. `stat` is `/proc/stat`.
    pub(super) fn add(&mut self, stat: &str) {
        let times: Vec<u64> =
            stat.lines().next().unwrap_or("").split_whitespace().skip(1).filter_map(|n| n.parse().ok()).collect();
        let total: u64 = times.iter().sum();
        let busy = total - times.iter().skip(3).take(2).sum::<u64>();
        let (busy_part, part) = (busy.saturating_sub(self.last.0), total.saturating_sub(self.last.1));
        self.last = (busy, total);
        self.history.push_back(busy_part * 100 / part.max(1));
        if self.history.len() > Self::SECONDS {
            self.history.pop_front();
        }
    }
}

/// The hottest core in degrees Celsius.
pub(super) fn cpu_heat() -> Option<u64> {
    let zones = std::fs::read_dir("/sys/class/thermal").ok()?;
    let heat = |path: std::path::PathBuf| {
        let kind = read_to_string(path.join("type")).ok()?;
        (kind.starts_with("cpu-") && kind.trim().ends_with("-usr"))
            .then(|| number(path.join("temp").to_str()?))
            .flatten()
    };
    zones.flatten().filter_map(|zone| heat(zone.path())).max().map(|t| t / 1000)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_is_the_busy_part_between_two_reads() {
        let mut load = Load::default();
        load.add("cpu  100 0 100 700 100 0 0 0 0 0\ncpu0 1 1 1 1");
        load.add("cpu  130 0 120 740 110 0 0 0 0 0\n");
        assert_eq!(load.history.back(), Some(&50));
        for _ in 0..200 {
            load.add("cpu  130 0 120 740 110 0 0 0 0 0\n");
        }
        assert_eq!((load.history.len(), load.history.back()), (Load::SECONDS, Some(&0)));
    }
}
