//! HTTPS with an own name lookup. Android without its interface has no system lookup for a static program.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::{self, Error, ErrorKind};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::time::{Duration, Instant};
use ureq::Agent;
use ureq::config::Config;
use ureq::http::Uri;
use ureq::unversioned::resolver::{ResolvedSocketAddrs, Resolver};
use ureq::unversioned::transport::{DefaultConnector, NextTimeout};

const WAIT: Duration = Duration::from_secs(3);

/// `servers` are the name servers. The bot tries them in this order.
pub fn agent(servers: Vec<SocketAddr>) -> Agent {
    // The second call in one process returns an error, which has no effect.
    let _ = rustls_graviola::default_provider().install_default();
    let config = Config::builder().http_status_as_error(false).max_redirects(0).build();
    Agent::with_parts(config, DefaultConnector::default(), Names { servers })
}

#[derive(Debug)]
struct Names {
    servers: Vec<SocketAddr>,
}

impl Resolver for Names {
    fn resolve(&self, uri: &Uri, _: &Config, _: NextTimeout) -> Result<ResolvedSocketAddrs, ureq::Error> {
        let host = uri.host().ok_or(ureq::Error::HostNotFound)?;
        let port = uri.port_u16().unwrap_or(if uri.scheme_str() == Some("http") { 80 } else { 443 });
        let addresses = match host.parse::<IpAddr>() {
            Ok(address) => vec![address],
            Err(_) => lookup(&self.servers, host, WAIT)?.into_iter().map(IpAddr::V4).collect(),
        };
        let mut out = self.empty();
        for address in addresses.into_iter().take(8) {
            out.push(SocketAddr::new(address, port));
        }
        Ok(out)
    }
}

fn lookup(servers: &[SocketAddr], name: &str, wait: Duration) -> io::Result<Vec<Ipv4Addr>> {
    let mut last = Error::new(ErrorKind::NotFound, "no name server");
    for server in servers {
        match ask(*server, name, wait) {
            Ok(addresses) if !addresses.is_empty() => return Ok(addresses),
            Ok(_) => last = Error::new(ErrorKind::NotFound, format!("{name} has no address")),
            Err(e) => last = Error::new(e.kind(), format!("name lookup of {name}: {e}")),
        }
    }
    Err(last)
}

/// One DNS query for IPv4 addresses
fn ask(server: SocketAddr, name: &str, wait: Duration) -> io::Result<Vec<Ipv4Addr>> {
    let id = (RandomState::new().build_hasher().finish() as u16).to_be_bytes();
    let mut query = vec![id[0], id[1], 1, 0, 0, 1, 0, 0, 0, 0, 0, 0];
    for part in name.trim_end_matches('.').split('.') {
        if !(1..=63).contains(&part.len()) {
            return Err(Error::new(ErrorKind::InvalidInput, "the name is not correct"));
        }
        query.push(part.len() as u8);
        query.extend(part.as_bytes());
    }
    query.extend([0, 0, 1, 0, 1]);

    let socket = UdpSocket::bind("0.0.0.0:0")?;
    socket.connect(server)?;
    socket.send(&query)?;
    let end = Instant::now() + wait;
    let mut answer = [0; 1500];
    loop {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(ErrorKind::TimedOut.into());
        }
        socket.set_read_timeout(Some(left))?;
        let size = socket.recv(&mut answer)?;
        // A different ID or question is an answer to another query, or an attack.
        if size >= query.len() && answer[..2] == id && answer[12..query.len()] == query[12..] {
            return addresses(&answer[..size], query.len()).ok_or(ErrorKind::InvalidData.into());
        }
    }
}

/// `at` is the start of the first record. `None` if the answer is not correct.
fn addresses(answer: &[u8], mut at: usize) -> Option<Vec<Ipv4Addr>> {
    let count = u16::from_be_bytes([*answer.get(6)?, *answer.get(7)?]);
    let mut out = vec![];
    for _ in 0..count {
        while (1..0xc0).contains(answer.get(at)?) {
            at += answer[at] as usize + 1;
        }
        at += if answer[at] == 0 { 1 } else { 2 };
        let head = answer.get(at..at + 10)?;
        let size = u16::from_be_bytes([head[8], head[9]]) as usize;
        let data = answer.get(at + 10..at + 10 + size)?;
        if head[..4] == [0, 1, 0, 1] {
            out.push(<[u8; 4]>::try_from(data).ok()?.into());
        }
        at += 10 + size;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    const WAIT: Duration = Duration::from_millis(200);

    /// A name server that sends these packets for one query. The function gets the query.
    fn server(answers: impl Fn(&[u8]) -> Vec<Vec<u8>> + Send + 'static) -> SocketAddr {
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        let address = socket.local_addr().unwrap();
        thread::spawn(move || {
            let mut query = [0; 500];
            let (size, client) = socket.recv_from(&mut query).unwrap();
            for answer in answers(&query[..size]) {
                socket.send_to(&answer, client).unwrap();
            }
        });
        address
    }

    /// An alias record and an address record
    fn correct(query: &[u8], last: u8) -> Vec<u8> {
        let mut answer = query.to_vec();
        answer[2] = 0x81;
        answer[7] = 2;
        answer.extend([0xc0, 12, 0, 5, 0, 1, 0, 0, 0, 9, 0, 4, 1, b'x', 0xc0, 12]);
        answer.extend([1, b'x', 0xc0, 12, 0, 1, 0, 1, 0, 0, 0, 9, 0, 4, 10, 0, 0, last]);
        answer
    }

    #[test]
    fn finds_an_address_behind_an_alias() {
        let server = server(|q| vec![correct(q, 1)]);
        assert_eq!(lookup(&[server], "example.com", WAIT).unwrap(), [Ipv4Addr::new(10, 0, 0, 1)]);
    }

    #[test]
    fn ignores_an_answer_with_a_different_id() {
        let server = server(|q| {
            let mut wrong = correct(q, 66);
            wrong[0] ^= 1;
            vec![wrong, correct(q, 1)]
        });
        assert_eq!(lookup(&[server], "example.com", WAIT).unwrap(), [Ipv4Addr::new(10, 0, 0, 1)]);
    }

    #[test]
    fn an_incorrect_answer_gives_an_error() {
        for cut in 1..34 {
            let server = server(move |q| {
                let answer = correct(q, 1);
                vec![answer[..answer.len() - cut].to_vec()]
            });
            assert!(lookup(&[server], "example.com", WAIT).is_err(), "{cut} bytes less");
        }
    }

    #[test]
    fn uses_the_second_server_if_the_first_is_silent() {
        let servers = [server(|_| vec![]), server(|q| vec![correct(q, 2)])];
        assert_eq!(lookup(&servers, "example.com", WAIT).unwrap(), [Ipv4Addr::new(10, 0, 0, 2)]);
    }

    #[test]
    fn refuses_incorrect_names() {
        for name in ["", "a..b", &"a".repeat(64)] {
            assert_eq!(
                lookup(&[server(|q| vec![correct(q, 1)])], name, WAIT).unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
        }
    }
}
