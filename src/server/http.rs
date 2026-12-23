//! The part of HTTP 1.1 that the server needs. Each connection has one request.

use serde_json::{Value, json};
use std::io::{self, ErrorKind, Read, Write};
use std::net::{IpAddr, TcpStream};
use std::time::Duration;

const MAX_HEAD: usize = 32 << 10;
const MAX_BODY: usize = 8 << 20;

/// The reason that a request gets no normal answer.
pub(super) enum Failure {
    /// The client is gone, so nobody can read a message.
    Gone(io::Error),
    /// An HTTP status and a message for the client.
    Refused(u16, String),
}

impl From<io::Error> for Failure {
    fn from(e: io::Error) -> Failure {
        Failure::Gone(e)
    }
}

pub(super) struct Request {
    pub(super) method: String,
    pub(super) path: String,
    /// Names are in lower case.
    headers: Vec<(String, String)>,
    /// The start of the body, which can arrive with the headers.
    rest: Vec<u8>,
}

impl Request {
    pub(super) fn header(&self, name: &str) -> &str {
        self.headers.iter().find(|(n, _)| n == name).map_or("", |(_, v)| v)
    }
}

pub(super) fn read_head(stream: &mut TcpStream) -> Result<Request, Failure> {
    let mut bytes = vec![];
    let mut buffer = [0; 4096];
    let end = loop {
        if let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
            break end;
        }
        if bytes.len() > MAX_HEAD {
            return Err(Failure::Refused(431, "the headers are too long".into()));
        }
        match stream.read(&mut buffer)? {
            0 => return Err(Failure::Gone(ErrorKind::UnexpectedEof.into())),
            n => bytes.extend(&buffer[..n]),
        }
    };
    let head = String::from_utf8_lossy(&bytes[..end]).into_owned();
    let mut lines = head.split("\r\n");
    let first: Vec<&str> = lines.next().unwrap_or_default().split(' ').collect();
    let [method, target, _] = first[..] else {
        return Err(Failure::Refused(400, "this is not an HTTP request".into()));
    };
    Ok(Request {
        method: method.into(),
        path: target.split('?').next().unwrap_or_default().into(),
        headers: lines
            .filter_map(|l| l.split_once(':'))
            .map(|(n, v)| (n.to_ascii_lowercase(), v.trim().to_string()))
            .collect(),
        rest: bytes.split_off(end + 4),
    })
}

/// A web page can point its own name at this computer. Then the Host header has that name, and never an address.
pub(super) fn check_host(request: &Request) -> Result<(), Failure> {
    let host = request.header("host").to_ascii_lowercase();
    let name = host.rsplit_once(':').filter(|(_, port)| port.parse::<u16>().is_ok()).map_or(&*host, |(name, _)| name);
    if name == "localhost" || name.trim_matches(['[', ']']).parse::<IpAddr>().is_ok() {
        return Ok(());
    }
    Err(Failure::Refused(403, "use an IP address, or start the server with an API key".into()))
}

pub(super) fn read_body(stream: &mut TcpStream, request: &Request) -> Result<Vec<u8>, Failure> {
    // Browsers send other content types to any address without a check.
    if !request.header("content-type").to_ascii_lowercase().starts_with("application/json") {
        return Err(Failure::Refused(415, "the content type must be application/json".into()));
    }
    let Ok(length) = request.header("content-length").parse::<usize>() else {
        return Err(Failure::Refused(411, "the request must have a Content-Length header".into()));
    };
    if length > MAX_BODY {
        return Err(Failure::Refused(413, "the request is too large".into()));
    }
    if request.header("expect").eq_ignore_ascii_case("100-continue") {
        stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    let mut body = request.rest.clone();
    let received = body.len().min(length);
    body.resize(length, 0);
    stream.read_exact(&mut body[received..])?;
    Ok(body)
}

pub(super) fn check_client(stream: &TcpStream) -> io::Result<()> {
    stream.set_nonblocking(true)?;
    let result = stream.peek(&mut [0]);
    stream.set_nonblocking(false)?;
    match result {
        Ok(0) => Err(ErrorKind::BrokenPipe.into()),
        Err(e) if e.kind() != ErrorKind::WouldBlock => Err(e),
        _ => Ok(()),
    }
}

pub(super) fn start_stream(stream: &mut TcpStream) -> io::Result<()> {
    stream.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
    )
}

pub(super) fn send_event(stream: &mut TcpStream, event: &Value) -> io::Result<()> {
    stream.write_all(format!("data: {event}\n\n").as_bytes())
}

pub(super) fn error_json(status: u16, message: &str) -> Value {
    let kind = if status < 500 { "invalid_request_error" } else { "server_error" };
    json!({"error": {"message": message, "type": kind}})
}

pub(super) fn send_error(stream: &mut TcpStream, status: u16, message: &str) -> io::Result<()> {
    send(stream, status, "application/json", error_json(status, message).to_string().as_bytes())?;
    // The system removes the answer if the client still sends data when this side closes.
    stream.shutdown(std::net::Shutdown::Write)?;
    stream.set_read_timeout(Some(Duration::from_secs(1)))?;
    let _ = io::copy(&mut stream.take(MAX_BODY as u64), &mut io::sink());
    Ok(())
}

pub(super) fn send(stream: &mut TcpStream, status: u16, kind: &str, body: &[u8]) -> io::Result<()> {
    let reason = match status {
        200 => "OK",
        400..500 => "Request Error",
        _ => "Server Error",
    };
    let length = body.len();
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {kind}\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(&[head.as_bytes(), body].concat())
}
