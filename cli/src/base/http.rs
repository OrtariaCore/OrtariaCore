//! Asks our own server, on this computer, and nothing else: no name to look for, no TLS.  What comes from elsewhere goes through curl.
use std::{
    io::{self, BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, SocketAddr, TcpStream},
    time::{Duration, Instant},
};

use crate::{error::{Error, Kind, Result}, stop::Stop};

/// The body of an answer, as it comes.
pub struct Answer {
    pub status: u16,
    from: BufReader<Wire>,
    /// What is left of the body or of this piece of it; None: until the end.
    left: Option<u64>,
    chunked: bool,
    over: bool,
}

/// A socket that hears our order to stop.
struct Wire {
    s: TcpStream,
    stop: Stop,
    silence: Duration,
}

impl Read for Wire {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        let end = Instant::now() + self.silence;
        loop {
            match self.s.read(b) {
                Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted) => {
                    if self.stop.stopped() {
                        return Err(Error::cancelled().into());
                    }
                    if Instant::now() > end {
                        return Err(io::ErrorKind::TimedOut.into());
                    }
                }
                r => return r,
            }
        }
    }
}

pub fn lost(e: io::Error) -> Error {
    match Error::from(e) {
        e if e.is(Kind::Cancelled) => e,
        e => Error::new(Kind::Server, format!("the server does not answer: {}", e.text)),
    }
}

/// body: None to read, a JSON text to send.
pub fn local(stop: &Stop, port: u16, path: &str, body: Option<&[u8]>, silence: Duration) -> Result<Answer> {
    let go = || -> io::Result<Answer> {
        let mut s = TcpStream::connect_timeout(&SocketAddr::from((Ipv4Addr::LOCALHOST, port)), Duration::from_secs(2))?;
        s.set_read_timeout(Some(Duration::from_millis(100)))?;
        s.set_nodelay(true)?;
        let what = match body {
            Some(b) => format!("POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", b.len()),
            None => format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"),
        };
        s.write_all(what.as_bytes())?;
        s.write_all(body.unwrap_or_default())?;
        let mut from = BufReader::new(Wire { s, stop: stop.clone(), silence });
        let bad = || io::Error::other("not an answer of a server");
        let mut line = String::new();
        from.read_line(&mut line)?;
        let status = line.split(' ').nth(1).and_then(|n| n.parse().ok()).ok_or_else(bad)?;
        let (mut left, mut chunked) = (None, false);
        for n in 0.. {
            line.clear();
            if n > 200 || from.read_line(&mut line)? == 0 {
                return Err(bad());
            }
            let Some((k, v)) = line.trim_end().split_once(':') else { break };
            match k.to_ascii_lowercase().as_str() {
                "content-length" => left = v.trim().parse().ok(),
                "transfer-encoding" => chunked = v.to_ascii_lowercase().contains("chunked"),
                _ => {}
            }
        }
        if chunked {
            left = Some(0);
        }
        Ok(Answer { status, from, left, chunked, over: false })
    };
    go().map_err(lost)
}

impl Answer {
    pub fn all(&mut self, most: u64) -> io::Result<Vec<u8>> {
        let mut b = Vec::new();
        self.take(most).read_to_end(&mut b)?;
        Ok(b)
    }
}

impl Read for Answer {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        if self.over || b.is_empty() {
            return Ok(0);
        }
        if self.chunked && self.left == Some(0) {
            let mut line = String::new();
            self.from.read_line(&mut line)?;
            if line.trim().is_empty() {
                line.clear();
                self.from.read_line(&mut line)?; // the end of the piece before
            }
            let n = u64::from_str_radix(line.split(';').next().unwrap_or_default().trim(), 16).map_err(|_| io::Error::other("a piece without its size"))?;
            self.left = Some(n);
            if n == 0 {
                self.over = true;
                return Ok(0);
            }
        }
        let most = self.left.map_or(b.len(), |n| b.len().min(n as usize));
        if most == 0 {
            self.over = true;
            return Ok(0);
        }
        let n = self.from.read(&mut b[..most])?;
        if n == 0 {
            self.over = true;
            return if self.left.is_some() { Err(io::ErrorKind::UnexpectedEof.into()) } else { Ok(0) };
        }
        self.left = self.left.map(|l| l - n as u64);
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_forms_of_a_body() {
        for (says, want) in [
            ("HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nabcdeXX", "abcde"),
            ("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2;x=1\r\nde\r\n0\r\n\r\n", "abcde"),
            ("HTTP/1.0 404 No\r\n\r\nabcde", "abcde"),
        ] {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let port = l.local_addr().unwrap().port();
            let t = std::thread::spawn(move || {
                let (mut s, _) = l.accept().unwrap();
                let _ = s.read(&mut [0; 4096]);
                s.write_all(says.as_bytes()).unwrap();
            });
            let mut a = local(&Stop::new(), port, "/", None, Duration::from_secs(5)).unwrap();
            assert_eq!(a.all(1000).unwrap(), want.as_bytes(), "{says}");
            assert_eq!(a.status == 200, says.contains("200"));
            t.join().unwrap();
        }
    }
}
