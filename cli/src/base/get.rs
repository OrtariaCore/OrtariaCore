//! The files of the models.  They come through curl, which Windows has since 2018, into NAME.part beside their place: exactly as `get` of
//! 1.2.1 does, so that what one began the other ends.
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

use crate::{catalog::Catalog, error::{Error, Kind, Result}, proc, sha, stop::Stop};

pub struct Getter<'a> {
    pub(crate) catalog: &'a Catalog,
    pub folder: PathBuf,
}

fn length(p: &Path) -> i64 {
    fs::metadata(p).ok().filter(|m| m.is_file()).map_or(-1, |m| m.len() as i64)
}

pub fn part(p: &Path) -> PathBuf {
    p.with_added_extension("part")
}

impl Getter<'_> {
    /// Where a file is or goes: in the folder of its model, or right in the folder of the models when somebody put it there.
    pub fn path(&self, name: &str) -> PathBuf {
        let model = self.catalog.variants().find(|v| v.names().any(|n| n == name)).map_or("", |v| &v.model.launcher);
        let (own, flat) = (self.folder.join(model).join(name), self.folder.join(name));
        let whole = |p: &Path| self.catalog.files.get(name).is_some_and(|f| length(p) == f.bytes);
        if !whole(&own) && whole(&flat) { flat } else { own }
    }

    /// The bytes of a file that are here.
    pub fn have(&self, name: &str) -> i64 {
        let Some(f) = self.catalog.files.get(name) else { return 0 };
        let p = self.path(name);
        if length(&p) == f.bytes { f.bytes } else { length(&part(&p)).clamp(0, f.bytes) }
    }

    /// A file that has its name and its size was checked before it took them.
    pub fn there(&self, name: &str) -> bool {
        self.catalog.files.get(name).is_some_and(|f| length(&self.path(name)) == f.bytes)
    }

    /// Brings a file up to its last byte, in its .part: see check.
    pub fn bring(&self, stop: &Stop, name: &str, tell: &dyn Fn(i64)) -> Result<()> {
        let f = self.catalog.files.get(name).ok_or_else(|| Error::other(format!("{name:?} is not described")))?;
        let p = self.path(name);
        if let Some(d) = p.parent() {
            fs::create_dir_all(d)?;
        }
        // The same file under another name, from a version of before.
        if !part(&p).exists() && let Some(twin) = self.catalog.files.iter().find(|(n, o)| *n != name && o.sha256 == f.sha256 && self.there(n)).map(|x| self.path(x.0)) && fs::hard_link(twin, &p).is_ok() {
            return Ok(());
        }
        download(stop, &self.catalog.address(f), &part(&p), f.bytes, tell)
    }

    /// Reads the .part again, and gives the file its name when its sum is right.  A wrong one is deleted.
    pub fn check(&self, stop: &Stop, name: &str, tell: &dyn Fn(i64)) -> Result<()> {
        let f = self.catalog.files.get(name).ok_or_else(|| Error::other(format!("{name:?} is not described")))?;
        let p = self.path(name);
        if length(&p) == f.bytes {
            return Ok(());
        }
        let b = part(&p);
        if sum(stop, &b, tell)? != f.sha256 {
            fs::remove_file(&b)?;
            return Err(Error::new(Kind::Sum, format!("{name}: wrong SHA-256")));
        }
        Ok(crate::core::replace(&b, &p)?)
    }

    /// Deletes a file, and what was begun of it.  Gives the bytes.
    pub fn delete(&self, name: &str) -> Result<i64> {
        let (p, mut n) = (self.path(name), 0);
        for p in [part(&p), p] {
            n += length(&p).max(0);
            crate::error::unless_missing(fs::remove_file(&p))?;
        }
        Ok(n)
    }
}

/// SHA-256 of a file.
pub fn sum(stop: &Stop, p: &Path, tell: &dyn Fn(i64)) -> Result<String> {
    let (mut f, mut s, mut b, mut done) = (fs::File::open(p)?, sha::Sha::default(), vec![0; 4 << 20], 0);
    loop {
        let n = f.read(&mut b)?;
        if n == 0 {
            return Ok(sha::hex(&s.end()));
        }
        if stop.stopped() {
            return Err(Error::cancelled());
        }
        s.add(&b[..n]);
        done += n as i64;
        tell(done);
    }
}

pub(crate) fn curl() -> Result<Command> {
    let p = proc::find(if cfg!(windows) { "curl.exe" } else { "curl" }).ok_or_else(|| Error::new(Kind::NoCurl, "curl is missing"))?;
    Ok(Command::new(p))
}

/// Goes on with a file from where it is.  bytes: its size, 0 when it is not known.
pub(crate) fn download(stop: &Stop, url: &str, to: &Path, bytes: i64, tell: &dyn Fn(i64)) -> Result<()> {
    if bytes > 0 && length(to) > bytes {
        fs::remove_file(to)?;
    }
    for again in 0.. {
        let had = length(to);
        if bytes > 0 && had == bytes {
            return Ok(());
        }
        let mut c = curl()?;
        c.args(["-fL", "-sS", "--retry", "8", "--retry-delay", "3", "--connect-timeout", "30", "--speed-limit", "1000", "--speed-time", "60", "-C", "-", "-o"]).arg(to).arg(url);
        // Out of reach of our Ctrl-C: we end it ourselves, and say what stays.
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut c, 0);
        let mut p = proc::with_us(c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()))?;
        let mut err = p.stderr.take();
        let says = std::thread::spawn(move || {
            let mut s = String::new();
            let _ = err.as_mut().map(|e| e.read_to_string(&mut s));
            s
        });
        let code = loop {
            if let Some(s) = p.try_wait()? {
                break s.code().unwrap_or(-1);
            }
            tell(length(to).max(0));
            if !stop.sleep(Duration::from_millis(120)) {
                let _ = p.kill();
                let _ = p.wait();
                return Err(Error::cancelled());
            }
        };
        let (now, says) = (length(to), says.join().unwrap_or_default());
        tell(now.max(0));
        if if bytes > 0 { now == bytes } else { code == 0 } {
            return Ok(());
        }
        let says = says.lines().last().unwrap_or_default().trim().to_string();
        match code {
            0 => {
                fs::remove_file(to)?;
                return Err(Error::new(Kind::Gone, format!("the file online has {now} bytes instead of {bytes}")));
            }
            33 | 36 if had > 0 && again == 0 => fs::remove_file(to)?, // the server cannot go on from the middle
            _ if now > had && again < 20 => {}                        // cut, but it went further
            22 => return Err(Error::new(Kind::Gone, says)),
            23 => return Err(Error::new(Kind::Full, says)),
            _ => return Err(Error::new(Kind::Network, says)),
        }
    }
    unreachable!()
}

/// Measures the bytes a second over the last seconds, for the time left: never a guess before there is something to measure.
#[derive(Default)]
pub struct Rate(std::collections::VecDeque<(Instant, i64)>);

impl Rate {
    pub fn add(&mut self, now: Instant, n: i64) {
        if self.0.back().is_some_and(|x| now - x.0 < Duration::from_millis(200)) {
            return;
        }
        self.0.push_back((now, n));
        while self.0.len() > 2 && now - self.0[1].0 >= Duration::from_secs(12) {
            self.0.pop_front();
        }
    }

    /// 0 while less than two seconds were seen.
    pub fn per_second(&self) -> f64 {
        match (self.0.front(), self.0.back()) {
            (Some(a), Some(b)) if (b.0 - a.0).as_secs_f64() >= 2.0 => (b.1 - a.1) as f64 / (b.0 - a.0).as_secs_f64(),
            _ => 0.0,
        }
    }
}
