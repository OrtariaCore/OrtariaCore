//! Another version of OrtariaCore in the place of this one.  Same trust as the installer: the sums are those of the release, read over
//! HTTPS.  The version of before stays beside until the new one has started a model.
use std::{
    fs, io,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

use serde::Serialize;

use crate::{App, VERSION, core::replace, engine, error::{Error, Kind, Result, unless_missing}, get, hw, install::{Event, Flow, Tell}, proc, stop::Stop};

const RELEASES: &str = "https://github.com/OrtariaCore/OrtariaCore/releases";
const ARCHIVE: &str = if cfg!(windows) { "ortaria-moteur-windows-nvidia-x64.zip" } else { "ortaria-moteur-linux-nvidia-x64.tar.gz" };

/// What is online.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Newer {
    pub current: String,
    pub latest: String,
    /// It comes after the one that is there.
    pub newer: bool,
    #[serde(skip)]
    tag: String,
}

/// "1.10.0" comes after "1.9.9"; what is not such a number comes before all.
fn rank(v: &str) -> Vec<u32> {
    v.split('-').next().unwrap_or_default().split('.').map(|n| n.parse().ok()).collect::<Option<_>>().unwrap_or_default()
}

/// Another address, for the tests.
fn releases() -> String {
    std::env::var("ORTARIACORE_RELEASES").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| RELEASES.into()).trim_end_matches('/').into()
}

fn ask(stop: &Stop, args: &[&str]) -> Result<String> {
    let mut c = get::curl()?;
    let a = proc::ask(c.args(["-sS", "--connect-timeout", "20", "--max-time", "60"]).args(args), stop, Duration::from_secs(70)).map_err(|e| if stop.stopped() { Error::cancelled() } else { e.into() })?;
    if a.ok { Ok(a.out) } else { Err(Error::new(Kind::Network, a.err.trim())) }
}

/// Deletes a folder; on Windows a program of it that runs stays, alone, and is deleted the next time.
fn sweep(d: &Path) {
    for e in fs::read_dir(d).into_iter().flatten().flatten() {
        if e.file_type().is_ok_and(|t| t.is_dir()) { sweep(&e.path()) } else { let _ = fs::remove_file(e.path()); }
    }
    let _ = fs::remove_dir(d);
}

/// Everything that is in a folder goes into another.  The program itself goes last: until then it can begin again.
fn pour(from: &Path, to: &Path) -> io::Result<()> {
    fs::create_dir_all(to)?;
    let mut l: Vec<PathBuf> = fs::read_dir(from)?.map(|e| e.map(|e| e.path())).collect::<io::Result<_>>()?;
    l.sort_by_key(|p| p.file_stem().is_some_and(|n| n == "ortariacore"));
    for p in l {
        if let Some(n) = p.file_name() {
            replace(&p, &to.join(n))?;
        }
    }
    Ok(())
}

impl App {
    fn beside(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    pub fn newest(&self, stop: &Stop) -> Result<Newer> {
        let to = ask(stop, &["-o", if cfg!(windows) { "NUL" } else { "/dev/null" }, "-w", "%{redirect_url}", &format!("{}/latest", releases())])?;
        let tag = to.trim().rsplit('/').next().unwrap_or_default().to_string();
        let latest = tag.strip_prefix("moteur-").unwrap_or_default().to_string();
        if rank(&latest).is_empty() || !tag.bytes().all(|b| b.is_ascii_alphanumeric() || b"-._".contains(&b)) {
            return Err(Error::new(Kind::Gone, format!("no version is given by {to:?}")));
        }
        Ok(Newer { current: VERSION.into(), newer: rank(&latest) > rank(VERSION), latest, tag })
    }

    /// Brings that version and puts it in the place of this one.  agreed: a model that runs may be stopped, and is started again.
    pub fn update(&self, stop: &Stop, to: &Newer, agreed: bool, tell: Tell) -> Result<()> {
        if !self.marked {
            return Err(Error::new(Kind::Unmarked, "this folder was not made by the installer"));
        }
        let _one = self.lock()?;
        self.mend()?;
        if self.running().is_some() && !agreed {
            return Err(Error::new(Kind::Running, "a model is running"));
        }
        let [new, before] = [".new", ".before"].map(|n| self.beside(n));
        fs::create_dir_all(&new)?;
        let at = format!("{}/download/{}", releases(), to.tag);
        let sums = ask(stop, &["-fL", &format!("{at}/SHA256SUMS")])?;
        let want = sums.lines().filter_map(|l| l.split_once(char::is_whitespace)).find(|(_, n)| n.trim().trim_start_matches('*') == ARCHIVE).map(|x| x.0.to_string());
        let want = want.filter(|s| crate::catalog::is_sum(s)).ok_or_else(|| Error::new(Kind::Archive, format!("no sum for {ARCHIVE}")))?;
        // One begun for another version is not gone on with.
        let file = new.join(format!("{}-{ARCHIVE}", &want[..16]));
        for e in fs::read_dir(&new)?.flatten().filter(|e| e.path() != file) {
            if e.path().is_dir() { sweep(&e.path()) } else { let _ = fs::remove_file(e.path()); }
        }
        let address = format!("{at}/{ARCHIVE}");
        let head = ask(stop, &["-fLI", &address])?;
        let bytes: i64 = head.lines().filter_map(|l| l.split_once(':')).filter(|(k, _)| k.eq_ignore_ascii_case("content-length")).filter_map(|(_, v)| v.trim().parse().ok()).next_back().unwrap_or(0);
        let (room, left) = (bytes.saturating_mul(5), hw::disk(&self.dir));
        if left >= 0 && left < room {
            return Err(Error::space(room, left)); // the archive, and what comes out of it
        }
        let f = Flow::new("download", bytes, tell);
        get::download(stop, &address, &file, bytes, &|done| f.at(done))?;
        tell(Event { done: bytes, total: bytes, ..Event::at("download") });
        tell(Event::at("check"));
        if get::sum(stop, &file, &|_| {})? != want {
            fs::remove_file(&file)?;
            return Err(Error::new(Kind::Sum, format!("{ARCHIVE}: wrong SHA-256")));
        }
        tell(Event::at("unpack"));
        let out = new.join("out");
        fs::create_dir(&out)?;
        unpack(stop, &file, &out)?;
        let fresh = [out.clone()].into_iter().chain(fs::read_dir(&out)?.flatten().map(|e| e.path())).find(|d| engine::program(d).is_ok() && d.join(engine::exe("ortariacore")).is_file());
        let fresh = fresh.ok_or_else(|| Error::new(Kind::Archive, "no engine in it"))?;
        tell(Event::at("try"));
        works(stop, &fresh, Some(&to.latest))?;

        // From here on nothing is stopped half way.
        tell(Event::at("replace"));
        let was = self.running();
        if was.is_some() {
            self.stop()?;
        }
        sweep(&before);
        crate::core::put(&self.beside("update.json"), &crate::pretty(&to))?; // until it is there whole: see mend
        let done = pour(&self.engine, &before).and_then(|_| pour(&fresh, &self.engine));
        let done = done.map_err(Error::from).and_then(|_| works(&Stop::new(), &self.engine, Some(&to.latest)));
        if let Err(e) = done {
            self.go_back()?;
            self.again(was.as_ref(), tell)?;
            return Err(e);
        }
        unless_missing(fs::remove_file(self.beside("update.json")))?;
        sweep(&new);
        // With the version of before when the new one does not start: see start_now.
        match self.again(was.as_ref(), tell) {
            Err(e) if e.waits().is_some() => tell(Event { line: self.explain(&e).title, ..Event::at("waits") }),
            r => r?,
        }
        if was.is_some() && works(&Stop::new(), &self.engine, Some(&to.latest)).is_err() {
            return Err(Error::new(Kind::Unlaid, "the new version did not start the model"));
        }
        tell(Event::at("ready"));
        Ok(())
    }

    /// Starts again the model that an update stopped.
    fn again(&self, r: Option<&engine::Run>, tell: Tell) -> Result<()> {
        let Some(v) = r.and_then(|r| self.catalog.variant(&r.variant)).cloned() else { return Ok(()) };
        tell(Event::at("start"));
        self.start_now(&Stop::new(), &v, true, None, &|l| tell(Event { line: l.into(), ..Event::at("start") })).map(drop)
    }

    /// The version of before is still beside: this one has not started a model yet.
    pub(crate) fn on_trial(&self) -> bool {
        self.marked && engine::program(&self.beside(".before")).is_ok()
    }

    pub(crate) fn adopt(&self) {
        sweep(&self.beside(".before"));
    }

    /// Gives its place back to the version of before.
    pub(crate) fn go_back(&self) -> Result<()> {
        let (before, bad) = (self.beside(".before"), self.beside(".new").join("bad"));
        sweep(&bad);
        fs::create_dir_all(&bad)?;
        // What had not been moved yet stays where it is.
        for e in fs::read_dir(&before)?.flatten() {
            let here = self.engine.join(e.file_name());
            if here.exists() {
                replace(&here, &bad.join(e.file_name()))?;
            }
            replace(&e.path(), &here)?;
        }
        unless_missing(fs::remove_file(self.beside("update.json")))?;
        sweep(&before);
        sweep(&self.beside(".new"));
        Ok(())
    }

    /// The computer went off while one version took the place of the other: the one of before comes back.
    pub fn mend(&self) -> Result<()> {
        if self.marked && self.beside("update.json").exists() {
            if self.beside(".before").exists() { self.go_back()? } else { fs::remove_file(self.beside("update.json"))? }
        }
        Ok(())
    }
}

/// The program and the engine of a folder begin here, and are of that version.
fn works(stop: &Stop, d: &Path, version: Option<&str>) -> Result<()> {
    let bad = |what: &str, says: String| Error::new(Kind::Archive, format!("{what} does not start: {}", says.trim()));
    let a = proc::ask(Command::new(d.join(engine::exe("ortariacore"))).arg("version"), stop, Duration::from_secs(60)).map_err(|e| bad("ortariacore", e.to_string()))?;
    if !a.ok || version.is_some_and(|v| a.out.trim() != format!("OrtariaCore {v}")) {
        return Err(bad("ortariacore", a.out + &a.err));
    }
    let mut c = Command::new(engine::program(d)?);
    engine::libraries(&mut c, d);
    let a = proc::ask(c.arg("--help"), stop, Duration::from_secs(60)).map_err(|e| bad("ds4-server", e.to_string()))?;
    if a.ok { Ok(()) } else { Err(bad("ds4-server", a.err)) }
}

/// Its sum is right: it is what was published.  tar is in Windows since 2018, and reads zip too.
fn unpack(stop: &Stop, file: &Path, to: &Path) -> Result<()> {
    let own = std::env::var_os("SystemRoot").map(|d| PathBuf::from(d).join("System32").join("tar.exe")).filter(|p| cfg!(windows) && p.is_file());
    let tar = own.or_else(|| proc::find(if cfg!(windows) { "tar.exe" } else { "tar" })).ok_or_else(|| Error::new(Kind::Archive, "tar is missing"))?;
    let a = proc::ask(Command::new(tar).arg("-xf").arg(file).arg("-C").arg(to), stop, Duration::from_secs(1800)).map_err(|e| if stop.stopped() { Error::cancelled() } else { e.into() })?;
    if a.ok { Ok(()) } else { Err(Error::new(Kind::Archive, a.err.trim())) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_of_the_versions() {
        for (a, b, yes) in [("1.2.3", "1.2.2", true), ("1.10.0", "1.9.9", true), ("1.2.2", "1.2.2", false), ("2", "1.9", true), ("x", "1.2.2", false)] {
            assert_eq!(rank(a) > rank(b), yes, "{a} {b}");
        }
    }
}
