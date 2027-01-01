//! Starts, watches and stops ds4-server through the launcher (os/launch.c, in this program), which holds all its settings.
use std::{
    ffi::OsString,
    fs, io,
    io::{Read, Seek, SeekFrom},
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

use chrono::{DateTime, FixedOffset, Local};
use serde::{Deserialize, Serialize};

use crate::{catalog::{Catalog, Variant}, error::{Error, Kind, Result}, get::Getter, http, hw::{Gpu, Pc}, native, proc, stop::Stop};

pub fn exe(name: &str) -> String {
    format!("{name}{}", std::env::consts::EXE_SUFFIX)
}

/// What the launcher would do on that computer.
#[derive(Debug, Default)]
pub struct Plan {
    pub ok: bool,
    /// Tokens; 0: the longest that fits, found when it starts.
    pub context: i64,
    /// vram, vram_total, ram, or "" for another reason.
    pub lack: String,
    /// MiB.
    pub need: i64,
    pub left: i64,
    /// MiB of experts that the card can keep, when the model shares them with the RAM.
    pub pool: i64,
    /// Those that it keeps when the RAM is not short, and what the engine then likes to have beside, in MiB: milestones, large requests.
    pub pool_first: i64,
    pub beside: i64,
    /// Buffers of the card are lent to experts: each one has a copy in RAM.
    pub lends: bool,
    pub said: String,
}

/// The words of the launcher for a computer: its variable ORTARIA_SIMULATE.
fn simulate(pc: &Pc, g: &Gpu, gib: i64) -> String {
    // Windows does not say what is free on a Radeon: suppose nine tenths, the launcher asks the driver when it starts for good.
    let free = if g.free_mib < 0 { g.total_mib * 9 / 10 } else { g.free_mib };
    let mut s = format!(
        "kind={} free={free} total={} ram={} cores={} avx2={} windows={}",
        g.vendor, g.total_mib, pc.ram_free_mib, pc.cores, pc.avx2 as i32, (pc.os == "windows") as i32
    );
    if g.vendor == "amd" {
        s += &format!(" gfx={}", g.gfx);
        if g.bus_mbs > 0 {
            s += &format!(" bus={}", g.bus_mbs);
        }
    }
    if gib >= 0 {
        s += &format!(" files={gib}");
    }
    s
}

const SETTINGS: [&str; 20] = [
    "MODEL", "MODELS", "CTX", "DRAFT", "VISION", "NAME", "HOST", "PORT", "KEEP", "BIN", "CARD", "VRAM_FREE_MIB", "RAM_FREE_MIB", "GLIMMER_SIZE", "ORTARIA_SIMULATE", "ORTARIA_ENGINE",
    "ORTARIA_FIT", "PROFILE", "CHUNK", "PRINT",
];

/// Our environment without the settings that would change the answers of the launcher.
fn clean(c: &mut Command) -> &mut Command {
    for (k, _) in std::env::vars_os() {
        if k.to_str().is_some_and(|k| SETTINGS.contains(&k.to_uppercase().as_str())) {
            c.env_remove(k);
        }
    }
    c.env("ORTARIA_FIT", "1")
}

/// Gives the plan of the launcher for a version, whether its files are there or not.
pub fn ask(stop: &Stop, launch: &Path, pc: &Pc, c: &Catalog, v: &Variant) -> Result<Plan> {
    let g = pc.card().ok_or_else(|| Error::other("no card"))?;
    let gib = c.files.get(&v.main).map_or(0, |f| f.bytes >> 30);
    let mut cmd = Command::new(launch);
    clean(&mut cmd).env("ORTARIA_SIMULATE", simulate(pc, g, gib)).envs(&v.env).args([native::LAUNCH, "--print", &v.model.launcher, &v.main, "8080"]);
    let a = proc::ask(&mut cmd, stop, Duration::from_secs(20)).map_err(|e| if stop.stopped() { Error::cancelled() } else { e.into() })?;
    let mut p = Plan { ok: a.ok, said: a.err.trim().to_string(), ..Plan::default() };
    let mut next = false;
    for l in a.out.lines() {
        match l.split_whitespace().collect::<Vec<_>>()[..] {
            [_, n] if next => {
                // "auto:N": N, or less if the memory has moved once the model is loaded.
                p.context = n.strip_prefix("auto:").unwrap_or(n).parse().unwrap_or(0);
                next = false;
            }
            ["arg", "-c"] => next = true,
            ["env", kv] => match kv.split_once('=') {
                // When the RAM is short the engine puts more of them on the card, up to the second figure.
                Some((k @ ("DS4_M5_POOL_MIB" | "DS4_M5_POOL_MAX_MIB"), n)) => {
                    let n = n.parse().unwrap_or(0);
                    p.pool = p.pool.max(n);
                    if k == "DS4_M5_POOL_MIB" {
                        p.pool_first = n;
                    }
                }
                Some(("DS4_M5_MILESTONES", n)) => p.beside += 27 * n.parse().unwrap_or(0),
                Some(("REQUEST_MB", n)) => p.beside += n.parse().unwrap_or(0),
                Some(("DS4_M5_LEND", n)) => p.lends = n != "0",
                _ => {}
            },
            ["need", what, need, left] => (p.lack, p.need, p.left) = (what.into(), need.parse().unwrap_or(0), left.parse().unwrap_or(0)),
            _ => {}
        }
    }
    Ok(p)
}

/// The server that was started, kept in run.json so that another ortaria finds it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Run {
    pub pid: u32,
    /// When the system says it started: a number used again is another program.
    pub born: i64,
    pub port: u16,
    #[serde(default)]
    pub variant: String,
    /// Of the model, for the API.
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub context: i64,
    pub started: DateTime<FixedOffset>,
    /// Before it took its part.
    #[serde(default)]
    pub card_free_mib: i64,
    #[serde(default)]
    pub ram_free_mib: i64,
    /// It reads images.
    #[serde(default)]
    pub sees: bool,
}

impl Run {
    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}/v1", self.port)
    }
}

/// The most that the engine keeps on the disk for each model.
const KEPT_MB: &str = "8192";

/// What is needed to start it.
pub struct Server {
    /// Folder of run.json.
    pub state: PathBuf,
    pub log: PathBuf,
    /// Folder of ds4-server.
    pub engine: PathBuf,
    /// Folder of what the engine keeps on the disk.
    pub keep: PathBuf,
    /// Another computer, for the tests.
    pub pretend: Option<Pc>,
    /// What is said to be free is all that it may take: the launcher does not look by itself.
    pub most: bool,
}

/// Its own libraries first.
pub fn libraries(c: &mut Command, engine: &Path) {
    let (name, own) = (if cfg!(windows) { "PATH" } else { "LD_LIBRARY_PATH" }, if cfg!(windows) { engine.to_path_buf() } else { engine.join("lib") });
    if own.exists() {
        let mut l: OsString = own.into();
        if let Some(old) = std::env::var_os(name).filter(|s| !s.is_empty()) {
            l.push(if cfg!(windows) { ";" } else { ":" });
            l.push(old);
        }
        c.env(name, l);
    }
}

/// ds4-server in the folder of an engine; an error when it is not one.
pub fn program(folder: &Path) -> Result<PathBuf> {
    let p = folder.join(exe("ds4-server"));
    if p.is_file() { Ok(p) } else { Err(Error::new(Kind::NoEngine, format!("no engine: {}", p.display()))) }
}

fn free_port(first: u16) -> Result<u16> {
    let last = first.saturating_add(49);
    for p in first..=last {
        if TcpListener::bind((Ipv4Addr::LOCALHOST, p)).is_ok() {
            // Someone may hold it on every address, which some systems let pass.
            if TcpStream::connect_timeout(&SocketAddr::from((Ipv4Addr::LOCALHOST, p)), Duration::from_millis(200)).is_err() {
                return Ok(p);
            }
        }
    }
    Err(Error::other(format!("no free port from {first} to {last}")))
}

/// A file that only the user reads.
pub fn write_private(p: &Path, b: &[u8]) -> io::Result<()> {
    let mut o = fs::OpenOptions::new();
    o.create(true).write(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    io::Write::write_all(&mut o.open(p)?, b)
}

pub fn make_private(p: &Path) -> io::Result<()> {
    let mut d = fs::DirBuilder::new();
    d.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut d, 0o700);
    d.create(p)
}

impl Server {
    fn file(&self) -> PathBuf {
        self.state.join("run.json")
    }

    /// The server that runs, if one does.
    pub fn running(&self) -> Option<Run> {
        let r: Run = serde_json::from_slice(&fs::read(self.file()).ok()?).ok()?;
        (r.pid > 0 && os::alive(r.pid, r.born)).then_some(r)
    }

    fn save(&self, r: &Run) -> Result<()> {
        Ok(write_private(&self.file(), &crate::pretty(r))?)
    }

    /// Keeps that this very program is about to become a server: see App::register.
    pub fn register(&self, variant: &str, port: u16, pc: &Pc, sees: bool) -> Result<()> {
        let pid = std::process::id();
        self.save(&Run {
            pid,
            born: os::born(pid),
            port,
            variant: variant.into(),
            name: String::new(),
            context: 0,
            started: Local::now().fixed_offset(),
            card_free_mib: pc.card().map_or(-1, |g| g.free_mib),
            ram_free_mib: pc.ram_free_mib,
            sees,
        })
    }

    /// Starts the server and waits until it answers.  tell gets the last line of its log.
    pub fn start(&self, stop: &Stop, pc: &Pc, v: &Variant, files: &Getter, port: u16, tell: &dyn Fn(&str)) -> Result<Run> {
        let sees = v.sees() && files.there(&v.vision);
        if let Some(r) = self.running() {
            if r.variant == v.id && r.sees == sees && models(stop, r.port).is_ok() {
                return Ok(r);
            }
            self.stop()?;
        }
        let bin = program(&self.engine)?;
        let port = free_port(port)?;
        let g = pc.card().ok_or_else(|| Error::other("no card"))?;
        let mut c = Command::new(native::exe());
        let main = files.path(&v.main);
        clean(&mut c).env("BIN", bin).env("ORTARIA_ENGINE", &self.engine).env("MODELS", main.parent().unwrap_or(&files.folder)).env("KEEP", &self.keep).env("CARD", &g.vendor).envs(&v.env);
        if !v.draft.is_empty() {
            c.env("DRAFT", files.path(&v.draft));
        }
        if sees {
            c.env("VISION", files.path(&v.vision));
        } else if v.later() {
            c.env("VISION", "off"); // a file that is not whole must not stop it
        }
        if !v.api_name.is_empty() {
            c.env("NAME", &v.api_name);
        }
        if let Some(p) = &self.pretend {
            c.env("ORTARIA_SIMULATE", simulate(p, g, -1));
        } else if g.vendor == "nvidia" {
            c.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID").env("CUDA_VISIBLE_DEVICES", g.index.to_string());
        } else if pc.os == "linux" {
            // The launcher does not look for a Radeon on Linux: it is told.
            c.env("VRAM_FREE_MIB", g.free_mib.to_string()).env("HIP_VISIBLE_DEVICES", g.index.to_string());
        }
        if self.most && self.pretend.is_none() {
            // The launcher takes this figure as it is: what it keeps for the screen of Windows is taken off here.
            if g.free_mib >= 0 {
                c.env("VRAM_FREE_MIB", (g.free_mib - if pc.os == "windows" { 512 } else { 0 }).max(0).to_string());
            }
            c.env("RAM_FREE_MIB", pc.ram_free_mib.to_string());
        }
        libraries(&mut c, &self.engine);

        if let Some(d) = self.log.parent() {
            make_private(d)?;
        }
        let old = self.log.with_added_extension("1");
        let _ = fs::remove_file(&old);
        let _ = fs::rename(&self.log, old);
        write_private(&self.log, b"")?;
        let log = fs::OpenOptions::new().append(true).open(&self.log)?;
        c.args([native::LAUNCH, &v.model.launcher]).arg(main).arg(port.to_string());
        c.current_dir(&self.engine).stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log);
        // Where the engine writes what it has read when it stops.  Glimmer has always had KEEP; the launcher knows KV_DIR for NemoChonk.
        c.env("KEEP_MB", KEPT_MB).env_remove("KV_DIR");
        let left = if self.pretend.is_some() { pc.disk_free_bytes } else { crate::hw::disk(&self.state) };
        if left > 20 << 30 {
            let d = self.keep.join(&v.model.launcher);
            match v.model.launcher.as_str() {
                "nemochonk" => drop(c.env("KV_DIR", &d).env("KV_MB", KEPT_MB)),
                "qwen4" => drop(c.arg("--").arg("--kv-disk-dir").arg(&d).args(["--kv-disk-space-mb", KEPT_MB])),
                _ => {}
            }
            if v.model.launcher != "glimmer" {
                make_private(&d)?;
            }
        }
        os::apart(&mut c);
        let mut child = c.spawn()?;
        let mut r = Run {
            pid: child.id(),
            born: os::born(child.id()),
            port,
            variant: v.id.clone(),
            name: String::new(),
            context: 0,
            started: Local::now().fixed_offset(),
            card_free_mib: g.free_mib,
            ram_free_mib: pc.ram_free_mib,
            sees,
        };
        if let Err(e) = self.save(&r) {
            os::kill(r.pid);
            let _ = child.wait();
            return Err(e);
        }
        // Someone must hear that it ended, else it stays as a ghost.
        let (say, ended) = std::sync::mpsc::channel();
        std::thread::spawn(move || say.send(child.wait().is_ok()));
        let give = |e: Error| {
            let _ = self.end(&r);
            Err(e)
        };
        let limit = Instant::now() + Duration::from_secs(20 * 60); // 35 GB from a hard disk
        loop {
            if !stop.sleep(Duration::from_millis(250)) {
                return give(Error::cancelled());
            }
            if ended.try_recv().is_ok() {
                let _ = fs::remove_file(self.file());
                if let Some(s) = short(&self.log) {
                    let said = last_words(&self.log);
                    return Err(Error::new(Kind::Ram { id: v.id.clone(), code: s.code, group: s.limit == "group", missing: s.missing_mib }, format!("the engine stopped while starting: {said}")));
                }
                return Err(Error::new(Kind::Stopped, format!("the engine stopped while starting: {}", last_words(&self.log))));
            }
            if Instant::now() > limit {
                return give(Error::new(Kind::Slow, "the engine does not answer"));
            }
            tell(tail(&self.log, 1).first().map_or("", String::as_str));
            if os::foreign(port) {
                continue; // another user took the port while the model was loading: the questions are not for them
            }
            if let Ok((name, context)) = models(stop, port) {
                (r.name, r.context) = (name, context);
                return match self.save(&r) {
                    Ok(()) => Ok(r),
                    Err(e) => {
                        let _ = self.end(&r);
                        Err(e)
                    }
                };
            }
        }
    }

    /// Ends the server and waits until its memory is given back.
    pub fn stop(&self) -> Result<()> {
        match self.running() {
            Some(r) => self.end(&r),
            None => {
                let _ = fs::remove_file(self.file());
                Ok(())
            }
        }
    }

    fn end(&self, r: &Run) -> Result<()> {
        let gone = |tenths: u32| {
            for _ in 0..tenths * 2 {
                if !os::alive(r.pid, r.born) {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            !os::alive(r.pid, r.born)
        };
        os::term(r.pid);
        if !gone(300) { // it writes the conversation: see resume
            os::kill(r.pid);
            if !gone(50) {
                return Err(Error::other(format!("program {} does not stop", r.pid)));
            }
        }
        let _ = fs::remove_file(self.file());
        Ok(())
    }
}

/// Asks the server for the name of its model and its context.
pub fn models(stop: &Stop, port: u16) -> Result<(String, i64)> {
    #[derive(Deserialize)]
    struct One {
        id: String,
        #[serde(default)]
        context_length: i64,
    }
    #[derive(Deserialize)]
    struct All {
        #[serde(default)]
        data: Vec<One>,
    }
    let mut a = http::local(stop, port, "/v1/models", None, Duration::from_secs(5))?;
    let b = a.all(1 << 20).map_err(http::lost)?;
    let m: All = serde_json::from_slice(&b)?;
    match m.data.into_iter().next() {
        Some(m) if a.status == 200 => Ok((m.id, m.context_length)),
        _ => Err(Error::other(format!("answer {}", a.status))),
    }
}

/// The last lines of a file.
pub fn tail(path: &Path, n: usize) -> Vec<String> {
    let mut b = Vec::new();
    if let Ok(mut f) = fs::File::open(path) {
        if f.metadata().is_ok_and(|m| m.len() > 256 << 10) {
            let _ = f.seek(SeekFrom::End(-(256 << 10)));
        }
        let _ = f.take(1 << 20).read_to_end(&mut b);
    }
    let all = String::from_utf8_lossy(&b).replace('\u{fffd}', "?");
    let l: Vec<&str> = all.split('\n').map(|l| l.trim_end_matches([' ', '\r', '\t'])).filter(|l| !l.is_empty()).collect();
    l[l.len().saturating_sub(n)..].iter().map(|s| s.to_string()).collect()
}

/// What the engine says when it gives up for want of RAM, from 1.2.1 on: one line, « ds4-error: » and JSON, before the sentence that
/// people read.  What is not known in it is passed over; the engines of before write no such line.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Short {
    /// ram_short, ram_pin_failed
    pub code: String,
    /// machine, group
    pub limit: String,
    pub missing_mib: i64,
}

/// The last one of the log that we know how to say.
pub fn short(log: &Path) -> Option<Short> {
    let l = tail(log, 400);
    let s: Short = serde_json::from_str(l.iter().rev().find_map(|l| l.strip_prefix("ds4-error: "))?).ok()?;
    ["ram_short", "ram_pin_failed"].contains(&&s.code[..]).then_some(s)
}

/// The engine started, but gave up the copies that make it fast: other programs took the RAM meanwhile.
pub fn slowed(log: &Path) -> bool {
    tail(log, 400).iter().any(|l| l.starts_with("ds4: RAM is short while loading"))
}

/// The line that most likely says why the server stopped.
pub fn last_words(path: &Path) -> String {
    let mut l = tail(path, 40);
    // The launcher of Windows has the last word, a number: what the engine said before is worth more.
    while l.len() > 1 && ["ortariacore : le serveur s'est arrêté", "ortariacore: the server stopped"].iter().any(|w| l[l.len() - 1].starts_with(w)) {
        l.pop();
    }
    const SIGNS: [&str; 12] = ["error", "needed", "missing", "refus", "cannot", "failed", "introuvable", "il en faut", "manque", "not enough", "ortariacore :", "ortariacore:"];
    let said = l.iter().rev().find(|s| {
        if s.starts_with("ds4-error: ") {
            return false; // for programs: see short
        }
        let s = s.to_lowercase();
        SIGNS.iter().any(|w| s.contains(w))
    });
    said.or(l.last()).cloned().unwrap_or_default()
}

#[cfg(unix)]
pub(crate) mod os {
    use std::{os::unix::process::CommandExt, process::Command};

    /// Lets the server live after us, out of reach of our Ctrl-C.
    pub fn apart(c: &mut Command) {
        unsafe {
            c.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
    }

    /// The whole group when it leads one: a server of ours does.  `run` in a script is in the group of the script, which is not ours.
    fn signal(pid: u32, n: i32) {
        let pid = pid as i32;
        unsafe { libc::kill(if libc::getpgid(pid) == pid { -pid } else { pid }, n) };
    }

    pub fn term(pid: u32) {
        signal(pid, libc::SIGTERM)
    }

    pub fn kill(pid: u32) {
        signal(pid, libc::SIGKILL)
    }

    /// The state of a program and when it started.
    fn stat(pid: u32) -> Option<(String, i64)> {
        let s = String::from_utf8_lossy(&std::fs::read(format!("/proc/{pid}/stat")).ok()?).into_owned();
        let w: Vec<&str> = s[s.rfind(')')? + 1..].split_whitespace().collect();
        Some((w.first()?.to_string(), w.get(19)?.parse().ok()?))
    }

    pub fn born(pid: u32) -> i64 {
        stat(pid).map_or(0, |s| s.1)
    }

    pub fn alive(pid: u32, since: i64) -> bool {
        stat(pid).is_some_and(|(s, born)| s != "Z" && s != "X" && born == since)
    }

    /// Says if another user listens on this port of the computer.
    pub fn foreign(port: u16) -> bool {
        let me = unsafe { libc::getuid() };
        let l = std::fs::read_to_string("/proc/net/tcp").unwrap_or_default();
        let mut who = l.lines().filter_map(|l| {
            let c: Vec<_> = l.split_whitespace().collect();
            (*c.get(3)? == "0A" && u16::from_str_radix(c[1].rsplit(':').next()?, 16) == Ok(port)).then(|| c.get(7)?.parse::<u32>().ok())?
        });
        who.any(|u| u != me)
    }
}

#[cfg(windows)]
pub(crate) mod os {
    use std::{mem::zeroed, os::windows::process::CommandExt, process::Command};
    use windows_sys::Win32::{
        Foundation::{CloseHandle, FILETIME, HANDLE, HANDLE_FLAG_INHERIT, INVALID_HANDLE_VALUE, SetHandleInformation, WAIT_TIMEOUT},
        System::{Console::{GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE}, Diagnostics::ToolHelp::*, Threading::*},
    };

    struct Handle(HANDLE);

    impl Drop for Handle {
        fn drop(&mut self) {
            unsafe { CloseHandle(self.0) };
        }
    }

    fn open(pid: u32, rights: u32) -> Option<Handle> {
        let h = unsafe { OpenProcess(rights, 0, pid) };
        (!h.is_null()).then_some(Handle(h))
    }

    /// No window, and out of reach of our Ctrl-C.  The launcher stays, and the server ends with it (a job object of os/launch.c).
    /// Windows would also give it our own output: who reads that one to its end would wait as long as the model runs.
    pub fn apart(c: &mut Command) {
        for n in [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
            unsafe { SetHandleInformation(GetStdHandle(n), HANDLE_FLAG_INHERIT, 0) };
        }
        c.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP);
    }

    /// The engine waits for an event of its name, and writes the conversation before it ends: the launcher then ends too.  One that has
    /// none yet has nothing to write.
    pub fn term(pid: u32) {
        let asked = below(pid).into_iter().filter(|&p| {
            let name: Vec<u16> = format!("Local\\ds4-stop-{p}\0").encode_utf16().collect();
            let h = unsafe { OpenEventW(EVENT_MODIFY_STATE, 0, name.as_ptr()) };
            (!h.is_null()).then(|| Handle(h)).is_some_and(|h| unsafe { SetEvent(h.0) } != 0)
        });
        if asked.count() == 0 {
            kill(pid)
        }
    }

    /// The programs that this one started.
    fn below(pid: u32) -> Vec<u32> {
        let mut l = Vec::new();
        unsafe {
            let all = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if all == INVALID_HANDLE_VALUE {
                return l;
            }
            let all = Handle(all);
            let mut e: PROCESSENTRY32W = zeroed();
            e.dwSize = size_of::<PROCESSENTRY32W>() as u32;
            let mut more = Process32FirstW(all.0, &mut e) != 0;
            while more {
                if e.th32ParentProcessID == pid {
                    l.push(e.th32ProcessID);
                }
                more = Process32NextW(all.0, &mut e) != 0;
            }
        }
        l
    }

    pub fn kill(pid: u32) {
        if let Some(h) = open(pid, PROCESS_TERMINATE) {
            unsafe { TerminateProcess(h.0, 1) };
        }
    }

    fn since(h: &Handle) -> i64 {
        unsafe {
            let (mut c, mut e, mut k, mut u): (FILETIME, FILETIME, FILETIME, FILETIME) = (zeroed(), zeroed(), zeroed(), zeroed());
            if GetProcessTimes(h.0, &mut c, &mut e, &mut k, &mut u) == 0 {
                return 0;
            }
            unix((c.dwHighDateTime as i64) << 32 | c.dwLowDateTime as i64)
        }
    }

    /// From 1601 by hundreds of nanoseconds, to 1970 by nanoseconds.  A process that is only being made has no date yet: 0.
    pub(super) fn unix(t: i64) -> i64 {
        (t - 116_444_736_000_000_000).max(0).saturating_mul(100)
    }

    pub fn born(pid: u32) -> i64 {
        open(pid, PROCESS_QUERY_LIMITED_INFORMATION).map_or(0, |h| since(&h))
    }

    pub fn alive(pid: u32, born: i64) -> bool {
        open(pid, PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE).is_some_and(|h| unsafe { WaitForSingleObject(h.0, 0) } == WAIT_TIMEOUT && since(&h) == born)
    }

    pub fn foreign(_: u16) -> bool {
        false // not looked at here
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn dates_of_windows() {
        assert_eq!([0, 116_444_736_000_000_001, i64::MAX].map(os::unix), [0, 100, i64::MAX]);
    }

    #[test]
    fn why_it_stopped() {
        let d = crate::tests::folder("words");
        let p = d.join("log");
        fs::write(&p, "a\nds4: Failed to open\nbye\nortariacore : le serveur s'est arrêté (3)\n").unwrap();
        assert_eq!(last_words(&p), "ds4: Failed to open");
        assert_eq!(tail(&p, 2).len(), 2);
        assert_eq!(last_words(&d.join("none")), "");
        // What 1.2.1 says when the RAM went: the JSON is for us, the sentence for people.
        let json = r#"ds4-error: {"code":"ram_short","model":"NemoChonk","stage":"loading","limit":"machine","needed_mib":22678,"available_mib":22369,"missing_mib":309,"later":[1]}"#;
        fs::write(&p, format!("one\n{json}\nds4: NemoChonk stops.  309 MiB missing.\n")).unwrap();
        assert_eq!(short(&p), Some(Short { code: "ram_short".into(), limit: "machine".into(), missing_mib: 309 }));
        assert_eq!(last_words(&p), "ds4: NemoChonk stops.  309 MiB missing.");
        fs::write(&p, format!("{json}\n")).unwrap();
        assert_eq!(last_words(&p), json, "alone, it is better than nothing");
        fs::write(&p, "ds4-error: {\"code\":\"of_later\"}\nds4: error: no\n").unwrap();
        assert_eq!((short(&p), last_words(&p)), (None, "ds4: error: no".to_string()));
        assert!(!slowed(&p));
        let _ = fs::remove_dir_all(d);
    }
}
