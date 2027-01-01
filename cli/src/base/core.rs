//! One computer, one installation, one server: what the commands and the screens have in common.
use std::{
    collections::BTreeMap,
    fs, io,
    ops::Deref,
    path::{Component, Path, PathBuf},
    sync::{Arc, Mutex, RwLock},
    time::Duration,
};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{advise::{self, Advice}, catalog::{Catalog, Variant}, engine::{self, Run}, error::{Error, Kind, Result}, get::Getter, hw::{self, Pc, Probe}, i18n::{self, Lang}, memory::Closed, native, or_default, stop::{Stop, lock}};

pub use crate::text::home;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

fn no(b: &bool) -> bool {
    !b
}

fn zero(n: &u16) -> bool {
    *n == 0
}

/// What the user chose, in config.json.  There is no other file of settings: the application reads and writes this one, by the command
/// `config`.  What is not known here is kept as it is.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// The model in use.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub model: String,
    /// "": models, in our folder.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub models_dir: String,
    /// 0: 8080.
    #[serde(skip_serializing_if = "zero")]
    pub port: u16,
    /// fr, en; "": the one of the system.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub lang: String,
    /// light, dark; "": the one of the terminal.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub theme: String,
    /// No movement.
    #[serde(skip_serializing_if = "no")]
    pub calm: bool,
    /// Closed before a model starts, when the memory does not suffice: the user said so for each of them.
    #[serde(skip_serializing_if = "Vec::is_empty", deserialize_with = "or_default")]
    pub close_before: Vec<Closed>,
    /// The performance mode is on: see perf.
    #[serde(skip_serializing_if = "no")]
    pub perf: bool,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// The settings that `config` reads and writes, in order.
pub const SETTINGS: [&str; 7] = ["model", "models_dir", "port", "lang", "theme", "calm", "close_before"];

const FIRST_PORT: u16 = 8080;

/// What App::ram_said says.
static RAM_SAID: Mutex<String> = Mutex::new(String::new());

pub struct Shared {
    /// The installation: its mark, the settings, the models.
    pub dir: PathBuf,
    /// The engine, and this program.
    pub engine: PathBuf,
    /// Put there by the installer: it can be updated and uninstalled.
    pub marked: bool,
    pub catalog: Catalog,
    pub(crate) config: RwLock<Config>,
    lang: RwLock<Lang>,
}

/// Cheap to copy: every copy is the same one.
#[derive(Clone)]
pub struct App(Arc<Shared>);

impl Deref for App {
    type Target = Shared;
    fn deref(&self) -> &Shared {
        &self.0
    }
}

/// Says that a folder was made by the installer.
pub const MARK: &str = ".ortariacore";

/// A path without its « . » and « .. ».
fn clean(p: &Path) -> PathBuf {
    let mut o = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir if matches!(o.components().next_back(), Some(Component::Normal(_))) => drop(o.pop()),
            Component::ParentDir if o.has_root() => {}
            c => o.push(c),
        }
    }
    o
}

pub fn absolute(p: impl AsRef<Path>) -> io::Result<PathBuf> {
    std::path::absolute(p).map(|p| clean(&p))
}

fn env(n: &str) -> Option<String> {
    std::env::var(n).ok().filter(|v| !v.is_empty())
}

/// Does it again for a second when Windows refuses because another program holds the file: that lasts an instant.
fn insist<T>(mut f: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    let mut n = 0;
    loop {
        match f() {
            Err(e) if cfg!(windows) && e.kind() != io::ErrorKind::NotFound && n < 50 => n += 1,
            r => return r,
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Puts a file in the place of another, which may be read at this instant.
pub(crate) fn replace(from: &Path, to: &Path) -> io::Result<()> {
    insist(|| fs::rename(from, to))
}

/// Reads a file that may be replaced at this instant.
pub(crate) fn read(p: &Path) -> io::Result<Vec<u8>> {
    insist(|| fs::read(p))
}

/// Writes beside, and takes the place only when all is on the disk: a power cut leaves the old file or the new one.
pub(crate) fn put(p: &Path, b: &[u8]) -> io::Result<()> {
    let new = p.with_added_extension(format!("{}.new", crate::random(5)));
    let mut o = fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600); // read by the user alone
    let done = o.open(&new).and_then(|mut f| {
        io::Write::write_all(&mut f, b)?;
        f.sync_all()?;
        drop(f);
        replace(&new, p)
    });
    if done.is_err() {
        let _ = fs::remove_file(&new);
    }
    done
}

/// The changes of the settings, one after the other.
static CHANGES: Mutex<()> = Mutex::new(());

impl App {
    /// The same places as os/ortariacore.c: the engine is beside this program, or in ORTARIA_ENGINE; the installation is the folder above
    /// when the mark is there.
    pub fn open() -> Result<App> {
        let engine = match env("ORTARIA_ENGINE") {
            Some(d) => absolute(d)?,
            None => native::exe().parent().map(Path::to_path_buf).unwrap_or_default(),
        };
        let above = engine.parent().filter(|d| d.join(MARK).exists()).map(Path::to_path_buf);
        App::open_in(above.clone().unwrap_or_else(|| engine.clone()), engine, above.is_some())
    }

    pub(crate) fn open_in(dir: PathBuf, engine: PathBuf, marked: bool) -> Result<App> {
        let c: Config = match read(&dir.join("config.json")) {
            Ok(b) => serde_json::from_slice(&b).map_err(|e| Error::from(e).at(dir.join("config.json").display()))?,
            Err(e) if e.kind() == io::ErrorKind::NotFound => Config::default(),
            Err(e) => return Err(e.into()),
        };
        let catalog = Catalog::load(&engine)?;
        Ok(App(Arc::new(Shared { dir, engine, marked, catalog, lang: RwLock::new(i18n::pick(&c.lang)), config: RwLock::new(c) })))
    }

    pub fn config(&self) -> Config {
        self.config.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn lang(&self) -> Lang {
        *self.lang.read().unwrap_or_else(|e| e.into_inner())
    }

    pub fn t(&self, key: &str, args: &[&dyn std::fmt::Display]) -> String {
        i18n::t(self.lang(), key, args)
    }

    /// Changes config.json as it is now on the disk: another command may have written in it since we opened.
    pub fn change(&self, f: impl Fn(&mut Config)) -> Result<()> {
        let _one = lock(&CHANGES);
        let p = self.dir.join("config.json");
        let mut now: Config = match read(&p) {
            Ok(b) => serde_json::from_slice(&b)?,
            Err(e) if e.kind() == io::ErrorKind::NotFound => Config::default(),
            Err(e) => return Err(e.into()),
        };
        f(&mut now);
        let mut b = crate::pretty(&now);
        b.push(b'\n');
        put(&p, &b)?;
        *self.lang.write().unwrap_or_else(|e| e.into_inner()) = i18n::pick(&now.lang);
        *self.config.write().unwrap_or_else(|e| e.into_inner()) = now;
        Ok(())
    }

    /// Writes a setting from the words of a command; "": as when nothing was chosen.
    pub fn set(&self, name: &str, value: &str) -> Result<()> {
        let bad = || Error::new(Kind::Setting, format!("{name} {value}"));
        let yes = || match value {
            "true" | "on" | "1" => Ok(true),
            "false" | "off" | "0" | "" => Ok(false),
            _ => Err(bad()),
        };
        match name {
            "model" => {
                let id = if value.is_empty() { String::new() } else { self.catalog.variant(value).ok_or_else(bad)?.id.clone() };
                self.change(|c| c.model = id.clone())
            }
            "models_dir" => {
                let d = if value.is_empty() { String::new() } else { absolute(value)?.to_string_lossy().into_owned() };
                if !d.is_empty() {
                    fs::create_dir_all(&d)?;
                }
                self.change(|c| c.models_dir = d.clone())
            }
            "port" => {
                let n = if value.is_empty() { 0 } else { value.parse().ok().filter(|n| (1024..=65000).contains(n)).ok_or_else(bad)? };
                self.change(|c| c.port = n)
            }
            "lang" if ["", "fr", "en"].contains(&value) => self.change(|c| c.lang = value.into()),
            "theme" if ["", "light", "dark"].contains(&value) => self.change(|c| c.theme = value.into()),
            "calm" => {
                let on = yes()?;
                self.change(|c| c.calm = on)
            }
            "close_before" if value.is_empty() => self.change(|c| c.close_before.clear()),
            _ => Err(bad()),
        }
    }

    pub fn models_dir(&self) -> PathBuf {
        match env("MODELS") {
            Some(d) => absolute(&d).unwrap_or_else(|_| d.into()),
            None => match self.config().models_dir {
                d if d.is_empty() => self.dir.join("models"),
                d => d.into(),
            },
        }
    }

    pub fn getter(&self) -> Getter<'_> {
        Getter { catalog: &self.catalog, folder: self.models_dir() }
    }

    pub fn log_file(&self) -> PathBuf {
        self.dir.join("logs").join("engine.log")
    }

    pub(crate) fn launcher(&self) -> Result<PathBuf> {
        Ok(native::exe())
    }

    pub fn look(&self, stop: &Stop) -> Pc {
        self.look_and(stop, &|_, _| {})
    }

    /// Describes the computer.  While our server runs, the memory it took counts as free: it gives it back when the model changes.
    pub fn look_and(&self, stop: &Stop, tell: &(dyn Fn(Probe, &Pc) + Sync)) -> Pc {
        let run = self.running();
        let credit = |pc: &mut Pc| {
            self.pretend_open(pc);
            if let Some(r) = run.as_ref().filter(|_| !pc.pretend) {
                if let Some(g) = pc.card_mut() {
                    g.free_mib = g.free_mib.max(r.card_free_mib);
                }
                pc.ram_free_mib = pc.ram_free_mib.max(r.ram_free_mib);
            }
        };
        let mut pc = hw::look(stop, &self.models_dir(), &|p, pc| {
            let mut pc = pc.clone();
            credit(&mut pc);
            tell(p, &pc);
        });
        credit(&mut pc);
        pc
    }

    pub fn advise(&self, stop: &Stop, pc: Pc) -> Result<Advice> {
        let g = self.getter();
        advise::advise(stop, &self.catalog, &self.launcher()?, self.lang(), pc, &|n| g.have(n), &|_| false)
    }

    fn server(&self) -> engine::Server {
        engine::Server { state: self.dir.clone(), log: self.log_file(), engine: self.engine.clone(), keep: self.dir.join("conversations"), pretend: None, most: false }
    }

    pub fn running(&self) -> Option<Run> {
        self.server().running()
    }

    /// `run` gives its place to the engine: what `status` and `stop` must know of it.  Nothing when another server is known already.
    pub fn register(&self, model: &str, version: &str, port: &str) {
        let id = match (model, version) {
            ("qwen4", "-") => "qwen4".to_string(),
            ("nemochonk", "normal") => "nemochonk-s".into(),
            ("nemochonk", "compact") => "nemochonk-xxs".into(),
            ("glimmer", v) if !v.is_empty() => format!("glimmer-{v}"),
            _ => String::new(),
        };
        if self.running().is_some() {
            return;
        }
        let pc = hw::look(&Stop::new(), &self.models_dir(), &|_, _| {});
        let v = self.catalog.variant(&id);
        let _ = self.server().register(v.map_or("", |v| &v.id), port.parse().unwrap_or(FIRST_PORT), &pc, v.is_some_and(|v| self.sees(v)));
    }

    /// Every file without which a version does not start is there.
    pub fn installed(&self, v: &Variant) -> bool {
        let g = self.getter();
        v.state == "ready" && v.needed().all(|n| g.there(n))
    }

    /// It is installed, and its images too.
    pub fn whole(&self, v: &Variant) -> bool {
        let g = self.getter();
        v.state == "ready" && v.names().all(|n| g.there(n))
    }

    /// Says if a version reads images now, or will once installed.
    pub fn sees(&self, v: &Variant) -> bool {
        v.sees() && (!v.later() || !self.installed(v) || self.getter().there(&v.vision))
    }

    pub fn bytes(&self, v: &Variant) -> i64 {
        self.catalog.bytes(v)
    }

    pub fn all_installed(&self) -> Vec<Arc<Variant>> {
        self.catalog.variants().filter(|v| self.installed(v)).cloned().collect()
    }

    /// The version in use: the one that was chosen, else the only model that is there, as 1.2.1 may have left it.
    pub fn current(&self) -> Option<Arc<Variant>> {
        let chosen = self.catalog.variant(&self.config().model).filter(|v| self.installed(v)).cloned();
        chosen.or_else(|| match &self.all_installed()[..] {
            [v] => Some(v.clone()),
            _ => None,
        })
    }

    /// What somebody calls a version: its id, or as `get` of 1.2.1 says it: "qwen4", "nemochonk compact", "glimmer 16".  Err: the id of
    /// a model that has several.
    pub fn named(&self, l: &[String]) -> Option<Arc<Variant>> {
        let id = match l.iter().map(|s| s.to_lowercase()).collect::<Vec<_>>() {
            l if l.len() == 1 => l[0].clone(),
            l if l.len() == 2 => match (&l[0][..], &l[1][..]) {
                ("nemochonk", "normal") => "nemochonk-s".into(),
                ("nemochonk", "compact") => "nemochonk-xxs".into(),
                (a, b) => format!("{a}-{b}"),
            },
            _ => return None,
        };
        self.catalog.variant(&id).cloned()
    }

    pub fn port(&self) -> u16 {
        match self.config().port {
            0 => FIRST_PORT,
            p => p,
        }
    }

    /// Starts the version in use, or another one that is installed.  When other programs hold the memory that it needs, the error is
    /// Kind::Memory; anyway: lack of RAM alone does not stop it.
    pub fn start(&self, stop: &Stop, v: Option<Arc<Variant>>, anyway: bool, tell: &dyn Fn(&str)) -> Result<Run> {
        self.start_within(stop, v, anyway, None, tell)
    }

    /// most: it takes no more than that much free on the card and in RAM, in MiB, even when more is.
    pub(crate) fn start_within(&self, stop: &Stop, v: Option<Arc<Variant>>, anyway: bool, most: Option<(i64, i64)>, tell: &dyn Fn(&str)) -> Result<Run> {
        let v = v.or_else(|| self.current()).filter(|v| self.installed(v)).ok_or_else(|| Error::new(Kind::NotInstalled, "not installed"))?;
        loop {
            match self.lock() {
                Ok(_one) => return self.start_now(stop, &v, anyway, most, tell),
                Err(e) => {
                    let Some(r) = self.running().filter(|r| e.is(Kind::Busy) && r.variant == v.id) else { return Err(e) };
                    // Another one of us is starting it: wait for it.
                    if engine::models(stop, r.port).is_ok()
                        && let Some(r) = self.running() {
                            return Ok(r);
                        }
                    if !stop.sleep(Duration::from_millis(300)) {
                        return Err(Error::cancelled());
                    }
                }
            }
        }
    }

    pub(crate) fn start_now(&self, stop: &Stop, v: &Variant, anyway: bool, most: Option<(i64, i64)>, tell: &dyn Fn(&str)) -> Result<Run> {
        let mut s = self.server();
        engine::program(&self.engine)?;
        let pc = self.look(stop);
        if stop.stopped() {
            return Err(Error::cancelled());
        }
        if !pc.problem.is_empty() {
            return Err(Error::problem(&pc.problem));
        }
        // One that runs already has its memory.
        let mut pc = if self.running().is_some_and(|r| r.variant == v.id) {
            pc
        } else {
            let pc = self.make_room(stop, pc, v, anyway)?;
            // The gauge is made again with what is free at this instant.
            self.ram_says(String::new());
            if let Ok(n) = advise::needs(stop, &self.catalog, &self.launcher()?, &pc, v) {
                if v.experts_mib > 0 && (n.tight() || n.ram_lacks()) {
                    let l = self.lang();
                    self.ram_says(self.t("ram_tight", &[&v.title(l), &i18n::memory(l, n.ram_free), &i18n::memory(l, n.ram_ease)]));
                }
                let g = self.gauge_of(&pc, n, if n.lacks() { crate::gauge::FREES } else { crate::gauge::FITS });
                tell(&self.t("gauge_now", &[&g.says, &g.card.need_text, &g.card.free_text, &g.ram.need_text, &g.ram.free_text]));
            }
            pc
        };
        if let Some((card, ram)) = most {
            if let Some(g) = pc.card_mut().filter(|g| g.free_mib >= 0) {
                g.free_mib = g.free_mib.min(card);
            }
            pc.ram_free_mib = pc.ram_free_mib.min(ram);
            s.most = true;
        }
        if pc.pretend {
            s.pretend = Some(pc.clone());
        }
        let g = self.getter();
        let go = || s.start(stop, &pc, v, &g, self.port(), tell);
        let done = go();
        // Loaded, what was said before is over; the engine may have given up what makes it fast.
        self.ram_says(if done.is_ok() && v.experts_mib > 0 && engine::slowed(&s.log) { self.t("ram_slower", &[&v.title(self.lang())]) } else { String::new() });
        if !self.on_trial() {
            return done;
        }
        match done {
            Ok(r) => {
                self.adopt();
                Ok(r)
            }
            Err(e) if e.is(Kind::Cancelled) || e.waits().is_some() => Err(e),
            // The new engine did not start here: the one of before does it, unless something else is wrong.
            Err(e) => {
                if self.go_back().is_err() {
                    return Err(e);
                }
                go().map_err(|_| e)
            }
        }
    }

    /// What is to be known of the RAM of the model that starts or runs; "": nothing.
    pub fn ram_said(&self) -> String {
        lock(&RAM_SAID).clone()
    }
    fn ram_says(&self, says: String) {
        *lock(&RAM_SAID) = says;
    }

    pub fn stop(&self) -> Result<()> {
        self.ram_says(String::new());
        self.server().stop()
    }

    pub fn status(&self, stop: &Stop) -> Status {
        let r = self.running();
        let v = r.as_ref().and_then(|r| self.catalog.variant(&r.variant).cloned()).or_else(|| if r.is_none() { self.current() } else { None });
        let mut s = Status { version: VERSION.into(), perf: self.config().perf, port: self.port(), log: self.log_file(), ..Status::default() };
        if let Some(v) = v {
            s.installed = self.installed(&v);
            s.name = v.title(self.lang()).into();
            s.sees = r.as_ref().map_or_else(|| self.sees(&v), |r| r.sees);
            (s.model, s.uncensored) = (v.id.clone(), v.uncensored);
        }
        if let Some(r) = r {
            (s.running, s.url, s.context, s.pid, s.port) = (true, r.url(), r.context, r.pid, r.port);
            s.since = r.started.to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
            s.api_model = r.name;
            if let Ok((n, c)) = engine::models(stop, r.port) {
                (s.answers, s.api_model, s.context) = (true, n, c);
            }
        }
        s.state = match (s.running, s.answers) {
            (false, _) => "stopped",
            (_, true) => "running",
            _ => "starting",
        };
        s
    }

    /// Settings by their names, for scripts: what is used, with what is chosen when nothing was written.
    pub fn settings(&self) -> BTreeMap<&'static str, Value> {
        let c = self.config();
        SETTINGS.iter().map(|k| (*k, match *k {
            "model" => self.current().map_or(Value::Null, |v| v.id.clone().into()),
            "models_dir" => self.models_dir().to_string_lossy().into(),
            "port" => self.port().into(),
            "lang" => self.lang().into(),
            "theme" => c.theme.clone().into(),
            "calm" => c.calm.into(),
            _ => serde_json::to_value(&c.close_before).unwrap_or_default(),
        })).collect()
    }
}

/// Of the whole, for the screen and for scripts.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Status {
    pub version: String,
    /// stopped, starting, running
    pub state: &'static str,
    pub running: bool,
    /// It answers to its address.
    pub answers: bool,
    /// The id of the version that runs, or of the one in use; "": none.
    pub model: String,
    pub name: String,
    pub installed: bool,
    pub uncensored: bool,
    /// It reads images.
    pub sees: bool,
    /// Where it answers, or will.
    pub port: u16,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub url: String,
    /// The name to give in the questions.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub api_model: String,
    #[serde(skip_serializing_if = "none")]
    pub context: i64,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub since: String,
    #[serde(skip_serializing_if = "gone")]
    pub pid: u32,
    pub perf: bool,
    pub log: PathBuf,
}

fn none(n: &i64) -> bool {
    *n == 0
}

fn gone(n: &u32) -> bool {
    *n == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A command and the application read and change the settings at the same instant: nobody is refused, and what is not known stays.
    #[test]
    fn settings_together() {
        let d = crate::tests::folder("settings");
        fs::write(d.join("config.json"), r#"{"theme":"dark","of_later":{"a":[1]},"close_before":null}"#).unwrap();
        let open = || App::open_in(d.clone(), d.clone(), true).unwrap();
        let end = std::time::Instant::now() + Duration::from_millis(1000);
        std::thread::scope(|s| {
            for i in 0..6 {
                s.spawn(move || {
                    let mut n = 0;
                    while std::time::Instant::now() < end {
                        let a = open();
                        if i < 2 {
                            a.change(|c| c.calm = n % 2 == 0).unwrap();
                        }
                        n += 1;
                    }
                });
            }
        });
        let c = open().config();
        assert_eq!((c.theme.as_str(), &c.rest["of_later"]["a"][0]), ("dark", &1.into()));
        assert!(fs::read_dir(&d).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().ends_with(".new")));
        let a = open();
        for (k, v, ok) in [("port", "9000", true), ("port", "80", false), ("lang", "fr", true), ("lang", "de", false), ("model", "qwen4", true), ("model", "x", false), ("what", "1", false), ("calm", "on", true)] {
            assert_eq!(a.set(k, v).is_ok(), ok, "{k} {v}");
        }
        assert_eq!((a.config().port, a.lang(), open().config().model.as_str()), (9000, "fr", "qwen4"));
        let _ = fs::remove_dir_all(d);
    }

    #[test]
    fn paths() {
        assert_eq!(clean(Path::new("/a/./b/../c")), Path::new("/a/c"));
        assert_eq!(clean(Path::new("/../a")), Path::new("/a"));
    }

    #[test]
    fn names_of_before() {
        let d = crate::tests::folder("names");
        let a = App::open_in(d.clone(), d.clone(), true).unwrap();
        let id = |s: &str| a.named(&s.split(' ').map(str::to_string).collect::<Vec<_>>()).map(|v| v.id.clone());
        assert_eq!(["qwen4", "nemochonk compact", "Glimmer 16", "glimmer-16-uncensored", "nemochonk", "rien"].map(id).map(|x| x.unwrap_or_default()), ["qwen4", "nemochonk-xxs", "glimmer-16", "glimmer-16-uncensored", "", ""]);
        let _ = fs::remove_dir_all(d);
    }
}
