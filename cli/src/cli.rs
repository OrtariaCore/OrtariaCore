//! The commands.  Written for people; with --json, for programs: docs/APP.md says what each one gives, and must be kept true.
use std::{
    cell::RefCell,
    fmt::Display,
    io::{BufRead, IsTerminal, Read, Write, stderr, stdin, stdout},
    sync::Arc,
    time::{Duration, Instant},
};

use base::{App, Error, Kind, Stop, VERSION, catalog::Variant, chat, core::SETTINGS, engine, i18n, install::Event, memory::Memory, native, words::{ModelView, Report, Trouble}};
use serde::Serialize;
use serde_json::{Value, json};

use crate::tui;

/// Of what --json gives.  It changes only when something that a program reads is taken away or changes its meaning.
pub const FORMAT: i64 = 1;

// The codes given back.
const DONE: i32 = 0;
const FAILED: i32 = 1;
/// The command is wrong.
const MISUSED: i32 = 2;
/// No model runs.
const OFF: i32 = 3;
/// Another work is under way.
const BUSY: i32 = 4;
/// Nothing was done: it needs --yes.
const AGREE: i32 = 5;
/// Memory lacks: closing programs may mend it.
const MEMORY: i32 = 6;
const DISK: i32 = 7;
const NETWORK: i32 = 8;
/// Not on this computer.
const NEVER: i32 = 9;
const CANCELLED: i32 = 130;

fn code_of(e: &Error) -> i32 {
    match &e.kind {
        Kind::Cancelled => CANCELLED,
        Kind::Busy => BUSY,
        Kind::Running => AGREE,
        Kind::Setting => MISUSED,
        Kind::Memory { .. } | Kind::Ram { .. } => MEMORY,
        Kind::Space { .. } | Kind::Full => DISK,
        Kind::Network | Kind::Gone | Kind::NoCurl => NETWORK,
        Kind::Refused(_) | Kind::Problem(_) | Kind::NoEngineOs(_) => NEVER,
        _ => FAILED,
    }
}

/// Writes on the output; a reader that went away is not a problem of ours.
fn put(s: impl Display) {
    let mut o = stdout().lock();
    let _ = write!(o, "{s}").and_then(|_| o.flush());
}

fn say(s: impl Display) {
    put(format_args!("{s}\n"));
}

fn grumble(s: impl Display) {
    let _ = writeln!(stderr().lock(), "{s}");
}

/// A line of a log may hold what a terminal would obey.
fn shown(s: &str) -> String {
    s.chars().filter(|c| *c == '\t' || !base::text::hidden(*c)).collect()
}

struct Command {
    app: App,
    stop: Stop,
    args: Vec<String>,
    json: bool,
    yes: bool,
    anyway: bool,
    check: bool,
    always: bool,
    close: Vec<String>,
    lines: usize,
    /// Somebody can see screens and answer.
    screen: bool,
}

type Code = std::result::Result<i32, i32>;

/// An object for programs: the version of the format comes first.
fn object(x: impl Serialize) -> Value {
    let mut v = serde_json::to_value(x).unwrap_or_default();
    if let Some(o) = v.as_object_mut() {
        o.insert("format".into(), FORMAT.into());
    }
    v
}

fn trouble(json: bool, t: &Trouble) {
    if json {
        return say(json!({"format": FORMAT, "error": t}));
    }
    grumble(format_args!("ortariacore: {}", t.title));
    // Under these, the detail would only say it again, in English.
    let said = ["cancelled", "busy", "not_installed", "no_engine", "silent", "running", "unmarked", "setting", "no_curl", "memory", "refused"].contains(&&t.code[..]) || t.code.starts_with("problem");
    for x in [Some(&t.help), Some(&t.raw).filter(|_| !said)].into_iter().flatten().filter(|x| !x.is_empty()) {
        grumble(format_args!("  {x}"));
    }
}

/// The part in C does these words, as in 1.2.1, unless JSON is asked for.
fn of_before(app: &App, l: &[String]) -> bool {
    match &l[0][..] {
        "run" | "list" | "doctor" | "uninstall" => true,
        // A version that it does not know, such as the uncensored ones, is brought here.
        "get" => l.len() > 1 && ["qwen4", "nemochonk", "glimmer"].contains(&&l[1].to_lowercase()[..]) && (l.len() == 2 || app.named(&l[1..]).is_none_or(|v| !v.uncensored)),
        _ => false,
    }
}

fn before(app: &App, l: &[String]) -> i32 {
    let lang = app.lang();
    let fail = |e: Error| {
        trouble(false, &app.explain(&e));
        code_of(&e)
    };
    // The models may have been put elsewhere by a setting, which the part in C does not read.
    if std::env::var_os("MODELS").is_none_or(|d| d.is_empty()) && !app.config().models_dir.is_empty() {
        // SAFETY: nothing else of this program runs yet.
        unsafe { std::env::set_var("MODELS", app.models_dir()) };
    }
    match &l[0][..] {
        "get" => {
            // One download at a time, whoever asks for it.
            let _one = match app.lock() {
                Ok(f) => f,
                Err(e) => return fail(e),
            };
            native::command(l, lang)
        }
        "run" => {
            let a = app.clone();
            native::when_starting(move |model, version, port| a.register(model, version, port));
            native::command(l, lang)
        }
        "uninstall" if app.marked && app.running().is_some() => {
            if !l.iter().any(|a| a == "--yes") {
                trouble(false, &app.explain(&Error::new(Kind::Running, "a model is running")));
                return AGREE;
            }
            if let Err(e) = app.stop() {
                return fail(e);
            }
            native::command(l, lang)
        }
        _ => native::command(l, lang),
    }
}

pub fn main(l: Vec<String>) -> i32 {
    let wants_json = l.iter().take_while(|a| *a != "--").any(|a| a == "--json");
    let first = l.first().map_or("", |a| &a[..]);
    if ["version", "--version"].contains(&first) && !wants_json {
        say(format_args!("OrtariaCore {VERSION}"));
        return DONE;
    }
    let app = match App::open() {
        Ok(a) => a,
        Err(e) => {
            trouble(wants_json, &Trouble { code: "folder".into(), title: base::text::private(&e.text), ..Trouble::default() });
            return FAILED;
        }
    };
    if !l.is_empty() && !wants_json && of_before(&app, &l) {
        return before(&app, &l);
    }
    let screen = stdin().is_terminal() && stdout().is_terminal() && std::env::var("TERM").map_or(cfg!(windows), |t| t != "dumb");
    let mut c = Command { app, stop: base::stop::signals(), args: Vec::new(), json: wants_json, yes: false, anyway: false, check: false, always: false, close: Vec::new(), lines: 40, screen };
    let mut name = String::new();
    let mut l = l.into_iter();
    let mut words = false;
    while let Some(a) = l.next() {
        if words || (name == "ask" && a == "-") || !a.starts_with('-') || (name == "config" && c.args.len() == 1) {
            if name.is_empty() { name = a } else { c.args.push(a) }
            continue;
        }
        let (k, v) = a.split_once('=').map_or((&a[..], None), |(k, v)| (k, Some(v.to_string())));
        match k {
            "--" => words = true,
            "--json" => {}
            "--yes" | "-y" => c.yes = true,
            "--anyway" => c.anyway = true,
            "--check" => c.check = true,
            "--always" => c.always = true,
            "--close" | "-n" => {
                let Some(v) = v.or_else(|| l.next()) else { return c.wrong("cli_needs_value", &[&k]) };
                if k == "--close" {
                    c.close.push(v);
                } else {
                    match v.parse() {
                        Ok(n) if n > 0 => c.lines = n,
                        _ => return c.wrong("cli_bad", &[&format!("-n {v}")]),
                    }
                }
            }
            "-h" | "--help" => name = "help".into(),
            "--version" => name = "version".into(),
            _ => return c.wrong("cli_bad", &[&a]),
        }
    }
    let r = match &name[..] {
        "" => c.screens(),
        "recommend" => c.recommend(),
        "get" => c.get(),
        "list" => c.list(),
        "start" => c.start(),
        "stop" => c.halt(),
        "status" => c.status(),
        "memory" => c.memory(),
        "perf" => c.perf(),
        "logs" => c.logs(),
        "config" => c.config(),
        "update" => c.update(),
        "remove" => c.remove(),
        "ask" => c.ask(),
        "version" => c.version(),
        "help" => {
            put(c.t("cli_usage"));
            Ok(DONE)
        }
        _ => Err(c.wrong("cli_bad", &[&name])),
    };
    r.unwrap_or_else(|n| n)
}

impl Command {
    fn t(&self, k: &str) -> String {
        self.app.t(k, &[])
    }

    fn wrong(&self, k: &str, args: &[&dyn Display]) -> i32 {
        trouble(self.json, &Trouble { code: "usage".into(), title: self.app.t(k, args), ..Trouble::default() });
        MISUSED
    }

    /// Nothing is done without --yes.
    fn needs_yes(&self) -> i32 {
        trouble(self.json, &Trouble { code: "needs_yes".into(), title: self.t("cli_needs_yes"), ..Trouble::default() });
        AGREE
    }

    fn fail(&self, e: Error) -> i32 {
        trouble(self.json, &self.app.explain(&e));
        if e.waits().is_some() && !self.json {
            grumble(format_args!("  {}", self.t("cli_memory")));
        }
        code_of(&e)
    }

    fn or<T>(&self, r: base::Result<T>) -> std::result::Result<T, i32> {
        r.map_err(|e| self.fail(e))
    }

    fn give(&self, x: impl Serialize) {
        say(object(x));
    }

    /// A question whose answer is no unless somebody says yes.
    fn agreed(&self, question: &str) -> bool {
        if self.yes {
            return true;
        }
        if !self.screen || self.json {
            return false;
        }
        put(format_args!("{question} "));
        let mut s = String::new();
        let _ = stdin().lock().read_line(&mut s);
        matches!(s.trim().to_lowercase().chars().next(), Some('o' | 'y'))
    }

    fn named(&self) -> std::result::Result<Option<Arc<Variant>>, i32> {
        if self.args.is_empty() {
            return Ok(None);
        }
        match self.app.named(&self.args) {
            Some(v) => Ok(Some(v)),
            None => {
                let m = self.args[0].to_lowercase();
                let ids: Vec<&str> = self.app.catalog.variants().filter(|v| v.model.id == m && v.state == "ready").map(|v| &v.id[..]).collect();
                let said = self.args.join(" ");
                Err(if ids.is_empty() || self.args.len() > 1 { self.wrong("cli_no_version", &[&said]) } else { self.wrong("cli_which", &[&said, &ids.join(", ")]) })
            }
        }
    }

    fn screens(&self) -> Code {
        if self.json {
            return Err(self.wrong("cli_bad", &[&"--json"]));
        }
        if !self.screen {
            put(self.t("cli_usage"));
            return Ok(DONE);
        }
        self.or(tui::run(self.app.clone()))?;
        if let Some(r) = self.app.running() {
            say(self.app.t("cli_left_on", &[&r.url()]));
        }
        Ok(DONE)
    }

    fn version(&self) -> Code {
        let a = &self.app;
        self.give(json!({
            "version": VERSION,
            "installed": a.marked,
            "root": a.dir,
            "engine": a.engine,
            "models_dir": a.models_dir(),
            "log": a.log_file(),
            "settings": a.dir.join("config.json"),
            "engine_ready": engine::program(&a.engine).is_ok(),
        }));
        Ok(DONE)
    }

    fn report(&self) -> std::result::Result<Report, i32> {
        self.or(self.app.report(&self.stop, &|_, _| {}, &|_| {}))
    }

    /// The computer, the model that suits it and why, and the others.
    fn recommend(&self) -> Code {
        let r = self.report()?;
        if self.json {
            self.give(&r);
        } else {
            self.tell(&r);
        }
        Ok(if r.best.is_some() { DONE } else { NEVER })
    }

    fn tell(&self, r: &Report) {
        for x in &r.rows {
            say(format_args!("{:<26} {}", x.name, x.value));
        }
        say("");
        if !r.problem.is_empty() {
            say(format_args!("{}\n{}\n", r.problem, r.help));
        }
        for x in [&r.engine_says, &r.experiment].into_iter().filter(|x| !x.is_empty()) {
            say(format_args!("{x}\n"));
        }
        match &r.best {
            Some(b) => {
                say(self.app.t("named", &[&self.t("recommended"), &b.name]));
                say(format_args!("  {}", r.reason));
                self.line(b, true);
            }
            None if r.problem.is_empty() => say(self.t("no_model")),
            None => {}
        }
        let rest = |l: &[ModelView], title: &str, f: &dyn Fn(&ModelView) -> bool| {
            let l: Vec<&ModelView> = l.iter().filter(|x| f(x)).collect();
            if !l.is_empty() {
                say(format_args!("\n{}", self.t(title)));
                l.into_iter().for_each(|x| self.line(x, false));
            }
        };
        rest(&r.choices, "compatible", &|x| !x.recommended);
        rest(&r.others, "possible", &|x| x.possible);
        rest(&r.others, "incompatible", &|x| !x.possible);
        // Where the speeds come from.
        if let Some(s) = r.best.iter().chain(&r.choices).chain(&r.others).find_map(|x| x.speed.as_ref()) {
            say(format_args!("\n{}", self.app.t("from_tests", &[&s.card])));
            if r.pc.os == "windows" {
                say(self.t("not_windows"));
            }
        }
        if let Some(b) = r.best.as_ref().filter(|b| !b.installed) {
            say(format_args!("\n{}", self.app.t("cli_get_it", &[&b.id])));
        }
    }

    fn line(&self, x: &ModelView, whole: bool) {
        let speed = x.speed.as_ref().map_or_else(|| self.t("not_measured"), |s| self.app.t("rate", &[&s.text]));
        let says = match () {
            _ if x.current => self.t("in_use"),
            _ if x.installed => self.t("installed"),
            _ => String::new(),
        };
        if whole {
            say(format!("  {}   {}   {speed}   {says}", x.id, x.download).trim_end());
        } else {
            say(format!("  {:<22} {:<20} {:>9}   {speed}   {says}", x.id, x.name, x.download).trim_end());
        }
        match &x.gauge {
            _ if !x.why.is_empty() => say(format_args!("    {}", x.why)),
            Some(g) if !x.current => say(format_args!("    {}", self.app.t("gauge_now", &[&g.says, &g.card.need_text, &g.card.free_text, &g.ram.need_text, &g.ram.free_text]))),
            _ => {}
        }
        if let Some(u) = &x.uncensored {
            say(format_args!("    {:<32} {}", u.id, if u.why.is_empty() { self.t("uncensored") } else { u.why.clone() }));
        }
    }

    /// Without a model: the advice, then a question.  With --json or a version that the part in C does not know, all is done here.
    fn get(&self) -> Code {
        let v = match self.named()? {
            Some(v) => v,
            // "nemochonk" alone: the version that fits the best, as the part in C chooses it.
            None => {
                let r = self.report()?;
                if !self.json {
                    self.tell(&r);
                    say("");
                }
                if !r.pc.problem.is_empty() {
                    return Err(if self.json { self.fail(Error::problem(&r.pc.problem)) } else { NEVER });
                }
                let Some(b) = r.best else {
                    return Err(if self.json { self.fail(Error::other("no model fits")) } else { NEVER });
                };
                if b.installed && !b.lacks_images {
                    if self.json {
                        self.give(json!({"step": "ready", "model": b.id, "already": true}));
                    } else {
                        say(self.app.t("cli_there", &[&b.name, &b.id]));
                    }
                    return Ok(DONE);
                }
                if !self.agreed(&self.app.t("cli_get_ask", &[&b.name, &b.download])) {
                    if self.screen && !self.json {
                        say(self.t("cli_nothing"));
                        return Ok(DONE);
                    }
                    return Err(self.needs_yes());
                }
                self.app.catalog.variant(&b.id).cloned().ok_or(FAILED)?
            }
        };
        let name = self.app.version_name(Some(&v));
        let tell = self.progress(&format!("{} · {name}", v.title(self.app.lang())));
        let r = self.app.download(&self.stop, &v, &*tell);
        drop(tell);
        self.or(r)?;
        if self.json {
            self.give(json!({"step": "ready", "model": v.id, "already": false}));
        } else {
            say(self.app.t("cli_got", &[&v.title(self.app.lang()), &v.id]));
        }
        Ok(DONE)
    }

    /// Where a work is: a line that changes on a terminal, a line every ten percent elsewhere, an object a line when asked.
    fn progress(&self, title: &str) -> Box<dyn Fn(Event) + '_> {
        if self.json {
            return Box::new(|e| if e.step != "ready" { self.give(e) });
        }
        let tty = stdout().is_terminal();
        say(title);
        struct Seen {
            step: &'static str,
            tenth: i64,
            at: Option<Instant>,
            wide: usize,
        }
        let seen = RefCell::new(Seen { step: "", tenth: -1, at: None, wide: 0 });
        Box::new(move |e| {
            let (l, mut s) = (self.app.lang(), seen.borrow_mut());
            if e.step == "ready" {
                return;
            }
            if e.step != s.step {
                (s.step, s.tenth, s.wide, s.at) = (e.step, -1, 0, None);
                say(self.t(&format!("doing_{}", e.step)));
            }
            if e.total <= 0 || !matches!(e.step, "model" | "download" | "check") {
                return;
            }
            let n = (e.done as i128 * 100 / e.total as i128) as i64;
            let mut x = format!("  {n:3} %  {}", self.app.t("amount_of", &[&i18n::size(l, e.done), &i18n::size(l, e.total)]));
            if e.rate > 0.0 && e.step != "check" {
                x += &format!("  {}/s  {}", i18n::size(l, e.rate as i64), self.app.t("time_left", &[&i18n::time(e.left)]));
            }
            if tty {
                if e.done < e.total && s.at.is_some_and(|t| t.elapsed() < Duration::from_millis(250)) {
                    return;
                }
                s.at = Some(Instant::now());
                s.wide = s.wide.max(x.chars().count());
                put(format_args!("\r{x:<0$}", s.wide));
                if e.done >= e.total {
                    say("");
                }
            } else if n / 10 != s.tenth {
                s.tenth = n / 10;
                say(x);
            }
        })
    }

    /// The models of the catalogue and what of them is on the disk: nothing is measured, it is immediate.
    fn list(&self) -> Code {
        let (a, l) = (&self.app, self.app.lang());
        let g = a.getter();
        let now = a.current().map(|v| v.id.clone());
        let models: Vec<Value> = a.catalog.variants().filter(|v| v.state == "ready").map(|v| {
            let files: Vec<Value> = v.names().map(|n| {
                let f = &a.catalog.files[n];
                json!({"name": n, "path": g.path(n), "bytes": f.bytes, "have": g.have(n), "there": g.there(n)})
            }).collect();
            json!({
                "id": v.id, "model": v.model.id, "name": v.title(l), "version": a.version_name(Some(v)), "uncensored": v.uncensored,
                "installed": a.installed(v), "whole": a.whole(v), "current": now.as_ref() == Some(&v.id), "sees": a.sees(v),
                "bytes": a.bytes(v), "have": v.names().map(|n| g.have(n)).sum::<i64>(),
                "license": v.model.license, "license_url": v.model.license_url, "files": files,
            })
        }).collect();
        self.give(json!({"models_dir": a.models_dir(), "models": models}));
        Ok(DONE)
    }

    fn status(&self) -> Code {
        let s = self.app.status(&self.stop);
        if self.json {
            self.give(&s);
        } else {
            let row = |k: &str, v: &str| say(format_args!("{:<26} {v}", self.t(k)));
            row("server", &self.t(s.state));
            row("model", &if s.name.is_empty() { self.t("no_model_yet") } else { format!("{} ({})", s.name, s.model) });
            if s.running {
                row("address", &s.url);
                row("model_name", &s.api_model);
                row("context", &self.app.t("tokens", &[&i18n::number(self.app.lang(), s.context)]));
            }
            row("perf_mode", &self.t(if s.perf { "on" } else { "off" }));
        }
        if s.running { Ok(DONE) } else { Err(OFF) }
    }

    fn start(&self) -> Code {
        let v = self.named()?;
        if !self.json {
            say(self.t("doing_start"));
        }
        let told = RefCell::new(String::new());
        let hear = |_: &str| {
            // What is said of the RAM, once.
            let x = self.app.ram_said();
            if !self.json && !x.is_empty() && *told.borrow() != x {
                say(&x);
                *told.borrow_mut() = x;
            }
        };
        let r = self.or(self.app.start(&self.stop, v.clone(), self.anyway, &hear))?;
        if let Some(v) = v.filter(|v| v.id != self.app.config().model) {
            self.or(self.app.change(|c| c.model = v.id.clone()))?;
        }
        if self.json {
            return self.status();
        }
        hear("");
        say(format_args!("{:<26} {}", self.t("address"), r.url()));
        say(format_args!("{:<26} {}", self.t("model_name"), r.name));
        Ok(DONE)
    }

    fn halt(&self) -> Code {
        self.or(self.app.stop())?;
        if self.json {
            self.give(self.app.status(&self.stop));
        } else {
            say(self.t("cli_stopped"));
        }
        Ok(DONE)
    }

    /// What a model needs, what is free and who takes the rest.  --close asks the applications named to close first.
    fn memory(&self) -> Code {
        let v = match self.named()? {
            Some(v) => v,
            None => match self.app.current() {
                Some(v) => v,
                // Nothing is there yet: for the one that is advised.
                None => {
                    let r = self.report()?;
                    let id = r.best.or_else(|| r.others.into_iter().find(|x| x.possible)).map(|b| b.id).unwrap_or_default();
                    self.or(self.app.catalog.variant(&id).cloned().ok_or_else(|| if r.pc.problem.is_empty() { Error::new(Kind::NotInstalled, "not installed") } else { Error::problem(&r.pc.problem) }))?
                }
            },
        };
        let m: Memory = self.or(if self.close.is_empty() { self.app.memory_of(&self.stop, &v) } else { self.app.free_memory(&self.stop, &v, &self.close, self.always) })?;
        if self.json {
            self.give(&m);
            return Ok(if m.enough { DONE } else { MEMORY });
        }
        say(&m.name);
        for (k, s) in [("memory_card", &m.card), ("memory_ram", &m.ram)] {
            let lacks = if s.lacks > 0 { format!("   {} {}", self.t("memory_lacks"), s.lacks_text) } else { String::new() };
            say(format_args!("  {:<18} {} {}   {} {}{lacks}", self.t(k), self.t("memory_need"), s.need_text, self.t("memory_free"), s.free_text));
        }
        if !m.left.is_empty() {
            say(self.app.t("memory_left", &[&shown(&m.left.join(", "))]));
        }
        if !m.apps.is_empty() {
            say(format_args!("\n{:<34}{:>10}{:>10}   --close", self.t("memory_apps"), if m.card_known { self.t("col_card") } else { String::new() }, self.t("col_ram")));
            for a in &m.apps {
                say(format_args!("  {:<32}{:>10}{:>10}   {}", shown(&a.name), a.card_text, a.ram_text, shown(&a.id)));
            }
            if !m.card_known {
                say(self.t("memory_no_card"));
            }
            say(self.t("memory_polite"));
        } else if !m.enough {
            say(self.t("memory_none"));
        }
        if let Some(x) = m.lighter.as_ref().filter(|_| !m.enough) {
            say(self.app.t("memory_lighter", &[&x.name, &x.ram_text]));
        }
        Ok(if m.enough { DONE } else { MEMORY })
    }

    /// The performance mode: on, off, or what it gained.  Only the applications named by --close are asked to close.
    fn perf(&self) -> Code {
        let tell = |l: &str| if !self.json { say(l) };
        match self.args.first().map(|a| &a[..]) {
            Some("on") => drop(self.or(self.app.perf_on(&self.stop, &self.close, self.always, &tell))?),
            Some("off") => {
                self.or(self.app.perf_off(&self.stop, &tell))?;
                tell(&self.t("perf_off_done"));
            }
            None => {}
            Some(x) => return Err(self.wrong("cli_bad", &[&format!("perf {x}")])),
        }
        let v = self.app.perf_view();
        if self.json {
            self.give(&v);
        } else if self.args.is_empty() || v.on {
            say(format_args!("{:<26} {}", self.t("perf_mode"), self.t(if v.on { "on" } else { "off" })));
            v.gained.iter().for_each(|l| say(format_args!("  {l}")));
            if !v.left.is_empty() {
                say(format_args!("  {}", self.app.t("perf_left", &[&shown(&v.left.join(", "))])));
            }
        }
        Ok(DONE)
    }

    fn logs(&self) -> Code {
        let (l, p) = (engine::tail(&self.app.log_file(), self.lines), self.app.log_file());
        if self.json {
            self.give(json!({"path": p, "lines": l}));
        } else {
            l.iter().for_each(|x| say(shown(x)));
            grumble(self.app.t("cli_other_logs", &[&p.display()]));
        }
        Ok(DONE)
    }

    /// All the settings, one, or its new value; an empty one gives back what it is when nothing is chosen.
    fn config(&self) -> Code {
        let show = |v: &Value| v.as_str().map_or_else(|| v.to_string(), str::to_string);
        if let Some(k) = self.args.first().filter(|k| !SETTINGS.contains(&&k[..])) {
            return Err(self.wrong("cli_no_setting", &[k, &SETTINGS.join(", ")]));
        }
        if self.args.len() > 2 {
            return Err(self.wrong("cli_bad", &[&self.args[2..].join(" ")]));
        }
        if let [k, v] = &self.args[..] {
            self.or(self.app.set(k, v))?;
        }
        let all = self.app.settings();
        match (self.json, self.args.first()) {
            (true, _) => self.give(json!({"path": self.app.dir.join("config.json"), "settings": all})),
            (_, Some(k)) => say(show(&all[&k[..]])),
            _ => SETTINGS.iter().for_each(|k| say(format_args!("{k:<14} {}", show(&all[k])))),
        }
        Ok(DONE)
    }

    fn update(&self) -> Code {
        let n = self.or(self.app.newest(&self.stop))?;
        if self.check || !n.newer {
            if self.json {
                self.give(&n);
            } else {
                say(if n.newer { self.app.t("update_there", &[&n.latest, &n.current]) } else { self.app.t("update_none", &[&n.current]) });
            }
            return Ok(DONE);
        }
        if !self.app.marked {
            return Err(self.fail(Error::new(Kind::Unmarked, "not installed by the installer")));
        }
        let runs = self.app.running().is_some();
        let mut q = self.app.t("update_ask", &[&n.latest]);
        if runs {
            q = format!("{} {q}", self.t("stops_model"));
        }
        if !self.agreed(&q) {
            if self.screen && !self.json {
                say(self.t("cli_nothing"));
                return Ok(DONE);
            }
            return Err(if runs { self.fail(Error::new(Kind::Running, "a model is running")) } else { self.needs_yes() });
        }
        let tell = self.progress(&format!("OrtariaCore {}", n.latest));
        let r = self.app.update(&self.stop, &n, true, &*tell);
        drop(tell);
        self.or(r)?;
        if self.json {
            self.give(json!({"step": "ready", "before": n.current, "version": n.latest}));
        } else {
            say(self.app.t("update_done", &[&n.latest]));
        }
        Ok(DONE)
    }

    fn remove(&self) -> Code {
        let Some(v) = self.named()? else { return Err(self.wrong("cli_needs_value", &[&"remove"])) };
        let name = format!("{} ({})", v.title(self.app.lang()), v.id);
        let runs = self.app.running().is_some_and(|r| r.variant == v.id);
        let mut q = self.app.t("cli_remove_ask", &[&name]);
        if runs {
            q = format!("{} {q}", self.t("stops_model"));
        }
        if !self.agreed(&q) {
            if self.screen && !self.json {
                say(self.t("cli_nothing"));
                return Ok(DONE);
            }
            return Err(if runs { self.fail(Error::new(Kind::Running, "a model is running")) } else { self.needs_yes() });
        }
        let n = self.or(self.app.remove_model(&v))?;
        if self.json {
            self.give(json!({"model": v.id, "freed": n}));
        } else {
            say(self.app.t("cli_removed", &[&name, &i18n::size(self.app.lang(), n)]));
        }
        Ok(DONE)
    }

    /// One question, to see that the model answers.  Nothing is kept.
    fn ask(&self) -> Code {
        let mut q = self.args.join(" ");
        if q == "-" {
            q.clear();
            self.or(stdin().read_to_string(&mut q).map_err(Error::from))?;
        }
        if q.trim().is_empty() {
            return Err(self.wrong("cli_needs_value", &[&"ask"]));
        }
        let Some(r) = self.app.running() else {
            trouble(self.json, &Trouble { code: "off".into(), title: self.t("cli_off"), ..Trouble::default() });
            return Err(OFF);
        };
        let v = self.app.catalog.variant(&r.variant).cloned();
        let (a, done) = chat::ask(&self.stop, &r, v.as_deref(), &[chat::Message { mine: true, text: q }], 0, &mut |text, _| match self.json {
            true if !text.is_empty() => self.give(json!({"text": text})),
            true => {}
            _ => put(text.chars().filter(|c| *c == '\n' || !base::text::hidden(*c)).collect::<String>()),
        });
        if !self.json {
            say("");
        }
        self.or(done)?;
        if self.json {
            self.give(json!({"answer": a.text, "speed": a.speed, "full": a.full}));
        } else {
            let s = self.app.speed_line(a.speed.as_ref());
            if !s.is_empty() {
                grumble(s);
            }
        }
        Ok(DONE)
    }
}

/// What `doctor` says, for the screens: it is asked to this program itself, whose part in C writes on the output.
pub fn doctor(app: &App, stop: &Stop) -> String {
    let mut c = std::process::Command::new(native::exe());
    c.arg("doctor");
    if !app.config().models_dir.is_empty() {
        c.env("MODELS", app.models_dir());
    }
    match base::proc::ask(&mut c, stop, Duration::from_secs(60)) {
        Ok(a) => base::text::private(format!("{}{}", a.out, a.err).trim_end()),
        Err(e) => e.to_string(),
    }
}
