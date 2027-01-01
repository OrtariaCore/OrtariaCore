//! Brings a model, checks it, starts it and asks it a real question.
use std::{
    cell::RefCell,
    collections::HashSet,
    fs::{self, File},
    sync::LazyLock,
    time::{Duration, Instant},
};

use regex::Regex;
use serde::Serialize;

use crate::{App, advise, catalog::Variant, chat, engine::{self, Run}, error::{Error, Kind, Result}, get::Rate, stop::Stop};

/// The steps of an installation, in order.
pub const STEPS: [&str; 5] = ["space", "model", "check", "start", "test"];

/// Tells where the work is.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Event {
    /// One of STEPS, then ready; for an update: download, check, unpack, try, replace, start, ready.
    pub step: &'static str,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub file: String,
    pub done: i64,
    pub total: i64,
    /// Bytes a second, received over the last seconds; 0: not known yet.
    pub rate: f64,
    /// Seconds at that rate; 0: not known yet.
    #[serde(skip_serializing_if = "unknown")]
    pub left: f64,
    /// Of the engine.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub line: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub answer: String,
}

fn unknown(x: &f64) -> bool {
    *x == 0.0
}

impl Event {
    pub fn at(step: &'static str) -> Event {
        Event { step, ..Event::default() }
    }
}

pub type Tell<'a> = &'a dyn Fn(Event);

const QUESTION: &str = "Combien font 17 + 25 ? Réponds seulement par le nombre.";

/// Turns what was received into events: eight a second at most.
pub(crate) struct Flow<'a> {
    step: &'static str,
    file: String,
    before: i64,
    total: i64,
    shown: RefCell<(Option<Instant>, Rate)>,
    tell: Tell<'a>,
}

impl<'a> Flow<'a> {
    pub fn new(step: &'static str, total: i64, tell: Tell<'a>) -> Flow<'a> {
        Flow { step, file: String::new(), before: 0, total, shown: Default::default(), tell }
    }

    pub fn at(&self, done: i64) {
        let (now, mut s) = (Instant::now(), self.shown.borrow_mut());
        let done = self.before + done;
        s.1.add(now, done);
        if s.0.is_some_and(|t| now - t < Duration::from_millis(120)) {
            return;
        }
        s.0 = Some(now);
        let rate = s.1.per_second();
        (self.tell)(Event { file: self.file.clone(), done, total: self.total, rate, left: if rate > 0.0 { (self.total - done).max(0) as f64 / rate } else { 0.0 }, ..Event::at(self.step) });
    }
}

impl App {
    /// One work at a time on this installation, whoever asks for it: a download, a start, a removal, an update.  The lock goes with what
    /// is given, and with the program that holds it.
    pub fn lock(&self) -> Result<File> {
        fs::create_dir_all(&self.dir)?;
        let mut o = File::options();
        o.create(true).truncate(false).read(true).write(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
        let f = o.open(self.dir.join("lock"))?;
        let mut n = 0;
        while f.try_lock().is_err() {
            n += 1;
            if n > 10 {
                return Err(Error::new(Kind::Busy, "another work is under way"));
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        Ok(f)
    }

    /// Says if a version can be taken here; one that would fit once programs are closed can: only its start waits.
    fn allowed(&self, stop: &Stop, v: &Variant) -> Result<()> {
        let pc = self.look(stop);
        if stop.stopped() {
            return Err(Error::cancelled());
        }
        if !pc.problem.is_empty() {
            return Err(Error::problem(&pc.problem));
        }
        let adv = self.advise(stop, pc)?;
        if !adv.pc.problem.is_empty() {
            return Err(Error::problem(&adv.pc.problem));
        }
        match adv.find(&v.id) {
            None => Err(Error::other(format!("{:?} cannot be installed", v.id))),
            Some(x) if x.ok || x.possible => Ok(()),
            Some(x) if x.why == advise::LACK_DISK => Err(Error::space(x.need, x.left)),
            Some(x) => Err(Error::new(Kind::Refused(Box::new(x.clone())), format!("{} {}", x.why, x.said).trim())),
        }
    }

    /// Brings a version and makes it the one in use.  What is downloaded stays when it is interrupted.
    pub fn download(&self, stop: &Stop, v: &Variant, tell: Tell) -> Result<()> {
        let _one = self.lock()?;
        self.bring(stop, v, tell)
    }

    fn bring(&self, stop: &Stop, v: &Variant, tell: Tell) -> Result<()> {
        tell(Event::at("space"));
        if self.engine_state(&self.look(stop)) != "there" {
            return Err(Error::new(Kind::NoEngine, "no engine"));
        }
        let whole = self.whole(v);
        if !whole {
            self.allowed(stop, v)?;
        }
        let g = self.getter();
        let (names, bytes) = (v.names().collect::<Vec<_>>(), |n: &str| self.catalog.files[n].bytes);
        let total = names.iter().map(|n| bytes(n)).sum();
        let fresh: Vec<&str> = names.iter().copied().filter(|n| !g.there(n)).collect();
        let mut f = Flow::new("model", total, tell);
        for n in &names {
            f.file = n.to_string();
            if fresh.contains(n) {
                g.bring(stop, n, &|done| f.at(done))?;
            }
            f.before += bytes(n);
        }
        tell(Event { done: total, total, ..Event::at("model") });
        let to_read = fresh.iter().filter(|n| !g.there(n)).map(|n| bytes(n)).sum();
        let mut f = Flow::new("check", to_read, tell);
        for n in &fresh {
            f.file = n.to_string();
            g.check(stop, n, &|done| f.at(done))?;
            f.before += bytes(n);
        }
        tell(Event { done: to_read, total: to_read, ..Event::at("check") });
        self.change(|c| c.model = v.id.clone())
    }

    /// Brings a version, starts it and asks it something.  An error that waits for memory: all is there and checked, only the start waits.
    pub fn install(&self, stop: &Stop, v: &Variant, tell: Tell) -> Result<Run> {
        let _one = self.lock()?;
        self.bring(stop, v, tell)?;
        tell(Event::at("start"));
        let r = self.start_now(stop, v, false, None, &|l| tell(Event { line: l.into(), ..Event::at("start") }))?;
        tell(Event::at("test"));
        let answer = self.test(stop, &r, v)?;
        tell(Event { answer, ..Event::at("ready") });
        Ok(r)
    }

    /// Asks a real question, whose answer is known.
    pub fn test(&self, stop: &Stop, r: &Run, v: &Variant) -> Result<String> {
        let q = [chat::Message { mine: true, text: QUESTION.into() }];
        let (a, done) = chat::ask(&stop.child_for(Duration::from_secs(300)), r, Some(v), &q, 1024, &mut |_, _| {});
        if stop.stopped() {
            return Err(Error::cancelled());
        }
        done.map_err(|e| Error::new(Kind::Silent, format!("the model does not answer: {e}")))?;
        let s = a.text.trim();
        static RIGHT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b42\b").expect("a right pattern"));
        if !RIGHT.is_match(s) {
            return Err(Error::new(Kind::Wrong, format!("the model answers, but wrongly: {:?}", s.chars().take(80).collect::<String>())));
        }
        Ok(s.into())
    }

    /// Deletes the files of a version that no other installed version uses, and what was begun of them.  Gives the bytes.
    pub fn remove_model(&self, v: &Variant) -> Result<i64> {
        let _one = self.lock()?;
        if self.running().is_some_and(|r| r.variant == v.id) {
            self.stop()?;
        }
        let used: HashSet<&str> = self.catalog.variants().filter(|o| o.id != v.id && self.installed(o)).flat_map(|o| o.names()).collect();
        let (g, mut n) = (self.getter(), 0);
        for f in v.names().filter(|n| !used.contains(n)) {
            n += g.delete(f)?;
        }
        if self.config().model == v.id {
            self.change(|c| c.model.clear())?;
        }
        Ok(n)
    }

    /// "there"; else the state of the engine for such a card in the catalogue ("unpublished", "not_built"), or "missing".
    pub fn engine_state(&self, pc: &crate::hw::Pc) -> String {
        match pc.card().and_then(|g| self.catalog.engine(&pc.os, &g.vendor)) {
            Some(e) if e.state != "ready" => e.state.clone(),
            _ if engine::program(&self.engine).is_ok() => "there".into(),
            _ => "missing".into(),
        }
    }
}
