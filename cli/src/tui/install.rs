//! The installation, what it gives, and what stops it.
use std::{sync::Arc, thread::JoinHandle, time::Duration};

use base::{Error, Kind, Stop, catalog::Variant, core::Status, engine, i18n, install::{Event, STEPS}, words::Trouble};

use super::{Go, Menu, Model, Msg, Page, Screen, ask::Ask, look::*, manage::{self, Manage}, memory::Free, setup::Detect, to};
use crate::row;

/// The installation under way.
pub struct Job {
    n: u64,
    v: Arc<Variant>,
    stop: Stop,
    work: JoinHandle<()>,
    /// The last one that had numbers.
    last: Event,
    step: &'static str,
    line: String,
}

impl Job {
    /// Stops it and waits: what is downloaded is kept.
    pub fn end(self) {
        self.stop.stop();
        let _ = self.work.join();
    }
}

/// Starts bringing a version, and gives its screen.
pub fn start(m: &mut Model, v: Arc<Variant>) -> Box<dyn Screen> {
    let (n, stop) = (m.next(), m.stop.child());
    let work = {
        let (v, stop) = (v.clone(), stop.clone());
        m.spawn(move |app, _, tx| {
            let r = app.install(&stop, &v, &|e| drop(tx.send(Msg::Job(n, e))));
            let _ = tx.send(Msg::JobOver(n, r));
        })
    };
    m.job = Some(Job { n, v, stop, work, last: Event::default(), step: "", line: String::new() });
    Box::new(Install::default())
}

/// What the installation says; Some: the screen that comes when it is over.
pub fn take(m: &mut Model, msg: Msg) -> Option<Go> {
    let j = m.job.as_mut()?;
    match msg {
        Msg::Job(n, e) if n == j.n => {
            if e.step != j.step {
                (j.step, j.line) = (e.step, String::new());
            }
            if !e.line.is_empty() {
                j.line = e.line.clone();
            }
            if e.total > 0 {
                j.last = e;
            }
            None
        }
        Msg::JobOver(n, r) if n == j.n => {
            let j = m.job.take()?;
            let _ = j.work.join();
            Some(match r {
                Ok(_) => to(Ready::default()),
                // All is there: only the start waits for memory.
                Err(e) if e.waits().is_some_and(|id| m.app.catalog.variant(id).is_some()) => to(Free::new(m.app.catalog.variant(e.waits()?).cloned()?, true)),
                Err(e) => Go::Swap(Box::new(Failed::new(m, &e, j.v, j.last))),
            })
        }
        _ => None,
    }
}

#[derive(Default)]
struct Install {
    /// The part of the bar that is drawn: it follows the real one smoothly.
    shown: f64,
    more: bool,
    /// Cancel?
    ask: bool,
    menu: Menu<bool>,
    ended: bool,
}

impl Screen for Install {
    fn busy(&self) -> bool {
        true
    }

    fn enter(&mut self, m: &mut Model) {
        self.menu.set(vec![(m.t("cancel_no"), false), (m.t("cancel_yes"), true)]);
    }

    fn update(&mut self, m: &mut Model, msg: Msg) -> Go {
        let Some(j) = &m.job else { return Go::Stay };
        match msg {
            Msg::Tick if j.last.total > 0 => {
                let to = j.last.done as f64 / j.last.total as f64;
                self.shown = if (to - self.shown).abs() < 0.002 { to } else { self.shown + (to - self.shown) * 0.4 };
            }
            Msg::Key(k) => match &k.low()[..] {
                "esc" if self.ask => self.ask = false,
                _ if self.ask => match self.menu.key(&k) {
                    Some(true) => {
                        self.ended = true;
                        j.stop.stop();
                    }
                    Some(false) => self.ask = false,
                    None => {}
                },
                "ctrl+c" | "esc" => (self.ask, self.menu.at) = (true, 0),
                "tab" | "d" => self.more = !self.more,
                _ => {}
            },
            _ => {}
        }
        Go::Stay
    }

    fn view(&mut self, m: &Model) -> Page {
        let Some(j) = &m.job else { return Page::default() };
        let (t, w, l) = (&m.t, m.cw(), m.app.lang());
        let mut b = Vec::new();
        b.extend([line(t.bold, m.g.say(&[j.v.title(l), &m.app.version_name(Some(&j.v))].join(&m.dot()))), Line::default()]);
        let at = if j.step.is_empty() { 0 } else { STEPS.iter().position(|k| *k == j.step).unwrap_or(STEPS.len()) };
        for (i, k) in STEPS.iter().enumerate() {
            let doing = || m.t(&format!("doing_{k}"));
            b.push(match i.cmp(&at) {
                std::cmp::Ordering::Less => add(pad(line(t.accent, m.g.yes), 4), line(t.text, m.t(&format!("step_{k}")))),
                std::cmp::Ordering::Equal => add(pad(m.spin(), 4), line(t.text, doing())),
                _ => add(pad(line(t.second, m.g.wait), 4), line(t.second, doing())),
            });
        }
        b.push(Line::default());
        let mut p = Page { title: m.t("title_install"), right: "4 / 4".into(), ..Page::default() };
        match j.step {
            "model" | "check" => {
                let none = Event::default();
                let e = if j.last.step == j.step { &j.last } else { &none };
                let n = if e.total > 0 { (e.done as i128 * 100 / e.total as i128).min(100) as usize } else { 0 };
                b.push(add(m.bar(if e.total > 0 { self.shown } else { 0.0 }, (w - 8).min(60)), line(t.bold, right(&format!("{n} %"), 7))));
                if m.h > 22 {
                    b.push(Line::default());
                }
                p.bar = Some(n);
                if e.total > 0 {
                    let amount = m.say("amount_of", &[&i18n::size(l, e.done), &i18n::size(l, e.total)]);
                    let (rate, time) = if j.step == "check" { Default::default() } else if e.rate > 0.0 { (m.g.say(&format!("{}/s", i18n::size(l, e.rate as i64))), m.say("time_left", &[&i18n::time(e.left)])) } else { (String::new(), m.t("measuring")) };
                    if w >= 74 {
                        b.push(line(t.text, format!("{}{}{time}", fill(&amount, 27), fill(&rate, 16))));
                    } else {
                        b.extend([line(t.text, amount), line(t.text, format!("{rate}  {time}").trim())]);
                    }
                } else {
                    b.push(Line::default());
                }
                if !self.ask {
                    // The question says it too.
                    b.push(Line::default());
                    b.extend(m.para(&m.t("resume_note"), t.second));
                }
            }
            "start" => b.extend(m.para(&m.t("start_note"), t.second)),
            _ => {}
        }
        if self.more {
            b.push(Line::default());
            if !j.last.file.is_empty() && j.step == "model" {
                b.push(line(t.second, m.cut_text(&format!("{}  {}", m.t("file_now"), j.last.file), w)));
            }
            b.extend(m.para(&m.t("sum_note"), t.second));
            if !j.line.is_empty() {
                b.push(line(t.second, m.cut_text(&m.g.say(&safe(&j.line)), w)));
            }
            p.follow = b.len();
        }
        p.keys = vec![m.hint("Tab", if self.more { "hide_details" } else { "details" }), m.hint("Ctrl+C", "cancel")];
        if self.ask {
            b.push(Line::default());
            b.extend(m.trouble(&m.t("cancel_ask"), ""));
            p.follow = b.len() + self.menu.at;
            if self.ended {
                b.push(add(m.spin(), line(t.text, format!(" {}", m.t("stopping")))));
            } else {
                b.extend(self.menu.lines(m));
            }
            p.keys = m.keys_move(vec![m.enter_key("key_confirm")]);
        }
        p.body = b;
        p
    }
}

#[derive(Clone, Copy)]
enum Use {
    Ask,
    Address,
    Curl,
    Python,
    Manage,
}

/// Ready: what to do with it.
#[derive(Default)]
pub struct Ready {
    menu: Menu<Use>,
    st: Status,
    /// A text to select by hand.
    show: String,
}

impl Screen for Ready {
    fn enter(&mut self, m: &mut Model) {
        self.menu.set([("do_ask", Use::Ask), ("copy_address", Use::Address), ("copy_curl", Use::Curl), ("copy_python", Use::Python), ("manage", Use::Manage)].map(|(k, u)| (m.t(k), u)).into());
        m.ask_status();
    }

    fn update(&mut self, m: &mut Model, msg: Msg) -> Go {
        match msg {
            Msg::Status(s) => self.st = s,
            Msg::Key(k) => match &k.low()[..] {
                "ctrl+c" | "q" => return Go::Quit,
                "esc" => return Go::Home,
                _ => {
                    let Some(u) = self.menu.key(&k) else { return Go::Stay };
                    let ask = m.app.t("example_ask", &[]);
                    let penalty = m.app.catalog.variant(&self.st.model).and_then(|v| v.model.presence_penalty.clone());
                    self.show = match u {
                        Use::Ask => return Go::Over(Box::new(Ask::new())),
                        Use::Manage => return to(Manage::default()),
                        Use::Address => self.st.url.clone(),
                        Use::Curl => manage::curl_example(&self.st.url, &self.st.api_model, &ask, penalty.as_ref()),
                        Use::Python => manage::python_example(&self.st.url, &self.st.api_model, &ask, penalty.as_ref()),
                    };
                    m.copy(&self.show);
                }
            },
            _ => {}
        }
        Go::Stay
    }

    fn view(&mut self, m: &Model) -> Page {
        let t = &m.t;
        let mut b = Vec::new();
        let example = self.show.contains('\n'); // it says the address and the name too, and has to be there whole
        if !self.st.name.is_empty() {
            b.push(row![t.accent => m.g.yes, t.bold => format!(" {}", m.say("is_ready", &[&self.st.name]))]);
        }
        if !example {
            b.extend(m.para(&m.t("ready_what"), t.text));
            b.push(Line::default());
            b.extend([line(t.second, m.t("address")), line(t.strong, self.st.url.clone()), line(t.second, m.t("model_name")), line(t.strong, self.st.api_model.clone())]);
        }
        b.push(Line::default());
        let follow = b.len() + self.menu.at;
        b.extend(self.menu.lines(m));
        if example {
            b.push(Line::default());
            b.extend(self.show.trim_end().split('\n').flat_map(|x| wrap(line(t.second, m.g.say(x)), m.cw())));
        }
        Page { title: m.t("title_ready"), body: b, follow, keys: m.keys_move(vec![m.enter_key("key_confirm"), m.hint("Q", "quit")]), ..Page::default() }
    }
}

#[derive(Clone, Copy)]
enum After {
    Retry,
    Others,
    Doctor,
    More,
    Quit,
}

/// What went wrong, what is kept, what can be done.
struct Failed {
    t: Trouble,
    v: Arc<Variant>,
    last: Event,
    menu: Menu<After>,
    more: bool,
}

impl Failed {
    fn new(m: &Model, e: &Error, v: Arc<Variant>, last: Event) -> Failed {
        let mut t = m.app.explain(e);
        if e.is(Kind::Cancelled) {
            t.raw = String::new();
        }
        let mut menu = Menu::default();
        for (on, k, a) in [
            (t.retry, "retry", After::Retry),
            (true, "see_others", After::Others),
            (true, "copy_doctor", After::Doctor),
            (true, "details", After::More),
            (true, "quit", After::Quit),
        ] {
            if on {
                menu.add(m.t(k), a);
            }
        }
        Failed { t, v, last, menu, more: false }
    }
}

impl Screen for Failed {
    fn update(&mut self, m: &mut Model, msg: Msg) -> Go {
        match msg {
            Msg::Doctor(s) => m.copy(&s),
            Msg::Key(k) => match &k.low()[..] {
                "ctrl+c" => return Go::Quit,
                "esc" => return Go::Back,
                _ => match self.menu.key(&k) {
                    Some(After::Retry) => return Go::Swap(start(m, self.v.clone())),
                    Some(After::Others) => return to(Detect::default()),
                    Some(After::Doctor) => {
                        m.toast_for(m.t("searching"), Duration::from_secs(20)); // the copy is said when it is done
                        m.ask_doctor();
                    }
                    Some(After::More) => self.more = !self.more,
                    Some(After::Quit) => return Go::Quit,
                    None => {}
                },
            },
            _ => {}
        }
        Go::Stay
    }

    fn view(&mut self, m: &Model) -> Page {
        let (t, l) = (&m.t, m.app.lang());
        let mut b = m.trouble(&m.g.say(&self.t.title), "");
        b.push(Line::default());
        if self.last.step == "model" && self.last.done > 0 && self.t.code != "sum" {
            b.extend(m.para(&m.say("kept", &[&i18n::size(l, self.last.done), &i18n::size(l, self.last.total)]), t.text));
        }
        if !self.t.help.is_empty() {
            b.extend(m.para(&m.g.say(&self.t.help), t.text));
        }
        if self.more {
            b.push(Line::default());
            b.extend(m.para(&m.g.say(&safe(&self.t.raw)), t.second));
            b.extend(engine::tail(&m.app.log_file(), 6).iter().map(|x| line(t.second, m.cut_text(&m.g.say(&safe(&base::text::private(x))), m.cw()))));
        }
        b.push(Line::default());
        let follow = b.len() + self.menu.at;
        b.extend(self.menu.lines(m));
        Page { title: m.t("title_stopped"), body: b, follow, keys: m.keys_move(vec![m.enter_key("key_confirm")]), ..Page::default() }
    }
}
