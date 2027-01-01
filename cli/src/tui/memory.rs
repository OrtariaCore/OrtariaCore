//! « Libérer de la mémoire »: what a model needs, what is free, and the open applications that can be asked to close.
use std::sync::Arc;

use base::{Error, catalog::Variant, error::Kind, i18n, memory::{Memory, Side}, words::Trouble};

use super::{Go, Model, Msg, Page, Screen, look::*, manage::Manage};
use crate::row;

pub struct Free {
    v: Arc<Variant>,
    /// It was just installed: that is said first.
    fresh: bool,
    /// The engine itself said that it lacks RAM, and how much.
    said: String,
    seen: Option<Memory>,
    bad: Option<Trouble>,
    ticked: Vec<String>,
    always: bool,
    /// Applications were asked to close: what was measured after is said.
    closed: bool,
    /// The last answer that is waited for; "": nothing.
    doing: &'static str,
    n: u64,
    at: usize,
}

#[derive(Clone, PartialEq)]
enum Row {
    App(String),
    Lighter,
    Always,
    Start,
    Close,
    Again,
    Anyway,
    Later,
}

impl Free {
    pub fn new(v: Arc<Variant>, fresh: bool) -> Free {
        Free { v, fresh, said: String::new(), seen: None, bad: None, ticked: Vec::new(), always: false, closed: false, doing: "", n: 0, at: 0 }
    }

    /// After a start that the lack of memory has stopped.
    pub fn after(m: &Model, e: &Error) -> Free {
        let v = e.waits().and_then(|id| m.app.catalog.variant(id)).cloned().expect("looked at before");
        let x = m.app.explain(e);
        Free { said: if matches!(e.kind, Kind::Ram { .. }) { format!("{} {}", x.title, x.help) } else { String::new() }, ..Free::new(v, false) }
    }

    fn measure(&mut self, m: &mut Model) {
        self.doing = "memory_again";
        self.n = m.next();
        let (n, v) = (self.n, self.v.clone());
        m.spawn(move |app, stop, tx| drop(tx.send(Msg::Memory(n, Box::new(app.memory_of(&stop, &v))))));
    }

    fn rows(&self) -> Vec<Row> {
        let mut l = Vec::new();
        let Some(x) = &self.seen else { return vec![Row::Again, Row::Later] };
        if x.enough {
            l.push(Row::Start);
        }
        if !x.enough {
            l.extend(x.lighter.iter().map(|_| Row::Lighter));
            l.extend(x.apps.iter().map(|a| Row::App(a.id.clone())));
            if !x.apps.is_empty() {
                l.extend([Row::Always, Row::Close]);
            }
            l.push(Row::Again);
        }
        if x.anyway {
            l.push(Row::Anyway);
        }
        l.push(Row::Later);
        l
    }

    fn go(&mut self, anyway: bool) -> Go {
        Go::To(Box::new(Manage::starting(self.v.clone(), anyway)))
    }
}

/// One line for the card or the RAM: needed, free, missing.
fn side(m: &Model, name: &str, s: &Side) -> Vec<Line> {
    let t = &m.t;
    let lacks = if s.lacks > 0 { line(t.bad, format!("{} {}", m.t("memory_lacks"), m.g.say(&s.lacks_text))) } else { row![t.accent => m.g.yes] };
    let (need, free) = (format!("{} {}", m.t("memory_need"), m.g.say(&s.need_text)), format!("{} {}", m.t("memory_free"), m.g.say(&s.free_text)));
    if m.cw() < 74 {
        return vec![add(line(t.bold, fill(&m.t(name), 20)), lacks), line(t.text, format!("  {need}{}{free}", m.dot()))];
    }
    vec![add(row![t.bold => fill(&m.t(name), 20), t.text => fill(&need, 18), t.text => fill(&free, 18)], lacks)]
}

impl Screen for Free {
    fn busy(&self) -> bool {
        !self.doing.is_empty()
    }

    fn enter(&mut self, m: &mut Model) {
        self.measure(m);
    }

    fn update(&mut self, m: &mut Model, msg: Msg) -> Go {
        match msg {
            Msg::Memory(n, r) if n == self.n => {
                let (first, row) = (self.seen.is_none(), self.rows().get(self.at).cloned());
                self.closed = self.doing == "memory_closing";
                self.doing = "";
                match *r {
                    Err(e) => self.bad = Some(m.app.explain(&e)),
                    Ok(x) => {
                        if first {
                            self.ticked = x.apps.iter().filter(|a| a.always).map(|a| a.id.clone()).collect();
                            self.always = x.always;
                        }
                        self.ticked.retain(|id| x.apps.iter().any(|a| a.id == *id));
                        (self.seen, self.bad) = (Some(x), None);
                    }
                }
                self.at = if first || self.seen.as_ref().is_some_and(|x| x.enough) { 0 } else {
                    // On the same line, though there are fewer above it.
                    let l = self.rows();
                    l.iter().position(|x| Some(x) == row.as_ref()).unwrap_or(self.at.min(l.len() - 1))
                };
            }
            Msg::Key(k) => {
                let (rows, k) = (self.rows(), k.low());
                match &k[..] {
                    "ctrl+c" => return Go::Quit,
                    "esc" => return Go::Back,
                    _ if !self.doing.is_empty() => {}
                    "up" | "k" => self.at = (self.at + rows.len() - 1) % rows.len(),
                    "down" | "j" => self.at = (self.at + 1) % rows.len(),
                    "enter" | "space" => match rows.get(self.at).cloned() {
                        Some(Row::App(id)) => match self.ticked.iter().position(|x| *x == id) {
                            Some(i) => drop(self.ticked.remove(i)),
                            None => self.ticked.push(id),
                        },
                        Some(Row::Always) => self.always = !self.always,
                        Some(Row::Start) => return self.go(false),
                        Some(Row::Lighter) => {
                            let x = self.seen.as_ref().and_then(|x| x.lighter.clone()).and_then(|x| Some((x.installed, m.app.catalog.variant(&x.id).cloned()?)));
                            let Some((there, v)) = x else { return Go::Stay };
                            if there {
                                return Go::To(Box::new(Manage::starting(v, false)));
                            }
                            return Go::To(super::install::start(m, v));
                        }
                        Some(Row::Anyway) => return self.go(true),
                        Some(Row::Again) => self.measure(m),
                        Some(Row::Later) => return Go::Back,
                        Some(Row::Close) if !self.ticked.is_empty() => {
                            self.doing = "memory_closing";
                            self.n = m.next();
                            let (n, v, ids, always) = (self.n, self.v.clone(), self.ticked.clone(), self.always);
                            m.spawn(move |app, stop, tx| drop(tx.send(Msg::Memory(n, Box::new(app.free_memory(&stop, &v, &ids, always))))));
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
            _ => {}
        }
        Go::Stay
    }

    fn view(&mut self, m: &Model) -> Page {
        let (t, w, lang) = (&m.t, m.cw(), m.app.lang());
        let name = m.g.say(self.v.title(lang));
        let mut b = Vec::new();
        let mut follow = 0;
        let enough = self.seen.as_ref().is_some_and(|x| x.enough);
        if self.fresh {
            b.push(row![t.accent => m.g.yes, t.text => " ", t.bold => m.cut_text(&m.say("memory_installed", &[&name]), w - 2)]);
            b.push(Line::default());
        }
        if !self.said.is_empty() {
            b.extend(m.para(&m.g.say(&self.said), t.bold));
            if enough {
                b.push(Line::default());
            }
        }
        if enough {
            b.extend(m.para(&m.say("memory_enough", &[&name]), t.bold));
        } else if !self.fresh && self.said.is_empty() {
            b.extend(m.para(&m.say("memory_why", &[&name]), t.text));
        }
        if !b.last().is_none_or(|l| l.width() == 0) {
            b.push(Line::default());
        }
        if let Some(x) = &self.bad {
            b.extend(m.trouble(&m.g.say(&x.title), &m.g.say(&x.help)));
            b.push(Line::default());
        }
        if let Some(x) = &self.seen {
            b.extend(side(m, "memory_card", &x.card));
            b.extend(side(m, "memory_ram", &x.ram));
            b.push(Line::default());
            if !x.left.is_empty() {
                b.extend(m.trouble(&m.g.say(&m.say("memory_left", &[&safe(&x.left.join(", "))])), ""));
                b.push(Line::default());
            } else if self.closed {
                b.extend(m.para(&m.g.say(&m.say("memory_measured", &[&x.card.free_text, &x.ram.free_text])), t.text));
                b.push(Line::default());
            }
            if !enough {
                if x.apps.is_empty() {
                    b.extend(m.para(&m.t("memory_none"), t.second));
                    b.push(Line::default());
                } else {
                    let col = |s: &str| right(s, 12);
                    let cards = if x.card_known { col(&m.t("col_card")) } else { String::new() };
                    b.push(line(t.second, format!("{}{cards}{}", fill(&m.t("memory_apps"), w - 12 - cards.chars().count()), col(&m.t("col_ram")))));
                }
            }
        }
        let rows = self.rows();
        for (i, r) in rows.iter().enumerate() {
            let on = i == self.at && self.doing.is_empty();
            let (mark, st) = m.mark(on);
            if i == self.at {
                follow = b.len();
            }
            let tick = |on: bool| if on { m.g.on } else { m.g.off };
            match (r, &self.seen) {
                (Row::App(id), Some(x)) => {
                    let Some(a) = x.apps.iter().find(|a| a.id == *id) else { continue };
                    let card = if x.card_known { right(&m.g.say(&a.card_text), 12) } else { String::new() };
                    let n = w - 6 - 12 - if x.card_known { 12 } else { 0 };
                    let who = fill(&m.cut_text(&m.g.say(&safe(&a.name)), n - 1), n);
                    b.push(add(mark, row![st => tick(self.ticked.contains(id)), st => " ", st => who, t.text => card, t.text => right(&m.g.say(&a.ram_text), 12)]));
                    // Under the last one, what the choice would give, and how they are closed.
                    if x.apps.last().is_some_and(|l| l.id == *id) {
                        b.push(Line::default());
                        let sum = |f: &dyn Fn(&base::memory::Open) -> i64| i18n::room(lang, x.apps.iter().filter(|a| self.ticked.contains(&a.id)).map(f).sum());
                        let (card, ram) = (sum(&|a| a.card.unwrap_or(0)), sum(&|a| a.ram));
                        let says = match () {
                            _ if self.ticked.is_empty() => m.t("memory_gain_none"),
                            _ if x.card_known => m.say("memory_gain", &[&card, &ram]),
                            _ => m.say("memory_gain_ram", &[&ram]),
                        };
                        b.extend(m.para(&m.g.say(&says), if self.ticked.is_empty() { t.second } else { t.text }));
                        if !x.card_known {
                            b.extend(m.para(&m.t("memory_no_card"), t.second));
                        }
                        b.extend(m.para(&m.t("memory_polite"), t.second));
                        b.push(Line::default());
                    }
                }
                (Row::Lighter, Some(x)) => {
                    let Some(l) = &x.lighter else { continue };
                    let name = m.g.say(&l.name);
                    let says = if l.installed { m.say("memory_lighter_go", &[&name]) } else { m.say("memory_lighter_get", &[&name, &l.size]) };
                    b.push(add(mark, line(st, m.cut_text(&m.g.say(&says), w - 2))));
                    b.extend(fold(&m.g.say(&m.say("memory_lighter", &[&name, &l.ram_text])), t.second, w - 2).into_iter().map(|l| add("  ".into(), l)));
                    b.push(Line::default());
                }
                (Row::Always, _) => {
                    let l = fold(&m.t("memory_always"), st, w - 6);
                    b.extend(l.into_iter().enumerate().map(|(k, l)| if k == 0 { add(add(mark.clone(), line(st, format!("{} ", tick(self.always)))), l) } else { add("      ".into(), l) }));
                    b.extend(fold(&m.t("memory_always_what"), t.second, w - 6).into_iter().map(|l| add("      ".into(), l)));
                    b.push(Line::default());
                }
                _ => {
                    let says = match r {
                        Row::Start => m.say("memory_start", &[&name]),
                        Row::Close => m.t("memory_close"),
                        Row::Again => m.t("memory_again"),
                        Row::Anyway => m.t("memory_anyway"),
                        _ => m.t("memory_later"),
                    };
                    let st = if *r == Row::Close && self.ticked.is_empty() && !on { t.second } else { st };
                    b.push(add(mark, line(st, m.cut_text(&says, w - 2))));
                    if *r == Row::Anyway {
                        b.extend(fold(&m.t("memory_computed"), t.second, w - 2).into_iter().map(|l| add("  ".into(), l)));
                    }
                }
            }
        }
        if !self.doing.is_empty() {
            b.push(Line::default());
            b.push(add(m.spin(), line(t.text, format!(" {}", m.t(if self.doing == "memory_closing" { "memory_closing" } else { "searching" })))));
            follow = b.len();
        }
        Page { title: m.t("memory_title"), body: b, follow, keys: m.keys_move(vec![m.enter_key("key_confirm"), m.esc_key()]), ..Page::default() }
    }
}

/// The applications that are always closed before a model: each one can be taken off.
#[derive(Default)]
pub struct Always {
    at: usize,
}

impl Screen for Always {
    fn update(&mut self, m: &mut Model, msg: Msg) -> Go {
        let Msg::Key(k) = msg else { return Go::Stay };
        let l = m.app.config().close_before;
        match &k.low()[..] {
            "ctrl+c" => return Go::Quit,
            "esc" => return Go::Back,
            "up" | "k" => self.at = (self.at + l.len()) % (l.len() + 1),
            "down" | "j" => self.at = (self.at + 1) % (l.len() + 1),
            "enter" | "space" => {
                let Some(x) = l.get(self.at) else { return Go::Back };
                if let Err(e) = m.app.change(|c| c.close_before.retain(|y| y.id != x.id)) {
                    m.oops(&e);
                }
                if l.len() == 1 {
                    return Go::Back;
                }
            }
            _ => {}
        }
        Go::Stay
    }

    fn view(&mut self, m: &Model) -> Page {
        let l = m.app.config().close_before;
        let mut b = m.para(&m.t("close_before_what"), m.t.text);
        b.push(Line::default());
        let follow = b.len() + self.at;
        for (i, x) in l.iter().enumerate() {
            let (mark, st) = m.mark(i == self.at);
            b.push(add(mark, row![st => m.cut_text(&m.g.say(&safe(&x.name)), m.cw() - 24), m.t.second => format!("   {}", m.t("close_before_drop"))]));
        }
        let (mark, st) = m.mark(self.at == l.len());
        b.push(add(mark, line(st, m.t("back"))));
        Page { title: m.t("close_before"), body: b, follow, keys: m.keys_move(vec![m.enter_key("close_before_drop"), m.esc_key()]), ..Page::default() }
    }
}
