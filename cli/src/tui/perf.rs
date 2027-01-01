//! The performance mode: what it gives, and the applications to close first.  None closes unless it is ticked.
use std::sync::Arc;

use base::{catalog::Variant, memory::Memory, perf::View, words::Trouble};

use super::{Go, Model, Msg, Page, Screen, look::*};
use crate::row;

#[derive(Default)]
pub struct Perf {
    v: Option<Arc<Variant>>,
    view: View,
    seen: Option<Memory>,
    bad: Option<Trouble>,
    ticked: Vec<String>,
    doing: &'static str,
    n: u64,
    at: usize,
}

impl Perf {
    /// The applications, then the button, then the way back.
    fn apps(&self) -> usize {
        if self.view.on { 0 } else { self.seen.as_ref().map_or(0, |x| x.apps.len()) }
    }
}

impl Screen for Perf {
    fn busy(&self) -> bool {
        !self.doing.is_empty()
    }

    fn enter(&mut self, m: &mut Model) {
        self.view = m.app.perf_view();
        self.v = m.app.current();
        let Some(v) = self.v.clone() else { return };
        (self.doing, self.n) = ("searching", m.next());
        let n = self.n;
        m.spawn(move |app, stop, tx| drop(tx.send(Msg::Memory(n, Box::new(app.memory_of(&stop, &v))))));
    }

    fn update(&mut self, m: &mut Model, msg: Msg) -> Go {
        match msg {
            Msg::Memory(n, r) if n == self.n => {
                self.doing = "";
                match *r {
                    Ok(x) => {
                        self.ticked = x.apps.iter().filter(|a| a.always).map(|a| a.id.clone()).collect();
                        self.seen = Some(x);
                        self.at = self.apps();
                    }
                    Err(e) => self.bad = Some(m.app.explain(&e)),
                }
            }
            Msg::Done(r) => {
                self.doing = "";
                self.view = m.app.perf_view();
                self.at = self.apps();
                self.bad = r.err().map(|e| m.app.explain(&e));
            }
            Msg::Key(k) => {
                let n = self.apps() + 2;
                match &k.low()[..] {
                    "ctrl+c" => return Go::Quit,
                    _ if !self.doing.is_empty() => {}
                    "esc" => return Go::Back,
                    "up" | "k" => self.at = (self.at + n - 1) % n,
                    "down" | "j" => self.at = (self.at + 1) % n,
                    "enter" | "space" if self.at + 1 == n => return Go::Back,
                    "enter" | "space" if self.at + 2 == n => {
                        let (on, ids) = (!self.view.on, self.ticked.clone());
                        (self.doing, self.bad) = (if on { "perf_turning_on" } else { "perf_turning_off" }, None);
                        m.work(move |app, stop| {
                            if on { app.perf_on(stop, &ids, false, &|_| {}).map(drop)? } else { app.perf_off(stop, &|_| {})? }
                            Ok(String::new())
                        });
                    }
                    "enter" | "space" => {
                        let Some(a) = self.seen.as_ref().and_then(|x| x.apps.get(self.at)) else { return Go::Stay };
                        match self.ticked.iter().position(|x| *x == a.id) {
                            Some(i) => drop(self.ticked.remove(i)),
                            None => self.ticked.push(a.id.clone()),
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        Go::Stay
    }

    fn view(&mut self, m: &Model) -> Page {
        let (t, w) = (&m.t, m.cw());
        let mut b = m.para(&m.t("perf_what"), t.text);
        b.push(Line::default());
        if let Some(x) = &self.bad {
            b.extend(m.trouble(&m.g.say(&x.title), &m.g.say(&x.help)));
            b.push(Line::default());
        }
        if self.view.on {
            b.extend(self.view.gained.iter().flat_map(|s| m.para(&m.g.say(s), t.text)));
            if !self.view.left.is_empty() {
                b.extend(m.para(&m.g.say(&m.say("perf_left", &[&safe(&self.view.left.join(", "))])), t.second));
            }
            b.push(Line::default());
        }
        let n = self.apps();
        if let Some(x) = self.seen.as_ref().filter(|_| n > 0) {
            let col = |s: &str| right(s, 12);
            let cards = if x.card_known { col(&m.t("col_card")) } else { String::new() };
            b.push(line(t.second, format!("{}{cards}{}", fill(&m.t("memory_apps"), w - 12 - wide(&cards)), col(&m.t("col_ram")))));
            for (i, a) in x.apps.iter().enumerate() {
                let (mark, st) = m.mark(i == self.at);
                let card = if x.card_known { col(&m.g.say(&a.card_text)) } else { String::new() };
                let room = w - 6 - 12 - wide(&card);
                let tick = if self.ticked.contains(&a.id) { m.g.on } else { m.g.off };
                b.push(add(mark, row![st => tick, st => " ", st => fill(&m.cut_text(&m.g.say(&safe(&a.name)), room - 1), room), t.text => card, t.text => col(&m.g.say(&a.ram_text))]));
            }
            b.push(Line::default());
            b.extend(m.para(&m.t("memory_polite"), t.second));
            b.push(Line::default());
        }
        let mut follow = self.at + 3;
        if self.doing.is_empty() {
            for (i, k) in [(n, if self.view.on { "perf_off_do" } else { "perf_on_do" }), (n + 1, "back")] {
                let (mark, st) = m.mark(self.at == i);
                if self.at == i {
                    follow = b.len();
                }
                b.push(add(mark, line(st, m.t(k))));
            }
        } else {
            b.push(add(m.spin(), line(t.text, format!(" {}", m.t(self.doing)))));
            follow = b.len();
        }
        Page { title: m.t("perf_mode"), right: m.t(if self.view.on { "on" } else { "off" }), live: self.view.on, body: b, follow, keys: m.keys_move(vec![m.enter_key("key_confirm"), m.esc_key()]), ..Page::default() }
    }
}
