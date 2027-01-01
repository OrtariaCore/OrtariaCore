//! « Essayer »: a few questions, to see that the model answers and how fast.  Nothing is kept.
use base::{Stop, chat::{self, Message}};

use super::{Go, Model, Msg, Page, Screen, field::Field, look::*};
use crate::row;

pub struct Ask {
    field: Field,
    said: Vec<Message>,
    /// The answer that comes.
    now: String,
    /// Of the last answer: its speed, or what went wrong.
    end: String,
    bad: bool,
    work: Option<(u64, Stop)>,
    /// Lines from the end.
    at: usize,
}

impl Ask {
    pub fn new() -> Ask {
        Ask { field: Field::new(true), said: Vec::new(), now: String::new(), end: String::new(), bad: false, work: None, at: 0 }
    }

    fn send(&mut self, m: &mut Model) {
        let q = self.field.text().trim().to_string();
        if q.is_empty() || self.work.is_some() {
            return;
        }
        self.field.clear();
        self.said.push(Message { mine: true, text: q });
        (self.now, self.end, self.bad, self.at) = (String::new(), String::new(), false, 0);
        let (n, stop, l) = (m.next(), m.stop.child(), self.said.clone());
        self.work = Some((n, stop.clone()));
        m.spawn(move |app, _, tx| {
            let Some(r) = app.running() else {
                let _ = tx.send(Msg::Answer(n, chat::Answer::default(), Err(base::Error::new(base::Kind::Stopped, "no model runs"))));
                return;
            };
            let v = app.catalog.variant(&r.variant).cloned();
            let (a, done) = chat::ask(&stop, &r, v.as_deref(), &l, 0, &mut |t, _| drop(tx.send(Msg::Piece(n, t.into()))));
            let _ = tx.send(Msg::Answer(n, a, done));
        });
    }
}

impl Screen for Ask {
    fn busy(&self) -> bool {
        self.work.is_some()
    }

    fn enter(&mut self, m: &mut Model) {
        if self.said.is_empty() && self.field.is_empty() {
            self.field.set(m.app.t("example_ask", &[]));
        }
    }

    fn update(&mut self, m: &mut Model, msg: Msg) -> Go {
        let ours = |n: u64, w: &Option<(u64, Stop)>| w.as_ref().is_some_and(|w| w.0 == n);
        match msg {
            Msg::Piece(n, s) if ours(n, &self.work) => self.now += &s,
            Msg::Answer(n, a, r) if ours(n, &self.work) => {
                self.work = None;
                self.now.clear();
                self.end = m.app.speed_line(a.speed.as_ref());
                if !a.text.trim().is_empty() {
                    self.said.push(Message { mine: false, text: a.text });
                } else if r.is_err() {
                    // Without an answer the question comes back where it was written.
                    self.field.set(self.said.pop().map(|q| q.text).unwrap_or_default());
                }
                if let Err(e) = r.map_err(|e| m.app.explain(&e)) {
                    (self.end, self.bad) = (format!("{} {}", e.title, e.help).trim().into(), true);
                }
            }
            Msg::Paste(s) => self.field.insert(&s),
            Msg::Key(k) => match &k.name[..] {
                "ctrl+c" | "esc" if self.work.is_some() => {
                    if let Some(w) = &self.work {
                        w.1.stop();
                    }
                }
                "ctrl+c" => return Go::Quit,
                "esc" => return Go::Back,
                "enter" => self.send(m),
                "pgup" => self.at += m.room() / 2,
                "pgdown" => self.at = self.at.saturating_sub(m.room() / 2),
                _ => drop(self.field.key(&k)),
            },
            _ => {}
        }
        Go::Stay
    }

    fn view(&mut self, m: &Model) -> Page {
        let t = &m.t;
        let mut b = Vec::new();
        let now = Message { mine: false, text: self.now.clone() };
        for x in self.said.iter().chain(self.work.iter().map(|_| &now)) {
            let (who, st) = if x.mine { (m.t("ask_you"), t.second) } else { (m.t("ask_model"), t.accent) };
            b.push(line(st, who));
            for l in safe(&x.text).trim().split('\n') {
                b.extend(fold(&m.g.say(l), t.text, m.cw()));
            }
            b.push(Line::default());
        }
        if self.work.is_some() && self.now.is_empty() {
            b.pop();
            b.push(row![t.second => m.t("ask_waits")]);
            b.push(m.spin());
        }
        if !self.end.is_empty() {
            b.extend(m.para(&m.g.say(&self.end), if self.bad { t.bad } else { t.second }));
        }
        if b.is_empty() {
            b.extend(m.para(&m.t("ask_what"), t.second));
        }
        // What was said above, where one writes always at the end.
        self.field.resize(m.cw().saturating_sub(4));
        let room = m.room().saturating_sub(self.field.height() + 2).max(1);
        self.at = self.at.min(b.len().saturating_sub(room));
        let from = b.len().saturating_sub(room + self.at);
        let mut b: Vec<Line> = b.drain(from..).take(room).collect();
        b.resize(room, Line::default());
        b.push(m.rule());
        let (l, (x, y)) = self.field.show();
        let cursor = Some((x + 2, b.len() + y));
        b.extend(l.into_iter().enumerate().map(|(i, s)| add(if i == 0 { m.mark(true).0 } else { "  ".into() }, line(t.text, m.g.say(&s)))));
        let follow = b.len();
        let keys = match self.work {
            Some(_) => vec![m.hint("PgUp PgDn", "key_scroll"), super::Hint(m.t("key_esc"), m.t("ask_cut"))],
            None => vec![m.enter_key("ask_send"), m.hint("PgUp PgDn", "key_scroll"), m.esc_key()],
        };
        Page { title: m.t("do_ask"), body: b, full: true, cursor, follow, keys, ..Page::default() }
    }
}
