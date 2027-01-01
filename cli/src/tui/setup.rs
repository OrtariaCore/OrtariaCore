//! From the first screen to the version that is chosen.
use base::{Result, i18n, words::{ModelView, Report, Row, Trouble}};

use super::{Go, Menu, Model, Msg, Page, Screen, install::start, look::*, manage::{Manage, Settings}, memory::Free, over};
use crate::row;

#[derive(Clone, Copy)]
enum Next {
    Best,
    List,
    Again,
    Copy,
    Settings,
}

/// What the computer has: each line comes as soon as it is known.
#[derive(Default)]
pub struct Detect {
    rows: Vec<Row>,
    r: Option<Report>,
    done: bool,
    err: Option<Trouble>,
    /// Of the search: an answer to an earlier one is not ours.
    n: u64,
    menu: Menu<Next>,
}

const ROWS: [(&str, &str); 8] = [
    ("card", "row_card"),
    ("card", "row_vram"),
    ("card", "row_bus"),
    ("computer", "row_cpu"),
    ("computer", "row_ram"),
    ("computer", "row_disk"),
    ("system", "row_system"),
    ("system", "row_driver"),
];

impl Detect {
    fn over(&mut self, m: &mut Model, r: Result<Report>) -> Go {
        self.done = true;
        let mut l = Vec::new();
        let mut add = |k: &str, n| l.push((m.t(k), n));
        match r {
            Err(e) => {
                self.err = Some(m.app.explain(&e));
                add("check_again", Next::Again);
                add("copy_doctor", Next::Copy);
            }
            Ok(r) => {
                if r.best.is_some() { add("see_advice", Next::Best) } else { add("see_models", Next::List) }
                add("check_again", Next::Again);
                if !r.problem.is_empty() {
                    add("copy_doctor", Next::Copy);
                }
                self.r = Some(r.clone());
                m.report = Some(r);
            }
        }
        l.push((m.t("settings"), Next::Settings));
        self.menu = Menu { at: 0, items: l };
        Go::Stay
    }
}

impl Screen for Detect {
    fn busy(&self) -> bool {
        !self.done
    }

    fn enter(&mut self, m: &mut Model) {
        let n = m.next();
        *self = Detect { n, ..Detect::default() };
        m.spawn(move |app, stop, tx| {
            let probe = { let tx = std::sync::Mutex::new(tx.clone()); move |_, l: &[Row]| if let Ok(tx) = tx.lock() { let _ = tx.send(Msg::Rows(n, l.to_vec())); } };
            let r = app.report(&stop, &probe, &|r| drop(tx.send(Msg::Part(n, Box::new(r.clone())))));
            let _ = tx.send(Msg::Report(n, Box::new(r)));
        });
    }

    fn back(&mut self, m: &mut Model) {
        // Its sentences may be in another language since, and a folder may have been given.
        if m.report.is_none() || self.r.as_ref().is_some_and(|r| !r.engine_says.is_empty()) {
            self.enter(m);
        }
    }

    fn update(&mut self, m: &mut Model, msg: Msg) -> Go {
        match msg {
            Msg::Rows(n, l) if n == self.n => self.rows.extend(l),
            Msg::Part(n, r) if n == self.n && !self.done => self.r = Some(*r),
            Msg::Report(n, r) if n == self.n && !self.done => return self.over(m, *r),
            Msg::Doctor(s) => m.copy(&s),
            Msg::Key(k) => match &k.low()[..] {
                "ctrl+c" => return Go::Quit,
                "esc" => return if m.app.current().is_some() { Go::Home } else { Go::Quit },
                "r" if self.done => self.enter(m),
                _ if self.done => match self.menu.key(&k) {
                    Some(Next::Best) => return over(Best::default()),
                    Some(Next::List) => return over(List::default()),
                    Some(Next::Again) => self.enter(m),
                    Some(Next::Copy) => m.ask_doctor(),
                    Some(Next::Settings) => return over(Settings::default()),
                    None => {}
                },
                _ => {}
            },
            _ => {}
        }
        Go::Stay
    }

    fn view(&mut self, m: &Model) -> Page {
        let (t, w) = (&m.t, m.cw());
        let mut b = Vec::new();
        let known = |name: &str| {
            let l = self.r.as_ref().map_or(&self.rows, |r| &r.rows);
            l.iter().find(|r| r.name == name)
        };
        let names: Vec<String> = ROWS.iter().map(|r| m.app.t(r.1, &[])).collect();
        for (i, (group, key)) in ROWS.iter().enumerate() {
            let mut mark = Line::default();
            if i == 0 || ROWS[i - 1].0 != *group {
                if i > 0 {
                    b.push(Line::default());
                }
                let l: Vec<Option<&Row>> = (0..8).filter(|&k| ROWS[k].0 == *group).map(|k| known(&names[k])).collect();
                mark = if l.iter().flatten().any(|r| r.bad) {
                    line(t.bad, "!")
                } else if l.iter().all(Option::is_some) {
                    line(t.accent, m.g.yes)
                } else if self.err.is_some() {
                    line(t.text, "!")
                } else {
                    m.spin()
                };
            }
            let v = match known(&names[i]) {
                Some(r) => line(t.text, m.g.say(&r.value)),
                None => line(t.second, if self.err.is_some() { "-".into() } else { m.t("searching") }),
            };
            let name = line(t.second, m.g.say(&names[i]));
            if w < 50 {
                b.extend([add(pad(mark, 3), name), add("   ".into(), m.cut(v, w - 3))]);
                continue;
            }
            let mut l = add(add(pad(mark, 3), pad(name, 22)), m.cut(v, w - 25));
            if let Some(r) = self.r.as_ref().filter(|_| w >= 74) {
                // What is free, drawn.
                let (free, total) = match (*key, r.pc.card()) {
                    ("row_vram", Some(g)) => (g.free_mib, g.total_mib),
                    ("row_ram", _) => (r.pc.ram_free_mib, r.pc.ram_total_mib),
                    _ => (-1, 0),
                };
                if total > 0 && free >= 0 {
                    l = add(pad(l, w - 14), m.bar(free as f64 / total as f64, 14));
                }
            }
            b.push(l);
        }
        b.push(Line::default());
        let leave = if m.app.current().is_some() { m.esc_key() } else { super::Hint(m.t("key_esc"), m.t("quit")) };
        let mut keys = vec![m.hint("R", "check_again"), leave.clone()];
        match (&self.err, &self.r) {
            (Some(e), _) => b.extend(m.trouble(&m.g.say(&e.title), &m.g.say(&e.help))),
            (_, Some(r)) if !r.problem.is_empty() => b.extend(m.trouble(&m.g.say(&r.problem), &m.g.say(&r.help))),
            (_, Some(r)) if self.done => {
                b.extend(m.para(&m.t(match r.choices.len() { 0 => "no_model", 1 => "one_model", _ => "several_models" }), t.text));
                if r.choices.is_empty() {
                    b.extend(m.para(&m.t("no_model_help"), t.second));
                }
                for x in [&r.experiment, &r.engine_says] {
                    if !x.is_empty() {
                        b.extend(m.trouble(&m.g.say(x), ""));
                    }
                }
            }
            (_, Some(_)) => b.push(add(add(m.spin(), "  ".into()), line(t.second, m.t("comparing")))),
            _ => {}
        }
        let mut follow = 0;
        if self.done {
            b.push(Line::default());
            follow = b.len() + self.menu.at;
            b.extend(self.menu.lines(m));
            keys = m.keys_move(vec![m.enter_key("continue"), m.hint("R", "check_again"), leave]);
        }
        Page { title: m.t("title_computer"), right: "1 / 4".into(), body: b, keys, follow, ..Page::default() }
    }
}

/// Pairs of a label and a value, two on a line when there is room.
fn facts(m: &Model, l: &[(String, String)]) -> Vec<Line> {
    let one = |x: &(String, String), a: usize, b: usize| add(pad(line(m.t.second, m.cut_text(&x.0, a - 1)), a), pad(line(m.t.text, x.1.clone()), b));
    if m.cw() < 74 {
        return l.iter().map(|x| one(x, 22, 0)).collect();
    }
    l.chunks(2).map(|x| {
        let s = one(&x[0], 20, 18);
        if let Some(y) = x.get(1) { add(s, one(y, 20, 0)) } else { s }
    }).collect()
}

/// What an answer of 300 words takes, and where it comes from.
fn time(m: &Model, v: &ModelView) -> Vec<Line> {
    let Some(s) = &v.speed else { return m.para(&m.t("no_speed"), m.t.bold) };
    let mut b = vec![line(m.t.strong, m.say("about_time", &[&s.time_300])), line(m.t.text, m.t("to_write"))];
    b.extend(m.para(&m.say("from_tests", &[&s.card]), m.t.second));
    if m.report.as_ref().is_some_and(|r| r.pc.os == "windows") {
        b.extend(m.para(&m.t("not_windows"), m.t.second));
    }
    b
}

/// What most people do not need.
fn tech(m: &Model, v: &ModelView) -> Vec<Line> {
    let mut b = facts(m, &[(m.t("row_ram"), m.g.say(&v.ram)), (m.t("context"), m.g.say(&v.context_text))]);
    let Some(s) = &v.speed else {
        b.push(row![m.t.second => fill(&m.t("speed"), 20), m.t.text => m.t("not_measured_")]);
        return b;
    };
    let n = |x: i64| m.say("rate", &[&i18n::number(m.app.lang(), x)]);
    b.extend(facts(m, &[(m.t("speed_text"), n(s.text)), (m.t("speed_code"), n(s.code)), (m.t("speed_read"), n(s.read))]));
    b.push(line(m.t.second, m.say("on_card", &[&s.card])));
    if !s.note.is_empty() {
        b.extend(m.para(&m.g.say(&s.note), m.t.second));
    }
    b
}

/// The model recommended.
#[derive(Default)]
struct Best {
    menu: Menu<bool>,
    help: bool,
    more: bool,
}

impl Screen for Best {
    fn enter(&mut self, m: &mut Model) {
        if let Some(v) = m.report.as_ref().and_then(|r| r.best.as_ref()) {
            self.menu.set(vec![(m.say("choose_it", &[&v.name]), true), (m.t("see_others"), false)]);
        }
    }

    fn update(&mut self, m: &mut Model, msg: Msg) -> Go {
        let Msg::Key(k) = msg else { return Go::Stay };
        match &k.low()[..] {
            "ctrl+c" => return Go::Quit,
            "esc" if self.help || self.more => (self.help, self.more) = (false, false),
            "esc" => return Go::Back,
            "?" => (self.help, self.more) = (!self.help, false),
            "tab" => (self.help, self.more) = (false, !self.more),
            _ => match self.menu.key(&k) {
                Some(true) => {
                    if let Some(v) = m.report.as_ref().and_then(|r| r.best.clone()) {
                        let id = v.id.clone();
                        return over(Version::new(v, &id));
                    }
                }
                Some(false) => return over(List::default()),
                None => {}
            },
        }
        Go::Stay
    }

    fn view(&mut self, m: &Model) -> Page {
        let Some((r, v)) = m.report.as_ref().and_then(|r| Some((r, r.best.as_ref()?))) else { return Page::default() };
        let t = &m.t;
        let mut b = vec![row![t.accent => m.g.yes, t.accent => " ", t.accent => m.t("for_you")], line(t.bold, m.g.say(&v.name))];
        b.extend(m.para(&m.g.say(&r.reason), t.text));
        b.push(Line::default());
        b.extend(time(m, v));
        b.push(Line::default());
        let mut l = format!("{}{}{}", m.say("to_download", &[&v.download]), m.dot(), m.say("on_disk", &[&v.disk]));
        if v.sees {
            let s = m.t("sees");
            if wide(&l) + 3 + wide(&s) <= m.cw() {
                l += &(m.dot() + &s);
            } else {
                b.push(line(t.text, s));
            }
        }
        b.extend(m.para(&l, t.text));
        if !v.note.is_empty() {
            b.extend(m.para(&m.g.say(&v.note), t.second));
        }
        b.push(Line::default());
        let mut follow = b.len() + self.menu.at;
        b.extend(self.menu.lines(m));
        if self.more {
            b.push(Line::default());
            b.extend(tech(m, v));
            follow = b.len();
        }
        if self.help {
            b.push(Line::default());
            b.extend(["figures_token", "figures_ctx", "figures_speed", "figures_ram", "time_how"].iter().flat_map(|k| m.para(&m.t(k), t.second)));
            follow = b.len();
        }
        let keys = m.keys_move(vec![m.enter_key("continue"), m.hint("Tab", "key_details"), m.hint("?", "key_figures"), m.esc_key()]);
        Page { title: m.t("title_recommended"), right: "2 / 4".into(), body: b, follow, keys, ..Page::default() }
    }
}

/// Every model.
#[derive(Default)]
struct List {
    at: usize,
    more: bool,
}

fn tags(m: &Model, v: &ModelView) -> String {
    let u = v.uncensored.as_ref();
    let mut l = Vec::new();
    if v.recommended {
        l.push(m.t("recommended"));
    }
    if v.current || u.is_some_and(|u| u.current) {
        l.push(m.t("in_use"));
    } else if v.installed || u.is_some_and(|u| u.installed) {
        l.push(m.t("installed"));
    }
    if l.is_empty() { String::new() } else { format!("   {}", l.join(&m.dot())) }
}

impl Screen for List {
    fn update(&mut self, m: &mut Model, msg: Msg) -> Go {
        let (Msg::Key(k), Some(r)) = (msg, &m.report) else { return Go::Stay };
        let n = r.choices.len() + r.others.len();
        match &k.low()[..] {
            "ctrl+c" => return Go::Quit,
            "esc" => return Go::Back,
            "up" | "k" => self.at = (self.at + n - 1) % n.max(1),
            "down" | "j" => self.at = (self.at + 1) % n.max(1),
            "tab" | "i" => self.more = !self.more,
            "enter" | "space" => {
                if let Some(v) = r.choices.iter().chain(&r.others).nth(self.at).filter(|v| v.ok || v.possible || v.installed) {
                    return over(Version::new(v.clone(), &v.id));
                }
            }
            _ => {}
        }
        Go::Stay
    }

    fn view(&mut self, m: &Model) -> Page {
        let Some(r) = &m.report else { return Page::default() };
        let (t, w) = (&m.t, m.cw());
        let l: Vec<&ModelView> = r.choices.iter().chain(&r.others).collect();
        let Some(v) = l.get(self.at) else { return Page::default() };
        let (large, mut b, mut follow) = (w >= 74, Vec::new(), 0);
        let speed = |v: &ModelView| v.speed.as_ref().map_or_else(|| m.t("not_measured"), |s| m.say("about_time", &[&s.time_300]));
        let columns = |a: &str, b: &str, c: &str, d: &str| format!("{}{}{}{}", fill(a, 13), right(b, 20), right(c, 15), right(d, 8));
        if large {
            let head = columns(&m.t("strong"), &m.t("time_300"), &m.t("col_download"), &m.t("row_disk"));
            b.extend([line(t.second, format!("  {}{head}", fill(&m.t("model"), 18))), Line::default()]);
        }
        for (i, v) in l.iter().enumerate() {
            // Three groups: now, once memory is freed, never here.
            let group = |v: &ModelView| if v.ok { "compatible" } else if v.possible { "possible" } else { "incompatible" };
            if i == 0 || group(l[i - 1]) != group(v) {
                if i > 0 {
                    b.push(Line::default());
                }
                b.push(line(t.second, format!("  {}", m.t(group(v)))));
            }
            let (mark, mut st) = m.mark(i == self.at);
            if i == self.at {
                follow = b.len();
            } else if !v.ok && !v.possible {
                st = t.second;
            }
            let name = add(mark, line(st, m.g.say(&v.name)));
            if large {
                let st = if v.ok || v.possible { t.text } else { t.second };
                b.push(add(pad(name, 20), line(st, columns(&m.t(&format!("strong_{}", v.kind)), &speed(v), &m.g.say(&v.download), &m.g.say(&v.disk)))));
            } else {
                b.extend([name, row![t.text => "  ", t.second => m.cut_text(&format!("{}{}{}", m.g.say(&v.download), m.dot(), speed(v)), w - 2)]]);
            }
            if !v.ok {
                b.extend(fold(&m.g.say(&v.why), t.second, w - 4).into_iter().map(|x| add("    ".into(), x)));
            }
        }
        b.push(Line::default());
        b.push(row![t.bold => m.g.say(&v.name), t.second => tags(m, v)]);
        b.extend(m.para(&m.g.say(&v.about), t.text));
        if !v.note.is_empty() {
            b.extend(m.para(&m.g.say(&v.note), t.text));
        }
        if self.more {
            b.push(Line::default());
            b.extend(tech(m, v));
            b.push(line(t.second, v.full_name.clone()));
            b.extend(m.para(&format!("{} {}  {}", m.t("license"), v.license, v.license_url), t.second));
            follow = b.len() - 1;
        } else if let Some(s) = &v.speed {
            b.extend(m.para(&m.say("from_tests", &[&s.card]), t.second));
        }
        let keys = m.keys_move(vec![m.enter_key("key_choose"), m.hint("Tab", "key_details"), m.esc_key()]);
        Page { title: m.t("which_model"), right: "2 / 4".into(), body: b, follow, keys, ..Page::default() }
    }
}

/// Normal or uncensored, then "Install".
pub struct Version {
    v: ModelView,
    /// 0 normal, 1 uncensored, 2 the button.
    at: usize,
    un: bool,
}

impl Version {
    fn new(v: ModelView, id: &str) -> Version {
        let un = v.uncensored.as_ref().is_some_and(|u| u.id == id && (u.ok || u.possible));
        Version { v, at: if un { 2 } else { 0 }, un }
    }

    fn can(&self) -> bool {
        self.v.uncensored.as_ref().is_some_and(|u| u.ok || u.possible)
    }

    fn step(&mut self, d: usize) {
        self.at = (self.at + d) % 3;
        if self.at == 1 && !self.can() {
            self.at = (self.at + d) % 3;
        }
    }
}

/// Why the engine cannot be had: nothing is brought then.
fn no_engine(m: &Model) -> Option<String> {
    let s = m.report.as_ref().map(|r| m.app.engine_state(&r.pc))?;
    match &s[..] {
        "there" => None,
        "not_built" | "missing" => Some(m.t(&format!("engine_{s}"))),
        _ => Some(m.t("engine_unpublished")),
    }
}

impl Screen for Version {
    fn update(&mut self, m: &mut Model, msg: Msg) -> Go {
        let Msg::Key(k) = msg else { return Go::Stay };
        match &k.low()[..] {
            "ctrl+c" => return Go::Quit,
            "esc" if self.at == 2 => self.at = self.un as usize,
            "esc" => return Go::Back,
            "up" | "k" | "shift+tab" => self.step(2),
            "down" | "j" | "tab" => self.step(1),
            "enter" | "space" if self.at < 2 => (self.un, self.at) = (self.at == 1, 2),
            "enter" | "space" => {
                if no_engine(m).is_some() {
                    return Go::Back;
                }
                let u = self.v.uncensored.as_ref().filter(|_| self.un);
                let (id, there) = u.map_or((&self.v.id, self.v.installed && !self.v.lacks_images), |u| (&u.id, u.installed));
                let Some(v) = m.app.catalog.variant(id).cloned() else { return Go::Stay };
                // What is there already is only started, once there is room for it.
                return match there {
                    true if self.v.possible => over(Free::new(v, false)),
                    true => Go::To(Box::new(Manage::starting(v, false))),
                    false => Go::Over(start(m, v)),
                };
            }
            _ => {}
        }
        Go::Stay
    }

    fn view(&mut self, m: &Model) -> Page {
        let (t, w) = (&m.t, m.cw());
        let mut b = m.para(&m.t("which_version"), t.text);
        b.push(Line::default());
        let mut follow = 0;
        let mut show = |b: &mut Vec<Line>, i: usize, on: bool, name: String, by: String, what: &[&str]| {
            let (mark, st) = m.mark(self.at == i);
            if self.at == i {
                follow = b.len() + 2;
            }
            b.push(add(mark, row![st => if on { m.g.on } else { m.g.off }, st => " ", st => name, t.second => format!("   {by}")]));
            b.extend(what.iter().flat_map(|k| fold(&m.t(k), t.second, w - 6)).map(|x| add("      ".into(), x)));
        };
        show(&mut b, 0, !self.un, m.t("normal"), m.t("by_default"), &["normal_what"]);
        b.push(Line::default());
        if self.can() {
            show(&mut b, 1, self.un, m.t("uncensored"), String::new(), &["uncensored_what", "uncensored_who"]);
        } else {
            b.push(line(t.second, format!("      {}{}{}", m.t("uncensored"), m.dot(), m.t("not_yet"))));
        }
        if m.h > 22 {
            b.push(Line::default());
        }
        b.push(m.rule());
        let u = self.v.uncensored.as_ref().filter(|_| self.un);
        let there = u.map_or(self.v.installed, |u| u.installed);
        let end = if there { m.t("installed") } else { m.say("to_download", &[&self.v.download]) };
        b.extend(m.para(&[m.g.say(&self.v.name), m.t(if self.un { "uncensored" } else { "normal" }), end].join(&m.dot()), t.text));
        b.extend(m.para(&format!("{} {}", m.t("license"), self.v.license), t.second));
        let mut button = if there { "do_start" } else { "install" };
        if let Some(why) = no_engine(m) {
            b.extend(m.trouble(&why, ""));
            button = "back";
        }
        b.push(Line::default());
        if self.at == 2 {
            follow = b.len();
        }
        let (mark, st) = m.mark(self.at == 2);
        b.push(add(mark, line(st, m.t(button))));
        let keys = m.keys_move(vec![m.enter_key(if self.at == 2 { button } else { "key_confirm" }), m.esc_key()]);
        Page { title: m.say("title_version", &[&self.v.name]), right: "3 / 4".into(), body: b, follow, keys, ..Page::default() }
    }
}
