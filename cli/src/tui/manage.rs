//! The engine and its model, what is installed, the settings, the log.
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use base::{App, Result, Stop, catalog::Variant, core::Status, engine, i18n, install::Event, update::Newer, words::Trouble};
use serde_json::Number;

use super::{Go, Menu, Model, Msg, Page, Screen, ask::Ask, field::Field, look::*, memory::{Always, Free}, over, perf::Perf, setup::Detect, to};
use crate::row;

/// Asks for the folder of the models.
pub struct Folder {
    field: Field,
    bad: String,
}

/// A line to write in, at the top of a list.
pub fn under(m: &Model, f: &mut Field, says: &str) -> (Vec<Line>, Option<(usize, usize)>) {
    f.resize(m.cw().saturating_sub(4));
    let (l, (x, _)) = f.show();
    let text = if f.is_empty() { line(m.t.second, m.cut_text(says, m.cw() - 4)) } else { line(m.t.text, m.g.say(&l[0])) };
    (vec![add(m.mark(true).0, text), m.rule()], Some((x + 2, 0)))
}

impl Screen for Folder {
    fn enter(&mut self, m: &mut Model) {
        self.field.set(m.app.models_dir().to_string_lossy().into_owned());
    }

    fn update(&mut self, m: &mut Model, msg: Msg) -> Go {
        match msg {
            Msg::Paste(s) => self.field.insert(&s),
            Msg::Key(k) => match &k.name[..] {
                "ctrl+c" => return Go::Quit,
                "esc" => return Go::Back,
                "enter" => match m.app.set("models_dir", self.field.text().trim()) {
                    Ok(()) => {
                        m.report = None; // other models are there, and another disk
                        return Go::Back;
                    }
                    Err(e) => self.bad = m.g.say(&m.app.explain(&e).title),
                },
                _ => drop(self.field.key(&k)),
            },
            _ => {}
        }
        Go::Stay
    }

    fn view(&mut self, m: &Model) -> Page {
        let mut b = m.para(&m.t("folder_models_what"), m.t.text);
        b.push(Line::default());
        let y = b.len();
        let (l, c) = under(m, &mut self.field, "");
        b.extend(l);
        b.push(Line::default());
        if !self.bad.is_empty() {
            b.extend(m.trouble(&self.bad, ""));
        }
        Page { title: m.t("models_folder"), body: b, cursor: c.map(|c| (c.0, y)), keys: vec![m.enter_key("key_confirm"), m.esc_key()], ..Page::default() }
    }
}

#[derive(Clone, Copy)]
enum Set {
    Lang,
    Theme,
    Models,
    Port,
    Always,
    Back,
}

/// What `config` writes, for people.
#[derive(Default)]
pub struct Settings {
    menu: Menu<Set>,
    /// The port is being written.
    port: Option<Field>,
    bad: String,
}

impl Screen for Settings {
    fn enter(&mut self, m: &mut Model) {
        let c = m.app.config();
        let lang = if m.app.lang() == "fr" { "Français" } else { "English" };
        let theme = m.t(match &c.theme[..] { "dark" => "theme_dark", "light" => "theme_light", _ => "theme_auto" });
        let mut l = vec![
            (format!("{}  {}", m.t("language"), m.g.say(lang)), Set::Lang),
            (format!("{}  {theme}", m.t("theme")), Set::Theme),
            (format!("{}  {}", m.t("port"), m.app.port()), Set::Port),
            (m.t("models_folder"), Set::Models),
        ];
        if !c.close_before.is_empty() {
            l.push((m.t("close_before"), Set::Always));
        }
        l.push((m.t("back"), Set::Back));
        self.menu.set(l);
    }

    fn update(&mut self, m: &mut Model, msg: Msg) -> Go {
        let k = match (msg, &mut self.port) {
            (Msg::Paste(s), Some(f)) => {
                f.insert(&s);
                return Go::Stay;
            }
            (Msg::Key(k), _) => k,
            _ => return Go::Stay,
        };
        if let Some(f) = &mut self.port {
            match &k.name[..] {
                "ctrl+c" => return Go::Quit,
                "esc" => self.port = None,
                "enter" => match m.app.set("port", f.text().trim()) {
                    Ok(()) => (self.port, self.bad) = (None, String::new()),
                    Err(_) => self.bad = m.t("port_bad"),
                },
                _ => drop(f.key(&k)),
            }
            self.enter(m);
            return Go::Stay;
        }
        match &k.low()[..] {
            "ctrl+c" => return Go::Quit,
            "esc" => return Go::Back,
            _ => {}
        }
        let r = match self.menu.key(&k) {
            Some(Set::Lang) => {
                m.report = None; // its sentences are in the other language
                m.app.set("lang", if m.app.lang() == "fr" { "en" } else { "fr" })
            }
            Some(Set::Theme) => {
                let next = match &m.app.config().theme[..] { "" => "dark", "dark" => "light", _ => "" };
                if !next.is_empty() {
                    m.t = Theme::new(next == "dark");
                }
                m.app.set("theme", next)
            }
            Some(Set::Port) => {
                let mut f = Field::new(false);
                f.set(m.app.port().to_string());
                (self.port, self.bad) = (Some(f), String::new());
                Ok(())
            }
            Some(Set::Models) => return over(Folder { field: Field::new(false), bad: String::new() }),
            Some(Set::Always) => return over(Always::default()),
            Some(Set::Back) => return Go::Back,
            None => return Go::Stay,
        };
        if let Err(e) = r {
            m.oops(&e);
        }
        self.enter(m);
        Go::Stay
    }

    fn view(&mut self, m: &Model) -> Page {
        let under = |s: String| row![m.t.text => "  ", m.t.second => m.cut_text(&m.g.say(&safe(&s)), m.cw() - 2)];
        let (mut b, mut follow, mut cursor) = (Vec::new(), 0, None);
        for (i, l) in self.menu.lines(m).into_iter().enumerate() {
            if i == self.menu.at {
                follow = b.len();
            }
            b.push(l);
            match self.menu.items[i].1 {
                Set::Models => b.push(under(m.app.models_dir().to_string_lossy().into_owned())),
                Set::Always => b.push(under(m.app.config().close_before.into_iter().map(|x| x.name).collect::<Vec<_>>().join(", "))),
                Set::Port => {
                    if let Some(f) = &mut self.port {
                        f.resize(10);
                        let (l, (x, _)) = f.show();
                        cursor = Some((x + 4, b.len()));
                        b.push(row![m.t.text => "    ", m.t.strong => l[0].clone()]);
                    } else {
                        b.push(under(m.t("port_what")));
                    }
                    if !self.bad.is_empty() {
                        b.extend(m.trouble(&self.bad, ""));
                    }
                }
                _ => {}
            }
            b.push(Line::default());
        }
        b.extend(m.para(&m.say("settings_file", &[&m.app.dir.join("config.json").display()]), m.t.second));
        Page { title: m.t("settings"), body: b, follow, cursor, keys: m.keys_move(vec![m.enter_key("key_change"), m.esc_key()]), ..Page::default() }
    }
}

#[derive(Clone, Copy)]
enum Act {
    Ask,
    Stop,
    Start,
    Change,
    Memory,
    Perf,
    Address,
    Installed,
    Logs,
    Update,
    Settings,
    Doctor,
    Quit,
}

/// What is asked before it is done.
enum Before {
    Stop,
    Update(Newer),
}

/// The first screen once a model is there: what runs, where it answers, and everything else.
#[derive(Default)]
pub struct Manage {
    menu: Menu<Act>,
    /// Somebody has chosen a line: until then the first one is, whatever comes before the others.
    moved: bool,
    st: Status,
    doing: String,
    /// How far a download is.
    far: Arc<Mutex<String>>,
    ask: Option<(Before, Menu<bool>)>,
    bad: Option<Trouble>,
    /// To start at once, and whether lack of RAM does not stop it.
    first: Option<(Arc<Variant>, bool)>,
    /// What the search of an update found.
    new: Arc<Mutex<Option<Newer>>>,
}

pub fn locked<T>(s: &Mutex<T>) -> MutexGuard<'_, T> {
    s.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Writes how far a work is.
fn tells(far: Arc<Mutex<String>>) -> impl Fn(Event) {
    move |e| *locked(&far) = if e.total > 0 { format!("  {} %", e.done.saturating_mul(100) / e.total) } else { String::new() }
}

impl Manage {
    pub fn starting(v: Arc<Variant>, anyway: bool) -> Manage {
        Manage { first: Some((v, anyway)), ..Manage::default() }
    }

    fn work(&mut self, m: &mut Model, says: &str, f: impl FnOnce(&App, &Stop) -> Result<String> + Send + 'static) {
        (self.doing, self.bad) = (m.t(says), None);
        *locked(&self.far) = String::new();
        m.work(f);
    }

    fn start(&mut self, m: &mut Model, v: Option<Arc<Variant>>, anyway: bool) {
        self.work(m, "starting", move |app, stop| {
            app.start(stop, v.clone(), anyway, &|_| {})?;
            if let Some(v) = v.filter(|v| v.id != app.config().model) {
                app.change(|c| c.model = v.id.clone())?;
            }
            Ok(app.ram_said())
        });
    }

    fn items(&mut self, m: &Model) {
        let mut l = Vec::new();
        if self.st.running {
            l.extend([("do_ask", Act::Ask), ("copy_address", Act::Address), ("do_stop", Act::Stop)]);
        } else if self.st.installed {
            l.push(("do_start", Act::Start));
        }
        l.push(("change_model", Act::Change));
        if self.st.installed {
            l.extend([("do_memory", Act::Memory), ("perf_mode", Act::Perf), ("models_here", Act::Installed)]);
        }
        l.extend([("logs", Act::Logs), ("look_update", Act::Update), ("settings", Act::Settings), ("diagnosis", Act::Doctor), ("quit", Act::Quit)]);
        // The same line stays chosen when others come before it.
        let was = self.menu.items.get(self.menu.at).map(|x| x.1 as usize);
        self.menu.set(l.into_iter().map(|(k, a)| (m.t(k), a)).collect());
        if let Some(i) = self.menu.items.iter().position(|x| Some(x.1 as usize) == was) {
            self.menu.at = if self.moved { i } else { 0 };
        }
    }

    fn act(&mut self, m: &mut Model, a: Act) -> Go {
        match a {
            Act::Ask => return over(Ask::new()),
            Act::Stop => self.ask = Some((Before::Stop, Menu { at: 0, items: vec![(m.t("cancel"), false), (m.t("do_stop"), true)] })),
            Act::Start => self.start(m, None, false),
            Act::Change => return to(Detect::default()),
            Act::Memory => {
                if let Some(v) = m.app.catalog.variant(&self.st.model).cloned() {
                    return over(Free::new(v, false));
                }
            }
            Act::Perf => return over(Perf::default()),
            Act::Address => m.copy(&self.st.url.clone()),
            Act::Installed => return over(Installed::default()),
            Act::Logs => return over(Text::logs()),
            Act::Update => {
                let new = self.new.clone();
                self.work(m, "searching", move |app, stop| {
                    let n = app.newest(stop)?;
                    let says = if n.newer { String::new() } else { app.t("update_none", &[&n.current]) };
                    *locked(&new) = Some(n).filter(|n| n.newer);
                    Ok(says)
                });
            }
            Act::Settings => return over(Settings::default()),
            Act::Doctor => return over(Text::default()),
            Act::Quit => return Go::Quit,
        }
        Go::Stay
    }
}

impl Screen for Manage {
    fn busy(&self) -> bool {
        !self.doing.is_empty() || self.st.state == "starting"
    }

    fn enter(&mut self, m: &mut Model) {
        self.items(m);
        if let Some((v, anyway)) = self.first.take() {
            self.start(m, Some(v), anyway);
        }
        m.ask_status();
    }

    fn update(&mut self, m: &mut Model, msg: Msg) -> Go {
        match msg {
            Msg::Tick if self.doing.is_empty() && m.turn % 8 == 0 => m.ask_status(),
            Msg::Status(s) => {
                self.st = s;
                self.items(m);
            }
            Msg::Done(r) => {
                self.doing.clear();
                match r {
                    Err(e) if e.waits().is_some_and(|id| m.app.catalog.variant(id).is_some()) => return over(Free::after(m, &e)),
                    Err(e) => self.bad = Some(m.app.explain(&e)),
                    Ok(s) if !s.is_empty() => m.toast_for(m.g.say(&s), std::time::Duration::from_secs(6)),
                    Ok(_) => {}
                }
                if let Some(n) = locked(&self.new).take() {
                    self.ask = Some((Before::Update(n), Menu { at: 0, items: vec![(m.t("cancel"), false), (m.t("do_update"), true)] }));
                }
                m.ask_status();
            }
            Msg::Key(k) => match &k.low()[..] {
                "ctrl+c" => return Go::Quit,
                _ if !self.doing.is_empty() => {}
                k if self.ask.is_some() && k == "esc" => self.ask = None,
                _ if self.ask.is_some() => {
                    let Some(yes) = self.ask.as_mut().and_then(|a| a.1.key(&k)) else { return Go::Stay };
                    match self.ask.take() {
                        Some((Before::Stop, _)) if yes => self.work(m, "stopping", |app, _| app.stop().map(|_| String::new())),
                        Some((Before::Update(n), _)) if yes => {
                            let far = self.far.clone();
                            self.work(m, "updating", move |app, stop| app.update(stop, &n, true, &tells(far)).map(|_| app.t("update_done", &[&n.latest])));
                        }
                        _ => {}
                    }
                }
                "esc" | "q" => return Go::Quit,
                _ => {
                    self.moved = true;
                    if let Some(a) = self.menu.key(&k) {
                        return self.act(m, a);
                    }
                }
            },
            _ => {}
        }
        Go::Stay
    }

    fn view(&mut self, m: &Model) -> Page {
        let (t, st) = (&m.t, &self.st);
        let name = if st.name.is_empty() { m.t("no_model_yet") } else { [m.g.say(&st.name), m.t(if st.uncensored { "uncensored" } else { "normal" })].join(&m.dot()) };
        let mut f = vec![("model", name)];
        if st.running {
            f.extend([("context", m.say("tokens", &[&i18n::number(m.app.lang(), st.context)])), ("address", st.url.clone()), ("model_name", st.api_model.clone())]);
        } else if !st.name.is_empty() {
            f.push(("address", format!("http://127.0.0.1:{}/v1", st.port)));
        }
        let mut b: Vec<Line> = f.into_iter().map(|(k, v)| row![t.second => fill(&m.t(k), 28), t.text => v]).collect();
        b.push(Line::default());
        let mut follow = 0;
        if !self.doing.is_empty() {
            b.push(add(m.spin(), line(t.text, format!(" {}{}", self.doing, locked(&self.far)))));
        } else if let Some((what, a)) = &self.ask {
            match what {
                Before::Stop => b.extend(m.trouble(&m.t("stop_ask"), "")),
                Before::Update(n) => b.extend(m.trouble(&m.say("update_there", &[&n.latest, &n.current]), &if st.running { m.t("stops_model") } else { String::new() })),
            }
            b.push(Line::default());
            follow = b.len() + a.at;
            b.extend(a.lines(m));
        } else {
            if let Some(e) = &self.bad {
                b.extend(m.trouble(&m.g.say(&e.title), &m.g.say(&e.help)));
                b.push(Line::default());
            }
            follow = b.len() + self.menu.at;
            b.extend(self.menu.lines(m));
        }
        let state = if self.st.state.is_empty() { "stopped" } else { self.st.state };
        let keys = m.keys_move(vec![m.enter_key("key_confirm"), m.hint("Q", "quit")]);
        Page { title: m.t("manage"), right: m.t(state), live: st.running, body: b, follow, keys, ..Page::default() }
    }
}

/// The models that are on the disk, and how to take one away.
#[derive(Default)]
struct Installed {
    at: usize,
    ask: Option<Menu<bool>>,
    doing: bool,
}

impl Screen for Installed {
    fn busy(&self) -> bool {
        self.doing
    }

    fn update(&mut self, m: &mut Model, msg: Msg) -> Go {
        let l = m.app.all_installed();
        match msg {
            Msg::Done(r) => {
                self.doing = false;
                m.report = None;
                match r {
                    Ok(s) => m.toast_for(s, std::time::Duration::from_secs(4)),
                    Err(e) => m.oops(&e),
                }
                if m.app.all_installed().is_empty() {
                    return Go::Home;
                }
                self.at = 0;
            }
            Msg::Key(k) => match &k.low()[..] {
                "ctrl+c" => return Go::Quit,
                _ if self.doing => {}
                x if self.ask.is_some() && x == "esc" => self.ask = None,
                _ if self.ask.is_some() => {
                    let Some(yes) = self.ask.as_mut().and_then(|a| a.key(&k)) else { return Go::Stay };
                    self.ask = None;
                    if let Some(v) = l.get(self.at).cloned().filter(|_| yes) {
                        self.doing = true;
                        m.work(move |app, _| {
                            let n = app.remove_model(&v)?;
                            Ok(app.t("cli_removed", &[&v.title(app.lang()), &i18n::size(app.lang(), n)]))
                        });
                    }
                }
                "esc" => return Go::Back,
                "up" | "k" => self.at = (self.at + l.len()) % (l.len() + 1),
                "down" | "j" => self.at = (self.at + 1) % (l.len() + 1),
                "enter" | "space" if self.at == l.len() => return Go::Back,
                "enter" | "space" => self.ask = Some(Menu { at: 0, items: vec![(m.t("cancel"), false), (m.t("do_remove"), true)] }),
                _ => {}
            },
            _ => {}
        }
        Go::Stay
    }

    fn view(&mut self, m: &Model) -> Page {
        let (t, lang) = (&m.t, m.app.lang());
        let (l, now) = (m.app.all_installed(), m.app.current().map(|v| v.id.clone()));
        let mut b = m.para(&m.t("models_here_what"), t.text);
        b.push(Line::default());
        let mut follow = b.len() + self.at;
        for (i, v) in l.iter().enumerate() {
            let (mark, st) = m.mark(i == self.at);
            let used = if now.as_ref() == Some(&v.id) { format!("   {}", m.t("in_use")) } else { String::new() };
            let name = [m.g.say(v.title(lang)), m.app.version_name(Some(v))].join(&m.dot());
            b.push(add(mark, row![st => fill(&m.cut_text(&name, 40), 41), t.text => right(&m.g.say(&i18n::size(lang, m.app.bytes(v))), 9), t.second => used]));
        }
        let (mark, st) = m.mark(self.at == l.len());
        b.push(add(mark, line(st, m.t("back"))));
        if self.doing {
            b.extend([Line::default(), m.spin()]);
        }
        if let (Some(a), Some(v)) = (&self.ask, l.get(self.at)) {
            b.push(Line::default());
            b.extend(m.trouble(&m.say("cli_remove_ask", &[&v.title(lang)]).replace(" (o/n)", "").replace(" (y/n)", ""), ""));
            follow = b.len() + a.at;
            b.extend(a.lines(m));
        }
        Page { title: m.t("models_here"), body: b, follow, keys: m.keys_move(vec![m.enter_key("do_remove"), m.esc_key()]), ..Page::default() }
    }
}

/// How another program asks, to copy.
pub fn curl_example(url: &str, model: &str, ask: &str, penalty: Option<&Number>) -> String {
    let q = |s: &str| serde_json::to_string(s).unwrap_or_default();
    let penalty = penalty.map(|p| format!(r#","presence_penalty":{p}"#)).unwrap_or_default();
    let b = format!(r#"{{"model":{}{penalty},"messages":[{{"role":"user","content":{}}}]}}"#, q(model), q(ask));
    if cfg!(windows) {
        // cmd and PowerShell do not know the simple quote alike: this one goes in both.
        return format!("curl.exe {url}/chat/completions -H \"Content-Type: application/json\" -d \"{}\"", b.replace('"', "\\\""));
    }
    format!("curl {url}/chat/completions \\\n  -H 'Content-Type: application/json' \\\n  -d '{}'", b.replace('\'', r"'\''").replacen(",\"messages\"", ",\n       \"messages\"", 1).replacen(",\"content\"", ",\n       \"content\"", 1)) // short lines
}

pub fn python_example(url: &str, model: &str, ask: &str, penalty: Option<&Number>) -> String {
    let penalty = penalty.map(|p| format!("    presence_penalty={p},\n")).unwrap_or_default();
    format!(
        "from openai import OpenAI\n\nclient = OpenAI(base_url={url:?}, api_key=\"local\")\nanswer = client.chat.completions.create(\n    model={model:?},\n{penalty}    messages=[{{\"role\": \"user\",\n               \"content\": {ask:?}}}],\n)\nprint(answer.choices[0].message.content)\n"
    )
}

/// The log of the engine, or the diagnosis.
#[derive(Default)]
pub struct Text {
    log: bool,
    lines: Option<Vec<String>>,
    text: String,
    /// Lines from the end for a log, from the top otherwise.
    at: usize,
}

impl Text {
    pub fn logs() -> Text {
        Text { log: true, ..Text::default() }
    }

    fn read(&mut self, m: &Model) {
        let l: Vec<String> = engine::tail(&m.app.log_file(), 1000).iter().map(|x| m.g.say(&safe(x))).collect();
        self.text = l.join("\n");
        self.lines = Some(l);
    }
}

impl Screen for Text {
    fn busy(&self) -> bool {
        self.lines.is_none() || self.log
    }

    fn enter(&mut self, m: &mut Model) {
        if self.log { self.read(m) } else { m.ask_doctor() }
    }

    fn update(&mut self, m: &mut Model, msg: Msg) -> Go {
        let room = m.room() as isize;
        match msg {
            Msg::Tick if self.log && self.at == 0 && m.turn % 8 == 0 => self.read(m),
            Msg::Doctor(s) => {
                self.text = safe(&s);
                self.lines = Some(m.g.say(&self.text).trim_end().split('\n').map(Into::into).collect());
            }
            Msg::Key(k) => {
                let d = match &k.low()[..] {
                    "ctrl+c" => return Go::Quit,
                    "esc" | "q" | "enter" => return Go::Back,
                    "c" => {
                        m.copy(&self.text.clone());
                        0
                    }
                    "up" | "k" => -1,
                    "down" | "j" => 1,
                    "pgup" => -room,
                    "pgdown" | "space" => room,
                    _ => 0,
                };
                let most = self.lines.as_ref().map_or(0, Vec::len) as isize - room;
                self.at = (self.at as isize + if self.log { -d } else { d }).clamp(0, most.max(0)) as usize;
            }
            _ => {}
        }
        Go::Stay
    }

    fn view(&mut self, m: &Model) -> Page {
        let room = m.room();
        let b = match &self.lines {
            None => vec![m.spin()],
            Some(l) if l.is_empty() => vec![line(m.t.second, m.t("no_logs"))],
            Some(l) => {
                let most = l.len().saturating_sub(room);
                let from = if self.log { most.saturating_sub(self.at) } else { self.at.min(most) };
                l[from..l.len().min(from + room)].iter().map(|x| line(m.t.text, m.cut_text(x, m.cw()))).collect()
            }
        };
        let keys = vec![m.hint("C", "copy"), m.hint("PgUp PgDn", "key_scroll"), m.esc_key()];
        Page { title: m.t(if self.log { "logs" } else { "diagnosis" }), body: b, full: true, keys, ..Page::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn examples_to_copy() {
        let s = curl_example("http://u", "m", "l'eau", None);
        assert!(if cfg!(windows) { s.contains(r#"\"l'eau\""#) } else { s.contains(r#""content":"l'\''eau""#) }, "{s}");
        assert!(python_example("http://u", "m", "a\"b", Some(&Number::from(0))).contains("presence_penalty=0,"));
    }
}
