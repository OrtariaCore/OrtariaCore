//! The screens of the terminal.  One is shown at a time; what works runs beside, and sends messages.
mod ask;
mod field;
mod input;
mod install;
pub mod look;
mod manage;
mod memory;
mod perf;
mod setup;

use std::{
    io::{self, BufWriter, Stdout, Write},
    sync::mpsc::{self, Receiver, RecvTimeoutError, Sender},
    thread::JoinHandle,
    time::{Duration, Instant},
};

use base::{App, Error, Result, Stop, core::Status, engine::Run, install::Event, stop, words::{Report, Row}};
use crossterm::{QueueableCommand, cursor, event as ev, execute, queue, terminal};
use ratatui::{Terminal, backend::CrosstermBackend, layout::Rect, style::Style};

use self::{input::Key, look::*};
use crate::row;

/// What happens, for the screens.
pub enum Msg {
    Key(Key),
    Paste(String),
    Size,
    Tick,
    /// The program must end.
    End,
    /// Of the search with this number.
    Rows(u64, Vec<Row>),
    Part(u64, Box<Report>),
    Report(u64, Box<Result<Report>>),
    Job(u64, Event),
    JobOver(u64, Result<Run>),
    /// What is said while the model answers, then the whole answer.
    Piece(u64, String),
    Answer(u64, base::chat::Answer, Result<()>),
    Status(Status),
    Doctor(String),
    /// What a model needs in memory, measured.
    Memory(u64, Box<Result<base::memory::Memory>>),
    /// A work of the management is over, and what it says.
    Done(Result<String>),
    Copied(bool),
}

/// Where to go after a message.
pub enum Go {
    Stay,
    /// Over the present screen, which comes back.
    Over(Box<dyn Screen>),
    /// In the place of the present screen.
    Swap(Box<dyn Screen>),
    /// Without what was before.
    To(Box<dyn Screen>),
    /// The first screen: the engine and its model.
    Home,
    Back,
    Quit,
}

fn over(s: impl Screen + 'static) -> Go {
    Go::Over(Box::new(s))
}

fn to(s: impl Screen + 'static) -> Go {
    Go::To(Box::new(s))
}

pub trait Screen {
    fn enter(&mut self, _: &mut Model) {}
    /// What was over it is gone.
    fn back(&mut self, m: &mut Model) {
        self.enter(m)
    }
    fn update(&mut self, m: &mut Model, msg: Msg) -> Go;
    fn view(&mut self, m: &Model) -> Page;
    /// The spinner turns.
    fn busy(&self) -> bool {
        false
    }
}

#[derive(Clone)]
pub struct Hint(pub String, pub String);

#[derive(Default)]
pub struct Page {
    pub title: String,
    pub right: String,
    /// The point before right is lit.
    pub live: bool,
    pub body: Vec<Line>,
    pub keys: Vec<Hint>,
    /// The line of the body to keep in sight.
    pub follow: usize,
    /// Its column and its line in the body.
    pub cursor: Option<(usize, usize)>,
    pub full: bool,
    pub bare: bool,
    /// At the right of the keys.
    pub note: String,
    pub bar: Option<usize>,
}

pub struct Model {
    pub app: App,
    pub stop: Stop,
    pub tx: Sender<Msg>,
    pub w: usize,
    pub h: usize,
    pub t: Theme,
    pub g: Glyphs,
    pub report: Option<Report>,
    /// Of the spinner.
    pub turn: usize,
    toast: Option<(String, Instant)>,
    /// The installation under way: it lives apart from its screen.
    job: Option<install::Job>,
    /// What must end properly before we leave: a model that starts.
    starts: Vec<JoinHandle<()>>,
    /// For the terminal itself, after the next image.
    raw: String,
    count: u64,
}

impl Model {
    fn new(app: App, tx: Sender<Msg>, dark: bool) -> Model {
        let env = |k: &str| std::env::var(k).ok();
        Model { app, stop: stop::signals().child(), tx, w: 80, h: 24, t: Theme::new(dark), g: Glyphs::new(env), report: None, turn: 0, toast: None, job: None, starts: Vec::new(), raw: String::new(), count: 0 }
    }

    /// A sentence, for the terminal there is.
    pub fn t(&self, key: &str) -> String {
        self.g.say(&self.app.t(key, &[]))
    }

    pub fn say(&self, key: &str, args: &[&dyn std::fmt::Display]) -> String {
        self.g.say(&self.app.t(key, args))
    }

    /// A number that was never given.
    pub fn next(&mut self) -> u64 {
        self.count += 1;
        self.count
    }

    /// Does something long beside.
    pub fn spawn(&self, f: impl FnOnce(App, Stop, Sender<Msg>) + Send + 'static) -> JoinHandle<()> {
        let (app, stop, tx) = (self.app.clone(), self.stop.clone(), self.tx.clone());
        std::thread::spawn(move || f(app, stop, tx))
    }

    /// The same, for what starts or stops a model: we do not leave before it has ended.
    pub fn work(&mut self, f: impl FnOnce(&App, &Stop) -> Result<String> + Send + 'static) {
        let t = self.spawn(move |app, stop, tx| drop(tx.send(Msg::Done(f(&app, &stop)))));
        self.starts.retain(|t| !t.is_finished());
        self.starts.push(t);
    }

    pub fn ask_status(&self) {
        self.spawn(|app, stop, tx| drop(tx.send(Msg::Status(app.status(&stop)))));
    }

    pub fn ask_doctor(&self) {
        self.spawn(|app, stop, tx| drop(tx.send(Msg::Doctor(crate::cli::doctor(&app, &stop)))));
    }

    pub fn toast(&mut self, s: String) {
        self.toast_for(s, Duration::from_millis(1500));
    }

    pub fn toast_for(&mut self, s: String, d: Duration) {
        self.toast = Some((s, Instant::now() + d));
    }

    pub fn oops(&mut self, e: &Error) {
        let s = self.g.say(&self.app.explain(e).title);
        self.toast(s);
    }

    /// Gives a text to the clipboard: the one of the system when it can be reached, and the one of the terminal, which does not say
    /// whether it took it.
    pub fn copy(&mut self, s: &str) {
        self.raw += &format!("\x1b]52;c;{}\x07", base64(s.as_bytes()));
        let s = s.to_string();
        self.spawn(move |_, _, tx| drop(tx.send(Msg::Copied(crate::clip::copy(&s)))));
    }

    /// The width of the content.
    pub fn cw(&self) -> usize {
        if self.w > 100 { 96 } else { self.w.saturating_sub(4).max(16) }
    }

    /// The height of the body of a full screen.
    pub fn room(&self) -> usize {
        self.h.saturating_sub(if self.h < 16 { 4 } else { 6 }).max(1)
    }

    pub fn spin(&self) -> Line {
        line(self.t.accent, self.g.spin[self.turn % self.g.spin.len()])
    }

    pub fn rule(&self) -> Line {
        line(self.t.rule, self.g.line.repeat(self.cw()))
    }

    pub fn dot(&self) -> String {
        format!(" {} ", self.g.dot)
    }

    pub fn cut(&self, l: Line, n: usize) -> Line {
        cut(l, n, self.g.tail)
    }

    pub fn cut_text(&self, s: &str, n: usize) -> String {
        cut_text(s, n, self.g.tail)
    }

    pub fn para(&self, s: &str, st: Style) -> Vec<Line> {
        fold(s, st, self.cw())
    }

    /// A problem: the mark, what it is, what to do.
    pub fn trouble(&self, title: &str, help: &str) -> Vec<Line> {
        let mut l = Vec::new();
        for (i, x) in fold(title, self.t.bold, self.cw() - 2).into_iter().enumerate() {
            l.push(add(line(self.t.bad, if i == 0 { "! " } else { "  " }), x));
        }
        if !help.is_empty() {
            l.extend(fold(help, self.t.second, self.cw() - 2).into_iter().map(|x| add("  ".into(), x)));
        }
        l
    }

    /// The chosen line of a list has the point before it.
    pub fn mark(&self, on: bool) -> (Line, Style) {
        if on { (line(self.t.strong, format!("{} ", self.g.point)), self.t.strong) } else { ("  ".into(), self.t.text) }
    }

    pub fn keys_move(&self, more: Vec<Hint>) -> Vec<Hint> {
        let up = match (self.g.plain, self.app.lang()) {
            (false, _) => "↑ ↓",
            (_, "fr") => "Haut/Bas",
            _ => "Up/Down",
        };
        std::iter::once(Hint(up.into(), self.t("key_choose"))).chain(more).collect()
    }

    pub fn enter_key(&self, does: &str) -> Hint {
        Hint(self.t("key_enter"), self.t(does))
    }

    pub fn hint(&self, key: &str, does: &str) -> Hint {
        Hint(key.into(), self.t(does))
    }

    pub fn esc_key(&self) -> Hint {
        Hint(self.t("key_esc"), self.t("back"))
    }

    /// A bar on one line; full is the part that is done.
    pub fn bar(&self, part: f64, w: usize) -> Line {
        let part = part.clamp(0.0, 1.0);
        if self.g.plain {
            let n = ((part * w as f64 + 0.5) as usize).min(w);
            return row![self.t.accent => "#".repeat(n), self.t.second => ".".repeat(w - n)];
        }
        let n = (part * w as f64 * 8.0).round() as usize;
        let (full, some) = (n / 8, n % 8);
        let mut l = row![self.t.accent => "█".repeat(full)];
        if some > 0 {
            l = add(l, line(self.t.accent.bg(self.t.p.rule), ["▏", "▎", "▍", "▌", "▋", "▊", "▉"][some - 1]));
        }
        add(l, line(Style::new().bg(self.t.p.rule), " ".repeat(w - full - (some > 0) as usize)))
    }

    fn header(&self, p: &Page) -> Line {
        let (w, t) = (self.cw(), &self.t);
        let right = if p.right.is_empty() {
            Line::default()
        } else if p.right.contains('/') {
            line(t.second, p.right.clone())
        } else {
            let sign = if p.live { line(t.good, self.g.live) } else { line(t.second, self.g.dead) };
            add(sign, line(t.text, format!(" {}", p.right)))
        };
        let name = if w < 50 { Line::default() } else { row![t.bold => "OrtariaCore", t.text => "   "] };
        let title = self.cut_text(&p.title, w.saturating_sub(name.width() + right.width() + 2));
        let l = add(name, line(t.text, title));
        add(pad(l, w.saturating_sub(right.width())), right)
    }

    fn footer(&self, p: &Page) -> Line {
        let (w, t) = (self.cw(), &self.t);
        let mut l: Vec<Line> = p.keys.iter().map(|k| row![t.text => &k.0[..], t.second => format!(" {}", k.1)]).collect();
        let join = |l: &[Line], gap: usize| {
            l.iter().enumerate().fold(Line::default(), |o, (i, x)| add(if i > 0 { add(o, line(t.text, " ".repeat(gap))) } else { o }, x.clone()))
        };
        if !p.note.is_empty() {
            // The keys that fit, then what is told at the right.
            loop {
                let x = join(&l, 3);
                let room = w as isize - (x.width() + wide(&p.note)) as isize;
                if room >= 3 {
                    return add(pad(x, w - wide(&p.note)), line(t.second, p.note.clone()));
                }
                if l.len() <= 1 {
                    return self.cut(x, w);
                }
                l.pop();
            }
        }
        loop {
            if l.len() <= 1 {
                return self.cut(join(&l, 0), w);
            }
            let room = w as isize - l.iter().map(Line::width).sum::<usize>() as isize;
            if room >= 3 * (l.len() as isize - 1) {
                // The last one is at the right.
                let gap = 5.min((room - 3) / 1.max(l.len() as isize - 2)).max(3) as usize;
                let last = l.pop().unwrap_or_default();
                return add(pad(join(&l, gap), w - last.width()), last);
            }
            l.remove(l.len() - 2); // too narrow: the least useful one goes
        }
    }

    /// The lines of the whole screen, where the body begins and ends, and the cursor.
    #[allow(clippy::type_complexity)]
    fn compose(&self, mut p: Page) -> (Vec<Line>, (usize, usize), Option<(usize, usize)>) {
        let h = if p.full { self.h } else { self.h.min(30) };
        let two = |l: Line| add("  ".into(), l);
        let mut l = match () {
            _ if p.bare => Vec::new(),
            _ if self.h < 16 => vec![two(self.header(&p)), two(self.rule())], // every line counts
            _ => vec![Line::default(), two(self.header(&p)), two(self.rule()), Line::default()],
        };
        let top = l.len();
        let room = h.saturating_sub(top + 2).max(1);
        let mut from = 0;
        let mut body = std::mem::take(&mut p.body);
        if body.len() > room {
            from = (p.follow + 3).saturating_sub(room).min(body.len() - room);
            let more = from + room < body.len();
            body = body.drain(from..from + room).collect();
            if room > 2 {
                let mut sign = |i: usize, s: &str| {
                    let x = std::mem::take(&mut body[i]);
                    body[i] = add(pad(self.cut(x, self.cw() - 2), self.cw() - 1), line(self.t.accent, s));
                };
                if from > 0 {
                    sign(0, self.g.up);
                }
                if more {
                    sign(room - 1, self.g.down);
                }
            }
        }
        l.extend(body.into_iter().map(two));
        l.resize(l.len().max(h.saturating_sub(2)), Line::default());
        // A message longer than the line takes the empty lines at the end, else what is above moves up.
        let foot = self.toast.as_ref().map_or_else(|| vec![self.footer(&p)], |(s, _)| fold(s, self.t.strong, self.cw()));
        for _ in 1..foot.len() {
            if l.len() > top + 1 {
                if l.last().is_some_and(|x| x.width() == 0) { drop(l.pop()) } else { drop(l.remove(top)); from += 1 }
            }
        }
        let end = l.len();
        l.push(two(self.rule()));
        l.extend(foot.into_iter().map(two));
        let cursor = p.cursor.and_then(|(x, y)| Some((x + 2, (y + top).checked_sub(from)?)));
        (l, (top, end), cursor)
    }
}

pub fn base64(b: &[u8]) -> String {
    const L: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut o = String::with_capacity(b.len() / 3 * 4 + 4);
    for c in b.chunks(3) {
        let n = c.iter().fold(0u32, |n, &x| n << 8 | x as u32) << (8 * (3 - c.len()));
        for i in 0..4 {
            o.push(if i <= c.len() { L[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    o
}

/// A list of actions with one chosen.
pub struct Menu<A> {
    pub at: usize,
    pub items: Vec<(String, A)>,
}

impl<A> Default for Menu<A> {
    fn default() -> Self {
        Menu { at: 0, items: Vec::new() }
    }
}

impl<A: Copy> Menu<A> {
    pub fn add(&mut self, says: String, a: A) {
        self.items.push((says, a));
    }

    /// Other lines, the same place.
    pub fn set(&mut self, items: Vec<(String, A)>) {
        self.items = items;
        self.at = self.at.min(self.items.len().saturating_sub(1));
    }

    /// Some: this one is taken.
    pub fn key(&mut self, k: &Key) -> Option<A> {
        let n = self.items.len();
        if n == 0 {
            return None;
        }
        self.at = match &k.low()[..] {
            "up" | "shift+tab" | "k" => (self.at + n - 1) % n,
            "down" | "tab" | "j" => (self.at + 1) % n,
            "home" => 0,
            "end" => n - 1,
            "enter" | "space" => return Some(self.items[self.at].1),
            _ => return None,
        };
        None
    }

    pub fn lines(&self, m: &Model) -> Vec<Line> {
        self.items.iter().enumerate().map(|(i, x)| {
            let (mark, st) = m.mark(i == self.at);
            add(mark, line(st, x.0.clone()))
        }).collect()
    }
}

/// Everything of ours that the terminal must forget when we leave.
fn restore() {
    let mut o = io::stdout();
    let _ = o.write_all(b"\x1b]9;4;0;0\x07\x1b]112\x07\x1b[?1006l\x1b[?1000l");
    #[cfg(unix)]
    let _ = execute!(o, ev::PopKeyboardEnhancementFlags);
    #[cfg(windows)]
    let _ = execute!(o, ev::DisableMouseCapture);
    let _ = execute!(o, ev::DisableBracketedPaste, terminal::EndSynchronizedUpdate, cursor::Show, terminal::LeaveAlternateScreen);
    let _ = terminal::disable_raw_mode();
}

struct Restore;

impl Drop for Restore {
    fn drop(&mut self) {
        restore();
    }
}

struct Tui {
    m: Model,
    stack: Vec<Box<dyn Screen>>,
    rx: Receiver<Msg>,
    term: Terminal<CrosstermBackend<BufWriter<Stdout>>>,
    profile: Profile,
    /// When the body began to appear.
    fade: Option<Instant>,
    fades: bool,
    bar: Option<usize>,
}

/// The engine and its model; while there is none, the computer and what suits it.
fn home(app: &App) -> Box<dyn Screen> {
    if app.current().is_some() || app.running().is_some() { Box::new(manage::Manage::default()) } else { Box::new(setup::Detect::default()) }
}

/// Shows the screens until the user leaves them.
pub fn run(app: App) -> Result<()> {
    let first = home(&app);
    let (tx, rx) = mpsc::channel();
    let me = std::thread::current().id();
    let before = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |i| {
        if std::thread::current().id() == me {
            restore();
            before(i);
        }
    }));
    terminal::enable_raw_mode()?;
    let _back = Restore;
    let mut out = io::stdout();
    execute!(out, terminal::EnterAlternateScreen, terminal::SetTitle("OrtariaCore"), cursor::Hide)?;
    let given = std::env::var("ORTARIA_THEME").ok().filter(|t| !t.is_empty()).unwrap_or_else(|| app.config().theme);
    let told = if matches!(&given[..], "light" | "dark") { input::Told { dark: Some(given == "dark"), ..Default::default() } } else { input::background() };
    let dark = told.dark.unwrap_or_else(|| match std::env::var("COLORFGBG") {
        Ok(s) if s.contains(';') => !s.ends_with(";7") && !s.ends_with(";15"),
        _ => true,
    });
    queue!(out, ev::EnableBracketedPaste)?;
    #[cfg(unix)]
    queue!(out, ev::PushKeyboardEnhancementFlags(ev::KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES))?;
    let m = Model::new(app, tx.clone(), dark);
    let profile = Profile::of(|k| std::env::var(k).ok());
    if profile > Profile::Sixteen && !m.g.plain {
        write!(out, "\x1b]12;{}\x07", if dark { "#A9BCFF" } else { "#002FA7" })?;
    }
    out.flush()?;
    for k in told.typed {
        let _ = tx.send(Msg::Key(k));
    }
    {
        let tx = tx.clone();
        std::thread::spawn(move || input::listen(tx, told.late));
    }
    let _told = stop::signals().then(move || drop(tx.send(Msg::End)));
    let fades = profile == Profile::True && std::env::var_os("ORTARIA_CALM").is_none_or(|s| s.is_empty()) && !m.app.config().calm;
    let term = Terminal::new(CrosstermBackend::new(BufWriter::with_capacity(1 << 16, io::stdout())))?;
    let mut t = Tui { m, stack: vec![first], rx, term, profile, fade: None, fades, bar: None };
    t.size();
    let done = t.turn();
    t.end();
    Ok(done?)
}

/// Between two images, at least.
const FRAME: Duration = Duration::from_millis(16);
const TICK: Duration = Duration::from_millis(120);
const FADE: Duration = Duration::from_millis(100);

impl Tui {
    fn size(&mut self) {
        if let Ok(s) = self.term.size() {
            (self.m.w, self.m.h) = (s.width as usize, s.height as usize);
        }
    }

    fn busy(&self) -> bool {
        self.stack.last().is_some_and(|s| s.busy())
    }

    fn turn(&mut self) -> io::Result<()> {
        if let Some(s) = self.stack.last_mut() {
            s.enter(&mut self.m);
        }
        let (mut dirty, mut now) = (true, true);
        let (mut drawn, mut tick) = (Instant::now(), Instant::now());
        loop {
            let t = Instant::now();
            if self.m.toast.as_ref().is_some_and(|x| x.1 <= t) {
                self.m.toast = None;
                dirty = true;
            }
            let busy = self.busy();
            if busy && t >= tick + TICK {
                tick = t;
                self.m.turn += 1;
                if !self.go(|s, m| s.update(m, Msg::Tick)) {
                    return Ok(());
                }
                dirty = true;
            }
            dirty |= self.fade.is_some();
            if dirty && (now || t >= drawn + FRAME) {
                self.draw()?;
                drawn = Instant::now();
                (dirty, now) = (false, false);
            }
            let mut until: Option<Instant> = self.m.toast.as_ref().map(|x| x.1);
            let mut sooner = |x: Instant| until = Some(until.map_or(x, |u| u.min(x)));
            if busy {
                sooner(tick + TICK);
            }
            if dirty || self.fade.is_some() {
                sooner(drawn + FRAME);
            }
            let msg = match until {
                None => self.rx.recv().map_err(|_| RecvTimeoutError::Disconnected),
                Some(u) => self.rx.recv_timeout(u.saturating_duration_since(Instant::now())),
            };
            match msg {
                Ok(msg) => {
                    now |= matches!(msg, Msg::Key(_) | Msg::Size | Msg::Paste(_));
                    dirty = true;
                    if !self.take(msg) {
                        return Ok(());
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
            }
        }
    }

    /// false: it is over.
    fn take(&mut self, msg: Msg) -> bool {
        match msg {
            Msg::End => return false,
            // Enter typed before we were there to read it comes as an end of line.
            Msg::Key(k) if matches!(&k.name[..], "ctrl+j" | "ctrl+enter") => {
                return self.go(|s, m| s.update(m, Msg::Key(input::Key { name: "enter".into(), text: None })));
            }
            Msg::Size => {
                self.size();
                // Not clear(): it asks the terminal for its cursor, and waits up to two seconds for an answer that our reading takes.
                let _ = self.term.resize(Rect::new(0, 0, self.m.w as u16, self.m.h as u16));
            }
            Msg::Copied(sure) => {
                let s = self.m.t(if sure { "copied" } else { "copied_maybe" });
                self.m.toast_for(s, Duration::from_millis(if sure { 1500 } else { 4000 }));
            }
            Msg::Job(..) | Msg::JobOver(..) => {
                if let Some(s) = install::take(&mut self.m, msg) {
                    // The screen of the installation gives its place, whatever was over it.
                    return self.go(|_, _| s);
                }
            }
            msg => return self.go(|s, m| s.update(m, msg)),
        }
        true
    }

    fn go(&mut self, f: impl FnOnce(&mut dyn Screen, &mut Model) -> Go) -> bool {
        let Some(s) = self.stack.last_mut() else { return false };
        match f(s.as_mut(), &mut self.m) {
            Go::Stay => return true,
            Go::Quit => return false,
            Go::Over(s) => self.stack.push(s),
            Go::Swap(s) => {
                self.stack.pop();
                self.stack.push(s);
            }
            Go::To(s) => self.stack = vec![s],
            Go::Home => self.stack = vec![home(&self.m.app)],
            Go::Back => {
                self.stack.pop();
                if let Some(s) = self.stack.last_mut() {
                    s.back(&mut self.m);
                    self.appear();
                    return true;
                }
                self.stack.push(home(&self.m.app));
            }
        }
        if let Some(s) = self.stack.last_mut() {
            s.enter(&mut self.m);
        }
        self.appear();
        true
    }

    /// The body comes in a tenth of a second; header and footer stay where they are.
    fn appear(&mut self) {
        if self.fades {
            self.fade = Some(Instant::now());
        }
    }

    fn draw(&mut self) -> io::Result<()> {
        let Some(s) = self.stack.last_mut() else { return Ok(()) };
        let page = s.view(&self.m);
        let bar = page.bar;
        let shown = self.fade.map_or(1.0, |t| (0.35 + 0.65 * t.elapsed().as_secs_f32() / FADE.as_secs_f32()).min(1.0));
        if shown >= 1.0 {
            self.fade = None;
        }
        let (lines, (top, end), cursor) = self.m.compose(page);
        let (t, profile) = (self.m.t, self.profile);
        self.term.backend_mut().queue(terminal::BeginSynchronizedUpdate)?;
        self.term.draw(|f| {
            let area = f.area();
            let buf = f.buffer_mut();
            for (y, l) in lines.iter().enumerate().take(area.height as usize) {
                buf.set_line(0, y as u16, l, area.width);
            }
            let (top, end) = ((top as u16).min(area.height), (end as u16).min(area.height));
            t.finish(buf, Rect { height: top, ..area }, profile, 1.0);
            t.finish(buf, Rect { y: top, height: end - top, ..area }, profile, shown);
            t.finish(buf, Rect { y: end, height: area.height - end, ..area }, profile, 1.0);
            if let Some((x, y)) = cursor.filter(|c| c.0 < area.width as usize && c.1 < area.height as usize) {
                f.set_cursor_position((x as u16, y as u16));
            }
        })?;
        let o = self.term.backend_mut();
        if bar != self.bar {
            self.bar = bar;
            match bar {
                Some(n) => write!(o, "\x1b]9;4;1;{n}\x07")?,
                None => o.write_all(b"\x1b]9;4;0;0\x07")?,
            }
        }
        o.write_all(std::mem::take(&mut self.m.raw).as_bytes())?;
        o.queue(terminal::EndSynchronizedUpdate)?;
        o.flush()
    }

    /// Ends what is under way: nothing that was written is lost.
    fn end(&mut self) {
        if let Some(j) = self.m.job.take() {
            j.end();
        }
        self.m.stop.stop();
        for t in std::mem::take(&mut self.m.starts) {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipboard_code() {
        assert_eq!(["", "a", "ab", "abc", "é…"].map(|s| base64(s.as_bytes())), ["", "YQ==", "YWI=", "YWJj", "w6nigKY="]);
    }
}
