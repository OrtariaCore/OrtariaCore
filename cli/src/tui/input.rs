//! What the terminal says: keys, pasted texts, the wheel, its background.
use std::{sync::mpsc::Sender, time::Duration};

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

use super::Msg;

/// A key by its name, "ctrl+c", "alt+left", "enter", "a", and the letter that it writes.
#[derive(Clone, Debug, PartialEq)]
pub struct Key {
    pub name: String,
    pub text: Option<char>,
}

impl Key {
    /// The name, whatever the capitals: for what is not a text.
    pub fn low(&self) -> String {
        if self.text.is_some() { self.name.to_lowercase() } else { self.name.clone() }
    }
}

fn key(e: &KeyEvent) -> Option<Key> {
    if e.kind == KeyEventKind::Release {
        return None;
    }
    let mut m = e.modifiers;
    let mut text = None;
    let name = match e.code {
        KeyCode::Char(c) => {
            let (ctrl, alt) = (m.contains(KeyModifiers::CONTROL), m.contains(KeyModifiers::ALT));
            // AltGr is both, on Windows: it writes a letter.
            if ctrl == alt && (!ctrl || cfg!(windows) && !c.is_ascii_alphanumeric()) {
                text = Some(c);
                m = KeyModifiers::NONE;
            }
            m.remove(KeyModifiers::SHIFT);
            if c == ' ' { "space".into() } else if text.is_some() { c.to_string() } else { c.to_lowercase().to_string() }
        }
        KeyCode::Enter => "enter".into(),
        KeyCode::Esc => "esc".into(),
        KeyCode::Backspace => "backspace".into(),
        KeyCode::Tab => "tab".into(),
        KeyCode::BackTab => {
            m.insert(KeyModifiers::SHIFT);
            "tab".into()
        }
        KeyCode::Left => "left".into(),
        KeyCode::Right => "right".into(),
        KeyCode::Up => "up".into(),
        KeyCode::Down => "down".into(),
        KeyCode::Home => "home".into(),
        KeyCode::End => "end".into(),
        KeyCode::PageUp => "pgup".into(),
        KeyCode::PageDown => "pgdown".into(),
        KeyCode::Delete => "delete".into(),
        KeyCode::F(n) => format!("f{n}"),
        _ => return None,
    };
    let mut o = String::new();
    for (k, w) in [(KeyModifiers::CONTROL, "ctrl+"), (KeyModifiers::ALT, "alt+"), (KeyModifiers::SHIFT, "shift+")] {
        if m.contains(k) {
            o += w;
        }
    }
    Some(Key { name: o + &name, text })
}

/// Reads what the terminal says until the program ends.  late: it did not tell its background yet, and can still do so.
pub fn listen(tx: Sender<Msg>, late: bool) {
    let mut eats = Eats { late, on: false, seen: 0 };
    let mut next = None;
    loop {
        let e = match next.take().map_or_else(event::read, Ok) {
            Ok(e) => e,
            Err(_) => {
                let _ = tx.send(Msg::End);
                return;
            }
        };
        let msg = match e {
            Event::Key(k) => {
                let Some(k) = key(&k).filter(|k| !eats.key(k)) else { continue };
                if burst(k, &mut next).into_iter().any(|m| tx.send(m).is_err()) {
                    return;
                }
                continue;
            }
            Event::Paste(s) => Msg::Paste(s),
            Event::Resize(..) => Msg::Size,
            _ => continue,
        };
        if tx.send(msg).is_err() {
            return;
        }
    }
}

/// Windows says no more than the keys when a text is pasted: many at once, with an end of line inside, are a text and not a question.
#[cfg(windows)]
fn burst(k: Key, next: &mut Option<Event>) -> Vec<Msg> {
    if k.text.is_none() {
        return vec![Msg::Key(k)];
    }
    let mut l = vec![k];
    while event::poll(Duration::ZERO).unwrap_or(false) {
        let Ok(e) = event::read() else { break };
        match &e {
            Event::Key(x) if x.kind == KeyEventKind::Release => {}
            Event::Key(x) if matches!(x.code, KeyCode::Char(_) | KeyCode::Enter | KeyCode::Tab) => match key(x) {
                Some(x) if x.text.is_some() || matches!(&x.name[..], "enter" | "tab") => l.push(x),
                _ => {
                    *next = Some(e);
                    break;
                }
            },
            _ => {
                *next = Some(e);
                break;
            }
        }
    }
    let last = l.iter().rposition(|k| k.text.is_some()).unwrap_or(0);
    if l[..last].iter().any(|k| k.name == "enter") {
        return vec![Msg::Paste(l.iter().map(|k| k.text.unwrap_or(if k.name == "tab" { '\t' } else { '\n' })).collect())];
    }
    l.into_iter().map(Msg::Key).collect()
}

#[cfg(unix)]
fn burst(k: Key, _: &mut Option<Event>) -> Vec<Msg> {
    vec![Msg::Key(k)]
}

/// Takes away the background that a slow terminal tells after we stopped waiting: ESC ] 11 ; rgb:… ESC \ comes as keys.
struct Eats {
    late: bool,
    on: bool,
    seen: usize,
}

impl Eats {
    fn key(&mut self, k: &Key) -> bool {
        if self.on {
            self.seen += 1;
            self.on = !matches!(&k.name[..], "alt+\\" | "ctrl+g") && self.seen < 40;
            return true;
        }
        self.on = self.late && k.name == "alt+]";
        self.late &= !self.on;
        self.on
    }
}

/// What the terminal told about its background, and what was typed meanwhile.
#[derive(Default)]
pub struct Told {
    pub dark: Option<bool>,
    /// The answer can still come.
    pub late: bool,
    pub typed: Vec<Key>,
}

/// The second question is one that every terminal answers: when its answer comes, there is nothing more to wait for.
const ASK: &[u8] = b"\x1b]11;?\x1b\\\x1b[c";
const PATIENCE: Duration = Duration::from_millis(150);

/// Asks the terminal for its background: dark or not.
#[cfg(unix)]
pub fn background() -> Told {
    use std::io::Write;
    let mut out = std::io::stdout();
    if out.write_all(ASK).and_then(|_| out.flush()).is_err() {
        return Told::default();
    }
    let end = std::time::Instant::now() + PATIENCE;
    let mut b = Vec::new();
    let late = loop {
        let left = end.saturating_duration_since(std::time::Instant::now()).as_millis() as i32;
        let mut p = libc::pollfd { fd: 0, events: libc::POLLIN, revents: 0 };
        if left <= 0 || unsafe { libc::poll(&mut p, 1, left) } <= 0 {
            break true;
        }
        let mut x = [0u8; 256];
        let n = unsafe { libc::read(0, x.as_mut_ptr().cast(), x.len()) };
        if n <= 0 {
            break false;
        }
        b.extend_from_slice(&x[..n as usize]);
        if b.windows(3).position(|w| w == b"\x1b[?").is_some_and(|i| b[i..].contains(&b'c')) {
            break false;
        }
    };
    let s = String::from_utf8_lossy(&b);
    Told { dark: told(&s), late, typed: typed(&s) }
}

/// The console of Windows tells it by its table of colours; its new terminal answers the question.
#[cfg(windows)]
pub fn background() -> Told {
    use std::io::Write;
    use windows_sys::Win32::System::Console::{CONSOLE_SCREEN_BUFFER_INFOEX, GetConsoleScreenBufferInfoEx, GetStdHandle, STD_OUTPUT_HANDLE};
    if std::env::var_os("WT_SESSION").is_none() {
        let dark = unsafe {
            let mut i: CONSOLE_SCREEN_BUFFER_INFOEX = std::mem::zeroed();
            i.cbSize = size_of::<CONSOLE_SCREEN_BUFFER_INFOEX>() as u32;
            (GetConsoleScreenBufferInfoEx(GetStdHandle(STD_OUTPUT_HANDLE), &mut i) != 0).then(|| {
                let c = i.ColorTable[(i.wAttributes >> 4 & 15) as usize];
                dark([c & 255, c >> 8 & 255, c >> 16 & 255].map(|x| x as f32 / 255.0))
            })
        };
        return Told { dark, ..Told::default() };
    }
    let mut out = std::io::stdout();
    if out.write_all(ASK).and_then(|_| out.flush()).is_err() {
        return Told::default();
    }
    let end = std::time::Instant::now() + PATIENCE;
    let mut s = String::new();
    while event::poll(end.saturating_duration_since(std::time::Instant::now())).unwrap_or(false) {
        let Ok(Event::Key(k)) = event::read() else { continue };
        if k.kind == KeyEventKind::Release {
            continue;
        }
        if k.modifiers == KeyModifiers::ALT {
            s.push('\x1b');
        }
        match k.code {
            KeyCode::Char('g') if k.modifiers == KeyModifiers::CONTROL => s.push('\x07'),
            KeyCode::Char(c) => s.push(c),
            KeyCode::Esc => s.push('\x1b'),
            KeyCode::Enter => s.push('\r'),
            _ => {}
        }
        if s.split_once("\x1b[?").is_some_and(|x| x.1.contains('c')) {
            return Told { dark: told(&s), late: false, typed: typed(&s) };
        }
    }
    Told { dark: told(&s), late: true, typed: typed(&s) }
}

/// The letters that are not in the answers of the terminal.
fn typed(s: &str) -> Vec<Key> {
    super::look::safe(&s.replace('\r', "\n")).chars().map(|c| if c == '\n' { Key { name: "enter".into(), text: None } } else { Key { name: if c == ' ' { "space".into() } else { c.into() }, text: Some(c) } }).collect()
}

fn dark([r, g, b]: [f32; 3]) -> bool {
    0.299 * r + 0.587 * g + 0.114 * b < 0.5
}

fn told(s: &str) -> Option<bool> {
    let s = s.split("]11;rgb").nth(1)?.split_once(':')?.1;
    let mut l = s.split(|c: char| c != '/' && !c.is_ascii_hexdigit()).next()?.split('/').map(|w| {
        let most = (1u32 << (4 * w.len().min(4))) - 1;
        u32::from_str_radix(w, 16).ok().filter(|_| w.len() <= 4).map(|x| x as f32 / most as f32)
    });
    Some(dark([l.next()??, l.next()??, l.next()??]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        for (code, m, want, text) in [
            (KeyCode::Char('c'), KeyModifiers::CONTROL, "ctrl+c", None),
            (KeyCode::Char('Q'), KeyModifiers::SHIFT, "Q", Some('Q')),
            (KeyCode::Char(' '), KeyModifiers::NONE, "space", Some(' ')),
            (KeyCode::Enter, KeyModifiers::ALT, "alt+enter", None),
            (KeyCode::BackTab, KeyModifiers::NONE, "shift+tab", None),
            (KeyCode::Left, KeyModifiers::ALT, "alt+left", None),
        ] {
            assert_eq!(key(&KeyEvent::new(code, m)), Some(Key { name: want.into(), text }));
        }
    }

    #[test]
    fn backgrounds() {
        assert_eq!(told("\x1b]11;rgb:ffff/ffff/ffff\x1b\\\x1b[?62;c"), Some(false));
        assert_eq!(told("\x1b]11;rgb:1e/1e/2e\x07"), Some(true));
        assert_eq!(told("\x1b[?62;c"), None);
        assert_eq!(told("\x1b]11;rgb:zz"), None);
        let k: Vec<String> = typed("a\x1b]11;rgb:1e/1e/2e\x07 \x1b[?62;c\r").into_iter().map(|k| k.name).collect();
        assert_eq!(k, ["a", "space", "enter"]);
        // Said too late, it does not go in the question.
        let mut e = Eats { late: true, on: false, seen: 0 };
        let k = |s: &str| Key { name: s.into(), text: None };
        assert!(!e.key(&k("a")));
        for x in ["alt+]", "1", "1", ";", "r", "g", "b", "alt+\\"] {
            assert!(e.key(&k(x)), "{x}");
        }
        assert!(!e.key(&k("a")) && !e.key(&k("alt+]")));
    }
}
