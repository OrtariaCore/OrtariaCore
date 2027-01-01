//! The colours, the signs, and what is done with a line before it is shown.
use ratatui::{buffer::Buffer, layout::Rect, style::{Color, Modifier, Style}};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

pub type Line = ratatui::text::Line<'static>;
pub type Span = ratatui::text::Span<'static>;

/// The colours of the charter, for each background.
#[derive(Clone, Copy)]
pub struct Palette {
    pub bg: Color,
    pub text: Color,
    pub accent: Color,
    pub second: Color,
    pub rule: Color,
    pub good: Color,
    pub warn: Color,
    pub bad: Color,
}

const fn c(x: u32) -> Color {
    Color::Rgb((x >> 16) as u8, (x >> 8) as u8, x as u8)
}

const ON_DARK: Palette = Palette { bg: c(0x060608), text: c(0xf2f3f7), accent: c(0xa9bcff), second: c(0xa9adbc), rule: c(0x393e4c), good: c(0x83dcb5), warn: c(0xf2c680), bad: c(0xff9d99) };
const ON_LIGHT: Palette = Palette { bg: c(0xf2f3f7), text: c(0x10121a), accent: c(0x002fa7), second: c(0x535a6c), rule: c(0xc6cbd9), good: c(0x126746), warn: c(0x805000), bad: c(0xae272d) };

/// The colours that a terminal can show.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub enum Profile {
    Mono,
    Sixteen,
    Many,
    True,
}

impl Profile {
    pub fn of(env: impl Fn(&str) -> Option<String>) -> Profile {
        let get = |k: &str| env(k).unwrap_or_default().to_lowercase();
        let (term, more) = (get("TERM"), get("COLORTERM"));
        if !get("NO_COLOR").is_empty() {
            Profile::Mono
        } else if term == "linux" {
            Profile::Sixteen
        } else if more.contains("truecolor") || more.contains("24bit") || !get("WT_SESSION").is_empty() || cfg!(windows) && term.is_empty() || ["direct", "kitty", "ghostty", "alacritty", "wezterm", "foot"].iter().any(|x| term.contains(x)) {
            Profile::True
        } else if term.contains("256") {
            Profile::Many
        } else {
            Profile::Sixteen
        }
    }
}

#[derive(Clone, Copy)]
pub struct Theme {
    pub p: Palette,
    pub text: Style,
    pub bold: Style,
    pub accent: Style,
    pub strong: Style,
    pub second: Style,
    pub rule: Style,
    pub good: Style,
    pub bad: Style,
}

impl Theme {
    pub fn new(dark: bool) -> Theme {
        let p = if dark { ON_DARK } else { ON_LIGHT };
        let s = |c| Style::new().fg(c);
        let text = Style::new(); // the terminal's own colour
        let b = Modifier::BOLD;
        Theme { p, text, bold: text.add_modifier(b), accent: s(p.accent), strong: s(p.accent).add_modifier(b), second: s(p.second), rule: s(p.rule), good: s(p.good), bad: s(p.bad).add_modifier(b) }
    }

    /// Colours a part of the screen for the terminal there is.  shown goes from 0 to 1 while a screen appears; at 1 nothing is mixed.
    pub fn finish(&self, buf: &mut Buffer, area: Rect, profile: Profile, shown: f32) {
        if profile == Profile::True && shown >= 1.0 {
            return;
        }
        for y in area.top()..area.bottom() {
            for x in area.left()..area.right() {
                let cell = &mut buf[(x, y)];
                if shown < 1.0 {
                    let to = if cell.fg == Color::Reset { self.p.text } else { cell.fg };
                    cell.fg = mix(self.p.bg, to, shown);
                }
                match profile {
                    Profile::True => {}
                    Profile::Many => (cell.fg, cell.bg) = (many(cell.fg), many(cell.bg)),
                    Profile::Sixteen => (cell.fg, cell.bg) = (self.sixteen(cell.fg), self.sixteen(cell.bg)),
                    Profile::Mono => (cell.fg, cell.bg) = (Color::Reset, Color::Reset),
                }
            }
        }
    }

    fn sixteen(&self, c: Color) -> Color {
        let (p, dark) = (&self.p, self.p.bg == ON_DARK.bg);
        let l = [
            (p.accent, Color::LightBlue, Color::Blue),
            (p.second, Color::Gray, Color::DarkGray),
            (p.rule, Color::DarkGray, Color::Gray),
            (p.good, Color::LightGreen, Color::Green),
            (p.warn, Color::LightYellow, Color::Yellow),
            (p.bad, Color::LightRed, Color::Red),
        ];
        l.iter().find(|x| x.0 == c).map_or(Color::Reset, |x| if dark { x.1 } else { x.2 })
    }
}

fn mix(a: Color, b: Color, part: f32) -> Color {
    let (Color::Rgb(r, g, bl), Color::Rgb(x, y, z)) = (a, b) else { return b };
    let m = |a: u8, b: u8| (a as f32 + (b as f32 - a as f32) * part) as u8;
    Color::Rgb(m(r, x), m(g, y), m(bl, z))
}

/// The nearest of the 256 colours.
fn many(c: Color) -> Color {
    let Color::Rgb(r, g, b) = c else { return c };
    let step = |x: u8| if x < 48 { 0 } else if x < 115 { 1 } else { (x - 35) / 40 };
    let level = |n: u8| if n == 0 { 0 } else { 55 + 40 * n as i32 };
    let far = |x: i32, y: i32, z: i32| (x - r as i32).pow(2) + (y - g as i32).pow(2) + (z - b as i32).pow(2);
    let (x, y, z) = (step(r), step(g), step(b));
    let grey = ((r as i32 + g as i32 + b as i32) / 3 - 3).clamp(0, 238) / 10;
    let v = 8 + 10 * grey.min(23);
    if far(v, v, v) < far(level(x), level(y), level(z)) { Color::Indexed(232 + grey.min(23) as u8) } else { Color::Indexed(16 + 36 * x + 6 * y + z) }
}

/// The drawn characters, and what stands for them without Unicode.
pub struct Glyphs {
    pub point: &'static str,
    pub yes: &'static str,
    pub wait: &'static str,
    pub on: &'static str,
    pub off: &'static str,
    pub line: &'static str,
    pub live: &'static str,
    pub dead: &'static str,
    pub dot: &'static str,
    pub up: &'static str,
    pub down: &'static str,
    pub tail: &'static str,
    pub spin: &'static [&'static str],
    pub plain: bool,
    no_accents: bool,
}

const DRAWN: Glyphs = Glyphs { point: "›", yes: "✓", wait: "·", on: "(●)", off: "(○)", line: "─", live: "●", dead: "○", dot: "·", up: "↑", down: "↓", tail: "…", spin: &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧"], plain: false, no_accents: false };
const PLAIN: Glyphs = Glyphs { point: ">", yes: "[x]", wait: "[ ]", on: "(x)", off: "( )", line: "-", live: "*", dead: "-", dot: "-", up: "^", down: "v", tail: "~", spin: &["|", "/", "-", "\\"], plain: true, no_accents: false };

impl Glyphs {
    pub fn new(env: impl Fn(&str) -> Option<String>) -> Glyphs {
        let get = |k: &str| env(k).unwrap_or_default();
        match get("ORTARIA_ASCII").as_str() {
            "1" => return Glyphs { no_accents: true, ..PLAIN },
            "0" => return DRAWN,
            _ => {}
        }
        if cfg!(windows) {
            // The old console has none of these signs; the terminal of Windows 11 has them all.
            return if ["WT_SESSION", "TERM_PROGRAM", "TERM"].iter().all(|k| get(k).is_empty()) { PLAIN } else { DRAWN };
        }
        let l = ["LC_ALL", "LC_CTYPE", "LANG"].map(get).into_iter().find(|l| !l.is_empty()).unwrap_or_default().to_lowercase();
        let no_accents = !l.contains("utf-8") && !l.contains("utf8");
        if no_accents || get("TERM") == "linux" { Glyphs { no_accents, ..PLAIN } } else { DRAWN }
    }

    /// Prepares a text for the terminal there is.
    pub fn say(&self, s: &str) -> String {
        if !self.plain {
            return s.into();
        }
        let mut o = String::with_capacity(s.len());
        for c in s.chars() {
            let by = match c {
                '…' => "...",
                '’' | '‘' => "'",
                '“' | '”' | '«' | '»' => "\"",
                '–' | '—' | '·' | '•' | '─' => "-",
                '→' => "->",
                '←' => "<-",
                '↑' => "^",
                '↓' => "v",
                '\u{202f}' | '\u{a0}' => " ",
                '›' => ">",
                '✓' | '×' => "x",
                '≤' => "<=",
                '≥' => ">=",
                '│' => "|",
                'œ' if self.no_accents => "oe",
                'Œ' if self.no_accents => "OE",
                'æ' if self.no_accents => "ae",
                '€' if self.no_accents => "EUR",
                '°' if self.no_accents => "o",
                c if self.no_accents && !c.is_ascii() => {
                    let low = base::text::fold(&c.to_string());
                    let d = low.chars().next().filter(char::is_ascii).unwrap_or('?');
                    o.push(if c.is_uppercase() { d.to_ascii_uppercase() } else { d });
                    continue;
                }
                c => {
                    o.push(c);
                    continue;
                }
            };
            o.push_str(by);
        }
        o
    }
}

/// Takes out of a text that we did not write everything that could command the terminal.
pub fn safe(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    let mut l = s.chars().peekable();
    while let Some(c) = l.next() {
        match c {
            '\x1b' => match l.next() {
                Some('[') => while l.next().is_some_and(|c| !('@'..='~').contains(&c)) {},
                Some(']' | 'P' | 'X' | '^' | '_') => {
                    while let Some(c) = l.next() {
                        if c == '\x07' || c == '\x1b' && l.next_if_eq(&'\\').is_some() {
                            break;
                        }
                    }
                }
                _ => {}
            },
            '\n' => o.push(c),
            '\t' => o.push(' '),
            c if base::text::hidden(c) => {}
            c => o.push(c),
        }
    }
    o
}

pub fn wide(s: &str) -> usize {
    s.width()
}

pub fn line(st: Style, s: impl Into<String>) -> Line {
    Line::from(Span::styled(s.into(), st))
}

/// Several pieces on one line.
#[macro_export]
macro_rules! row {
    ($($st:expr => $s:expr),* $(,)?) => { $crate::tui::look::Line::from(vec![$($crate::tui::look::Span::styled(String::from($s), $st)),*]) };
}

pub fn add(mut l: Line, more: Line) -> Line {
    l.spans.extend(more.spans);
    l
}

pub fn pad(mut l: Line, n: usize) -> Line {
    let k = n.saturating_sub(l.width());
    if k > 0 {
        l.spans.push(" ".repeat(k).into());
    }
    l
}

pub fn fill(s: &str, n: usize) -> String {
    format!("{s}{}", " ".repeat(n.saturating_sub(wide(s))))
}

pub fn right(s: &str, n: usize) -> String {
    format!("{}{s}", " ".repeat(n.saturating_sub(wide(s))))
}

/// Ends what is too long with the sign of what is cut.
pub fn cut(l: Line, n: usize, tail: &str) -> Line {
    if l.width() <= n {
        return l;
    }
    let mut left = n.saturating_sub(wide(tail));
    let mut o = Line::default();
    for s in l.spans {
        let mut t = String::new();
        let mut over = false;
        for g in s.content.graphemes(true) {
            let w = g.width();
            if w > left {
                over = true;
                break;
            }
            left -= w;
            t.push_str(g);
        }
        if over && n > 0 {
            t.push_str(tail);
        }
        o.spans.push(Span::styled(t, s.style));
        if over {
            break;
        }
    }
    o
}

pub fn cut_text(s: &str, n: usize, tail: &str) -> String {
    cut(line(Style::new(), s), n, tail).spans.into_iter().map(|s| s.content.into_owned()).collect()
}

/// Folds a line on the spaces, and after a hyphen; what has none is cut where it must be.
pub fn wrap(l: Line, most: usize) -> Vec<Line> {
    let most = most.max(8);
    if l.width() <= most && !l.spans.iter().any(|s| s.content.contains('\n')) {
        return vec![l];
    }
    let cells: Vec<(&str, Style, usize)> = l.spans.iter().flat_map(|s| s.content.graphemes(true).map(|g| (g, s.style, g.width()))).collect();
    let mut out: Vec<Line> = Vec::new();
    let give = |out: &mut Vec<Line>, from: usize, to: usize| {
        let mut o = Line::default();
        for (g, st, _) in &cells[from..to] {
            match o.spans.last_mut() {
                Some(s) if s.style == *st => s.content.to_mut().push_str(g),
                _ => o.spans.push(Span::styled(g.to_string(), *st)),
            }
        }
        out.push(o);
    };
    let (mut from, mut w, mut brk, mut i) = (0, 0, None::<(usize, usize)>, 0);
    while i < cells.len() {
        let (g, _, n) = cells[i];
        if g == "\n" || g == "\r\n" {
            give(&mut out, from, i);
            (from, w, brk) = (i + 1, 0, None);
        } else if g == " " {
            // A space that does not fit goes with the end of the line.
            let start = brk.filter(|b| b.1 == i && cells[i - 1].0 == " ").map_or(i, |b| b.0);
            brk = Some((start, i + 1));
            w += 1;
        } else if w + n > most && i > from {
            let (end, next) = brk.filter(|b| b.0 > from).unwrap_or((i, i));
            give(&mut out, from, end);
            (from, brk) = (next, None);
            w = cells[from..i].iter().map(|c| c.2).sum::<usize>();
            continue;
        } else {
            w += n;
            if g == "-" && i > from && cells[i - 1].0 != " " {
                brk = Some((i + 1, i + 1));
            }
        }
        i += 1;
    }
    if from < cells.len() || out.is_empty() || cells.last().is_some_and(|c| c.0 == "\n") {
        let end = brk.filter(|b| b.1 == cells.len() && b.0 > from && w > most).map_or(cells.len(), |b| b.0);
        give(&mut out, from, end);
    }
    out
}

pub fn fold(s: &str, st: Style, most: usize) -> Vec<Line> {
    wrap(line(st, s), most)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(l: &Line) -> String {
        l.spans.iter().map(|s| &*s.content).collect()
    }

    fn folded(s: &str, n: usize) -> Vec<String> {
        fold(s, Style::new(), n).iter().map(text).collect()
    }

    #[test]
    fn lines_are_folded() {
        assert_eq!(folded("un deux trois quatre", 9), ["un deux", "trois", "quatre"]);
        assert_eq!(folded("abcdefghijkl mn", 8), ["abcdefgh", "ijkl mn"]);
        assert_eq!(folded("a\n\n  b\n", 20), ["a", "", "  b", ""]);
        assert_eq!(folded("12345678 90", 8), ["12345678", "90"]);
        assert_eq!(folded("celui-ci va", 8), ["celui-ci", "va"]);
        assert_eq!(folded("日本語日本語", 8), ["日本語日", "本語"]);
        assert_eq!(folded("", 8), [""]);
        for n in 8..40 {
            for l in folded("Le modèle répond    sur votre ordinateur, sans-internet : https://exemple.org/une/adresse/longue 👩‍💻👩‍💻 fin   ", n) {
                assert!(wide(&l) <= n, "{l:?} is wider than {n}");
            }
        }
    }

    #[test]
    fn lines_are_cut() {
        assert_eq!(cut_text("bonjour", 7, "…"), "bonjour");
        assert_eq!(cut_text("bonjour", 5, "…"), "bonj…");
        assert_eq!(cut_text("日本語", 4, "…"), "日…");
        assert_eq!(cut_text("bonjour", 0, "…"), "");
        assert_eq!((right("é", 3), fill("é", 3)), ("  é".into(), "é  ".into()));
    }

    #[test]
    fn nothing_commands_the_terminal() {
        assert_eq!(safe("a\x1b[31mb\x1b]52;c;AAAA\x07c\x1b]0;x\x1b\\d\te\r\nf\x07\u{202e}g\u{9b}31m"), "abcd e\nfg31m");
        assert_eq!(safe("fin\x1b"), "fin");
    }

    #[test]
    fn plain_signs() {
        let g = Glyphs { no_accents: true, ..PLAIN };
        assert_eq!(g.say("Été… « cœur » → 3 €\u{202f}日"), "Ete... \" coeur \" -> 3 EUR ?");
        assert_eq!(PLAIN.say("Été…"), "Été...");
        let env = |l: &'static [(&str, &str)]| move |k: &str| l.iter().find(|x| x.0 == k).map(|x| x.1.to_string());
        if cfg!(unix) {
            assert!(Glyphs::new(env(&[("LANG", "C")])).no_accents && !Glyphs::new(env(&[("LANG", "fr_FR.UTF-8")])).plain);
            assert!(Glyphs::new(env(&[("LANG", "fr_FR.UTF-8"), ("TERM", "linux")])).plain);
        }
        for (l, want) in [(&[("TERM", "xterm-256color")][..], Profile::Many), (&[("TERM", "linux"), ("COLORTERM", "truecolor")], Profile::Sixteen), (&[("TERM", "xterm"), ("COLORTERM", "truecolor")], Profile::True), (&[("NO_COLOR", "1"), ("TERM", "xterm")], Profile::Mono)] {
            assert_eq!(Profile::of(|k: &str| l.iter().find(|x| x.0 == k).map(|x| x.1.to_string())), want);
        }
        assert_eq!(many(c(0xffffff)), Color::Indexed(231));
        assert_eq!(many(c(0x808080)), Color::Indexed(244));
    }
}
