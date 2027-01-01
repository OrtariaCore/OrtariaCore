//! A place to write in: one line that slides, or several that fold.
use std::ops::Range;

use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use super::input::Key;

#[derive(Default)]
pub struct Field {
    text: String,
    /// Where the next letter goes, in bytes.
    at: usize,
    /// The column that moving up and down tries to keep.
    column: Option<usize>,
    /// Several lines; else what is pasted becomes one.
    many: bool,
    /// Of the last time it was shown.
    width: usize,
    /// First row that is shown.
    top: usize,
}

const MOST_ROWS: usize = 8;

impl Field {
    pub fn new(many: bool) -> Field {
        Field { many, width: 80, ..Field::default() }
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn set(&mut self, s: impl Into<String>) {
        self.text = s.into();
        self.at = self.text.len();
        self.column = None;
    }

    pub fn clear(&mut self) {
        self.set("");
    }

    pub fn insert(&mut self, s: &str) {
        let mut s = s.replace("\r\n", "\n").replace('\r', "\n").replace('\t', "    ");
        s.retain(|c| c == '\n' || !base::text::hidden(c));
        if !self.many {
            s = s.trim_end_matches('\n').replace('\n', " ");
        }
        self.text.insert_str(self.at, &s);
        self.at += s.len();
        self.column = None;
    }

    fn before(&self) -> usize {
        self.text[..self.at].grapheme_indices(true).next_back().map_or(0, |g| g.0)
    }

    fn after(&self) -> usize {
        self.text[self.at..].graphemes(true).next().map_or(self.at, |g| self.at + g.len())
    }

    fn word_before(&self) -> usize {
        let l = self.text[..self.at].trim_end();
        l.rfind(char::is_whitespace).map_or(0, |i| i + l[i..].chars().next().map_or(1, char::len_utf8))
    }

    fn word_after(&self) -> usize {
        let l = &self.text[self.at..];
        let skip = l.len() - l.trim_start().len();
        l[skip..].find(char::is_whitespace).map_or(self.text.len(), |i| self.at + skip + i)
    }

    fn line(&self) -> Range<usize> {
        let from = self.text[..self.at].rfind('\n').map_or(0, |i| i + 1);
        from..self.text[self.at..].find('\n').map_or(self.text.len(), |i| self.at + i)
    }

    fn drop(&mut self, r: Range<usize>) {
        self.at = r.start;
        self.text.replace_range(r, "");
    }

    /// Does what a key asks; false: it is not for us.
    pub fn key(&mut self, k: &Key) -> bool {
        let keeps = matches!(&k.name[..], "up" | "down");
        match &k.name[..] {
            "left" | "ctrl+b" => self.at = self.before(),
            "right" | "ctrl+f" => self.at = self.after(),
            "ctrl+left" | "alt+left" | "alt+b" => self.at = self.word_before(),
            "ctrl+right" | "alt+right" | "alt+f" => self.at = self.word_after(),
            "home" | "ctrl+a" => self.at = self.line().start,
            "end" | "ctrl+e" => self.at = self.line().end,
            "ctrl+home" => self.at = 0,
            "ctrl+end" => self.at = self.text.len(),
            "backspace" | "ctrl+h" | "shift+backspace" => self.drop(self.before()..self.at),
            "delete" | "ctrl+d" => self.drop(self.at..self.after()),
            "ctrl+w" | "alt+backspace" | "ctrl+backspace" => self.drop(self.word_before()..self.at),
            "alt+d" | "ctrl+delete" | "alt+delete" => self.drop(self.at..self.word_after()),
            "ctrl+u" => self.drop(self.line().start..self.at),
            "ctrl+k" => self.drop(self.at..self.line().end),
            "alt+enter" | "shift+enter" | "ctrl+j" | "ctrl+enter" if self.many => self.insert("\n"),
            "up" | "down" if self.many => {
                let rows = self.rows();
                let y = self.row(&rows);
                let to = if k.name == "up" { y.checked_sub(1) } else { Some(y + 1).filter(|y| *y < rows.len()) };
                let Some(to) = to else { return false };
                let x = *self.column.get_or_insert_with(|| self.text[rows[y].start..self.at].width());
                let mut w = 0;
                let r = &rows[to];
                let last = to + 1 == rows.len() || rows[to + 1].start > r.end;
                self.at = r.end;
                for (i, g) in self.text[r.clone()].grapheme_indices(true) {
                    if w >= x || !last && r.start + i + g.len() == r.end {
                        self.at = r.start + i;
                        break;
                    }
                    w += g.width();
                }
            }
            _ => match k.text {
                Some(c) => self.insert(c.encode_utf8(&mut [0; 4])),
                None => return false,
            },
        }
        if !keeps {
            self.column = None;
        }
        true
    }

    /// The rows of the text: together they hold all of it but the ends of lines.
    fn rows(&self) -> Vec<Range<usize>> {
        let most = self.width.max(4);
        let mut l = Vec::new();
        let mut from = 0;
        for x in self.text.split('\n') {
            let (mut start, mut w, mut brk) = (0, 0, 0);
            for (i, g) in x.grapheme_indices(true) {
                let n = g.width();
                if g == " " {
                    brk = i + 1; // hangs at the end of the row
                } else if w + n >= most && i > start {
                    let end = if brk > start { brk } else { i };
                    l.push(from + start..from + end);
                    (start, w) = (end, x[end..i].width());
                }
                w += n;
            }
            l.push(from + start..from + x.len());
            from += x.len() + 1;
        }
        l
    }

    fn row(&self, rows: &[Range<usize>]) -> usize {
        rows.iter().rposition(|r| r.start <= self.at).unwrap_or(0)
    }

    pub fn height(&self) -> usize {
        if self.many { self.rows().len().min(MOST_ROWS) } else { 1 }
    }

    pub fn resize(&mut self, width: usize) {
        self.width = width;
    }

    /// The rows in sight, and the place of the cursor in them.
    pub fn show(&mut self) -> (Vec<String>, (usize, usize)) {
        if !self.many {
            // What is around the cursor.
            let (mut from, mut w) = (self.at, 0);
            for g in self.text[..self.at].graphemes(true).rev() {
                w += g.width();
                if w >= self.width.max(2) {
                    break;
                }
                from -= g.len();
            }
            let (mut end, mut w) = (from, 0);
            for g in self.text[from..].graphemes(true) {
                w += g.width();
                if w > self.width {
                    break;
                }
                end += g.len();
            }
            return (vec![self.text[from..end].into()], (self.text[from..self.at].width(), 0));
        }
        let rows = self.rows();
        let y = self.row(&rows);
        let h = rows.len().min(MOST_ROWS);
        self.top = self.top.clamp((y + 1).saturating_sub(h), y).min(rows.len() - h);
        let l = rows[self.top..self.top + h].iter().map(|r| self.text[r.clone()].into()).collect();
        (l, (self.text[rows[y].start..self.at].width().min(self.width.saturating_sub(1)), y - self.top))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn press(f: &mut Field, l: &[&str]) {
        for k in l {
            f.key(&Key { name: k.to_string(), text: None });
        }
    }

    #[test]
    fn written_and_corrected() {
        let mut f = Field::new(true);
        f.insert("un deux été👩‍💻");
        press(&mut f, &["backspace", "backspace"]);
        assert_eq!(f.text(), "un deux ét");
        press(&mut f, &["ctrl+w", "alt+left", "delete"]);
        assert_eq!(f.text(), "un eux ");
        press(&mut f, &["home", "alt+enter", "up"]);
        f.insert("a\r\nb\x1b\t.");
        assert_eq!(f.text(), "a\nb    .\nun eux ");
        press(&mut f, &["ctrl+u", "ctrl+k", "down", "end", "ctrl+left", "ctrl+u"]);
        assert_eq!(f.text(), "a\n\neux ");
        let mut f = Field::new(false);
        f.insert("deux\nlignes\n");
        assert_eq!(f.text(), "deux lignes");
        assert!(!f.key(&Key { name: "up".into(), text: None }));
    }

    /// A whole file pasted in the question: nothing waits.
    #[test]
    fn long_texts() {
        for many in [true, false] {
            let mut f = Field::new(many);
            let t = std::time::Instant::now();
            f.insert(&"un mot, puis d'autres\n".repeat(10_000));
            f.insert(&"x".repeat(100_000));
            f.show();
            press(&mut f, &["left"]);
            assert_eq!(f.show().1.0, if many { 99_999 % 79 } else { 79 });
            assert!(t.elapsed().as_millis() < 700, "{:?}", t.elapsed());
        }
    }

    #[test]
    fn folded_and_moved_in() {
        let mut f = Field::new(true);
        f.resize(10);
        f.set("un deux trois quatre\ncinq");
        assert_eq!(f.show(), (vec!["un deux ".into(), "trois ".into(), "quatre".into(), "cinq".into()], (4, 3)));
        press(&mut f, &["up"]);
        assert_eq!(f.show().1, (4, 2));
        press(&mut f, &["up", "up"]);
        assert_eq!(f.show().1, (4, 0));
        press(&mut f, &["end"]);
        f.set("x".repeat(100));
        assert_eq!((f.height(), f.show().1), (8, (1, 7)));
        for n in 1..30 {
            f.resize(n);
            f.set("日本語 du texte, et des mots-composés  avec   des blancs 👩‍💻 ");
            for _ in 0..80 {
                let (l, (x, y)) = f.show();
                assert!(y < l.len() && x < n.max(4) + 1, "{x} {y} in {l:?} of {n}");
                press(&mut f, &["left"]);
            }
        }
    }
}
