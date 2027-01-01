//! Every sentence that the user reads, in French and in English, for the terminal, the window and the installers.
use std::{collections::{BTreeMap, HashMap}, fmt::Display, sync::LazyLock};

use crate::texts::TEXTS;

pub type Lang = &'static str;

/// The languages that we speak.
pub const LANGS: [Lang; 2] = ["fr", "en"];

static BY_KEY: LazyLock<HashMap<&'static str, [&'static str; 2]>> = LazyLock::new(|| TEXTS.iter().map(|t| (t.0, [t.1, t.2])).collect());

/// fr or en: the one asked for, else the one of the system.
pub fn pick(asked: &str) -> Lang {
    let of = |s: &str| {
        let s = s.trim().to_lowercase();
        (!s.is_empty()).then(|| if s.starts_with("fr") { "fr" } else { "en" })
    };
    of(asked).or_else(|| of(&std::env::var("ORTARIA_LANG").unwrap_or_default())).or_else(|| of(&system())).unwrap_or("en")
}

/// The language of the messages, not the one of the dates and of the numbers.
#[cfg(unix)]
fn system() -> String {
    ["LC_ALL", "LC_MESSAGES", "LANG"].iter().filter_map(|k| std::env::var(k).ok()).find(|s| !s.is_empty()).unwrap_or_default()
}

#[cfg(windows)]
fn system() -> String {
    use windows_sys::Win32::Globalization::{GetUserPreferredUILanguages, MUI_LANGUAGE_NAME};
    let (mut n, mut size, mut b) = (0u32, 512u32, [0u16; 512]);
    if unsafe { GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut n, b.as_mut_ptr(), &mut size) } == 0 {
        return String::new();
    }
    String::from_utf16_lossy(b.split(|&c| c == 0).next().unwrap_or_default())
}

/// A sentence, with what goes in the place of its %s and %d.
pub fn t(lang: &str, key: &str, args: &[&dyn Display]) -> String {
    let Some(w) = BY_KEY.get(key) else { return format!("?{key}?") };
    let s = w[(lang != "fr") as usize];
    if args.is_empty() {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len() + 32);
    let (mut args, mut l) = (args.iter(), s.split('%'));
    out.push_str(l.next().unwrap_or_default());
    while let Some(x) = l.next() {
        match x.chars().next() {
            Some('s' | 'd') => {
                if let Some(a) = args.next() {
                    out.push_str(&a.to_string());
                }
                out.push_str(&x[1..]);
            }
            None => { // %%
                out.push('%');
                out.push_str(l.next().unwrap_or_default());
            }
            _ => {
                out.push('%');
                out.push_str(x);
            }
        }
    }
    out
}

/// The sentences of a language, for the window.
pub fn all(lang: &str) -> BTreeMap<&'static str, &'static str> {
    TEXTS.iter().map(|t| (t.0, if lang == "fr" { t.1 } else { t.2 })).collect()
}

fn comma(lang: &str, s: String) -> String {
    if lang == "fr" { s.replacen('.', ",", 1) } else { s }
}

/// Bytes as they are said: 21,4 Go or 21.4 GB (decimal, as the shops and the downloads).
pub fn size(lang: &str, n: i64) -> String {
    let unit = if lang == "fr" { ["o", "ko", "Mo", "Go", "To"] } else { ["B", "kB", "MB", "GB", "TB"] };
    let (mut x, mut k) = (n as f64, 0);
    while x >= 1000.0 && k < unit.len() - 1 {
        x /= 1000.0;
        k += 1;
    }
    if k < 2 {
        return format!("{x:.0} {}", unit[k]);
    }
    format!("{} {}", comma(lang, format!("{x:.1}")), unit[k])
}

/// MiB as the memory of a card or of a computer is said: 24 Go for 24576, 23,1 Go for 23654.
pub fn memory(lang: &str, mib: i64) -> String {
    if mib < 0 {
        return t(lang, "unknown", &[]);
    }
    let s = format!("{:.1}", mib as f64 / 1024.0);
    let s = s.strip_suffix(".0").map(str::to_string).unwrap_or(s);
    comma(lang, s) + if lang == "fr" { " Go" } else { " GB" }
}

/// Memory that lacks: under one gigabyte, in megabytes, so that a little is not nothing.
pub fn room(lang: &str, mib: i64) -> String {
    if mib >= 1024 { memory(lang, mib) } else { format!("{mib} {}", if lang == "fr" { "Mo" } else { "MB" }) }
}

/// A figure with one decimal.
pub fn decimal(lang: &str, x: f64) -> String {
    comma(lang, format!("{x:.1}"))
}

/// 262144 as 262 144 or 262,144.
pub fn number(lang: &str, n: i64) -> String {
    let mut s = n.to_string();
    let mut i = s.len();
    while i > 3 {
        i -= 3;
        s.insert(i, if lang == "fr" { '\u{202f}' } else { ',' });
    }
    s
}

/// Seconds: 3 min 23 s.
pub fn time(s: f64) -> String {
    let n = (s + 0.5) as i64;
    match n {
        ..60 => format!("{n} s"),
        60..3600 => format!("{} min {:02} s", n / 60, n % 60),
        _ => format!("{} h {:02} min", n / 3600, n % 3600 / 60),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn figures() {
        assert_eq!(size("fr", 21_400_000_000), "21,4 Go");
        assert_eq!(size("en", 999), "999 B");
        assert_eq!(memory("fr", 24576), "24 Go");
        assert_eq!(memory("en", 23654), "23.1 GB");
        assert_eq!(number("en", 262144), "262,144");
        assert_eq!(number("fr", 12), "12");
        assert_eq!(time(203.0), "3 min 23 s");
        assert_eq!(time(3700.0), "1 h 01 min");
    }

    #[test]
    fn languages() {
        for (asked, is) in [("fr_CA.UTF-8", "fr"), ("fr-CA", "fr"), ("FR", "fr"), ("de_DE.UTF-8", "en"), ("en_US", "en"), ("C", "en")] {
            assert_eq!(pick(asked), is, "{asked}");
        }
    }

    /// Each sentence is there in both languages, once, with the same places to fill.
    #[test]
    fn nothing_is_missing() {
        let mut seen = std::collections::HashSet::new();
        let holes = |s: &str| s.matches(['%']).count() + 100 * s.matches("%d").count();
        for (k, fr, en) in TEXTS {
            assert!(seen.insert(k), "{k} is written twice");
            assert!(!fr.is_empty() && !en.is_empty(), "{k} is empty");
            assert_eq!(holes(fr), holes(en), "{k}: not the same places");
        }
        assert_eq!(t("fr", "back", &[]), "Retour");
        assert_eq!(t("en", "amount_of", &[&"3 GB", &"4 GB"]), "3 GB of 4 GB");
    }

    /// Every sentence that the program asks for is there, and the program asks for every sentence.
    #[test]
    fn none_is_unknown() {
        fn read(d: &std::path::Path, all: &mut String) {
            for p in std::fs::read_dir(d).unwrap().map(|e| e.unwrap().path()) {
                if p.is_dir() { read(&p, all) } else if p.extension().is_some_and(|x| x == "rs") && !p.ends_with("texts.rs") { *all += &std::fs::read_to_string(p).unwrap() }
            }
        }
        let mut code = String::new();
        read(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut code);
        let asked = regex::Regex::new(r#"(?:\b(?:t|say|wrong|enter_key)\(|hint\([^,()]+, )"([a-z_0-9]+)""#).unwrap();
        for c in asked.captures_iter(&code).filter(|c| !["fr", "en"].contains(&&c[1])) {
            assert!(TEXTS.iter().any(|x| x.0 == &c[1]), "{} is not written", &c[1]);
        }
        let made = ["doing_", "step_", "err_", "problem_", "help_", "engine_", "strong_"]; // the end of these is put there while it runs
        for (k, ..) in TEXTS {
            assert!(code.contains(&format!("\"{k}\"")) || made.iter().any(|m| k.starts_with(m)), "{k} serves nowhere");
        }
    }
}
