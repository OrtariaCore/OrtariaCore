//! Small works on letters.
use std::path::PathBuf;

/// The folder of the user.
pub fn home() -> PathBuf {
    std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from).unwrap_or_default()
}

/// Would change the screen, or the order of the letters.
pub fn hidden(c: char) -> bool {
    c.is_control() || matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
}

/// Small letters without accents.
pub fn fold(s: &str) -> String {
    s.chars().map(|c| match c.to_lowercase().next().unwrap_or(c) {
        'à' | 'â' | 'ä' | 'á' | 'ã' | 'å' => 'a',
        'ç' => 'c',
        'é' | 'è' | 'ê' | 'ë' => 'e',
        'î' | 'ï' | 'í' | 'ì' => 'i',
        'ô' | 'ö' | 'ó' | 'ò' | 'õ' => 'o',
        'ù' | 'û' | 'ü' | 'ú' => 'u',
        'ñ' => 'n',
        'ÿ' => 'y',
        c => c,
    }).collect()
}

#[cfg(windows)]
pub(crate) fn capital(s: &str) -> String {
    let mut c = s.chars();
    c.next().map_or_else(String::new, |a| a.to_uppercase().chain(c).collect())
}

/// A text that can be shown to somebody else: no folder of the user, not the name of the account.
pub fn private(s: &str) -> String {
    let mut s = s.to_string();
    let h = home().to_string_lossy().into_owned();
    for h in [h.replace('\\', "/"), h] {
        if h.len() >= 3 {
            s = s.replace(&h, "~");
        }
    }
    let name = std::env::var(if cfg!(windows) { "USERNAME" } else { "USER" }).unwrap_or_default();
    if name.chars().count() >= 2 && let Ok(r) = regex::Regex::new(&format!(r"(?i)(^|[^\pL\pN]){}($|[^\pL\pN])", regex::escape(&name))) {
        for _ in 0..2 {
            s = r.replace_all(&s, "${1}<user>${2}").into_owned(); // twice: two names side by side share the space between them
        }
    }
    s
}
