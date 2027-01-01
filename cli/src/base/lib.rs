//! What `ortariacore` does, without a screen: the computer, the advice, the memory, the models, the engine.
pub mod advise;
mod awake;
pub mod catalog;
pub mod chat;
pub mod core;
pub mod engine;
pub mod error;
pub mod gauge;
pub mod get;
pub mod http;
pub mod hw;
pub mod i18n;
pub mod install;
pub mod memory;
pub mod native;
pub mod perf;
pub mod proc;
pub mod sha;
pub mod stop;
pub mod text;
mod texts;
pub mod update;
#[cfg(windows)]
pub mod win;
pub mod words;

pub use crate::core::{App, Config, VERSION};
pub use error::{Error, Kind, Result};
pub use stop::Stop;

/// null stands for an empty list.
pub(crate) fn or_default<'de, D: serde::Deserializer<'de>, T: Default + serde::Deserialize<'de>>(d: D) -> std::result::Result<T, D::Error> {
    Ok(<Option<T> as serde::Deserialize>::deserialize(d)?.unwrap_or_default())
}

/// JSON with a space for each step, as every file of the folder is written.
pub(crate) fn pretty(x: &impl serde::Serialize) -> Vec<u8> {
    let mut b = Vec::new();
    let mut s = serde_json::Serializer::with_formatter(&mut b, serde_json::ser::PrettyFormatter::with_indent(b" "));
    x.serialize(&mut s).expect("only plain data is written");
    b
}

/// Bytes that nobody can guess, in letters.
pub fn random(n: usize) -> String {
    let mut b = vec![0; n];
    getrandom::fill(&mut b).expect("the system gives random numbers");
    sha::hex(&b)
}

#[cfg(test)]
pub(crate) mod tests {
    /// An empty folder for a test.
    pub fn folder(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("ortariacore-{name}-{}", crate::random(6)));
        std::fs::create_dir_all(&d).unwrap();
        d
    }
}
