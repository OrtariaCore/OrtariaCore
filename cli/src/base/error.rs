//! What went wrong, in one word for the program, and in a sentence for the details.  The sentences that the user reads are in words.rs.
use std::{fmt, io};

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Cancelled,
    Full,
    Sum,
    Gone,
    Network,
    /// Another download, start, removal or update is under way.
    Busy,
    /// The new version could not start the model; the one of before is there.
    Unlaid,
    /// No engine for this system yet; the word is the state of the catalogue.
    NoEngineOs(String),
    NoEngine,
    NoCurl,
    /// The folder was not made by the installer: nothing of it is replaced.
    Unmarked,
    /// A model runs, and nobody agreed to stop it.
    Running,
    /// A setting that is not known, or a value that it does not take.
    Setting,
    Archive,
    Stopped,
    Slow,
    Silent,
    Wrong,
    NotInstalled,
    Long,
    Server,
    Permission,
    NotFound,
    /// Room lacks on the disk, in bytes.
    Space { need: i64, left: i64 },
    /// The model is there, and other programs hold the memory that it needs: why is one of the words of advise, the rest in bytes.
    Memory { id: String, why: &'static str, need: i64, left: i64 },
    /// The engine gave up while it loaded: the RAM went meanwhile, in MiB, or its driver would not keep it.  See engine::Short.
    Ram { id: String, code: String, group: bool, missing: i64 },
    /// A version that this computer cannot take.
    Refused(Box<crate::advise::Choice>),
    /// What stands in the way on this computer: one of the words of hw.
    Problem(String),
    Other,
}

#[derive(Clone, Debug)]
pub struct Error {
    pub kind: Kind,
    pub text: String,
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn new(kind: Kind, text: impl Into<String>) -> Error {
        Error { kind, text: text.into() }
    }
    pub fn other(text: impl Into<String>) -> Error {
        Error::new(Kind::Other, text)
    }
    pub fn cancelled() -> Error {
        Error::new(Kind::Cancelled, "cancelled")
    }
    pub fn problem(what: &str) -> Error {
        Error::new(Kind::Problem(what.into()), what)
    }
    pub fn space(need: i64, left: i64) -> Error {
        Error::new(Kind::Space { need, left }, format!("{} bytes missing on the disk", need - left))
    }
    /// The version whose start waits for memory: closing programs may mend it.
    pub fn waits(&self) -> Option<&str> {
        match &self.kind {
            Kind::Memory { id, .. } => Some(id),
            Kind::Ram { id, code, group: false, .. } if code == "ram_short" => Some(id),
            _ => None,
        }
    }
    pub fn is(&self, k: Kind) -> bool {
        self.kind == k
    }
    /// Says first where it happened.
    pub fn at(mut self, place: impl fmt::Display) -> Error {
        self.text = format!("{place}: {}", self.text);
        self
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Error {
        // An error of ours that went through a reader or a writer comes out as it was.
        if let Some(mine) = e.get_ref().and_then(|x| x.downcast_ref::<Error>()) {
            return mine.clone();
        }
        let kind = match e.kind() {
            io::ErrorKind::NotFound => Kind::NotFound,
            io::ErrorKind::PermissionDenied | io::ErrorKind::ReadOnlyFilesystem => Kind::Permission,
            io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded => Kind::Full,
            _ => Kind::Other,
        };
        Error::new(kind, e.to_string())
    }
}

impl From<Error> for io::Error {
    fn from(e: Error) -> io::Error {
        io::Error::other(e)
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Error {
        Error::other(e.to_string())
    }
}

/// Lets a missing file be no error.
pub fn unless_missing(r: io::Result<()>) -> io::Result<()> {
    match r {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        r => r,
    }
}
