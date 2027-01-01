//! The part in C: os/ortariacore.c with os/launch.c inside.
use std::{ffi::{CStr, CString, c_char, c_int}, io::Write, path::PathBuf, sync::{OnceLock, RwLock}};

unsafe extern "C" {
    fn ortaria_command(argc: c_int, argv: *mut *mut c_char, french: c_int) -> c_int;
    fn ortaria_launch(argc: c_int, argv: *mut *mut c_char, french: c_int) -> c_int;
}

/// The word that makes this program the launcher of 1.2.1: for itself, when it asks what fits and when it starts a model.
pub const LAUNCH: &str = "launch";

/// This program, where it was when it began: an update puts another one in its place.
pub fn exe() -> PathBuf {
    static ME: OnceLock<PathBuf> = OnceLock::new();
    #[cfg(test)]
    return ME.get_or_init(tests::launcher).clone();
    #[cfg(not(test))]
    ME.get_or_init(|| std::env::current_exe().unwrap_or_default()).clone()
}

type Starting = Box<dyn Fn(&str, &str, &str) + Send + Sync>;
static STARTING: RwLock<Option<Starting>> = RwLock::new(None);

/// What is done just before `run` gives its place to the engine: model, version, port.
pub fn when_starting(f: impl Fn(&str, &str, &str) + Send + Sync + 'static) {
    *STARTING.write().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(f));
}

#[unsafe(no_mangle)]
extern "C" fn ortaria_starting(model: *const c_char, version: *const c_char, port: *const c_char) {
    let word = |p: *const c_char| if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() };
    if let Some(f) = &*STARTING.read().unwrap_or_else(|e| e.into_inner()) {
        f(&word(model), &word(version), &word(port));
    }
}

fn call(f: unsafe extern "C" fn(c_int, *mut *mut c_char, c_int) -> c_int, args: &[String], french: bool) -> i32 {
    let _ = std::io::stdout().flush();
    let l: Vec<CString> = ["ortariacore"].into_iter().chain(args.iter().map(String::as_str)).map(|a| CString::new(a.replace('\0', "")).unwrap_or_default()).collect();
    let mut p: Vec<*mut c_char> = l.iter().map(|a| a.as_ptr().cast_mut()).chain([std::ptr::null_mut()]).collect();
    // Rust lets a closed pipe be an error; C, and what it starts, expect the usual signal.
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    let code = unsafe { f(l.len() as c_int, p.as_mut_ptr(), french as c_int) };
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    }
    code
}

/// get, run, list, doctor, uninstall, version, as in 1.2.1.
pub fn command(args: &[String], lang: &str) -> i32 {
    call(ortaria_command, args, lang == "fr")
}

/// The launcher alone: [--print] model file port.
pub fn launch(args: &[String], lang: &str) -> i32 {
    call(ortaria_launch, args, lang == "fr")
}

#[cfg(test)]
mod tests {
    use std::{path::{Path, PathBuf}, process::Command};

    /// The program of the tests is not ours: os/launch.c alone does what ours does of the word LAUNCH.
    pub fn launcher() -> PathBuf {
        let d = std::env::current_exe().unwrap().with_extension("launcher"); // in the folder of cargo
        std::fs::create_dir_all(&d).unwrap();
        let (c, p) = (d.join("launch"), d.join("ortariacore"));
        let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("../os/launch.c");
        assert!(Command::new("cc").arg("-o").arg(&c).arg(from).arg("-lm").status().unwrap().success());
        // Written by another program: one that we have just written cannot always be started at once.
        let text = format!("printf '#!/bin/sh\\nshift\\nexec %s \"$@\"\\n' '{}' > '{}'; chmod +x '{1}'", c.display(), p.display());
        assert!(Command::new("sh").arg("-c").arg(text).status().unwrap().success());
        p
    }
}
