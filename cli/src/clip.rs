//! The clipboard of the system.

/// true: it has the text.
#[cfg(unix)]
pub fn copy(s: &str) -> bool {
    use std::{io::Write, process::{Command, Stdio}};
    let there = |k: &str| std::env::var_os(k).is_some_and(|v| !v.is_empty());
    let mut l: Vec<(&str, &[&str])> = Vec::new();
    if there("WAYLAND_DISPLAY") {
        l.push(("wl-copy", &[]));
    }
    if there("DISPLAY") {
        l.extend([("xclip", &["-in", "-selection", "clipboard"][..]), ("xsel", &["--input", "--clipboard"])]);
    }
    l.into_iter().filter(|x| base::proc::find(x.0).is_some()).any(|(p, args)| {
        // It stays to serve the text: its output must not keep ours.
        let c = Command::new(p).args(args).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn();
        let Ok(mut c) = c else { return false };
        let written = c.stdin.take().is_some_and(|mut i| i.write_all(s.as_bytes()).is_ok());
        written && c.wait().is_ok_and(|s| s.success())
    })
}

#[cfg(windows)]
pub fn copy(s: &str) -> bool {
    use windows_sys::Win32::{
        Foundation::GlobalFree,
        System::{
            DataExchange::{CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData},
            Memory::{GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock},
        },
    };
    const TEXT: u32 = 13; // CF_UNICODETEXT
    let w: Vec<u16> = s.replace("\r\n", "\n").replace('\n', "\r\n").encode_utf16().chain([0]).collect();
    unsafe {
        // Another program may hold it for an instant.
        if !(0..10).any(|i| OpenClipboard(std::ptr::null_mut()) != 0 || { std::thread::sleep(std::time::Duration::from_millis(5 * i)); false }) {
            return false;
        }
        let h = GlobalAlloc(GMEM_MOVEABLE, w.len() * 2);
        let p = GlobalLock(h) as *mut u16;
        let mut done = false;
        if !p.is_null() {
            std::ptr::copy_nonoverlapping(w.as_ptr(), p, w.len());
            GlobalUnlock(h);
            EmptyClipboard();
            done = !SetClipboardData(TEXT, h).is_null();
        }
        if !done {
            GlobalFree(h);
        }
        CloseClipboard();
        done
    }
}
