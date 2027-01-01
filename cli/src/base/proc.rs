//! Small programs that are asked something: no window on Windows, a limit of time, and nothing left behind.
use std::{
    io::{self, Read},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

use crate::stop::Stop;

/// No black window for a program of the console.
pub fn quiet(c: &mut Command) -> &mut Command {
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(c, windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    c
}

/// The thread that calls it leaves the processor to the others.  The processes that it starts do so too, on Linux.
pub fn gently() {
    #[cfg(target_os = "linux")]
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 10); // of this thread only, on Linux
    }
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}

/// A program that ends with us, even when we are killed: a download whose asker went away must not go on behind.
pub fn with_us(c: &mut Command) -> io::Result<std::process::Child> {
    #[cfg(target_os = "linux")]
    unsafe {
        std::os::unix::process::CommandExt::pre_exec(c, || {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
            Ok(())
        });
    }
    let p = quiet(c).spawn()?;
    #[cfg(windows)]
    unsafe {
        use std::{os::windows::io::AsRawHandle, ptr::null, sync::OnceLock};
        use windows_sys::Win32::System::JobObjects::*;
        // Never closed by us: Windows does it when we end, and ends what is inside.
        static JOB: OnceLock<usize> = OnceLock::new();
        let job = *JOB.get_or_init(|| {
            let j = CreateJobObjectW(null(), null());
            let mut l: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            l.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(j, JobObjectExtendedLimitInformation, (&raw const l).cast(), size_of_val(&l) as u32);
            j as usize
        });
        AssignProcessToJobObject(job as _, p.as_raw_handle() as _);
    }
    Ok(p)
}

pub struct Said {
    pub ok: bool,
    pub out: String,
    pub err: String,
}

/// Runs it and gives what it wrote.  An error: it could not run, or was stopped, or took too long.
pub fn ask(c: &mut Command, stop: &Stop, limit: Duration) -> io::Result<Said> {
    let mut p = quiet(c).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    let read = |r: Option<Box<dyn Read + Send>>| {
        std::thread::spawn(move || {
            let mut b = Vec::new();
            if let Some(mut r) = r {
                let _ = r.read_to_end(&mut b);
            }
            String::from_utf8_lossy(&b).into_owned()
        })
    };
    let out = read(p.stdout.take().map(|x| Box::new(x) as _));
    let err = read(p.stderr.take().map(|x| Box::new(x) as _));
    let end = Instant::now() + limit;
    let mut wait = Duration::from_millis(1);
    let status = loop {
        if let Some(s) = p.try_wait()? {
            break s;
        }
        if !stop.sleep(wait) || Instant::now() > end {
            let _ = p.kill();
            let _ = p.wait();
            return Err(io::Error::from(if stop.stopped() { io::ErrorKind::Interrupted } else { io::ErrorKind::TimedOut }));
        }
        wait = (wait * 2).min(Duration::from_millis(20));
    };
    Ok(Said { ok: status.success(), out: out.join().unwrap_or_default(), err: err.join().unwrap_or_default() })
}

/// Looks for a program in the PATH.
pub fn find(name: &str) -> Option<std::path::PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?).filter(|d| d.is_absolute()).map(|d| d.join(name)).find(|p| runs(p))
}

#[cfg(unix)]
fn runs(p: &std::path::Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    p.metadata().is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

#[cfg(windows)]
fn runs(p: &std::path::Path) -> bool {
    p.is_file()
}
