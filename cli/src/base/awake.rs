//! The computer does not go to sleep during an answer.  Asked of the system for the time of the answer only, by the documented way: no
//! setting is changed, the screen may still go dark, and the lid or the button of the computer do what they always do.

/// As long as it is there, in the thread that made it.
pub(crate) struct Awake {
    #[cfg(unix)]
    holds: Option<std::process::Child>,
    /// Windows counts by thread.
    _here: std::marker::PhantomData<*const ()>,
}

impl Awake {
    #[cfg(windows)]
    pub fn new() -> Awake {
        use windows_sys::Win32::System::Power::{ES_CONTINUOUS, ES_SYSTEM_REQUIRED, SetThreadExecutionState};
        unsafe { SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) };
        Awake { _here: Default::default() }
    }

    /// systemd-inhibit keeps the wish as long as its program runs, and that one ends with its input: with us, whatever happens.  A system
    /// without it sleeps as before.
    #[cfg(unix)]
    pub fn new() -> Awake {
        use std::process::{Command, Stdio};
        let holds = crate::proc::find("systemd-inhibit").and_then(|p| {
            Command::new(p).args(["--what=sleep:idle", "--who=OrtariaCore", "--why=answer", "--mode=block", "cat"]).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().ok()
        });
        Awake { holds, _here: Default::default() }
    }
}

impl Drop for Awake {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::System::Power::{ES_CONTINUOUS, SetThreadExecutionState};
            SetThreadExecutionState(ES_CONTINUOUS);
        }
        #[cfg(unix)]
        if let Some(mut c) = self.holds.take() {
            drop(c.stdin.take());
            std::thread::spawn(move || c.wait());
        }
    }
}
