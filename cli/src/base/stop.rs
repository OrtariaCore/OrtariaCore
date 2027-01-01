//! A word that travels from who asks for something to who does it: stop.  It can have children, that stop with it and not the other way.
use std::{
    sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, Weak},
    time::{Duration, Instant},
};

#[cfg(unix)]
use std::sync::atomic::{AtomicI32, Ordering::Relaxed};

type Hook = Box<dyn FnOnce() + Send>;

#[derive(Default)]
struct State {
    stopped: bool,
    hooks: Vec<(u64, Hook)>,
    next: u64,
}

#[derive(Default)]
struct Inner {
    state: Mutex<State>,
    changed: Condvar,
    parent: Mutex<Option<Guard>>,
}

#[derive(Clone, Default)]
pub struct Stop(Arc<Inner>);

/// Takes the hook away when it is dropped.
pub struct Guard {
    of: Weak<Inner>,
    id: u64,
}

pub(crate) fn lock<T: ?Sized>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Drop for Guard {
    fn drop(&mut self) {
        if let Some(i) = self.of.upgrade() {
            let hook = {
                let mut s = lock(&i.state);
                s.hooks.iter().position(|h| h.0 == self.id).map(|k| s.hooks.swap_remove(k))
            };
            drop(hook);
        }
    }
}

impl Stop {
    pub fn new() -> Stop {
        Stop::default()
    }

    pub fn child(&self) -> Stop {
        let c = Stop::new();
        let w = Arc::downgrade(&c.0);
        let g = self.then(move || {
            if let Some(i) = w.upgrade() {
                Stop(i).stop();
            }
        });
        *lock(&c.0.parent) = Some(g);
        c
    }

    /// A child that also stops by itself after some time.
    pub fn child_for(&self, time: Duration) -> Stop {
        let c = self.child();
        let w = Arc::downgrade(&c.0);
        std::thread::spawn(move || {
            let end = Instant::now() + time;
            while let Some(i) = w.upgrade() {
                let left = end.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Stop(i).stop();
                }
                if !Stop(i).sleep(left.min(Duration::from_millis(500))) {
                    return;
                }
            }
        });
        c
    }

    pub fn stop(&self) {
        let hooks = {
            let mut s = lock(&self.0.state);
            s.stopped = true;
            std::mem::take(&mut s.hooks)
        };
        self.0.changed.notify_all();
        for (_, h) in hooks {
            h();
        }
    }

    pub fn stopped(&self) -> bool {
        lock(&self.0.state).stopped
    }

    /// Waits; false: it was told to stop.
    pub fn sleep(&self, time: Duration) -> bool {
        let end = Instant::now() + time;
        let mut s = lock(&self.0.state);
        while !s.stopped {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return true;
            }
            s = self.0.changed.wait_timeout(s, left).unwrap_or_else(PoisonError::into_inner).0;
        }
        false
    }

    /// Does it at the stop, or at once when it was told already.
    pub fn then(&self, f: impl FnOnce() + Send + 'static) -> Guard {
        let mut s = lock(&self.0.state);
        let id = s.next;
        s.next += 1;
        if s.stopped {
            drop(s);
            f();
        } else {
            s.hooks.push((id, Box::new(f)));
        }
        Guard { of: Arc::downgrade(&self.0), id }
    }
}

/// Told to stop when the system, or the user in a terminal, asks the program to end.  To be called once, early.
pub fn signals() -> Stop {
    static ALL: OnceLock<Stop> = OnceLock::new();
    ALL.get_or_init(|| {
        let s = Stop::new();
        #[cfg(unix)]
        {
            use std::{io::Read, os::fd::{FromRawFd, IntoRawFd}};
            static PIPE: AtomicI32 = AtomicI32::new(-1);
            extern "C" fn told(_: i32) {
                unsafe { libc::write(PIPE.load(Relaxed), [0u8].as_ptr().cast(), 1) }; // all that a signal may do
            }
            let Ok((r, w)) = std::io::pipe() else { return s };
            PIPE.store(w.into_raw_fd(), Relaxed);
            for n in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
                unsafe {
                    let mut a: libc::sigaction = std::mem::zeroed();
                    a.sa_sigaction = told as extern "C" fn(i32) as usize;
                    a.sa_flags = libc::SA_RESTART;
                    libc::sigaction(n, &a, std::ptr::null_mut());
                }
            }
            let mut r = unsafe { std::fs::File::from_raw_fd(r.into_raw_fd()) };
            let me = s.clone();
            std::thread::spawn(move || {
                while r.read_exact(&mut [0]).is_ok() {
                    me.stop();
                }
            });
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Console::{CTRL_CLOSE_EVENT, SetConsoleCtrlHandler};
            unsafe extern "system" fn told(kind: u32) -> i32 {
                if let Some(s) = ALL.get() {
                    s.stop();
                }
                if kind >= CTRL_CLOSE_EVENT {
                    std::thread::sleep(Duration::from_secs(4)); // Windows ends the program when we come back: what is written is kept first
                }
                1
            }
            unsafe { SetConsoleCtrlHandler(Some(told), 1) };
        }
        s
    })
    .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn children_stop_with_their_parent_only() {
        let a = Stop::new();
        let (b, c) = (a.child(), a.child());
        b.stop();
        assert!(b.stopped() && !a.stopped() && !c.stopped());
        a.stop();
        assert!(c.stopped() && a.child().stopped());
        assert!(!c.sleep(Duration::from_secs(60)));
    }

    #[test]
    fn a_child_ends_by_itself() {
        let a = Stop::new();
        let b = a.child_for(Duration::from_millis(30));
        assert!(!b.sleep(Duration::from_secs(20)) && !a.stopped());
    }
}
