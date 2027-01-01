//! What several modules ask of Windows: texts, the registry, known folders.
use std::{ffi::OsStr, io, os::windows::ffi::OsStrExt, path::PathBuf, ptr};

use windows_sys::Win32::{
    Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS},
    System::{Com::CoTaskMemFree, Registry::*},
    UI::Shell::{KF_FLAG_CREATE, SHGetKnownFolderPath},
};
use windows_sys::core::GUID;

pub const CURRENT_USER: HKEY = HKEY_CURRENT_USER;
pub const LOCAL_MACHINE: HKEY = HKEY_LOCAL_MACHINE;

/// A text as Windows takes it, with its end.
pub fn wide(s: impl AsRef<OsStr>) -> Vec<u16> {
    s.as_ref().encode_wide().filter(|&c| c != 0).chain([0]).collect()
}

fn check(r: u32) -> io::Result<()> {
    if r == ERROR_SUCCESS { Ok(()) } else { Err(io::Error::from_raw_os_error(r as i32)) }
}

/// A key of the registry.
pub struct Key(HKEY);

impl Drop for Key {
    fn drop(&mut self) {
        unsafe { RegCloseKey(self.0) };
    }
}

impl Key {
    pub fn open(root: HKEY, path: &str) -> Option<Key> {
        let mut k = ptr::null_mut();
        (unsafe { RegOpenKeyExW(root, wide(path).as_ptr(), 0, KEY_READ, &mut k) } == ERROR_SUCCESS).then_some(Key(k))
    }

    pub fn create(root: HKEY, path: &str) -> io::Result<Key> {
        let mut k = ptr::null_mut();
        check(unsafe { RegCreateKeyExW(root, wide(path).as_ptr(), 0, ptr::null(), 0, KEY_READ | KEY_WRITE, ptr::null(), &mut k, ptr::null_mut()) })?;
        Ok(Key(k))
    }

    pub fn delete(root: HKEY, path: &str) -> io::Result<()> {
        match unsafe { RegDeleteKeyW(root, wide(path).as_ptr()) } {
            ERROR_FILE_NOT_FOUND => Ok(()),
            r => check(r),
        }
    }

    /// The kind and the bytes of a value; None: there is none.
    pub fn raw(&self, name: &str) -> io::Result<Option<(u32, Vec<u8>)>> {
        let n = wide(name);
        let (mut kind, mut size) = (0, 0);
        loop {
            match unsafe { RegQueryValueExW(self.0, n.as_ptr(), ptr::null(), &mut kind, ptr::null_mut(), &mut size) } {
                ERROR_FILE_NOT_FOUND => return Ok(None),
                r => check(r)?,
            }
            let mut b = vec![0u8; size as usize + 2];
            let mut got = b.len() as u32;
            match unsafe { RegQueryValueExW(self.0, n.as_ptr(), ptr::null(), &mut kind, b.as_mut_ptr(), &mut got) } {
                ERROR_SUCCESS => {
                    b.truncate(got as usize);
                    return Ok(Some((kind, b)));
                }
                windows_sys::Win32::Foundation::ERROR_MORE_DATA => continue, // it grew meanwhile
                r => check(r)?,
            }
        }
    }

    pub fn text(&self, name: &str) -> Option<String> {
        match self.raw(name) {
            Ok(Some((REG_SZ | REG_EXPAND_SZ, b))) => Some(to_text(&b)),
            _ => None,
        }
    }

    /// A number, whatever way it is written.
    pub fn number(&self, name: &str) -> Option<u64> {
        let (_, b) = self.raw(name).ok()??;
        match b.len() {
            4 => Some(u32::from_le_bytes(b[..4].try_into().ok()?) as u64),
            8 => Some(u64::from_le_bytes(b[..8].try_into().ok()?)),
            _ => None,
        }
    }

    pub fn put(&self, name: &str, kind: u32, value: &str) -> io::Result<()> {
        let b: Vec<u8> = wide(value).into_iter().flat_map(u16::to_le_bytes).collect();
        check(unsafe { RegSetValueExW(self.0, wide(name).as_ptr(), 0, kind, b.as_ptr(), b.len() as u32) })
    }

    pub fn put_text(&self, name: &str, value: &str) -> io::Result<()> {
        self.put(name, REG_SZ, value)
    }

    pub fn put_number(&self, name: &str, value: u32) -> io::Result<()> {
        check(unsafe { RegSetValueExW(self.0, wide(name).as_ptr(), 0, REG_DWORD, value.to_le_bytes().as_ptr(), 4) })
    }

    pub fn remove(&self, name: &str) -> io::Result<()> {
        match unsafe { RegDeleteValueW(self.0, wide(name).as_ptr()) } {
            ERROR_FILE_NOT_FOUND => Ok(()),
            r => check(r),
        }
    }

    pub fn keys(&self) -> Vec<String> {
        let mut l = Vec::new();
        loop {
            let (mut b, mut n) = ([0u16; 256], 256);
            if unsafe { RegEnumKeyExW(self.0, l.len() as u32, b.as_mut_ptr(), &mut n, ptr::null(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()) } != ERROR_SUCCESS {
                return l;
            }
            l.push(String::from_utf16_lossy(&b[..n as usize]));
        }
    }
}

pub fn to_text(b: &[u8]) -> String {
    let u: Vec<u16> = b.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect();
    String::from_utf16_lossy(u.split(|&c| c == 0).next().unwrap_or_default())
}

pub fn known_folder(id: &GUID) -> Option<PathBuf> {
    unsafe {
        let mut p = ptr::null_mut();
        let r = SHGetKnownFolderPath(id, KF_FLAG_CREATE as u32, ptr::null_mut(), &mut p);
        let s = (r >= 0 && !p.is_null()).then(|| {
            let n = (0..).take_while(|&i| *p.add(i) != 0).count();
            PathBuf::from(String::from_utf16_lossy(std::slice::from_raw_parts(p, n)))
        });
        CoTaskMemFree(p as _);
        s
    }
}

/// The number of this Windows, as it is: other functions tell an older one to programs without a manifest.
pub fn build() -> u32 {
    use windows_sys::{Wdk::System::SystemServices::RtlGetVersion, Win32::System::SystemInformation::OSVERSIONINFOW};
    unsafe {
        let mut v: OSVERSIONINFOW = std::mem::zeroed();
        v.dwOSVersionInfoSize = size_of::<OSVERSIONINFOW>() as u32;
        RtlGetVersion(&mut v);
        v.dwBuildNumber
    }
}

/// The name of the account, and the one written in it.
pub fn user() -> (String, String) {
    use windows_sys::Win32::{
        NetworkManagement::NetManagement::{NetApiBufferFree, NetUserGetInfo, USER_INFO_10},
        System::WindowsProgramming::GetUserNameW,
    };
    unsafe {
        let (mut b, mut n) = ([0u16; 257], 257);
        if GetUserNameW(b.as_mut_ptr(), &mut n) == 0 {
            return (std::env::var("USERNAME").unwrap_or_default(), String::new());
        }
        let (mut info, mut full) = (ptr::null_mut::<u8>(), String::new());
        if NetUserGetInfo(ptr::null(), b.as_ptr(), 10, &mut info) == 0 && !info.is_null() {
            let p = (*info.cast::<USER_INFO_10>()).usri10_full_name;
            if !p.is_null() {
                let n = (0..).take_while(|&i| *p.add(i) != 0).count();
                full = String::from_utf16_lossy(std::slice::from_raw_parts(p, n));
            }
            NetApiBufferFree(info.cast());
        }
        (String::from_utf16_lossy(&b[..n.saturating_sub(1) as usize]), full)
    }
}
