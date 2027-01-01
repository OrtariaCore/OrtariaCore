//! The applications of Windows: those that have a window of their own, of this account, without higher rights, out of the folder of
//! Windows.  Windows without a true PC under them: written after the documentation of Microsoft, tried under wine only.
use std::{collections::HashMap, mem::{size_of, zeroed}, path::{Path, PathBuf}, ptr};

use windows_sys::{
    Wdk::Graphics::Direct3D::*,
    Win32::{
        Foundation::{CloseHandle, HANDLE, HWND, INVALID_HANDLE_VALUE, LPARAM, LUID},
        Security::*,
        Storage::FileSystem::{GetFileVersionInfoSizeW, GetFileVersionInfoW, VerQueryValueW},
        System::{Diagnostics::ToolHelp::*, Performance::*, ProcessStatus::*, RemoteDesktop::ProcessIdToSessionId, SystemInformation::GetWindowsDirectoryW, Threading::*},
        UI::WindowsAndMessaging::*,
    },
};
use windows_sys::core::BOOL;

use super::{Process, Program};
use crate::{engine::os as process, text::capital, hw::Pc, stop::Stop, win::wide};

struct Handle(HANDLE);

impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { CloseHandle(self.0) };
    }
}

fn open(pid: u32) -> Option<Handle> {
    let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    (!h.is_null()).then_some(Handle(h))
}

/// Who runs a process and with what rights: the account, the level, and whether it was raised above the account.
fn rights(h: &Handle) -> Option<(Vec<u8>, u32, bool)> {
    unsafe {
        let mut t = ptr::null_mut();
        if OpenProcessToken(h.0, TOKEN_QUERY, &mut t) == 0 {
            return None;
        }
        let t = Handle(t);
        // Aligned for the structures that are read in it.
        let ask = |class| {
            let (mut b, mut n) = (vec![0u64; 64], 0);
            (GetTokenInformation(t.0, class, b.as_mut_ptr().cast(), 512, &mut n) != 0).then_some(b)
        };
        let user = ask(TokenUser)?;
        let sid = (*user.as_ptr().cast::<TOKEN_USER>()).User.Sid;
        let sid = std::slice::from_raw_parts(sid.cast::<u8>(), GetLengthSid(sid) as usize).to_vec();
        let level = ask(TokenIntegrityLevel)?;
        let s = (*level.as_ptr().cast::<TOKEN_MANDATORY_LABEL>()).Label.Sid;
        let level = *GetSidSubAuthority(s, *GetSidSubAuthorityCount(s) as u32 - 1);
        let raised = ask(TokenElevationType).is_none_or(|b| *b.as_ptr().cast::<i32>() == TokenElevationTypeFull);
        Some((sid, level, raised))
    }
}

fn path(h: &Handle) -> PathBuf {
    let (mut b, mut n) = ([0u16; 1024], 1024);
    match unsafe { QueryFullProcessImageNameW(h.0, 0, b.as_mut_ptr(), &mut n) } {
        0 => PathBuf::new(),
        _ => String::from_utf16_lossy(&b[..n as usize]).into(),
    }
}

/// The windows that a user sees, and closes with their cross.
fn windows() -> Vec<(u32, HWND)> {
    unsafe extern "system" fn one(w: HWND, to: LPARAM) -> BOOL {
        unsafe {
            let mut pid = 0;
            // One that another window owns goes with it, a tool of the desktop has no title.
            if IsWindowVisible(w) != 0 && GetWindow(w, GW_OWNER).is_null() && GetWindowTextLengthW(w) > 0 && GetWindowLongW(w, GWL_EXSTYLE) as u32 & WS_EX_TOOLWINDOW == 0 {
                GetWindowThreadProcessId(w, &mut pid);
                (*(to as *mut Vec<(u32, HWND)>)).push((pid, w));
            }
        }
        1
    }
    let mut l: Vec<(u32, HWND)> = Vec::new();
    unsafe { EnumWindows(Some(one), &raw mut l as LPARAM) };
    l
}

/// Terminals, tools of the cards and of the keyboards, by the name of their program.
const NEVER: [&str; 40] = [
    "explorer", "windowsterminal", "openconsole", "conhost", "cmd", "powershell", "pwsh", "wezterm-gui", "alacritty", "mintty", "conemu", "conemu64", "tabby", "hyper", "putty", "applicationframehost", "textinputhost",
    "shellexperiencehost", "startmenuexperiencehost", "searchhost", "systemsettings", "taskmgr", "nvcontainer", "nvidia app", "nvidia overlay", "nvidia share", "nvidia web helper", "nvcplui", "radeonsoftware",
    "amdrsserv", "cncmd", "igcc", "rtkuwp", "rthdvcpl", "lghub", "razer synapse", "msedgewebview2", "wine", "services", "dwm",
];
/// Guards against viruses and makers of drivers, by the name of the company in the program.
const MAKERS: [&str; 33] = [
    "nvidia", "advanced micro devices", "intel corp", "realtek", "synaptics", "elan micro", "avast", "avg tech", "gen digital", "kaspersky", "bitdefender", "eset", "norton", "nortonlifelock", "symantec", "mcafee", "malwarebytes",
    "sophos", "trend micro", "f-secure", "withsecure", "g data", "avira", "panda security", "crowdstrike", "sentinelone", "comodo", "webroot", "bullguard", "emsisoft", "dr.web", "doctor web", "check point",
];

/// The words that a program says of itself: FileDescription, CompanyName.
fn says(exe: &Path) -> [String; 2] {
    unsafe {
        let p = wide(exe);
        let n = GetFileVersionInfoSizeW(p.as_ptr(), ptr::null_mut());
        let mut b = vec![0u8; n as usize];
        if n == 0 || GetFileVersionInfoW(p.as_ptr(), 0, n, b.as_mut_ptr().cast()) == 0 {
            return Default::default();
        }
        let ask = |what: &str| {
            let (mut v, mut n) = (ptr::null_mut(), 0);
            (VerQueryValueW(b.as_ptr().cast(), wide(what).as_ptr(), &mut v, &mut n) != 0 && n > 0).then_some((v, n as usize))
        };
        let Some((v, n)) = ask(r"\VarFileInfo\Translation").filter(|x| x.1 >= 4) else { return Default::default() };
        let langs = std::slice::from_raw_parts(v.cast::<[u16; 2]>(), n / 4).to_vec();
        ["FileDescription", "CompanyName"].map(|k| {
            let one = langs.iter().find_map(|l| ask(&format!(r"\StringFileInfo\{:04x}{:04x}\{k}", l[0], l[1])));
            one.map(|(v, n)| String::from_utf16_lossy(std::slice::from_raw_parts(v.cast::<u16>(), n)).trim_matches(['\0', ' ']).to_string()).unwrap_or_default()
        })
    }
}

/// The path without what changes at each version: …\discord\app-1.0.9\discord.exe.
pub fn stable(exe: &Path) -> String {
    let s = exe.to_string_lossy().to_lowercase();
    s.split('\\').map(|w| if w.contains('.') && !w.ends_with(".exe") && w.chars().any(|c| c.is_ascii_digit()) { "*" } else { w }).collect::<Vec<_>>().join("\\")
}

fn system_folder() -> String {
    let mut b = [0u16; 300];
    let n = unsafe { GetWindowsDirectoryW(b.as_mut_ptr(), 300) } as usize;
    String::from_utf16_lossy(&b[..n.min(300)]).to_lowercase() + "\\"
}

pub fn processes(_lang: &str) -> Vec<Process> {
    let me = std::process::id();
    let session = |pid| {
        let mut n = u32::MAX;
        unsafe { ProcessIdToSessionId(pid, &mut n) };
        n
    };
    let (Some((account, level, _)), here, system) = (open(me).and_then(|h| rights(&h)), session(me), system_folder()) else { return Vec::new() };
    let seen: std::collections::HashSet<u32> = windows().into_iter().map(|w| w.0).collect();
    // Under wine every program is raised.  Only there, and only for those that the tests have made, that does not keep one out.
    let wine = super::only().is_some();
    let mut l = Vec::new();
    unsafe {
        let s = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if s == INVALID_HANDLE_VALUE {
            return l;
        }
        let s = Handle(s);
        let mut e: PROCESSENTRY32W = zeroed();
        e.dwSize = size_of::<PROCESSENTRY32W>() as u32;
        let mut more = Process32FirstW(s.0, &mut e);
        while more != 0 {
            let mut p = Process { pid: e.th32ProcessID, parent: e.th32ParentProcessID, barred: true, ..Process::default() };
            if let Some(h) = open(p.pid) {
                (p.exe, p.born) = (path(&h), process::born(p.pid));
                let own = rights(&h).is_some_and(|(who, high, raised)| who == account && high <= level && (!raised || wine));
                let full = p.exe.to_string_lossy().to_lowercase();
                let stem = p.exe.file_stem().unwrap_or_default().to_string_lossy().into_owned();
                p.barred = !own || full.is_empty() || full.starts_with(&system) || session(p.pid) != here || NEVER.contains(&&*stem.to_lowercase());
                if !p.barred && seen.contains(&p.pid) {
                    let [name, maker] = says(&p.exe);
                    if MAKERS.iter().any(|m| maker.to_lowercase().contains(m)) {
                        p.barred = true;
                    } else {
                        p.is = Some((stable(&p.exe), if name.is_empty() { capital(&stem) } else { name }));
                    }
                }
            }
            l.push(p);
            more = Process32NextW(s.0, &mut e);
        }
    }
    // The other processes of the same program are of the same application, whoever has started them.
    let known: HashMap<PathBuf, (String, String)> = l.iter().filter_map(|p| Some((p.exe.clone(), p.is.clone()?))).collect();
    for p in l.iter_mut().filter(|p| !p.barred && p.is.is_none()) {
        p.is = known.get(&p.exe).cloned();
    }
    l
}

/// The bytes that go back when it ends.  The exact figure is given since Windows 10 22H2; before, the smaller of two that bound it.
pub fn ram(pid: u32) -> i64 {
    let Some(h) = open(pid) else { return 0 };
    unsafe {
        let mut m: PROCESS_MEMORY_COUNTERS_EX2 = zeroed();
        m.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX2>() as u32;
        if K32GetProcessMemoryInfo(h.0, (&raw mut m).cast(), m.cb) != 0 && m.PrivateWorkingSetSize > 0 {
            return m.PrivateWorkingSetSize as i64;
        }
        let mut m: PROCESS_MEMORY_COUNTERS_EX = zeroed();
        m.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        if K32GetProcessMemoryInfo(h.0, (&raw mut m).cast(), m.cb) == 0 {
            return 0;
        }
        // wine counts as private only what went to the disk: often 0.
        [m.PrivateUsage, m.WorkingSetSize].into_iter().filter(|&n| n > 0).min().unwrap_or(0) as i64
    }
}

/// The bytes of the card that each process holds, from the counters that the task manager reads; None: this Windows has none.
/// NEVER TRIED on a real card.
pub fn card(_stop: &Stop, pc: &Pc) -> Option<HashMap<u32, i64>> {
    let l = counters(r"\GPU Process Memory(*)\Dedicated Usage")?;
    let ours = adapter(&pc.card()?.name);
    let mut m = HashMap::new();
    for (name, n) in l {
        // pid_4312_luid_0x00000000_0x0000D2A5_phys_0
        let name = name.to_lowercase();
        if ours.as_ref().is_some_and(|a| !name.contains(a)) {
            continue; // the graphics of the processor
        }
        if let Some(pid) = name.strip_prefix("pid_").and_then(|s| s.split('_').next()?.parse::<u32>().ok()) {
            *m.entry(pid).or_insert(0) += n;
        }
    }
    Some(m)
}

fn counters(path: &str) -> Option<Vec<(String, i64)>> {
    unsafe {
        let (mut q, mut c) = (ptr::null_mut(), ptr::null_mut());
        if PdhOpenQueryW(ptr::null(), 0, &mut q) != 0 {
            return None;
        }
        let read = || {
            if PdhAddEnglishCounterW(q, wide(path).as_ptr(), 0, &mut c) != 0 || PdhCollectQueryData(q) != 0 {
                return None;
            }
            let (mut size, mut n) = (0, 0);
            if PdhGetFormattedCounterArrayW(c, PDH_FMT_LARGE, &mut size, &mut n, ptr::null_mut()) != PDH_MORE_DATA {
                return None;
            }
            size += 4096; // a program may have come meanwhile
            let mut b = vec![0u64; size as usize / 8 + 1];
            let l = b.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
            if PdhGetFormattedCounterArrayW(c, PDH_FMT_LARGE, &mut size, &mut n, l) != 0 {
                return None;
            }
            Some(std::slice::from_raw_parts(l, n as usize).iter().filter(|x| x.FmtValue.CStatus <= PDH_CSTATUS_NEW_DATA).map(|x| {
                let end = (0..).take_while(|&i| *x.szName.add(i) != 0).count();
                (String::from_utf16_lossy(std::slice::from_raw_parts(x.szName, end)), x.FmtValue.Anonymous.largeValue)
            }).collect())
        };
        let mut read = read;
        let l = read();
        PdhCloseQuery(q);
        l
    }
}

/// The number that Windows gave to a card since it started, as the counters write it.  None: not found, every card is then counted.
fn adapter(name: &str) -> Option<String> {
    unsafe {
        let mut e: D3DKMT_ENUMADAPTERS2 = zeroed();
        if D3DKMTEnumAdapters2(&mut e) < 0 || e.NumAdapters == 0 {
            return None;
        }
        let mut l: Vec<D3DKMT_ADAPTERINFO> = vec![zeroed(); e.NumAdapters as usize];
        e.pAdapters = l.as_mut_ptr();
        if D3DKMTEnumAdapters2(&mut e) < 0 {
            return None;
        }
        l.truncate(e.NumAdapters as usize);
        let mut found = None;
        for a in &l {
            let mut r: D3DKMT_ADAPTERREGISTRYINFO = zeroed();
            let mut q = D3DKMT_QUERYADAPTERINFO { hAdapter: a.hAdapter, Type: KMTQAITYPE_ADAPTERREGISTRYINFO, pPrivateDriverData: (&raw mut r).cast(), PrivateDriverDataSize: size_of::<D3DKMT_ADAPTERREGISTRYINFO>() as u32 };
            let ok = D3DKMTQueryAdapterInfo(&mut q) >= 0;
            let s = String::from_utf16_lossy(&r.AdapterString);
            let s = s.split('\0').next().unwrap_or_default().to_lowercase();
            if ok && found.is_none() && !s.is_empty() && (s.contains(&name.to_lowercase()) || name.to_lowercase().contains(&s)) {
                found = Some(luid(&a.AdapterLuid));
            }
            D3DKMTCloseAdapter(&D3DKMT_CLOSEADAPTER { hAdapter: a.hAdapter });
        }
        found
    }
}

fn luid(l: &LUID) -> String {
    format!("luid_0x{:08x}_0x{:08x}", l.HighPart, l.LowPart)
}

/// What the cross of each window does: the application may ask to save, or stay.
pub fn close(p: &Program) {
    for (pid, w) in windows() {
        if p.all.iter().any(|x| x.pid == pid && alive(x)) {
            unsafe { PostMessageW(w, WM_CLOSE, 0, 0) };
        }
    }
}

pub fn alive(p: &Process) -> bool {
    process::alive(p.pid, p.born)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(["jeu", "éditeur 2", ""].map(capital), ["Jeu", "Éditeur 2", ""]);
        assert_eq!(stable(Path::new(r"C:\Users\x\AppData\Local\Discord\app-1.0.9163\Discord.exe")), r"c:\users\x\appdata\local\discord\*\discord.exe");
        assert_eq!(stable(Path::new(r"D:\Jeux\Mon Jeu 2\jeu.exe")), r"d:\jeux\mon jeu 2\jeu.exe");
        assert_eq!(luid(&LUID { HighPart: 0, LowPart: 0xD2A5 }), "luid_0x00000000_0x0000d2a5");
    }
}
