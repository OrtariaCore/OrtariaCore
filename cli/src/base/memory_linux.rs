//! The applications of the desktop on Linux: those that a .desktop file describes.  A process that none describes is not shown.
use std::{collections::{HashMap, HashSet}, fs, os::unix::fs::MetadataExt, path::{Path, PathBuf}, process::Command, time::Duration};

use super::{Process, Program};
use crate::{core::home, engine::os as process, hw::{self, Pc}, proc, stop::Stop};

/// What a .desktop file says of an application.
struct Entry {
    id: String,
    name: String,
    /// The program that it starts, its links followed.
    exe: PathBuf,
    /// The name of the command as it is written.
    command: String,
    barred: bool,
}

/// Kinds of applications that are of the desktop, or that hold the work of others.
const NEVER: [&str; 6] = ["TerminalEmulator", "FileManager", "System", "Settings", "Security", "DesktopSettings"];
/// They run anything: their own name says nothing.
const RUNNERS: [&str; 16] = ["sh", "bash", "dash", "zsh", "env", "python", "perl", "ruby", "node", "java", "gjs", "wine", "wine64", "mono", "flatpak", "snap"];
/// The desktop, whatever its file says.
const DESKTOP: [&str; 16] = [
    "gnome-", "plasma", "kwin", "xfce4-", "xfwm", "xfdesktop", "cinnamon", "mate-", "sway", "hyprland", "Xorg", "Xwayland", "systemd", "dbus", "pipewire", "wireplumber",
];

fn runner(name: &str) -> bool {
    let n = name.trim_end_matches(|c: char| c.is_ascii_digit() || c == '.');
    RUNNERS.contains(&n) || RUNNERS.contains(&name)
}

fn folders() -> Vec<PathBuf> {
    let env = |n: &str| std::env::var_os(n).filter(|v| !v.is_empty());
    let mut l = vec![env("XDG_DATA_HOME").map_or_else(|| home().join(".local/share"), PathBuf::from)];
    match env("XDG_DATA_DIRS") {
        Some(d) => l.extend(std::env::split_paths(&d)),
        None => l.extend(["/usr/local/share", "/usr/share"].map(PathBuf::from)),
    }
    l.extend([home().join(".local/share/flatpak/exports/share"), "/var/lib/flatpak/exports/share".into(), "/var/lib/snapd/desktop".into()]);
    l.into_iter().map(|d| d.join("applications")).collect()
}

fn entries(lang: &str) -> Vec<Entry> {
    let (mut l, mut seen) = (Vec::new(), HashSet::new());
    for d in folders() {
        for f in fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path()) {
            let Some(id) = f.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_suffix(".desktop")) else { continue };
            if seen.insert(id.to_string())
                && let Some(e) = fs::read_to_string(&f).ok().and_then(|s| entry(id, &s, lang)) {
                    l.push(e);
                }
        }
    }
    l
}

fn entry(id: &str, text: &str, lang: &str) -> Option<Entry> {
    let mut m: HashMap<&str, &str> = HashMap::new();
    let mut inside = false;
    for l in text.lines().map(str::trim) {
        if l.starts_with('[') {
            inside = l == "[Desktop Entry]";
        } else if let Some((k, v)) = l.split_once('=').filter(|_| inside) {
            m.entry(k.trim()).or_insert(v.trim());
        }
    }
    let of = |k: &str| m.get(k).copied().unwrap_or_default();
    if of("Type") != "Application" || of("Hidden") == "true" {
        return None;
    }
    // Exec=env A=b "/a program" --option %U
    let words = split(of("Exec"));
    let mut words = words.iter().map(String::as_str).skip_while(|w| *w == "env" || w.ends_with("/env") || w.contains('=') && !w.starts_with('/'));
    let mut first = words.next()?;
    let name = |p: &str| Path::new(p).file_name().unwrap_or_default().to_string_lossy().into_owned();
    if runner(&name(first)) {
        // The script that it runs, if it is one; a program in a box is known by its group instead.
        first = words.find(|w| w.starts_with('/')).unwrap_or(first);
    }
    let path = if first.contains('/') { PathBuf::from(first) } else { proc::find(first).unwrap_or_else(|| first.into()) };
    let command = name(first);
    let barred = of("NoDisplay") == "true" || of("Terminal") == "true" || of("Categories").split(';').any(|c| NEVER.contains(&c)) || DESKTOP.iter().any(|d| command.starts_with(d));
    let own = format!("Name[{lang}]");
    let title = [of(&own), of("Name")].into_iter().find(|s| !s.is_empty())?.to_string();
    Some(Entry { id: id.into(), name: title, exe: fs::canonicalize(&path).unwrap_or(path), command, barred })
}

fn split(s: &str) -> Vec<String> {
    let (mut l, mut w, mut quoted, mut chars) = (Vec::new(), String::new(), false, s.chars());
    while let Some(c) = chars.next() {
        match c {
            '"' => quoted = !quoted,
            '\\' if quoted => w.extend(chars.next()),
            ' ' if !quoted => l.push(std::mem::take(&mut w)),
            c => w.push(c),
        }
    }
    l.push(w);
    l.retain(|w| !w.is_empty());
    l
}

/// The name that the desktop gave to the group of a process: app-gnome-firefox-1234.scope, app-flatpak-org.gimp.GIMP-55.scope,
/// snap.firefox.firefox.….scope.
fn scope(pid: u32) -> Option<String> {
    let s = fs::read_to_string(format!("/proc/{pid}/cgroup")).ok()?;
    let last = s.lines().find_map(|l| l.strip_prefix("0::"))?.rsplit('/').find(|w| w.starts_with("app-") || w.starts_with("snap."))?.to_string();
    let last = last.replace("\\x2d", "-");
    let s = last.strip_suffix(".scope").or(last.strip_suffix(".service")).unwrap_or(&last);
    if let Some(s) = s.strip_prefix("snap.") {
        let mut w = s.split('.');
        return Some(format!("{}_{}", w.next()?, w.next()?.split('-').next()?));
    }
    let s = s.strip_prefix("app-")?;
    let s = s.rsplit_once(['-', '@']).filter(|x| x.1.chars().all(|c| c.is_ascii_alphanumeric())).map_or(s, |x| x.0);
    Some(s.to_string())
}

fn is<'a>(l: &'a [Entry], pid: u32, exe: &Path, args: &[String]) -> Option<&'a Entry> {
    let base = exe.file_name().unwrap_or_default().to_string_lossy();
    if let Some(s) = scope(pid)
        && let Some(e) = l.iter().find(|e| s == e.id || s.strip_suffix(&e.id).is_some_and(|x| x.ends_with('-'))) {
            return Some(e);
        }
    if runner(&base) {
        // The script it runs, if it is that of an application.
        let script = args.iter().skip(1).find(|a| !a.starts_with('-')).filter(|a| a.starts_with('/')).map(|a| fs::canonicalize(a).unwrap_or_else(|_| a.into()))?;
        return l.iter().find(|e| e.exe == script);
    }
    let common = |d: &Path| ["/bin", "/usr/bin", "/usr/local/bin", "/usr/games", "/usr/lib", "/usr/libexec"].iter().any(|c| d == Path::new(c)) || d.ends_with(".local/bin");
    l.iter().find(|e| e.exe == exe).or_else(|| l.iter().find(|e| !runner(&e.command) && e.command == base)).or_else(|| {
        let d = exe.parent().filter(|d| !common(d))?;
        l.iter().find(|e| e.exe.parent() == Some(d))
    })
}

/// The rights of a process over the others: none for a program of the user.
fn rights(pid: &str) -> Option<([u32; 4], u64)> {
    let s = fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let of = |k: &str| s.lines().find_map(|l| l.strip_prefix(k)).unwrap_or_default().trim().to_string();
    let ids: Vec<u32> = of("Uid:").split_whitespace().filter_map(|w| w.parse().ok()).collect();
    Some((ids.try_into().ok()?, u64::from_str_radix(&of("CapEff:"), 16).ok()?))
}

pub fn processes(lang: &str) -> Vec<Process> {
    let desk = entries(lang);
    let Some((me, mine)) = rights("self") else { return Vec::new() };
    let mut l = Vec::new();
    for e in fs::read_dir("/proc").into_iter().flatten().flatten() {
        let name = e.file_name();
        let Some(pid) = name.to_str().and_then(|n| n.parse::<u32>().ok()) else { continue };
        let Some(stat) = fs::read(e.path().join("stat")).ok().map(|b| String::from_utf8_lossy(&b).into_owned()) else { continue };
        let Some(w) = stat.rfind(')').map(|i| stat[i + 1..].split_whitespace().collect::<Vec<_>>()) else { continue };
        if w.first().is_none_or(|s| matches!(*s, "Z" | "X")) {
            continue;
        }
        let (parent, born) = (w.get(1).and_then(|n| n.parse().ok()).unwrap_or(0), w.get(19).and_then(|n| n.parse().ok()).unwrap_or(0));
        let own = e.metadata().is_ok_and(|m| m.uid() == me[0]) && rights(&pid.to_string()).is_some_and(|(ids, can)| ids == [me[0]; 4] && can & !mine == 0);
        let mut p = Process { pid, parent, born, barred: !own, ..Process::default() };
        if own {
            p.exe = fs::read_link(e.path().join("exe")).unwrap_or_default();
            if let Some(s) = p.exe.to_str().and_then(|s| s.strip_suffix(" (deleted)")) {
                p.exe = s.into(); // the application was updated while it runs
            }
            let args: Vec<String> = fs::read(e.path().join("cmdline")).unwrap_or_default().split(|b| *b == 0).map(|b| String::from_utf8_lossy(b).into_owned()).collect();
            let base = p.exe.file_name().unwrap_or_default().to_string_lossy().into_owned();
            if DESKTOP.iter().any(|d| base.starts_with(d)) {
                p.barred = true;
            } else if let Some(x) = is(&desk, pid, &p.exe, &args) {
                p.is = Some((x.id.clone(), x.name.clone()));
                p.barred = x.barred;
            }
        }
        l.push(p);
    }
    l
}

/// The bytes that go back when it ends: neither its files nor what it shares.
pub fn ram(pid: u32) -> i64 {
    let s = fs::read_to_string(format!("/proc/{pid}/smaps_rollup")).unwrap_or_default();
    s.lines().find_map(|l| l.strip_prefix("Private_Dirty:")).and_then(|l| l.trim().trim_end_matches(" kB").parse::<i64>().ok()).unwrap_or(0) << 10
}

/// The bytes of the card that each process holds; None: it is not said.
pub fn card(stop: &Stop, pc: &Pc) -> Option<HashMap<u32, i64>> {
    let g = pc.card()?;
    if g.vendor == "nvidia" {
        let a = proc::ask(Command::new(hw::nvidia_smi()?).args(["-q", "-x", "-i", &g.index.to_string()]), stop, Duration::from_secs(15)).ok().filter(|a| a.ok)?;
        return parse(&a.out);
    }
    Some(radeon())
}

/// Reads <process_info> of nvidia-smi -q -x, where the drawing programs are with the computing ones.
fn parse(xml: &str) -> Option<HashMap<u32, i64>> {
    let mut m = HashMap::new();
    let between = |s: &str, tag: &str| Some(s.split_once(&format!("<{tag}>"))?.1.split_once("</")?.0.trim().to_string());
    let mut said = xml.contains("<processes>");
    for x in xml.split("<process_info>").skip(1) {
        let Some(pid) = between(x, "pid").and_then(|p| p.parse::<u32>().ok()) else { continue };
        match between(x, "used_memory").and_then(|n| n.split_whitespace().next()?.parse::<i64>().ok()) {
            Some(n) => *m.entry(pid).or_insert(0) = n << 20,
            None => said = false, // N/A
        }
    }
    said.then_some(m)
}

/// NEVER TRIED on a real Radeon: what the kernel writes for each client of the driver, counted once.
fn radeon() -> HashMap<u32, i64> {
    let mut m = HashMap::new();
    for e in fs::read_dir("/proc").into_iter().flatten().flatten() {
        let Some(pid) = e.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else { continue };
        let mut seen = HashSet::new();
        for f in fs::read_dir(e.path().join("fdinfo")).into_iter().flatten().flatten() {
            let s = fs::read_to_string(f.path()).unwrap_or_default();
            let of = |k: &str| s.lines().find_map(|l| l.strip_prefix(k)).map(|v| v.trim().to_string());
            if let (Some(c), Some(n)) = (of("drm-client-id:"), of("drm-memory-vram:"))
                && seen.insert(c) {
                    *m.entry(pid).or_insert(0) += n.split_whitespace().next().and_then(|n| n.parse::<i64>().ok()).unwrap_or(0) << 10;
                }
        }
    }
    m
}

/// SIGTERM to the first process of the application only: it closes the others itself, and may ask to save.
pub fn close(p: &Program) {
    for x in &p.all {
        if !p.all.iter().any(|y| y.pid == x.parent) && alive(x) {
            unsafe { libc::kill(x.pid as i32, libc::SIGTERM) };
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
    fn desktop_files() {
        let e = entry("web", "[Desktop Entry]\nType=Application\nName=Web\nName[fr]=Toile\nExec=env A=b \"/opt/my web/web\" --new %U\nCategories=Network;\n[Desktop Action x]\nName=No\nExec=/bin/no", "fr").unwrap();
        assert_eq!((e.name.as_str(), e.exe.as_path(), e.command.as_str(), e.barred), ("Toile", Path::new("/opt/my web/web"), "web", false));
        let script = entry("s", "[Desktop Entry]\nType=Application\nName=S\nExec=/usr/bin/python3 /opt/s/main.py\n", "en").unwrap();
        assert_eq!(script.exe, Path::new("/opt/s/main.py"));
        for bad in ["Categories=System;TerminalEmulator;", "NoDisplay=true", "Terminal=true", "Categories=GTK;FileManager;"] {
            assert!(entry("t", &format!("[Desktop Entry]\nType=Application\nName=T\nExec=/opt/t\n{bad}"), "en").unwrap().barred, "{bad}");
        }
        assert!(entry("d", "[Desktop Entry]\nType=Application\nName=D\nExec=gnome-shell", "en").unwrap().barred);
        assert!(entry("l", "[Desktop Entry]\nType=Link\nName=L", "en").is_none());
        let l = [e, script];
        assert_eq!(is(&l, 0, Path::new("/opt/my web/helper"), &[]).unwrap().id, "web");
        assert_eq!(is(&l, 0, Path::new("/usr/bin/python3.11"), &["python3".into(), "/opt/s/main.py".into()]).unwrap().id, "s");
        assert!(is(&l, 0, Path::new("/usr/bin/python3.11"), &["python3".into(), "/home/x/work.py".into()]).is_none(), "the work of the user");
    }

    #[test]
    fn card_by_process() {
        let x = "<gpu><processes><process_info><pid>12</pid><type>G</type><process_name>/usr/lib/x</process_name><used_memory>310 MiB</used_memory></process_info>\
                 <process_info><pid>13</pid><used_memory>4 MiB</used_memory></process_info></processes></gpu>";
        assert_eq!(parse(x), Some(HashMap::from([(12, 310 << 20), (13, 4 << 20)])));
        assert_eq!(parse(&x.replace("310 MiB", "N/A")), None);
        assert_eq!(parse("<gpu></gpu>"), None);
    }
}
