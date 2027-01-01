//! Looks at the computer: card, memory, processor, disk, system.  It only reads.
use std::{collections::HashMap, path::Path, process::Command, sync::Mutex, time::Duration};

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::{proc, stop::{Stop, lock}};

#[cfg_attr(windows, path = "windows.rs")]
#[cfg_attr(unix, path = "linux.rs")]
mod here;

pub use here::disk;
#[cfg(unix)]
pub(crate) use here::nvidia_smi;

// What stands in the way, when it is known.
pub const NO_CARD: &str = "no_card";
/// A GeForce is there, its driver does not answer.
pub const NO_DRIVER: &str = "no_driver";
/// Set by advise, which knows the engine.
pub const OLD_DRIVER: &str = "old_driver";
/// The engine has no code for it.
pub const OLD_CARD: &str = "old_card";
pub const RX6000_WIN: &str = "rx6000_windows";
pub const NO_AVX2: &str = "no_avx2";
pub const UNSUPPORTED: &str = "unsupported_card";

fn is_zero<T: Default + PartialEq>(x: &T) -> bool {
    *x == T::default()
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Gpu {
    /// nvidia, amd
    pub vendor: String,
    pub name: String,
    pub index: i64,
    pub total_mib: i64,
    /// -1: not known
    pub free_mib: i64,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub driver: String,
    /// 8.6: the generation that CUDA gives
    #[serde(skip_serializing_if = "String::is_empty")]
    pub compute: String,
    /// 110000 for gfx1100
    #[serde(skip_serializing_if = "is_zero")]
    pub gfx: i64,
    /// The most that the slot can carry, in theory; 0: not known
    #[serde(skip_serializing_if = "is_zero")]
    pub bus_mbs: i64,
    #[serde(rename = "bus", skip_serializing_if = "String::is_empty")]
    pub bus_name: String,
    /// One of the words above
    #[serde(skip_serializing_if = "String::is_empty")]
    pub refused: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Pc {
    /// linux, windows
    pub os: String,
    pub system: String,
    pub arch: String,
    pub cpu: String,
    pub cores: i64,
    pub avx2: bool,
    pub ram_total_mib: i64,
    pub ram_free_mib: i64,
    /// -1: not known
    pub disk_free_bytes: i64,
    #[serde(deserialize_with = "crate::or_default")]
    pub gpus: Vec<Gpu>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub problem: String,
    /// Read from ORTARIA_PC: another computer, for the tests
    #[serde(skip_serializing_if = "is_zero")]
    pub pretend: bool,
    /// For the tests too: MiB of the card (-1: not measured) and of RAM that programs hold on that computer as long as they run here.
    #[serde(skip_serializing_if = "HashMap::is_empty")]
    pub apps: HashMap<String, [i64; 2]>,
}

/// What a probe has looked at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Probe {
    /// The system, the processor and the memory.
    Host,
    Disk,
    Cards,
}

/// Describes this computer.  folder: where the models go.  Each probe is told as soon as it is over: none waits for the others.
pub fn look(stop: &Stop, folder: &Path, tell: &(dyn Fn(Probe, &Pc) + Sync)) -> Pc {
    if let Some(mut pc) = pretended() {
        pc.pretend = true;
        if pc.disk_free_bytes == 0 {
            pc.disk_free_bytes = disk(folder);
        }
        pc.settle();
        for p in [Probe::Host, Probe::Disk, Probe::Cards] {
            tell(p, &pc);
        }
        return pc;
    }
    let pc = Mutex::new(Pc { os: std::env::consts::OS.into(), arch: "amd64".into(), disk_free_bytes: -1, ..Pc::default() });
    // Told while it is held: what comes next never tells less than what came before.
    let put = |p: Probe, f: &mut dyn FnMut(&mut Pc)| {
        let mut x = lock(&pc);
        f(&mut x);
        tell(p, &x);
    };
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut mine = Pc::default();
            mine.cores = here::cores();
            here::host(&mut mine);
            put(Probe::Host, &mut |x| {
                *x = Pc { os: x.os.clone(), arch: x.arch.clone(), disk_free_bytes: x.disk_free_bytes, gpus: std::mem::take(&mut x.gpus), problem: std::mem::take(&mut x.problem), ..mine.clone() }
            });
        });
        s.spawn(|| {
            let n = disk(folder);
            put(Probe::Disk, &mut |x| x.disk_free_bytes = n);
        });
        let red = s.spawn(here::radeons);
        let mut l = nvidia(stop);
        l.extend(red.join().unwrap_or_default());
        let lost = l.is_empty() && here::nvidia_without_driver();
        put(Probe::Cards, &mut |x| {
            x.gpus = l.clone();
            x.refuse();
            if lost {
                x.problem = NO_DRIVER.into();
            }
        });
    });
    let mut pc = pc.into_inner().unwrap_or_else(|e| e.into_inner());
    pc.settle();
    pc
}

/// Another computer, for the tests: ORTARIA_PC, a file, or ORTARIA_SIMULATE, the words of the launcher.
pub(crate) fn pretended() -> Option<Pc> {
    let env = |n| std::env::var(n).ok().filter(|f: &String| !f.is_empty());
    match env("ORTARIA_PC") {
        Some(f) => serde_json::from_slice(&std::fs::read(f).ok()?).ok(),
        None => env("ORTARIA_SIMULATE").map(|s| simulated(&s)),
    }
}

/// kind=nvidia free=15825 total=16303 ram=26000 cores=8 avx2=1 bus=16000 gfx=100302 windows=1, as os/launch.c reads them, and for us:
/// ram_total=32000 disk=500 (GB) driver=580 name=RTX_5070_Ti.  kind=none: no card.
fn simulated(s: &str) -> Pc {
    let m: HashMap<&str, &str> = s.split_whitespace().filter_map(|w| w.split_once('=')).collect();
    let n = |k: &str, or: i64| m.get(k).map_or(or, |v| v.parse().unwrap_or(0));
    let kind = m.get("kind").copied().unwrap_or("nvidia");
    let windows = n("windows", cfg!(windows) as i64) != 0;
    let ram = n("ram", 16000);
    let total = n("total", 0);
    let mut pc = Pc {
        os: if windows { "windows" } else { "linux" }.into(),
        system: "simulation".into(),
        arch: "amd64".into(),
        cpu: "simulation".into(),
        cores: n("cores", 8),
        avx2: n("avx2", 1) != 0,
        ram_total_mib: n("ram_total", ram),
        ram_free_mib: ram,
        disk_free_bytes: m.get("disk").and_then(|v| v.parse::<f64>().ok()).map_or(0, |g| (g * 1e9) as i64),
        ..Pc::default()
    };
    if kind != "none" {
        let amd = kind == "amd";
        pc.gpus.push(Gpu {
            vendor: if amd { "amd" } else { "nvidia" }.into(),
            name: m.get("name").map_or_else(|| if amd { "Radeon" } else { "GeForce RTX" }.to_string(), |s| s.replace('_', " ")),
            total_mib: total,
            free_mib: n("free", total),
            driver: m.get("driver").unwrap_or(&if amd { "" } else { "999" }).to_string(),
            compute: m.get("compute").unwrap_or(&if amd { "" } else { "8.9" }).to_string(),
            gfx: n("gfx", if amd { 110000 } else { 0 }),
            bus_mbs: n("bus", 0),
            ..Gpu::default()
        });
    }
    pc
}

impl Pc {
    fn refuse(&mut self) {
        for g in &mut self.gpus {
            if g.refused.is_empty() {
                g.refused = refusal(&self.os, g).into();
            }
        }
    }

    /// Says which cards cannot do, and what is wrong with the computer as a whole.
    pub fn settle(&mut self) {
        self.refuse();
        if self.problem.is_empty() {
            self.problem = match self.card() {
                None => NO_CARD.into(),
                Some(g) if !g.refused.is_empty() => g.refused.clone(),
                _ if !self.avx2 => NO_AVX2.into(),
                _ => return,
            };
        }
    }

    fn best(&self) -> Option<usize> {
        let worth = |g: &Gpu| g.total_mib + if g.vendor == "nvidia" { 1 << 30 } else { 0 } + if g.refused.is_empty() { 1 << 40 } else { 0 };
        let mut best: Option<usize> = None;
        for (i, g) in self.gpus.iter().enumerate() {
            if best.is_none_or(|b| worth(g) > worth(&self.gpus[b])) {
                best = Some(i);
            }
        }
        best
    }

    /// The one the engine will use: one that it can use, a GeForce before a Radeon, the largest.
    pub fn card(&self) -> Option<&Gpu> {
        self.best().map(|i| &self.gpus[i])
    }

    pub fn card_mut(&mut self) -> Option<&mut Gpu> {
        self.best().map(|i| &mut self.gpus[i])
    }
}

fn refusal(system: &str, g: &Gpu) -> &'static str {
    if g.vendor == "nvidia" {
        // The engine is compiled for sm_86, sm_89 and sm_120.
        return match g.compute.as_str() {
            "8.6" | "8.9" | "12.0" => "",
            "" if Regex::new(r"RTX (30|40|50)\d\d").unwrap().is_match(&g.name) => "",
            _ => OLD_CARD,
        };
    }
    if system == "windows" && (g.gfx / 100 == 1003 || g.name.contains("RX 6")) {
        return RX6000_WIN;
    }
    match g.gfx {
        100300 | 100301 | 100302 | 110000 | 110001 | 110002 | 120000 | 120001 => "",
        _ => UNSUPPORTED,
    }
}

impl Gpu {
    /// The gigabytes of a card as its box says them: 24 for 24576 MiB, and for 23028.
    pub fn size(&self) -> i64 {
        let n = (self.total_mib + 512) / 1024;
        [4, 6, 8, 10, 11, 12, 16, 20, 24, 32, 48].into_iter().find(|&k| n == k || n == k - 1).unwrap_or(n)
    }

    /// The name without the brand: RTX 4090, RTX 4060 Laptop GPU, RX 7900 XTX.
    pub fn short(&self) -> &str {
        let mut s = self.name.as_str();
        for p in ["NVIDIA ", "GeForce ", "AMD ", "Radeon "] {
            s = s.strip_prefix(p).unwrap_or(s);
        }
        s
    }

    pub fn driver_major(&self) -> i64 {
        self.driver.split('.').next().and_then(|s| s.parse().ok()).unwrap_or(0)
    }
}

fn nvidia(stop: &Stop) -> Vec<Gpu> {
    let Some(smi) = here::nvidia_smi() else { return Vec::new() };
    let fields = "--query-gpu=index,name,memory.total,memory.free,driver_version,pcie.link.gen.max,pcie.link.width.max";
    // Drivers before 510 do not know the last word.
    for f in [format!("{fields},compute_cap"), fields.to_string()] {
        if let Ok(x) = proc::ask(Command::new(&smi).args([f.as_str(), "--format=csv,noheader,nounits"]), stop, Duration::from_secs(15))
            && x.ok {
                return parse_smi(&x.out);
            }
    }
    Vec::new()
}

/// Reads the lines of nvidia-smi.
pub fn parse_smi(out: &str) -> Vec<Gpu> {
    let mut l = Vec::new();
    for line in out.lines() {
        let w: Vec<&str> = line.split(',').map(|x| x.trim().trim_matches('"')).collect();
        if w.len() < 7 {
            continue;
        }
        let Ok(total) = w[2].parse() else { continue };
        let (bus_mbs, bus_name) = bus(w[5].parse().unwrap_or(0), w[6].parse().unwrap_or(0));
        l.push(Gpu {
            vendor: "nvidia".into(),
            name: w[1].into(),
            index: w[0].parse().unwrap_or(0),
            total_mib: total,
            free_mib: w[3].parse().unwrap_or(-1),
            driver: w[4].into(),
            compute: w.get(7).filter(|c| !c.contains('[')).map(|c| c.to_string()).unwrap_or_default(),
            bus_mbs,
            bus_name,
            ..Gpu::default()
        });
    }
    l
}

fn bus(generation: i64, lanes: i64) -> (i64, String) {
    let lane = match generation {
        1 => 250,
        2 => 500,
        3 => 985,
        4 => 1969,
        5 => 3938,
        6 => 7877,
        _ => 0,
    };
    if lane == 0 || lanes == 0 {
        return (0, String::new());
    }
    (lane * lanes, format!("PCIe {generation}.0 x{lanes}"))
}

/// The generation of a Radeon from its name, for Windows where the driver does not say it.
#[cfg_attr(unix, allow(dead_code))]
fn gfx_of(name: &str) -> i64 {
    if name.contains("RX 9060") {
        return 120000;
    }
    for (like, gfx) in [
        (r"RX 9070", 120001),
        (r"RX 79\d\d", 110000),
        (r"RX 7[78]\d\d", 110001),
        (r"RX 7[46]\d\d", 110002),
        (r"RX 6[89]\d\d", 100300),
        (r"RX 67\d\d", 100301),
        (r"RX 66\d\d", 100302),
        (r"RX 6[45]\d\d", 100304),
    ] {
        if Regex::new(like).unwrap().is_match(name) {
            return gfx;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smi() {
        let l = parse_smi("0, NVIDIA GeForce RTX 4090, 24564, 23028, 595.84, 4, 16, 8.9\n1, NVIDIA GeForce GTX 1060, [N/A], 1, 1, 1, 1\n2, NVIDIA GeForce RTX 3090, 24576, [N/A], 470.1, 4, 16\n");
        assert_eq!(l.len(), 2);
        assert_eq!((l[0].compute.as_str(), l[0].bus_mbs, l[0].bus_name.as_str(), l[0].size(), l[0].short()), ("8.9", 31504, "PCIe 4.0 x16", 24, "RTX 4090"));
        assert_eq!((l[1].free_mib, l[1].driver_major(), l[1].index), (-1, 470, 2));
        assert_eq!(refusal("linux", &l[1]), "");
    }

    #[test]
    fn radeons_by_name() {
        for (n, g) in [("AMD Radeon RX 9070 XT", 120001), ("AMD Radeon RX 9060 XT", 120000), ("AMD Radeon RX 7900 XTX", 110000), ("AMD Radeon RX 7600", 110002), ("AMD Radeon RX 6800", 100300), ("x", 0)] {
            assert_eq!(gfx_of(n), g, "{n}");
        }
    }

    #[test]
    fn this_computer() {
        let seen = Mutex::new(Vec::new());
        let pc = look(&Stop::new(), Path::new("/"), &|p, _| lock(&seen).push(p));
        assert_eq!(lock(&seen).len(), 3);
        assert!(pc.ram_total_mib > 0 && pc.disk_free_bytes > 0 && pc.cores > 0 && !pc.system.is_empty(), "{pc:?}");
    }
}
