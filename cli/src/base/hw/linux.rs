use std::{collections::HashMap, ffi::CString, fs, os::unix::ffi::OsStrExt, path::{Path, PathBuf}};

use super::{Gpu, Pc};

pub fn nvidia_smi() -> Option<PathBuf> {
    crate::proc::find("nvidia-smi")
}

/// Those that we may use, whatever the share of their time.
pub fn cores() -> i64 {
    unsafe {
        let mut s: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut s) == 0 {
            return libc::CPU_COUNT(&s) as i64;
        }
    }
    std::thread::available_parallelism().map_or(1, |n| n.get() as i64)
}

fn text(p: impl AsRef<Path>) -> String {
    String::from_utf8_lossy(&fs::read(p).unwrap_or_default()).trim().to_string()
}

fn words(file: &str) -> HashMap<String, String> {
    let mut m = HashMap::new();
    for l in text(file).lines() {
        if let Some((k, v)) = l.split_once(':') {
            m.entry(k.trim().to_string()).or_insert_with(|| v.trim().to_string());
        }
    }
    m
}

pub fn host(pc: &mut Pc) {
    let m = words("/proc/meminfo");
    let mib = |k: &str| m.get(k).and_then(|s| s.trim_end_matches(" kB").parse::<i64>().ok()).unwrap_or(0) / 1024;
    (pc.ram_total_mib, pc.ram_free_mib) = (mib("MemTotal"), mib("MemAvailable"));
    let c = words("/proc/cpuinfo");
    let of = |k: &str| c.get(k).map(String::as_str).unwrap_or_default();
    pc.cpu = of("model name").split_whitespace().collect::<Vec<_>>().join(" ");
    pc.avx2 = of("flags").split(' ').any(|f| f == "avx2");
    pc.system = "Linux".into();
    for l in text("/etc/os-release").lines() {
        if let Some(v) = l.strip_prefix("PRETTY_NAME=") {
            pc.system = format!("Linux · {}", v.trim_matches('"'));
        }
    }
}

/// The free bytes where that folder is, or will be.
pub fn disk(folder: &Path) -> i64 {
    for d in folder.ancestors() {
        let Ok(p) = CString::new(d.as_os_str().as_bytes()) else { return -1 };
        unsafe {
            let mut s: libc::statvfs = std::mem::zeroed();
            if libc::statvfs(p.as_ptr(), &mut s) == 0 {
                return s.f_bavail as i64 * s.f_frsize as i64;
            }
        }
    }
    -1
}

pub fn nvidia_without_driver() -> bool {
    let Ok(l) = fs::read_dir("/sys/bus/pci/devices") else { return false };
    l.flatten().any(|d| text(d.path().join("vendor")) == "0x10de" && text(d.path().join("class")).starts_with("0x03"))
}

/// Reads the kernel driver, as scripts/card.sh.
pub fn radeons() -> Vec<Gpu> {
    let mut nodes: Vec<(i64, PathBuf)> = fs::read_dir("/sys/class/kfd/kfd/topology/nodes")
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| (e.file_name().to_string_lossy().parse().unwrap_or(0), e.path()))
        .collect();
    nodes.sort();
    let pairs = |p: PathBuf| -> HashMap<String, i64> {
        text(p).lines().filter_map(|l| l.split_once(' ')).map(|(k, v)| (k.to_string(), v.trim().parse().unwrap_or(0))).collect()
    };
    let (mut rank, mut l) = (0, Vec::new());
    for (_, n) in nodes {
        let p = pairs(n.join("properties"));
        let of = |k: &str| p.get(k).copied().unwrap_or(0);
        let gfx = of("gfx_target_version");
        if gfx == 0 {
            continue; // a processor
        }
        let dev = PathBuf::from(format!("/sys/class/drm/renderD{}/device", of("drm_render_minor")));
        let number = |f: &str| text(dev.join(f)).parse::<i64>().unwrap_or(0);
        let all = number("mem_info_vram_total");
        let name = text(dev.join("product_name"));
        let g = Gpu {
            vendor: "amd".into(),
            name: if name.is_empty() { format!("Radeon (gfx{}{}{:x})", gfx / 10000, gfx / 100 % 100, gfx % 100) } else { name },
            index: rank,
            gfx,
            total_mib: all >> 20,
            free_mib: (all - number("mem_info_vram_used")) >> 20,
            bus_mbs: pairs(n.join("io_links/0/properties")).get("max_bandwidth").copied().unwrap_or(0),
            driver: text("/sys/module/amdgpu/version"),
            ..Gpu::default()
        };
        rank += 1;
        // The graphics of a processor have no memory of their own.
        if !(gfx / 100 == 1003 && gfx > 100304 || gfx == 110003 || gfx / 100 == 1105) {
            l.push(g);
        }
    }
    l
}
