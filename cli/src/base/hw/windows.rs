use std::path::{Path, PathBuf};

use windows_sys::Win32::{
    Storage::FileSystem::GetDiskFreeSpaceExW,
    System::{
        SystemInformation::{GetSystemDirectoryW, GlobalMemoryStatusEx, MEMORYSTATUSEX},
        Threading::IsProcessorFeaturePresent,
    },
};

use super::{Gpu, Pc, gfx_of};
use crate::win::{Key, LOCAL_MACHINE, wide};

pub fn nvidia_smi() -> Option<PathBuf> {
    crate::proc::find("nvidia-smi.exe").or_else(|| {
        let mut b = [0u16; 260];
        let n = unsafe { GetSystemDirectoryW(b.as_mut_ptr(), 260) } as usize;
        let p = PathBuf::from(String::from_utf16_lossy(&b[..n.min(260)])).join("nvidia-smi.exe");
        p.is_file().then_some(p)
    })
}

pub fn cores() -> i64 {
    std::thread::available_parallelism().map_or(1, |n| n.get() as i64)
}

pub fn host(pc: &mut Pc) {
    unsafe {
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut m) != 0 {
            pc.ram_total_mib = (m.ullTotalPhys >> 20) as i64;
            pc.ram_free_mib = (m.ullAvailPhys.min(m.ullAvailPageFile) >> 20) as i64;
        }
        pc.avx2 = IsProcessorFeaturePresent(40) != 0; // PF_AVX2_INSTRUCTIONS_AVAILABLE
    }
    if let Some(k) = Key::open(LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") {
        pc.cpu = k.text("ProcessorNameString").unwrap_or_default().split_whitespace().collect::<Vec<_>>().join(" ");
    }
    let build = crate::win::build();
    pc.system = format!("Windows {} · {build}", if build >= 22000 { "11" } else { "10" });
}

/// The free bytes where that folder is, or will be.
pub fn disk(folder: &Path) -> i64 {
    for d in folder.ancestors() {
        let mut free = 0u64;
        if unsafe { GetDiskFreeSpaceExW(wide(d).as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) } != 0 {
            return free as i64;
        }
    }
    -1
}

/// The list of the graphics drivers: name, memory, version.
fn adapters() -> Vec<Gpu> {
    const CLASS: &str = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";
    let Some(k) = Key::open(LOCAL_MACHINE, CLASS) else { return Vec::new() };
    let mut l = Vec::new();
    for n in k.keys() {
        let Some(s) = Key::open(LOCAL_MACHINE, &format!(r"{CLASS}\{n}")) else { continue };
        let name = s.text("DriverDesc").unwrap_or_default();
        if !name.is_empty() {
            l.push(Gpu {
                name,
                driver: s.text("DriverVersion").unwrap_or_default(),
                total_mib: (s.number("HardwareInformation.qwMemorySize").unwrap_or(0) >> 20) as i64,
                free_mib: -1,
                ..Gpu::default()
            });
        }
    }
    l
}

pub fn nvidia_without_driver() -> bool {
    adapters().iter().any(|g| g.name.contains("NVIDIA") || g.name.contains("GeForce"))
}

/// NEVER TRIED on a real Radeon.  The free memory is not known here: the launcher asks the driver for it when it starts.
pub fn radeons() -> Vec<Gpu> {
    let mut l = adapters();
    l.retain(|g| g.name.contains("Radeon RX")); // not the graphics of a processor, nor another brand
    for (i, g) in l.iter_mut().enumerate() {
        g.vendor = "amd".into();
        g.gfx = gfx_of(&g.name);
        g.index = i as i64;
    }
    l
}
