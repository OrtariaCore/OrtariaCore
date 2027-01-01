//! Which model suits a computer.  The order and the reasons are the rules of the catalogue; whether a version fits is asked of the
//! launcher, so no setting of the engine is copied here.
use std::{collections::HashMap, path::Path, sync::Arc};

use crate::{catalog::{Catalog, Speed, Variant}, engine, error::{Error, Result}, hw::{self, Pc}, stop::Stop};

// Why a version cannot be taken.
pub const NOT_ONLINE: &str = "not_online";
pub const UNTESTED: &str = "untested";
/// Free memory of the card.
pub const LACK_VRAM: &str = "lack_vram";
/// The card is too small, whatever is closed.
pub const SMALL_CARD: &str = "small_card";
/// Free RAM.
pub const LACK_RAM: &str = "lack_ram";
/// The computer has too little.
pub const SMALL_RAM: &str = "small_ram";
pub const LACK_DISK: &str = "lack_disk";
/// Problem of the computer.
pub const BAD_CARD: &str = "bad_card";
/// Another refusal, in its own words.
pub const LAUNCHER: &str = "launcher";

#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub variant: Arc<Variant>,
    pub ok: bool,
    /// Not now, but it would fit once other programs have given their memory back.
    pub possible: bool,
    /// It fits, but with too little RAM left for what makes it fast: a smaller version of the same model is at ease here.
    pub tight: bool,
    /// One of the words above.
    pub why: &'static str,
    /// Bytes.
    pub need: i64,
    pub left: i64,
    pub said: String,
    /// In memory; None: not asked, for a version that this computer will never take or that is not published.
    pub needs: Option<Needs>,
    /// Tokens; 0: the longest that fits.
    pub context: i64,
    pub download: i64,
    /// While it installs, what is already there taken off.
    pub disk: i64,
    pub uncensored: Option<Box<Choice>>,
}

pub struct Advice {
    pub pc: Pc,
    /// The best one is the first of the choices.
    pub best: bool,
    pub reason: String,
    /// Those that can be installed, the best first.
    pub choices: Vec<Choice>,
    /// Those that cannot now, with why: first those that could once memory is freed.
    pub others: Vec<Choice>,
    /// A Radeon.
    pub experiment: bool,
    /// Smaller versions of a model whose larger one fits, and everything else.
    all: HashMap<String, Choice>,
}

/// Kept free on the disk.
pub(crate) const MARGIN: i64 = 1 << 30;

/// Compares every version of the catalogue with the computer.  have says how many bytes of a file are on the disk already, bare which
/// versions would come without the file of their images.
pub fn advise(stop: &Stop, c: &Catalog, launch: &Path, lang: &str, mut pc: Pc, have: &(dyn Fn(&str) -> i64 + Sync), bare: &(dyn Fn(&Variant) -> bool + Sync)) -> Result<Advice> {
    let mut experiment = false;
    if let Some(g) = pc.card() {
        experiment = g.vendor == "amd";
        let old = c.engine(&pc.os, &g.vendor).is_some_and(|e| e.driver_min > 0 && !g.driver.is_empty() && g.driver_major() < e.driver_min);
        if old && pc.problem.is_empty() {
            pc.problem = hw::OLD_DRIVER.into();
        }
    }
    // The launcher is asked for all of them at once.
    let looked: Vec<Result<Choice>> = std::thread::scope(|s| {
        let l: Vec<_> = c.variants().map(|v| (v, &pc)).map(|(v, pc)| s.spawn(move || look(stop, c, launch, pc, v, have, bare(v)))).collect();
        l.into_iter().map(|t| t.join().unwrap_or_else(|_| Err(Error::other("the comparison failed")))).collect()
    });
    let mut all = HashMap::new();
    for x in looked {
        let x = x?;
        all.insert(x.variant.id.clone(), x);
    }
    for v in c.variants().filter(|v| v.uncensored) {
        let half = Box::new(all[&v.id].clone());
        if let Some(x) = all.get_mut(&v.of) {
            x.uncensored = Some(half);
        }
    }
    let (mut choices, mut others) = (Vec::new(), Vec::new());
    // One that better files renewed is shown only to who has it.
    let past = |v: &Variant| c.renewed(v).is_some() && !v.needed().all(|n| c.files.get(n).is_some_and(|f| have(n) >= f.bytes));
    for v in c.variants().filter(|v| !v.uncensored && !past(v)) {
        let x = &all[&v.id];
        if !x.ok {
            others.push(x.clone());
        } else if !v.replaced_by.iter().any(|id| all.get(id).is_some_and(|r| r.ok && !r.tight)) {
            choices.push(x.clone());
        }
    }
    // A smaller version comes before the one that is tight here: it is the one to take.
    for i in 0..choices.len() {
        if choices[i].tight && let Some(j) = choices.iter().position(|x| x.variant.replaced_by.contains(&choices[i].variant.id)).filter(|j| *j > i) {
            let x = choices.remove(j);
            choices.insert(i, x);
        }
    }
    others.sort_by_key(|x| !x.possible);
    let total = pc.card().map(|g| g.total_mib);
    let rule = c.rules.iter().find(|r| all[&r.pick].ok && !all[&r.pick].tight && total.is_some_and(|t| t >= r.card_min_mib && (r.card_max_mib <= 0 || t <= r.card_max_mib)));
    // Nothing smaller fits either: then it is that one.
    let rule = rule.or_else(|| c.rules.iter().find(|r| all[&r.pick].ok && total.is_some_and(|t| t >= r.card_min_mib && (r.card_max_mib <= 0 || t <= r.card_max_mib))));
    let mut reason = String::new();
    if let Some(r) = rule {
        reason = r.why.of(lang).to_string();
        let first = match choices.iter().position(|x| x.variant.id == r.pick) {
            Some(i) => choices.remove(i),
            None => all[&r.pick].clone(),
        };
        choices.insert(0, first);
    }
    Ok(Advice { pc, best: rule.is_some(), reason, choices, others, experiment, all })
}

/// What the engine takes beside the experts of NemoChonk, in MiB, as its own command counts it (nemo_ram in os/ortariacore.c, 1.2.1): 60 of
/// buffers, 384 of work, 614 for the server itself, 512 never taken from the computer.
const M5_BESIDE: i64 = 60 + 384 + 614 + 512;
/// Lent places have a copy each.
const M5_LENT: i64 = 250;
/// Second copies that make it fast.
const M5_COPIES: i64 = 816;
/// Free on the card: with less, the smaller weights are the ones that were made for it.
const M5_CARD: i64 = 14000;

/// The free RAM that a version needs with the share that the card would keep, in MiB.  For NemoChonk it is what its experts weigh, less
/// those that the launcher and the engine put on the card, and what stands beside them.  COMPUTED, a little careful; what was measured is
/// in DEVELOPPEMENT.md.
pub fn ram_need(v: &Variant, p: &engine::Plan) -> i64 {
    let shared = if v.experts_mib > 0 { v.experts_mib - p.pool.min(v.experts_mib) + M5_BESIDE + if p.lends { M5_LENT } else { 0 } + 64 } else { 0 };
    shared.max(v.ram_free_mib)
}

/// The free RAM with which it keeps all that makes it fast; 0: a version for which that says nothing.
pub fn ram_ease(v: &Variant, p: &engine::Plan) -> i64 {
    if v.experts_mib == 0 {
        return 0;
    }
    let n = v.experts_mib - p.pool_first.min(v.experts_mib) + M5_BESIDE + if p.lends { M5_LENT } else { 0 } + M5_COPIES + p.beside;
    n.max(ram_need(v, p))
}

/// What a version needs in memory and what is there, in MiB.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct Needs {
    pub card: i64,
    /// -1: not known.
    pub card_free: i64,
    pub ram: i64,
    pub ram_free: i64,
    /// The RAM with which it is at ease: see ram_ease.  0: nothing to say.
    pub ram_ease: i64,
}

impl Needs {
    /// It starts, and has little to spare.
    pub fn tight(&self) -> bool {
        !self.lacks() && self.ram_free < self.ram_ease
    }
    pub fn card_lacks(&self) -> bool {
        self.card_free >= 0 && self.card_free < self.card
    }
    pub fn ram_lacks(&self) -> bool {
        self.ram_free < self.ram
    }
    pub fn lacks(&self) -> bool {
        self.card_lacks() || self.ram_lacks()
    }
}

/// The same computer with that much free on its card and in its RAM.
fn with(pc: &Pc, card: Option<i64>, ram: Option<i64>) -> Pc {
    let mut pc = pc.clone();
    if let (Some(g), Some(n)) = (pc.card_mut(), card) {
        g.free_mib = n;
    }
    pc.ram_free_mib = ram.unwrap_or(pc.ram_free_mib);
    pc
}

/// The least that a version needs on the card, and then in RAM: with more on the card, NemoChonk takes less RAM.
pub fn needs(stop: &Stop, c: &Catalog, launch: &Path, pc: &Pc, v: &Variant) -> Result<Needs> {
    let free = pc.card().map_or(-1, |g| g.free_mib);
    let mut n = Needs { card: 0, card_free: free, ram: 0, ram_free: pc.ram_free_mib, ram_ease: 0 };
    // A card where nothing is free: the launcher says what it wants, what it keeps for the screen put back.
    let kept = if pc.os == "windows" { 512 } else { 0 };
    let mut at = kept;
    for _ in 0..4 {
        let p = engine::ask(stop, launch, &with(pc, Some(at), Some(1 << 20)), c, v)?;
        if p.lack != "vram" {
            break;
        }
        // It may ask for more once it has that: the largest version of a model does.
        n.card = p.need + at - p.left;
        at = n.card;
    }
    let card = if free < 0 { None } else { Some(free.max(n.card)) };
    let p = engine::ask(stop, launch, &with(pc, card, Some(1)), c, v)?;
    if p.lack == "ram" {
        n.ram = p.need;
    }
    let p = engine::ask(stop, launch, &with(pc, card, Some(1 << 20)), c, v)?;
    n.ram = n.ram.max(ram_need(v, &p));
    n.ram_ease = ram_ease(v, &p);
    Ok(n)
}

/// What the system and the desktop keep when everything else is closed, in MiB: card, RAM.  SUPPOSED, not measured.  It only parts the
/// versions that closing programs can bring back from those that this computer will never take.
fn kept(os: &str) -> (i64, i64) {
    if os == "windows" { (600, 4096) } else { (300, 2048) }
}

fn look(stop: &Stop, c: &Catalog, launch: &Path, pc: &Pc, v: &Arc<Variant>, have: &dyn Fn(&str) -> i64, bare: bool) -> Result<Choice> {
    let mut x = Choice { variant: v.clone(), ok: false, possible: false, tight: false, why: "", need: 0, left: 0, said: String::new(), needs: None, context: 0, download: 0, disk: 0, uncensored: None };
    if v.state != "untested" {
        for n in v.names().filter(|n| !bare || *n != v.vision) {
            let b = c.files[n].bytes;
            x.download += b;
            x.disk += b - have(n).min(b);
        }
    }
    let no = |x: Choice, why, need, left| Ok(Choice { why, need, left, ..x });
    // What the computer can never do comes first, then what is not published yet, then what can be freed.
    let Some(g) = pc.card().filter(|_| pc.problem.is_empty()) else { return no(x, BAD_CARD, 0, 0) };
    if v.card_gb > 0 && g.size() < v.card_gb {
        return no(x, SMALL_CARD, v.card_gb << 30, g.size() << 30);
    }
    // A computer sold with 32 GB shows a little less; the graphics of its processor may take 2 GB more.
    if v.ram_gb > 0 && pc.ram_total_mib < v.ram_gb * 1024 * 7 / 8 {
        return no(x, SMALL_RAM, v.ram_gb << 30, ((pc.ram_total_mib + 512) / 1024) << 30);
    }
    match v.state.as_str() {
        "ready" => {}
        "not_online" => return no(x, NOT_ONLINE, 0, 0),
        _ => return no(x, UNTESTED, 0, 0),
    }
    let (said, lack) = fits(stop, c, launch, pc, v)?;
    (x.context, x.said) = (said.context, said.said);
    x.needs = needs(stop, c, launch, pc, v).ok(); // for the gauge: a comparison does not fail for it
    let room = x.disk + MARGIN;
    let full = pc.disk_free_bytes >= 0 && pc.disk_free_bytes < room;
    if let Some((why, need, left)) = lack {
        if [LACK_VRAM, LACK_RAM].contains(&why) {
            // Would it fit if the other programs were closed?
            let (card, ram) = kept(&pc.os);
            let empty = with(pc, (g.free_mib >= 0).then(|| g.free_mib.max(g.total_mib - card)), Some(pc.ram_free_mib.max(pc.ram_total_mib - ram)));
            x.possible = fits(stop, c, launch, &empty, v)?.1.is_none();
        }
        if x.possible && full {
            x.possible = false; // it could not even be downloaded
            return no(x, LACK_DISK, room, pc.disk_free_bytes);
        }
        return no(x, why, need, left);
    }
    if full {
        return no(x, LACK_DISK, room, pc.disk_free_bytes);
    }
    x.ok = true;
    let screen = if pc.os == "windows" { 512 } else { 0 };
    x.tight = v.experts_mib > 0 && (x.needs.is_some_and(|n| n.tight()) || v.card_gb >= 16 && g.free_mib >= 0 && g.free_mib - screen < M5_CARD);
    Ok(x)
}

/// What the launcher says of a version here, and what it lacks: why, what is needed and what is there, in bytes of the whole memory.
pub(crate) type Lack = Option<(&'static str, i64, i64)>;

pub(crate) fn fits(stop: &Stop, c: &Catalog, launch: &Path, pc: &Pc, v: &Variant) -> Result<(engine::Plan, Lack)> {
    let p = engine::ask(stop, launch, pc, c, v)?;
    let free = pc.card().map_or(-1, |g| g.free_mib);
    // The launcher counts without what it keeps for the screen on Windows; the user reads what is free on the whole card.
    let aside = if free >= 0 { free - p.left } else { 0 };
    let lack = match p.lack.as_str() {
        _ if p.ok => {
            let ram = ram_need(v, &p);
            (pc.ram_free_mib < ram).then_some((LACK_RAM, ram << 20, pc.ram_free_mib << 20))
        }
        "vram" => Some((LACK_VRAM, (p.need + aside) << 20, (p.left + aside) << 20)),
        "vram_total" => Some((SMALL_CARD, p.need << 20, p.left << 20)),
        "ram" => Some((LACK_RAM, p.need << 20, p.left << 20)),
        _ => Some((LAUNCHER, 0, 0)),
    };
    Ok((p, lack))
}

impl Advice {
    /// The choice for a version, normal or not; None: not in the catalogue.
    pub fn find(&self, id: &str) -> Option<&Choice> {
        self.all.get(id)
    }

    pub fn speed<'a>(&self, c: &'a Catalog, x: &Choice) -> Option<&'a Speed> {
        let g = self.pc.card()?;
        c.measured(&x.variant.id, g.short(), g.size())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hw::Gpu;

    fn pc(os: &str, total: i64, free: i64, ram: i64, ram_free: i64) -> Pc {
        let g = Gpu { vendor: "nvidia".into(), name: "NVIDIA GeForce RTX 5070 Ti".into(), total_mib: total, free_mib: free, driver: "600.1".into(), compute: "12.0".into(), ..Gpu::default() };
        Pc { os: os.into(), cores: 8, avx2: true, ram_total_mib: ram, ram_free_mib: ram_free, disk_free_bytes: 500 << 30, gpus: vec![g], ..Pc::default() }
    }

    fn all(p: Pc) -> (Advice, Catalog) {
        let c = Catalog::parse(include_bytes!("catalogue.json")).unwrap();
        let a = advise(&Stop::new(), &c, &crate::native::exe(), "fr", p, &|_| 0, &|_| false).unwrap();
        (a, c)
    }

    /// The free RAM asked for NemoChonk, on a card of 16 GB more and more busy: what its experts weigh, less the share that the launcher
    /// puts on the card.  Computed, not measured.
    #[test]
    fn ram_of_nemochonk() {
        // Free on the card, then what the whole and the compact one ask for, in MiB: Windows, where 512 stay for the screen, and Linux.
        for (free, windows, linux) in [(15800, [22100, 16416], [21588, 15904]), (14500, [22034, 17030], [22828, 17144]), (13000, [23534, 18530], [23022, 18018]), (11000, [0, 20534], [24962, 19958])] {
            for (os, want) in [("windows", windows), ("linux", linux)] {
                let mut p = pc(os, 16303, free, 32600, 100);
                p.ram_free_mib = 100;
                let (a, _) = all(p);
                let got = ["nemochonk-s", "nemochonk-xxs"].map(|id| a.find(id).unwrap()).map(|x| (x.why, x.need >> 20));
                // The whole one is not started under 10500 MiB: on Windows, 11000 are 12 short of it.
                assert_eq!(got, [if want[0] == 0 { (LACK_VRAM, 11012) } else { (LACK_RAM, want[0]) }, (LACK_RAM, want[1])], "{os} {free}");
                // One MiB less is refused, that much is taken.
                for (i, id) in ["nemochonk-s", "nemochonk-xxs"].into_iter().enumerate().filter(|x| want[x.0] > 0) {
                    assert!(!all(pc(os, 16303, free, 32600, want[i] - 1)).0.find(id).unwrap().ok);
                    assert!(all(pc(os, 16303, free, 32600, want[i])).0.find(id).unwrap().ok, "{os} {free} {id}");
                }
            }
        }
    }

    /// The figures of the engine's own command for the same cards (V2-MOTEUR, part 5): the application must choose as it does.
    #[test]
    fn whole_or_compact_nemochonk() {
        let of = |total, free, ram_free, id: &str| all(pc("linux", total, free, 32600, ram_free)).0.find(id).unwrap().clone();
        let n = |total, free, id| of(total, free, 31000, id).needs.unwrap();
        assert_eq!(n(16303, 15825, "nemochonk-s").ram_ease, 23692);
        assert_eq!(n(16303, 15825, "nemochonk-xxs").ram, 15879);
        assert!((n(16303, 15825, "nemochonk-xxs").ram_ease - 17994).abs() < 32); // the settings of the launcher move it by a few MiB
        // 1.2.1 stopped by itself with 17500 free and 3652 missing: we ask for that much, and hardly more.
        assert!((17500 + 3652..17500 + 3652 + 512).contains(&n(16303, 15825, "nemochonk-s").ram));
        let first = |free, ram_free| {
            let (a, _) = all(pc("linux", 16303, free, 32600, ram_free));
            let l: Vec<String> = a.choices.iter().map(|x| x.variant.id.clone()).filter(|x| x.starts_with("nemochonk")).collect();
            (l.join(" "), a.find("nemochonk-s").unwrap().tight)
        };
        // At ease: the whole one alone.  Just enough: both, the compact one first.  Too little: the compact one.
        assert_eq!(first(15825, 23692), ("nemochonk-s".into(), false));
        assert_eq!(first(15825, 23691), ("nemochonk-xxs nemochonk-s".into(), true));
        assert_eq!(first(15825, 17500), ("nemochonk-xxs".into(), false));
        assert_eq!(first(15825, 15000), (String::new(), false));
        // A card of 16 GB that something else fills takes the smaller weights.
        assert_eq!(first(13500, 30000), ("nemochonk-xxs nemochonk-s".into(), true));
    }

    /// The first computer where it was tried: other programs hold the card and the RAM.
    #[test]
    fn a_busy_computer_is_not_a_small_one() {
        let (a, _) = all(pc("windows", 16303, 13500, 32600, 14000));
        let of = |id: &str| a.find(id).unwrap();
        for (id, why) in [("glimmer-16", LACK_VRAM), ("nemochonk-s", LACK_RAM), ("nemochonk-xxs", LACK_RAM)] {
            assert!(!of(id).ok && of(id).possible && of(id).why == why, "{id}: {:?}", of(id));
        }
        assert_eq!((of("glimmer-16").need >> 20, of("glimmer-16").left >> 20), (14904, 13500), "of the whole card, with what is kept for the screen");
        assert!(!of("glimmer-24").possible && of("glimmer-24").why == SMALL_CARD);
        assert_eq!(a.choices[0].variant.id, "qwen4");
        assert!(a.best);
        // Those that can be freed come before the others.
        assert_eq!(a.others.iter().map(|x| x.possible).collect::<Vec<_>>(), [true, true, true, false]);
        // With everything closed, all three fit.
        let (a, _) = all(pc("windows", 16303, 15700, 32600, 27000));
        assert!(["glimmer-16", "nemochonk-s", "nemochonk-xxs"].iter().all(|id| a.find(id).unwrap().ok));
        assert_eq!(a.choices[0].variant.id, "glimmer-16");
        // A computer that could not free that much says so.
        let (a, _) = all(pc("windows", 15300, 13000, 32600, 27000));
        assert!(!a.find("glimmer-16").unwrap().possible);
        // Without room on the disk, freeing memory would not do.
        let mut p = pc("windows", 16303, 13500, 32600, 14000);
        p.disk_free_bytes = 1 << 30;
        assert_eq!((all(p).0.find("glimmer-16").unwrap().why, all(pc("windows", 16303, 13500, 32600, 14000)).0.find("glimmer-16").unwrap().why), (LACK_DISK, LACK_VRAM));
    }

    #[test]
    fn needs_of_a_version() {
        let l = crate::native::exe();
        let of = |p: &Pc, id: &str| {
            let c = Catalog::parse(include_bytes!("catalogue.json")).unwrap();
            needs(&Stop::new(), &c, &l, p, c.variant(id).unwrap()).unwrap()
        };
        let p = pc("windows", 16303, 13500, 32600, 14000);
        let n = of(&p, "glimmer-16");
        assert_eq!(n, Needs { card: 14904, card_free: 13500, ram: 6000, ram_free: 14000, ram_ease: 0 });
        assert!(n.card_lacks() && !n.ram_lacks());
        let n = of(&p, "nemochonk-s");
        assert!(!n.card_lacks() && n.ram_lacks() && n.card == 11012, "{n:?}");
        let n = of(&pc("linux", 8188, 3000, 32600, 9000), "nemochonk-xxs");
        assert!(n.card_lacks() && n.ram_lacks() && n.card == 6700, "{n:?}");
        let n = of(&pc("linux", 8188, 7000, 16000, 2000), "qwen4");
        assert!(n.ram_lacks() && n.ram > 5000, "{n:?}");
    }
}
