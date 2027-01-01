//! Frees memory for a model: the open applications that take the most, and a polite request to close those that the user ticks.  Nothing
//! is ever forced, no cache is emptied, and what is not surely an application of the user is not shown.
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

use crate::{App, advise, catalog::Variant, error::{Error, Kind, Result}, hw::Pc, i18n, stop::Stop};

#[cfg_attr(windows, path = "memory_windows.rs")]
#[cfg_attr(unix, path = "memory_linux.rs")]
mod os;


/// A process, as the system describes it.
#[derive(Clone, Debug, Default)]
pub(crate) struct Process {
    pub pid: u32,
    pub parent: u32,
    pub born: i64,
    pub exe: PathBuf,
    /// Another account, a higher right, the system, the desktop, a driver, a guard against viruses, a terminal: never shown.
    pub barred: bool,
    /// The application that it is by itself: a stable name for it, and the one that is read.
    pub is: Option<(String, String)>,
}

/// An application with all its processes.
#[derive(Clone, Debug, Default)]
pub(crate) struct Program {
    pub id: String,
    pub name: String,
    pub all: Vec<Process>,
    /// MiB; None: the system does not say what the card holds for each program.
    pub card: Option<i64>,
    pub ram: i64,
}

/// An application that the user always closes before a model.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Closed {
    pub id: String,
    pub name: String,
}

/// Puts each process with the application it belongs to: its own, or that of the nearest parent that is one.  An application is left
/// out whole when one of its processes is barred or is in `ours`.
pub(crate) fn group(l: Vec<Process>, ours: &HashSet<u32>) -> Vec<Program> {
    let by: HashMap<u32, &Process> = l.iter().map(|p| (p.pid, p)).collect();
    let owner = |p: &Process| {
        let mut at = p;
        for _ in 0..64 {
            if let Some(is) = &at.is {
                return Some(is.clone());
            }
            // A number used again: a parent is never younger than its child.
            at = by.get(&at.parent).copied().filter(|q| q.pid != at.pid && q.born <= at.born)?;
            if at.barred {
                return None;
            }
        }
        None
    };
    let (mut out, mut no): (Vec<Program>, HashSet<String>) = Default::default();
    for p in &l {
        // What a browser starts with other rights is not the browser: it goes with it.
        if p.barred && p.is.is_none() {
            continue;
        }
        let Some((id, name)) = owner(p) else { continue };
        if p.barred || ours.contains(&p.pid) {
            no.insert(id);
            continue;
        }
        match out.iter_mut().find(|x| x.id == id) {
            Some(x) => x.all.push(p.clone()),
            None => out.push(Program { id, name, all: vec![p.clone()], ..Program::default() }),
        }
    }
    out.retain(|x| !no.contains(&x.id));
    out
}

/// Ourselves, what started us, the engine, and all that these two have started.
fn ours(l: &[Process], engine: Option<u32>) -> HashSet<u32> {
    let mut o = HashSet::from([std::process::id()]);
    o.extend(engine);
    loop {
        let n = o.len();
        o.extend(l.iter().filter(|p| o.contains(&p.parent)).map(|p| p.pid).collect::<Vec<_>>());
        if o.len() == n {
            break;
        }
    }
    let mut at = std::process::id();
    for _ in 0..64 {
        let Some(p) = l.iter().find(|p| p.pid == at) else { break };
        at = p.parent;
        if at < 2 || !o.insert(at) {
            break;
        }
    }
    o
}

/// The tests close what they have made, and nothing else: only programs of that folder are then seen.
pub(crate) fn only() -> Option<PathBuf> {
    std::env::var_os("ORTARIA_APPS_ONLY").filter(|d| !d.is_empty()).map(PathBuf::from)
}

pub(crate) fn ours_by_name(exe: &Path) -> bool {
    let n = exe.file_stem().unwrap_or_default().to_string_lossy().to_lowercase();
    n.starts_with("ortaria") || n.starts_with("ds4")
}

/// What the screen shows for the card or for the RAM.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Side {
    /// MiB; free: -1 when it is not known.
    pub need: i64,
    pub free: i64,
    pub lacks: i64,
    pub need_text: String,
    pub free_text: String,
    pub lacks_text: String,
}

/// An open application, for the screen.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Open {
    pub id: String,
    pub name: String,
    /// MiB; null: not measured.
    pub card: Option<i64>,
    pub ram: i64,
    pub card_text: String,
    pub ram_text: String,
    /// The user always closes it before a model.
    pub always: bool,
}

/// A smaller version of the same model, that fits as the computer is now.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Lighter {
    pub id: String,
    pub name: String,
    pub installed: bool,
    /// To download; "": it is there.
    pub size: String,
    pub ram_text: String,
}

/// All that « Libérer de la mémoire » shows.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Memory {
    /// The model, and its name.
    pub id: String,
    pub name: String,
    pub enough: bool,
    /// Only RAM lacks: its need is computed, not measured, and the user may try all the same.
    pub anyway: bool,
    pub card: Side,
    pub ram: Side,
    pub apps: Vec<Open>,
    /// What the card holds for each program is known.
    pub card_known: bool,
    /// Those that were asked to close and are still there.
    pub left: Vec<String>,
    /// The choice « always » is on.
    pub always: bool,
    /// Instead of closing anything.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lighter: Option<Lighter>,
}

/// How many are shown, and from how many MiB.
const MOST: usize = 12;
const LEAST: i64 = 50;
/// Time given to the applications to close.
const PATIENCE: Duration = Duration::from_secs(12);

impl App {
    /// The applications of the user that are open, and whether the card says what each one takes.
    pub(crate) fn programs(&self, stop: &Stop, pc: &Pc) -> Vec<Program> {
        let mut l = os::processes(self.lang());
        let only = only();
        for p in &mut l {
            p.barred |= ours_by_name(&p.exe) || p.exe.starts_with(&self.engine);
            if only.as_ref().is_some_and(|d| !p.exe.starts_with(d)) {
                (p.barred, p.is) = (true, None); // not even as another process of the same application
            }
        }
        let ours = ours(&l, self.running().map(|r| r.pid));
        let mut l = group(l, &ours);
        if pc.pretend {
            // Another computer: what each program takes there is written beside.
            for p in &mut l {
                let n = pc.apps.get(short(p)).copied().unwrap_or_default();
                (p.card, p.ram) = ((n[0] >= 0).then_some(n[0]), n[1]);
            }
        } else {
            let card = os::card(stop, pc);
            for p in &mut l {
                p.card = card.as_ref().map(|c| p.all.iter().filter_map(|x| c.get(&x.pid)).sum::<i64>() >> 20);
                p.ram = p.all.iter().map(|x| os::ram(x.pid)).sum::<i64>() >> 20;
            }
        }
        l
    }

    /// The names of those that are open among these.
    pub(crate) fn names(&self, stop: &Stop, ids: &[String]) -> Vec<Closed> {
        let pc = Pc { pretend: true, ..Pc::default() }; // what they take is not asked
        self.programs(stop, &pc).into_iter().filter(|p| ids.contains(&p.id)).map(|p| Closed { id: p.id, name: p.name }).collect()
    }

    /// This is another computer, for the tests.
    pub(crate) fn pretends(&self) -> bool {
        crate::hw::pretended().is_some()
    }

    /// Takes off the memory of a pretended computer what its applications hold as long as they are open: closing them gives it back.
    pub(crate) fn pretend_open(&self, pc: &mut Pc) {
        if !pc.pretend || pc.apps.is_empty() {
            return;
        }
        for p in self.programs(&Stop::new(), pc) {
            pc.ram_free_mib -= p.ram;
            if let Some(g) = pc.card_mut() {
                g.free_mib -= p.card.unwrap_or(0);
            }
        }
    }

    /// What a version needs, what is free, and who takes the rest.
    pub fn memory_of(&self, stop: &Stop, v: &Variant) -> Result<Memory> {
        let pc = self.look(stop);
        if !pc.problem.is_empty() {
            return Err(Error::problem(&pc.problem));
        }
        let n = advise::needs(stop, &self.catalog, &self.launcher()?, &pc, v)?;
        let lack = self.lack(stop, &pc, v)?;
        let c = self.config().close_before;
        let mut l: Vec<Open> = self.programs(stop, &pc).into_iter().map(|p| self.open_view(p, &c)).collect();
        l.retain(|p| p.card.unwrap_or(0).max(p.ram) >= LEAST);
        // First those that give back what lacks.
        l.sort_by_key(|p| std::cmp::Reverse(if n.card_lacks() { (p.card.unwrap_or(0), p.ram) } else { (p.ram, p.card.unwrap_or(0)) }));
        l.truncate(MOST);
        Ok(Memory {
            id: v.id.clone(),
            name: v.title(self.lang()).into(),
            enough: lack.is_none(),
            anyway: lack.is_some() && !n.card_lacks(),
            card: self.side(n.card, n.card_free),
            ram: self.side(n.ram, n.ram_free),
            card_known: l.iter().all(|p| p.card.is_some()),
            always: !c.is_empty(),
            apps: l,
            left: Vec::new(),
            lighter: if lack.is_some() && n.ram > n.ram_free { self.lighter(stop, &pc, v) } else { None }, // the card has its own remedy: close what holds it
        })
    }

    /// The version that asks for less than this one and would start now.
    fn lighter(&self, stop: &Stop, pc: &Pc, v: &Variant) -> Option<Lighter> {
        let launch = self.launcher().ok()?;
        self.catalog.variants().filter(|x| x.state == "ready" && x.uncensored == v.uncensored && x.replaced_by.contains(&v.id)).find_map(|x| {
            if advise::fits(stop, &self.catalog, &launch, pc, x).ok()?.1.is_some() {
                return None;
            }
            let (l, g, there) = (self.lang(), self.getter(), self.installed(x));
            let bytes = x.names().map(|n| self.catalog.files.get(n).map_or(0, |f| f.bytes) - g.have(n)).sum::<i64>();
            let n = advise::needs(stop, &self.catalog, &launch, pc, x).ok()?;
            Some(Lighter { id: x.id.clone(), name: x.title(l).into(), installed: there, size: if there { String::new() } else { i18n::size(l, bytes.max(0)) }, ram_text: i18n::memory(l, n.ram) })
        })
    }

    fn open_view(&self, p: Program, always: &[Closed]) -> Open {
        let l = self.lang();
        Open {
            always: always.iter().any(|c| c.id == p.id),
            card_text: p.card.map(|n| i18n::room(l, n)).unwrap_or_default(),
            ram_text: i18n::room(l, p.ram),
            card: p.card,
            ram: p.ram,
            id: p.id,
            name: p.name,
        }
    }

    fn side(&self, need: i64, free: i64) -> Side {
        let (l, lacks) = (self.lang(), if free < 0 { 0 } else { (need - free).max(0) });
        Side { need, free, lacks, need_text: i18n::memory(l, need), free_text: i18n::memory(l, free), lacks_text: i18n::room(l, lacks) }
    }

    /// Asks these applications to close, as their own button would, and waits for them.  Gives the names of those that stay: they may
    /// be asking whether to save something.
    pub fn close_programs(&self, stop: &Stop, ids: &[String]) -> Vec<String> {
        let pc = Pc { pretend: true, ..Pc::default() }; // what they take is not asked
        let open = |app: &App| -> Vec<Program> { app.programs(stop, &pc).into_iter().filter(|p| ids.contains(&p.id)).collect() };
        // Looked at again now: a process that ended meanwhile may have given its number to another one.
        let asked = open(self);
        if asked.is_empty() {
            return Vec::new();
        }
        for p in &asked {
            os::close(p);
        }
        let there = |p: &&Program| p.all.iter().any(|x| os::alive(x));
        let end = Instant::now() + PATIENCE;
        while asked.iter().any(|p| there(&p)) && Instant::now() < end && stop.sleep(Duration::from_millis(200)) {}
        // The driver gives the memory of the card back a moment after.
        stop.sleep(Duration::from_millis(500));
        asked.iter().filter(there).map(|p| p.name.clone()).collect()
    }

    /// Closes what the user has ticked, keeps the choice for the next times or drops it, and measures again.
    pub fn free_memory(&self, stop: &Stop, v: &Variant, ids: &[String], always: bool) -> Result<Memory> {
        let known = self.names(stop, ids);
        // Nothing ticked: the choice of before stays, it goes in the settings.
        if !known.is_empty() && (always || !self.config().close_before.is_empty()) {
            self.change(|c| {
                c.close_before.retain(|x| !known.iter().any(|k| k.id == x.id));
                if always {
                    c.close_before.extend(known.iter().cloned());
                }
            })?;
        }
        let left = self.close_programs(stop, ids);
        Ok(Memory { left, ..self.memory_of(stop, v)? })
    }

    fn lack(&self, stop: &Stop, pc: &Pc, v: &Variant) -> Result<advise::Lack> {
        // Another refusal is said by the start itself, in the words of the launcher.
        Ok(advise::fits(stop, &self.catalog, &self.launcher()?, pc, v)?.1.filter(|x| [advise::LACK_VRAM, advise::LACK_RAM].contains(&x.0)))
    }

    /// Before a model starts: gives the computer as it is when the memory suffices, once the applications that the user always closes are
    /// closed if it does not.  Else an error that opens « Libérer de la mémoire ».  anyway: lack of RAM does not stop it.
    pub(crate) fn make_room(&self, stop: &Stop, pc: Pc, v: &Variant, anyway: bool) -> Result<Pc> {
        let Some(mut lack) = self.lack(stop, &pc, v)? else { return Ok(pc) };
        let mut pc = pc;
        let ids: Vec<String> = self.config().close_before.into_iter().map(|c| c.id).collect();
        if !ids.is_empty() {
            self.close_programs(stop, &ids);
            pc = self.look(stop);
            match self.lack(stop, &pc, v)? {
                None => return Ok(pc),
                Some(l) => lack = l,
            }
        }
        if stop.stopped() {
            return Err(Error::cancelled());
        }
        let (why, need, left) = lack;
        if anyway && why == advise::LACK_RAM {
            return Ok(pc);
        }
        Err(Error::new(Kind::Memory { id: v.id.clone(), why, need, left }, format!("{why}: {} MiB needed, {} free", need >> 20, left >> 20)))
    }
}

/// The name under which a pretended computer knows a program.
fn short(p: &Program) -> &str {
    p.all.iter().find(|x| x.is.is_some()).and_then(|x| x.exe.file_stem()).and_then(|s| s.to_str()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(pid: u32, parent: u32, is: &str) -> Process {
        Process { pid, parent, born: pid as i64, is: (!is.is_empty()).then(|| (is.into(), is.to_uppercase())), ..Process::default() }
    }

    #[test]
    fn processes_of_one_application() {
        // A browser with its tabs, a talk program under it, an editor whose number was used before by something else.
        let mut old = p(50, 90, "");
        old.born = 10;
        let l = vec![p(1, 0, ""), p(10, 1, "web"), p(11, 10, ""), p(12, 11, ""), p(13, 10, "talk"), p(14, 13, ""), p(90, 1, "edit"), old];
        let g = group(l, &HashSet::new());
        let seen: Vec<(&str, usize)> = g.iter().map(|x| (x.name.as_str(), x.all.len())).collect();
        assert_eq!(seen, [("WEB", 3), ("TALK", 2), ("EDIT", 1)]);
    }

    #[test]
    fn what_is_protected_is_left_out_whole() {
        let mut desk = p(20, 1, "desk");
        desk.barred = true;
        let under = p(21, 20, "");
        let l = vec![p(10, 1, "term"), p(11, 10, ""), desk, under, p(30, 20, "game")];
        let g = group(l.clone(), &HashSet::from([11]));
        assert_eq!(g.iter().map(|x| x.id.as_str()).collect::<Vec<_>>(), ["game"], "the terminal that runs us, the desktop and what it does");
        // Ourselves, the shell and the terminal above, the engine and its child.
        let me = std::process::id();
        let l = vec![p(2, 1, "term"), p(3, 2, ""), Process { pid: me, parent: 3, ..Process::default() }, p(me + 7, me, ""), p(40, 1, ""), p(41, 40, ""), p(60, 1, "web")];
        assert_eq!(ours(&l, Some(40)), HashSet::from([2, 3, me, me + 7, 40, 41]));
    }

    /// Nothing of this computer is closed here: it is only read.
    #[test]
    fn this_computer_is_read() {
        let l = os::processes("fr");
        let me = l.iter().find(|p| p.pid == std::process::id()).expect("we are in the list");
        assert!(me.is.is_none() && !me.exe.as_os_str().is_empty(), "{me:?}");
        assert!(os::ram(me.pid) > 100_000);
        assert!(os::alive(me));
        assert!(l.iter().filter(|p| p.is.is_some()).all(|p| p.pid != me.pid && p.parent != me.pid));
    }
}
