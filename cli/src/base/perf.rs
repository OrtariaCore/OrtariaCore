//! The performance mode: the model gets what the computer can give.  The applications that the user ticked are asked to close, what that
//! gave back is measured, and the model starts again when the launcher can place it better.  While it is on, the model stays loaded and
//! the computer does not sleep during an answer.  Nothing else: no frequency, no limit of power, no priority, nothing ended by force, no
//! cache emptied.  Turned off, everything is as before, but the applications stay closed.
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::{App, advise, catalog::Variant, core, engine::Plan, error::{Error, Kind, Result}, hw::Pc, i18n, memory::Closed, stop::Stop};

/// What was measured before and after, kept in performance.json until it is turned on again.  MiB and tokens.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Gain {
    pub variant: String,
    /// Given back by what was closed: free after less free before.  card is -1 when the system does not say it.
    pub card: i64,
    pub ram: i64,
    /// Of the model: 0 when it was not loaded.
    pub context_before: i64,
    pub context: i64,
    /// Experts that the launcher puts on the card; 0: this model has none.
    pub pool_before: i64,
    pub pool: i64,
    /// It was started again, or started.
    pub placed: bool,
    /// What was free for it when it was placed before: it takes no more once the mode is off.
    pub was: Option<(i64, i64)>,
    /// Asked to close, and still there.
    pub left: Vec<String>,
}

/// For the page.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct View {
    pub on: bool,
    /// What was gained, a sentence for each thing.
    pub gained: Vec<String>,
    pub left: Vec<String>,
}

/// Under that, a difference of what is free is only the life of the computer.
const FELT: i64 = 256;

impl App {
    /// What is free now, whatever our server holds.
    fn free_now(&self, stop: &Stop) -> (i64, i64) {
        let mut pc = crate::hw::look(stop, &self.models_dir(), &|_, _| {});
        self.pretend_open(&mut pc);
        (pc.card().map_or(-1, |g| g.free_mib), pc.ram_free_mib)
    }

    /// Where the launcher would put a version with that much free.
    fn placed(&self, stop: &Stop, pc: &Pc, free: (i64, i64), v: &Variant) -> Result<Plan> {
        let mut pc = pc.clone();
        if let Some(g) = pc.card_mut() {
            g.free_mib = free.0;
        }
        pc.ram_free_mib = free.1;
        Ok(advise::fits(stop, &self.catalog, &self.launcher()?, &pc, v)?.0)
    }

    /// Turns the mode on.  ids: the applications that the user has ticked, and always: for the next times too.
    pub fn perf_on(&self, stop: &Stop, ids: &[String], always: bool, tell: &dyn Fn(&str)) -> Result<Gain> {
        let v = self.current().ok_or_else(|| Error::new(Kind::NotInstalled, "not installed"))?;
        let mut g = Gain { variant: v.id.clone(), ..Gain::default() };
        let before = self.free_now(stop);
        if !ids.is_empty() {
            tell(&self.t("memory_closing", &[]));
            if always {
                let known: Vec<Closed> = self.names(stop, ids);
                self.change(|c| {
                    c.close_before.retain(|x| !known.iter().any(|k| k.id == x.id));
                    c.close_before.extend(known.iter().cloned());
                })?;
            }
            g.left = self.close_programs(stop, ids);
            if !self.pretends() {
                stop.sleep(Duration::from_secs(1)); // the figures of the system follow a moment after
            }
        }
        let after = self.free_now(stop);
        (g.card, g.ram) = if before.0 < 0 || after.0 < 0 { (-1, after.1 - before.1) } else { (after.0 - before.0, after.1 - before.1) };
        if stop.stopped() {
            return Err(Error::cancelled());
        }

        let (run, pc) = (self.running(), self.look(stop));
        let mine = run.as_ref().filter(|r| r.variant == v.id);
        if let Some(r) = mine {
            let was = (r.card_free_mib, r.ram_free_mib);
            g.context_before = r.context;
            g.was = Some(was);
            let old = self.placed(stop, &pc, was, &v)?;
            // What it would find free if it was stopped now: what it had, and what was given back since.
            let now = (was.0 + g.card.max(0), was.1 + g.ram.max(0));
            let new = self.placed(stop, &pc, now, &v)?;
            (g.context, g.pool_before, g.pool) = (r.context, old.pool, old.pool);
            g.placed = (g.card >= FELT || g.ram >= FELT) && new.ok && (new.context, new.pool) != (old.context, old.pool);
        } else {
            g.placed = true;
        }
        if g.placed {
            let there = mine.is_some();
            if there {
                self.stop()?; // what is free is then measured, and not supposed
            }
            // One that ran may start again even if the RAM is thought short.
            let r = self.start(stop, Some(v.clone()), there, tell)?;
            g.context = r.context;
            g.pool = self.placed(stop, &pc, (r.card_free_mib, r.ram_free_mib), &v).map_or(0, |p| p.pool);
        }
        core::put(&self.dir.join("performance.json"), &crate::pretty(&g))?;
        self.change(|c| c.perf = true)?;
        Ok(g)
    }

    /// Turns it off: the model takes no more than it had before, and the settings of before hold again.
    pub fn perf_off(&self, stop: &Stop, tell: &dyn Fn(&str)) -> Result<()> {
        self.change(|c| c.perf = false)?;
        let g = self.gain();
        let _ = std::fs::remove_file(self.dir.join("performance.json"));
        if let Some(g) = g.filter(|g| g.placed)
            && let Some(was) = g.was
            && self.running().is_some_and(|r| r.variant == g.variant)
            && let Some(v) = self.catalog.variant(&g.variant).cloned() {
                self.stop()?;
                self.start_within(stop, Some(v), true, Some(was), tell)?;
            }
        Ok(())
    }

    pub fn gain(&self) -> Option<Gain> {
        serde_json::from_slice(&core::read(&self.dir.join("performance.json")).ok()?).ok()
    }

    pub fn perf_view(&self) -> View {
        if !self.config().perf {
            return View::default();
        }
        let g = self.gain();
        View { on: true, gained: g.as_ref().map(|g| self.gained(g)).unwrap_or_default(), left: g.map(|g| g.left).unwrap_or_default() }
    }

    /// Only what was measured, or said by the launcher and the engine.
    fn gained(&self, g: &Gain) -> Vec<String> {
        let l = self.lang();
        let mut s = Vec::new();
        let (card, ram) = (g.card >= FELT, g.ram >= FELT);
        let [c, r] = [g.card, g.ram].map(|n| i18n::room(l, n));
        s.push(match (card, ram) {
            (true, true) => self.t("perf_gave_both", &[&c, &r]),
            (true, false) => self.t("perf_gave_card", &[&c]),
            (false, true) => self.t("perf_gave_ram", &[&r]),
            _ => self.t("perf_gave_none", &[]),
        });
        let [was, now] = [g.context_before, g.context].map(|n| i18n::number(l, n));
        if g.context > 0 {
            s.push(if g.context_before > 0 && g.context != g.context_before { self.t("perf_context", &[&was, &now]) } else { self.t("perf_context_same", &[&now]) });
        }
        if g.pool > 0 && g.pool != g.pool_before && g.pool_before > 0 {
            s.push(self.t("perf_pool", &[&i18n::memory(l, g.pool_before), &i18n::memory(l, g.pool)]));
        }
        if !g.placed {
            s.push(self.t("perf_not_placed", &[]));
        }
        s
    }
}
