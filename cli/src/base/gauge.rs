//! The gauge of a model, before it is downloaded and each time it starts: will it fit on the card and in RAM?  What it needs is what the
//! launcher says, never a figure of ours; what is free changes at every instant, so it is always called an estimate.
use serde::Serialize;

use crate::{App, advise::{self, Choice, Needs}, hw::Pc, i18n};

/// It fits now.
pub const FITS: &str = "fits";
/// It fits once that much is given back.
pub const FREES: &str = "frees";
/// It does not fit, whatever is closed.
pub const NEVER: &str = "never";

/// The card, or the RAM.  MiB; free: -1 when it is not known.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Bar {
    pub need: i64,
    pub free: i64,
    pub total: i64,
    /// To be given back.
    pub lacks: i64,
    pub need_text: String,
    pub free_text: String,
    pub total_text: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Gauge {
    /// fits, frees, never
    pub verdict: &'static str,
    /// « Tiendra en libérant 2 Go sur la carte »
    pub says: String,
    pub card: Bar,
    pub ram: Bar,
}

impl App {
    fn bar(&self, need: i64, free: i64, total: i64) -> Bar {
        let l = self.lang();
        Bar {
            need,
            free,
            total,
            lacks: if free < 0 { 0 } else { (need - free).max(0) },
            need_text: i18n::memory(l, need),
            free_text: if free < 0 { String::new() } else { i18n::memory(l, free) },
            total_text: i18n::memory(l, total),
        }
    }

    /// The gauge of a version, from what was compared.  None: nothing can be said of it.
    pub fn gauge(&self, pc: &Pc, x: &Choice) -> Option<Gauge> {
        let g = pc.card()?;
        let never = [advise::SMALL_CARD, advise::SMALL_RAM].contains(&x.why);
        let n = match x.needs {
            Some(n) => n,
            // The launcher is not asked for a card or a RAM that is too small: the catalogue says what it takes.
            None if never => Needs { card: x.variant.card_gb * 1024, card_free: g.free_mib, ram: x.variant.ram_gb * 1024, ram_free: pc.ram_free_mib, ram_ease: 0 },
            None => return None,
        };
        let verdict = if x.ok || x.why == advise::LACK_DISK && !n.lacks() {
            FITS
        } else if x.possible || x.why == advise::LACK_DISK {
            FREES
        } else {
            NEVER
        };
        Some(self.gauge_of(pc, n, verdict))
    }

    /// The gauge of a version that is about to start, on the computer as it is now.
    pub(crate) fn gauge_of(&self, pc: &Pc, n: Needs, verdict: &'static str) -> Gauge {
        let (l, total) = (self.lang(), pc.card().map_or(0, |g| g.total_mib));
        let (mut card, mut ram) = (self.bar(n.card, n.card_free, total), self.bar(n.ram, n.ram_free, pc.ram_total_mib));
        if verdict == FITS {
            (card.lacks, ram.lacks) = (0, 0);
        }
        let says = match verdict {
            FITS if n.tight() => self.t("gauge_tight", &[]),
            FITS => self.t("gauge_fits", &[]),
            NEVER => self.t("gauge_never", &[]),
            _ => {
                let room = |b: &Bar| i18n::room(l, b.lacks);
                match (card.lacks > 0, ram.lacks > 0) {
                    (true, true) => self.t("gauge_frees_both", &[&room(&card), &room(&ram)]),
                    (true, false) => self.t("gauge_frees_card", &[&room(&card)]),
                    (false, true) => self.t("gauge_frees_ram", &[&room(&ram)]),
                    _ => self.t("gauge_frees_some", &[]),
                }
            }
        };
        Gauge { verdict, says, card, ram }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{hw::Gpu, stop::Stop};

    /// The three verdicts, on the card of 16 GB and on one of 8.
    #[test]
    fn three_verdicts() {
        let d = crate::tests::folder("jauge");
        let a = App::open_in(d.clone(), d.clone(), true).unwrap();
        a.set("lang", "fr").unwrap();
        let look = |total: i64, free: i64, ram: i64, id: &str| {
            let g = Gpu { vendor: "nvidia".into(), name: "NVIDIA GeForce RTX 5070 Ti".into(), total_mib: total, free_mib: free, driver: "600.1".into(), compute: "12.0".into(), ..Gpu::default() };
            let pc = Pc { os: "linux".into(), cores: 8, avx2: true, ram_total_mib: 32600, ram_free_mib: ram, disk_free_bytes: 500 << 30, gpus: vec![g], ..Pc::default() };
            // A program that was just written cannot run as long as another test starts one at the same instant.
            let adv = loop {
                match a.advise(&Stop::new(), pc.clone()) {
                    Ok(x) => break x,
                    Err(_) => std::thread::sleep(std::time::Duration::from_millis(20)),
                }
            };
            let x = adv.find(id).unwrap();
            (x.ok, a.gauge(&adv.pc, x))
        };
        let (ok, g) = look(16303, 16000, 28000, "glimmer-16");
        let g = g.unwrap();
        assert!(ok && g.verdict == FITS && g.says == "Tiendra" && g.card.need > 0 && g.card.need <= 16000 && g.card.lacks + g.ram.lacks == 0, "{g:?}");
        let (ok, g) = look(16303, g.card.need - 2048, 28000, "glimmer-16");
        let g = g.unwrap();
        assert!(!ok && g.verdict == FREES && g.card.lacks == 2048 && g.ram.lacks == 0, "{g:?}");
        assert_eq!(g.says.replace('\u{a0}', " "), "Tiendra en libérant 2 Go sur la carte");
        let (_, g) = look(8188, 7900, 28000, "glimmer-16");
        assert_eq!(g.unwrap().verdict, NEVER);
        // RAM alone lacks.
        let (_, g) = look(16303, 15700, 9000, "nemochonk-xxs");
        let g = g.unwrap();
        assert!(g.verdict == FREES && g.card.lacks == 0 && g.ram.lacks > 0 && g.says.contains("mémoire vive"), "{g:?}");
        let _ = std::fs::remove_dir_all(d);
    }
}
