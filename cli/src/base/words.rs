//! What is said to the user: the computer, the models, the errors.
use serde::Serialize;

use crate::{App, advise::{self, Choice}, catalog::{About, Speed, Variant}, error::{Error, Kind, Result}, gauge::Gauge, hw::{self, Pc, Probe}, i18n, stop::Stop};

/// A speed measured on exactly the user's card.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SpeedView {
    pub card: String,
    pub text: i64,
    pub code: i64,
    pub read: i64,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub note: String,
    /// What writing 300 words takes at that speed: "3 secondes".
    pub time_300: String,
}

/// The uncensored version of a model.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Half {
    pub id: String,
    pub ok: bool,
    pub possible: bool,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub why: String,
    pub installed: bool,
    pub current: bool,
}

/// A version as the user reads it, the same in the terminal, in the window and for scripts.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ModelView {
    pub id: String,
    pub name: String,
    /// The model, whatever its version.
    pub kind: String,
    /// It understands images, here and now, or once installed.
    pub sees: bool,
    /// It is installed without its images, which `get` brings.
    pub lacks_images: bool,
    pub full_name: String,
    pub about: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub note: String,
    pub license: String,
    pub license_url: String,
    pub ok: bool,
    /// It would fit once other programs have given their memory back; it can be downloaded now.
    pub possible: bool,
    pub recommended: bool,
    pub installed: bool,
    pub current: bool,
    /// Why not, in one word, and in a sentence.
    #[serde(skip_serializing_if = "str::is_empty")]
    pub code: &'static str,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub why: String,
    pub download_bytes: i64,
    pub disk_bytes: i64,
    pub download: String,
    pub disk: String,
    pub ram: String,
    pub context: i64,
    pub context_text: String,
    /// null: not measured on this card.
    pub speed: Option<SpeedView>,
    /// An estimate of whether it fits; null for what is not published.
    pub gauge: Option<Gauge>,
    pub uncensored: Option<Half>,
}

/// All that is known before a choice.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Report {
    pub pc: Pc,
    pub rows: Vec<Row>,
    /// A sentence, and what to do about it.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub problem: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub help: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub experiment: String,
    /// See engine_state.
    pub engine: String,
    /// A sentence when it cannot be had.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub engine_says: String,
    pub best: Option<ModelView>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub reason: String,
    pub choices: Vec<ModelView>,
    pub others: Vec<ModelView>,
}

/// A line of what was found on the computer.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Row {
    /// card, computer, system
    pub group: &'static str,
    pub name: String,
    pub value: String,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub bad: bool,
    /// Who looked at it.
    #[serde(skip)]
    pub probe: Probe,
}

/// An error as the user reads it: what happened, what is kept or what to do, and what can be tried.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Trouble {
    pub code: String,
    pub title: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub help: String,
    /// For the details, without private data.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub raw: String,
    pub retry: bool,
}

/// The lines of one part of the computer, as soon as it was looked at.
pub type OnProbe<'a> = &'a (dyn Fn(Probe, &[Row]) + Sync);

impl App {
    /// Looks at the computer and compares it with the catalogue.  probe gets the lines of each part as soon as they are known; part
    /// gets all of them before the comparison, which takes longer.
    pub fn report(&self, stop: &Stop, probe: OnProbe, part: &dyn Fn(&Report)) -> Result<Report> {
        let pc = self.look_and(stop, &|p, pc| {
            let l: Vec<Row> = self.rows(pc).into_iter().filter(|r| r.probe == p).collect();
            probe(p, &l);
        });
        let mut r = Report { pc, ..Report::default() };
        self.words(&mut r);
        part(&r);
        let adv = self.advise(stop, r.pc)?;
        r.pc = adv.pc.clone();
        self.words(&mut r);
        if adv.experiment {
            r.experiment = self.t("amd_experimental", &[]);
        }
        let see = |x: &Choice, best| ModelView { gauge: self.gauge(&adv.pc, x), ..self.view(x, adv.speed(&self.catalog, x), best) };
        r.choices = adv.choices.iter().enumerate().map(|(i, x)| see(x, adv.best && i == 0)).collect();
        r.others = adv.others.iter().map(|x| see(x, false)).collect();
        if adv.best {
            r.best = r.choices.first().cloned();
            let card = r.pc.card().map_or(0, |g| g.size());
            r.reason = adv.reason.replace("{carte}", &i18n::memory(self.lang(), card * 1024));
        }
        Ok(r)
    }

    /// The lines of the computer.
    pub fn rows(&self, pc: &Pc) -> Vec<Row> {
        let l = self.lang();
        let mut rows = Vec::new();
        let mut add = |group, probe, name: &str, value: String, bad| {
            let value = if value.is_empty() { self.t("unknown", &[]) } else { value };
            rows.push(Row { group, name: self.t(name, &[]), value, bad, probe });
        };
        if let Some(g) = pc.card() {
            add("card", Probe::Cards, "row_card", g.name.clone(), !g.refused.is_empty());
            let total = i18n::memory(l, g.total_mib);
            add("card", Probe::Cards, "row_vram", if g.free_mib >= 0 { self.t("free_of", &[&i18n::memory(l, g.free_mib), &total]) } else { total }, false);
            add("card", Probe::Cards, "row_bus", if g.bus_mbs > 0 { self.t("bus_most", &[&g.bus_name, &i18n::size(l, g.bus_mbs * 1_000_000)]) } else { String::new() }, false);
        } else {
            add("card", Probe::Cards, "row_card", self.t("none_found", &[]), true);
            add("card", Probe::Cards, "row_vram", "-".into(), false);
            add("card", Probe::Cards, "row_bus", "-".into(), false);
        }
        add("computer", Probe::Host, "row_cpu", pc.cpu.clone(), !pc.avx2);
        add("computer", Probe::Host, "row_ram", self.t("free_of", &[&i18n::memory(l, pc.ram_free_mib), &i18n::memory(l, pc.ram_total_mib)]), false);
        add("computer", Probe::Disk, "row_disk", if pc.disk_free_bytes >= 0 { self.t("free", &[&i18n::size(l, pc.disk_free_bytes)]) } else { String::new() }, false);
        add("system", Probe::Host, "row_system", pc.system.clone(), false);
        let old = pc.problem == hw::OLD_DRIVER;
        let driver = pc.card().filter(|g| !g.driver.is_empty()).map(|g| self.t(if old { "driver_old" } else { "driver_ok" }, &[&g.driver]));
        add("system", Probe::Cards, "row_driver", driver.unwrap_or_default(), old || pc.problem == hw::NO_DRIVER);
        rows
    }

    fn words(&self, r: &mut Report) {
        r.rows = self.rows(&r.pc);
        (r.problem, r.help) = self.problem(&r.pc.problem, Some(&r.pc));
        r.engine = self.engine_state(&r.pc);
        r.engine_says = match r.engine.as_str() {
            "not_built" | "unpublished" | "missing" => self.t(&format!("engine_{}", r.engine), &[]),
            _ => String::new(),
        };
    }

    fn problem(&self, p: &str, pc: Option<&Pc>) -> (String, String) {
        if p.is_empty() {
            return Default::default();
        }
        if let Some((pc, g)) = pc.filter(|_| p == hw::OLD_DRIVER).and_then(|pc| Some((pc, pc.card()?))) {
            let n = self.catalog.engine(&pc.os, &g.vendor).map_or(0, |e| e.driver_min);
            return (self.t("problem_old_driver", &[]), self.t("help_old_driver", &[&n]));
        }
        (self.t(&format!("problem_{p}"), &[]), self.t(&format!("help_{p}"), &[]))
    }

    fn view(&self, x: &Choice, speed: Option<&Speed>, best: bool) -> ModelView {
        let (v, l, now) = (&x.variant, self.lang(), self.current().map(|v| v.id.clone()).unwrap_or_default());
        // Of what is not there yet, what it will do here: an engine of before the images would not read them.
        let installed = self.installed(v);
        let sees = self.sees(v);
        let half = x.uncensored.as_ref().map(|u| Half {
            id: u.variant.id.clone(),
            ok: u.ok,
            possible: u.possible,
            why: match u.why {
                _ if u.ok => String::new(),
                advise::NOT_ONLINE | advise::UNTESTED => self.t("not_yet", &[]),
                _ => self.reason(u),
            },
            installed: self.installed(&u.variant),
            current: now == u.variant.id,
        });
        ModelView {
            id: v.id.clone(),
            name: v.title(l).into(),
            kind: v.model.id.clone(),
            sees,
            full_name: v.model.full_name.clone(),
            about: self.about(v, sees).into(),
            note: v.note.of(l).into(),
            license: v.model.license.clone(),
            license_url: v.model.license_url.clone(),
            ok: x.ok,
            possible: x.possible,
            recommended: best,
            installed,
            lacks_images: installed && !self.whole(v),
            current: now == v.id,
            code: x.why,
            why: self.reason(x),
            download_bytes: x.download,
            disk_bytes: x.disk,
            download: i18n::size(l, x.download),
            disk: i18n::size(l, x.disk),
            ram: i18n::memory(l, v.ram_gb * 1024),
            context: x.context,
            context_text: match x.context {
                n if n > 0 => self.t("tokens", &[&i18n::number(l, n)]),
                _ if !x.ok => "-".into(),
                _ => self.t("context_auto", &[]),
            },
            speed: speed.map(|s| SpeedView { card: s.card.clone(), text: s.text, code: s.code, read: s.read, note: s.note.of(l).into(), time_300: self.time_300(&v.model, s.text) }),
            gauge: None,
            uncensored: half,
        }
    }

    /// What a model is, in a sentence.  It does not speak of images that the model cannot read here.
    pub fn about<'a>(&self, v: &'a Variant, sees: bool) -> &'a str {
        let l = self.lang();
        match v.model.about_text.of(l) {
            s if !sees && !s.is_empty() => s,
            _ => v.model.about.of(l),
        }
    }

    /// The time of an answer of 300 words, from the speed measured: the question and the reasoning are not in it.
    fn time_300(&self, m: &About, rate: i64) -> String {
        if rate <= 0 {
            return String::new();
        }
        match ((m.tokens_300(self.lang()) as f64 / rate as f64 + 0.5) as i64).max(1) {
            1 => self.t("second_one", &[]),
            n => self.t("seconds", &[&n]),
        }
    }

    /// Says in a sentence why a version cannot be taken.
    pub fn reason(&self, x: &Choice) -> String {
        let l = self.lang();
        match x.why {
            "" => String::new(),
            advise::NOT_ONLINE => self.t("why_not_online", &[&x.variant.title(l)]),
            advise::UNTESTED => self.t("not_yet", &[]),
            advise::SMALL_CARD => self.t("why_small_card", &[&i18n::memory(l, x.need >> 20), &i18n::memory(l, x.left >> 20)]),
            advise::SMALL_RAM => self.t("why_small_ram", &[&i18n::memory(l, x.need >> 20), &i18n::memory(l, x.left >> 20)]),
            advise::LACK_VRAM | advise::LACK_RAM => self.lacks(x.why, x.need, x.left) + &if x.possible { String::new() } else { format!(" {}", self.t("why_never", &[])) },
            advise::LACK_DISK => self.t("disk_full", &[&i18n::size(l, x.need - x.left)]),
            advise::BAD_CARD => self.t("why_bad_card", &[]),
            _ => self.t("why_launcher", &[]),
        }
    }

    /// « Il faut 14,6 Go libres sur la carte, vous en avez 13,2 », in bytes.
    fn lacks(&self, why: &str, need: i64, left: i64) -> String {
        let (l, card) = (self.lang(), why == advise::LACK_VRAM);
        let [a, b] = [need, left].map(|n| i18n::memory(l, n >> 20));
        if a == b {
            // Both would read the same: what lacks says more.
            return self.t(if card { "why_little_vram" } else { "why_little_ram" }, &[&i18n::room(l, (need - left + (1 << 20) - 1) >> 20)]);
        }
        self.t(if card { "why_lack_vram" } else { "why_lack_ram" }, &[&a, &b.trim_end_matches([' ', 'G', 'o', 'B'])])
    }

    pub fn explain(&self, e: &Error) -> Trouble {
        let mut t = Trouble { raw: crate::text::private(&e.text), retry: true, ..Trouble::default() };
        let code = match &e.kind {
            Kind::Space { need, left } => {
                t.title = self.t("err_disk", &[&i18n::size(self.lang(), need - left)]);
                "disk"
            }
            Kind::Memory { id, why, need, left } => {
                let name = self.catalog.variant(id).map_or("", |v| v.title(self.lang()));
                return Trouble { code: "memory".into(), title: self.t("err_memory", &[&name]), help: self.lacks(why, *need, *left), ..t };
            }
            Kind::Ram { id, code, group, missing } => {
                let name = self.catalog.variant(id).map_or("", |v| v.title(self.lang()));
                let mib = i18n::number(self.lang(), *missing);
                let title = match () {
                    _ if *missing > 0 => self.t("err_ram_short", &[&mib]),
                    _ if code == "ram_pin_failed" => self.t("err_ram_pin", &[&name]),
                    _ => self.t("err_memory", &[&name]),
                };
                let help = self.t(if code == "ram_pin_failed" { "err_ram_pin_help" } else if *group { "err_ram_group_help" } else { "err_ram_short_help" }, &[]);
                // Only what closing programs can mend opens « Libérer de la mémoire ».
                return Trouble { code: if code == "ram_short" && !group { "memory" } else { code }.into(), title, help, ..t };
            }
            Kind::Refused(x) => return Trouble { code: x.why.into(), title: self.reason(x), help: self.t("err_refused_help", &[]), ..t },
            Kind::Problem(p) => {
                (t.title, t.help) = self.problem(p, None);
                t.code = p.clone();
                return t;
            }
            Kind::NoEngineOs(s) => {
                t.title = self.t(if s == "not_built" { "engine_not_built" } else { "engine_unpublished" }, &[]);
                "no_engine"
            }
            Kind::NoEngine => "engine_missing",
            Kind::NoCurl => "no_curl",
            Kind::Unmarked => "unmarked",
            Kind::Running => "running",
            Kind::Setting => "setting",
            Kind::Cancelled => "cancelled",
            Kind::Full => "full",
            Kind::Sum => "sum",
            Kind::Gone => "gone",
            Kind::Network => "network",
            Kind::Busy => "busy",
            Kind::Unlaid => "unlaid",
            Kind::Archive => "archive",
            Kind::Stopped => "stopped",
            Kind::Slow => "slow",
            Kind::Silent => "silent",
            Kind::Wrong => "wrong",
            Kind::NotInstalled => "not_installed",
            Kind::Long => "long",
            Kind::Server => "server",
            Kind::Permission => "permission",
            Kind::NotFound | Kind::Other => "other",
        };
        if t.title.is_empty() {
            t.title = self.t(&format!("err_{code}"), &[]);
        }
        t.help = self.t(&format!("err_{code}_help"), &[]);
        t.code = code.into();
        t
    }

    /// Normal or uncensored, in words.
    pub fn version_name(&self, v: Option<&Variant>) -> String {
        self.t(if v.is_some_and(|v| v.uncensored) { "uncensored" } else { "normal" }, &[])
    }
}
