//! What the application offers: models, files, speeds measured, rules of the recommendation.
//! All of it is in catalogue.json; nothing about a model is written in the code.
use std::{collections::{BTreeMap, HashMap}, path::Path, sync::Arc};

use serde::Deserialize;
use serde_json::Number;

use crate::{error::{Error, Result}, or_default};

const EMBEDDED: &[u8] = include_bytes!("catalogue.json");

/// A sentence in each language of the application.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Words(HashMap<String, String>);

impl Words {
    pub fn of(&self, lang: &str) -> &str {
        self.0.get(lang).filter(|s| !s.is_empty()).or_else(|| self.0.get("en")).map(String::as_str).unwrap_or_default()
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Engine {
    pub id: String,
    pub os: String,
    pub arch: String,
    pub vendor: String,
    pub state: String,
    pub driver_min: i64,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct File {
    pub repo: String,
    pub revision: String,
    pub path: String,
    pub bytes: i64,
    pub sha256: String,
    pub license: String,
    /// Instead of the three first: see Catalog::load.
    pub url: String,
}

/// What the versions of a model have in common.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct About {
    pub id: String,
    pub name: String,
    pub launcher: String,
    pub license: String,
    pub reasoning: String,
    /// Asked with every question; nothing: the engine decides.
    pub presence_penalty: Option<Number>,
    pub full_name: String,
    pub license_url: String,
    pub about: Words,
    /// The same while the model does not see: see vision_since.
    pub about_text: Words,
    /// The engine from which the model reads images, "1.1.0": the file of the images can then come later than the others.  "": the model
    /// needs that file, with any engine.
    pub vision_since: String,
    /// Counted by the engine with the texts of essais/mots
    pub words_300: HashMap<String, i64>,
}

impl About {
    /// How many tokens 300 words of that language make for the model.
    pub fn tokens_300(&self, lang: &str) -> i64 {
        self.words_300.get(lang).copied().filter(|&n| n > 0).unwrap_or(430) // 100 tokens are about 70 words
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Variant {
    pub id: String,
    pub name: String,
    pub name_en: String,
    pub state: String,
    pub main: String,
    pub draft: String,
    pub vision: String,
    pub card_gb: i64,
    pub uncensored: bool,
    pub of: String,
    #[serde(deserialize_with = "or_default")]
    pub replaced_by: Vec<String>,
    /// The version of before, that this one replaces with better files: whoever has it is told, with the size.
    pub renews: String,
    pub ram_gb: i64,
    pub ram_free_mib: i64,
    /// What its experts weigh, in RAM and on the card together; 0: the launcher or ram_free_mib says all.  See advise::ram_need.
    pub experts_mib: i64,
    #[serde(deserialize_with = "or_default")]
    pub more: Vec<String>,
    pub api_name: String,
    #[serde(deserialize_with = "or_default")]
    pub env: BTreeMap<String, String>,
    pub note: Words,
    #[serde(skip)]
    pub model: Arc<About>,
}

impl PartialEq for Variant {
    fn eq(&self, o: &Variant) -> bool {
        self.id == o.id
    }
}

impl Variant {
    /// The files of a version.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        [&self.main, &self.draft, &self.vision].into_iter().chain(&self.more).map(String::as_str).filter(|n| !n.is_empty())
    }

    pub fn title(&self, lang: &str) -> &str {
        if lang != "fr" && !self.name_en.is_empty() { &self.name_en } else { &self.name }
    }

    /// It understands images, once all that it needs is there: see App::sees.
    pub fn sees(&self) -> bool {
        !self.vision.is_empty()
    }

    /// It works without the file of the images, which may come later.
    pub fn later(&self) -> bool {
        self.sees() && !self.model.vision_since.is_empty()
    }

    /// The files without which it does not start.
    pub fn needed(&self) -> impl Iterator<Item = &str> {
        self.names().filter(|n| !self.later() || *n != self.vision)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Model {
    pub info: Arc<About>,
    pub variants: Vec<Arc<Variant>>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Rule {
    pub pick: String,
    pub card_min_mib: i64,
    pub card_max_mib: i64,
    pub why: Words,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Speed {
    pub variant: String,
    pub card: String,
    pub card_gb: i64,
    pub text: i64,
    pub code: i64,
    pub read: i64,
    pub note: Words,
}

#[derive(Deserialize)]
struct RawModel {
    #[serde(flatten)]
    info: About,
    #[serde(default, deserialize_with = "or_default")]
    variants: Vec<Variant>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Raw {
    version: String,
    host: String,
    engines: Vec<Engine>,
    files: BTreeMap<String, File>,
    models: Vec<RawModel>,
    rules: Vec<Rule>,
    speeds: Vec<Speed>,
}

#[derive(Clone, Debug, Default)]
pub struct Catalog {
    pub version: String,
    pub host: String,
    pub engines: Vec<Engine>,
    pub files: BTreeMap<String, File>,
    pub models: Vec<Model>,
    pub rules: Vec<Rule>,
    pub speeds: Vec<Speed>,
}

/// Says if a version, "1.1.0" or "1.1.0-test", is that one or one after.
pub fn at_least(version: &str, first: &str) -> bool {
    let read = |s: &str| -> Option<Vec<u32>> { s.split('-').next()?.split('.').map(|n| n.parse().ok()).collect() };
    read(version).is_some_and(|v| read(first).is_some_and(|f| v >= f))
}

fn hex(s: &str, n: usize) -> bool {
    s.len() == n && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// A SHA-256 as it is written.
pub fn is_sum(s: &str) -> bool {
    hex(s, 64)
}

impl Catalog {
    /// The catalogue inside the program, with the sizes, the sums and the addresses of assets/models.txt beside the engine: the list
    /// that `get` of os/ortariacore.c reads.
    pub fn load(engine: &Path) -> Result<Catalog> {
        let mut c = Catalog::parse(EMBEDDED)?;
        let p = engine.join("assets").join("models.txt");
        let list = match std::fs::read_to_string(&p) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(c),
            r => r?,
        };
        for l in list.lines() {
            if let ["file", _, _, name, bytes, sum, url] = l.split_whitespace().collect::<Vec<_>>()[..]
                && let Some(f) = c.files.get_mut(name) {
                    (f.bytes, f.sha256, f.url) = (bytes.parse().ok().filter(|n| *n > 0).ok_or_else(|| Error::other(format!("{name}: no size")).at(p.display()))?, sum.into(), url.into());
                }
        }
        Ok(c)
    }

    pub fn parse(b: &[u8]) -> Result<Catalog> {
        let bad = |s: String| Err(Error::other(s));
        let raw: Raw = serde_json::from_slice(b)?;
        let models = raw.models.into_iter().map(|m| {
            let info = Arc::new(m.info);
            Model { variants: m.variants.into_iter().map(|v| Arc::new(Variant { model: info.clone(), ..v })).collect(), info }
        });
        let c = Catalog { version: raw.version, host: raw.host, engines: raw.engines, files: raw.files, models: models.collect(), rules: raw.rules, speeds: raw.speeds };
        let mut ids: HashMap<&str, &Variant> = HashMap::new();
        for v in c.variants() {
            if v.id.is_empty() || ids.insert(&v.id, v).is_some() {
                return bad(format!("version {:?} written twice, or without a name", v.id));
            }
            if v.state == "untested" {
                continue;
            }
            if v.main.is_empty() {
                return bad(format!("{} has no main file", v.id));
            }
            if v.later() && !at_least(&v.model.vision_since, &v.model.vision_since) {
                return bad(format!("{}: {:?} is not a version", v.id, v.model.vision_since));
            }
            for n in v.names() {
                let Some(f) = c.files.get(n) else { return bad(format!("{}: file {n:?} is not described", v.id)) };
                if n.contains(['/', '\\', ':']) || n.starts_with('.') {
                    return bad(format!("{n:?} is not a plain file name"));
                }
                if !is_sum(&f.sha256) || f.bytes <= 0 {
                    return bad(format!("{n}: no size or no SHA-256"));
                }
                if v.state == "ready" && (f.repo.is_empty() || !hex(&f.revision, 40) || f.path.is_empty()) {
                    return bad(format!("{n}: repository or revision (40 characters) missing"));
                }
            }
        }
        if let Some(r) = c.rules.iter().find(|r| !ids.contains_key(r.pick.as_str())) {
            return bad(format!("rule for {:?}, which does not exist", r.pick));
        }
        if let Some(s) = c.speeds.iter().find(|s| !ids.contains_key(s.variant.as_str())) {
            return bad(format!("speed of {:?}, which does not exist", s.variant));
        }
        if let Some(v) = c.variants().find(|v| v.uncensored && !ids.contains_key(v.of.as_str())) {
            return bad(format!("{}: uncensored version of nothing", v.id));
        }
        if let Some(v) = c.variants().find(|v| !v.renews.is_empty() && !ids.contains_key(v.renews.as_str())) {
            return bad(format!("{}: takes the place of {:?}, which does not exist", v.id, v.renews));
        }
        if !c.host.starts_with("https://") {
            return bad(format!("host: {:?} must be an https address", c.host));
        }
        Ok(c)
    }

    /// Every version, in the order of the catalogue.
    pub fn variants(&self) -> impl Iterator<Item = &Arc<Variant>> {
        self.models.iter().flat_map(|m| &m.variants)
    }

    pub fn variant(&self, id: &str) -> Option<&Arc<Variant>> {
        self.variants().find(|v| v.id == id)
    }

    /// The version that takes the place of this one with better files.
    pub fn renewed(&self, v: &Variant) -> Option<&Arc<Variant>> {
        self.variants().find(|n| n.renews == v.id)
    }

    /// The uncensored version of a normal one.
    pub fn uncensored(&self, v: &Variant) -> Option<&Arc<Variant>> {
        self.variants().find(|u| u.uncensored && u.of == v.id)
    }

    pub fn bytes(&self, v: &Variant) -> i64 {
        v.names().filter_map(|n| self.files.get(n)).map(|f| f.bytes).sum()
    }

    /// Where a file is.  ORTARIACORE_HOST=address: on another host that has the same paths.
    pub fn address(&self, f: &File) -> String {
        let url = if f.url.is_empty() { format!("{}/{}/resolve/{}/{}", self.host.trim_end_matches('/'), f.repo, f.revision, f.path) } else { f.url.clone() };
        match std::env::var("ORTARIACORE_HOST").ok().filter(|h| !h.is_empty()).zip(url.split_once("://").and_then(|x| x.1.split_once('/'))) {
            Some((h, (_, path))) => format!("{}/{path}", h.trim_end_matches('/')),
            None => url,
        }
    }

    pub fn engine(&self, os: &str, vendor: &str) -> Option<&Engine> {
        self.engines.iter().find(|e| e.os == os && e.vendor == vendor)
    }

    /// The speed on exactly that card.
    pub fn measured(&self, variant: &str, card: &str, card_gb: i64) -> Option<&Speed> {
        self.speeds.iter().find(|s| s.variant == variant && s.card.eq_ignore_ascii_case(card) && s.card_gb == card_gb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ours_is_right() {
        let c = Catalog::parse(EMBEDDED).unwrap();
        assert!(c.variants().count() > 3 && !c.version.is_empty());
        let v = c.variant("glimmer-ora").or(c.variants().next()).unwrap();
        assert!(c.bytes(v) > 0 && !v.model.launcher.is_empty() && !v.model.about.of("de").is_empty());
        let f = c.files.values().next().unwrap();
        assert!(c.address(f).starts_with("https://huggingface.co/OrtariaCore/"));
    }

    #[test]
    fn images_come_with_three_models() {
        let c = Catalog::parse(EMBEDDED).unwrap();
        for (id, file, later) in [("glimmer-24", "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", false), ("qwen4", "mmproj-Qwen4-35B-A3B-BF16.gguf", true), ("nemochonk-s", "mistral5-nano-vision-q8_0.gguf", true), ("nemochonk-xxs", "mistral5-nano-vision-q8_0.gguf", true)] {
            let v = c.variant(id).unwrap();
            assert!(v.vision == file && v.sees() && v.later() == later && v.names().any(|n| n == file), "{id}");
            assert_eq!(v.needed().any(|n| n == file), !later, "{id}");
            // What is said of the model without its images does not speak of them.
            assert_eq!(v.model.about_text.of("fr").is_empty(), !later, "{id}");
            assert!(!v.model.about_text.of("fr").contains("image") && !v.model.about_text.of("en").contains("image"), "{id}");
        }
        assert!(!c.variant("qwen4-uncensored").unwrap().sees());
        for (v, f, yes) in [("1.1.0", "1.1.0", true), ("1.0.0-test", "1.1.0", false), ("1.1.0-test", "1.1.0", true), ("1.10.0", "1.9.0", true), ("2.0", "1.1.0", true), ("", "1.1.0", false), ("neuf", "1.1.0", false)] {
            assert_eq!(at_least(v, f), yes, "{v} {f}");
        }
    }

    /// `get qwen4` and the advice bring the same files.
    #[test]
    fn same_files_as_the_list_of_get() {
        let c = Catalog::parse(EMBEDDED).unwrap();
        let mut n = 0;
        for l in include_str!("../../../os/models.txt").lines() {
            if let ["file", model, version, name, bytes, sum, url] = l.split_whitespace().collect::<Vec<_>>()[..] {
                let f = &c.files[name];
                assert_eq!((f.bytes.to_string().as_str(), f.sha256.as_str(), c.address(f).as_str()), (bytes, sum, url), "{name}");
                let id = match (model, version) { ("qwen4", _) => "qwen4".into(), ("nemochonk", "normal") => "nemochonk-s".into(), ("nemochonk", _) => "nemochonk-xxs".into(), (m, v) => format!("{m}-{v}") };
                assert!(c.variant(&id).unwrap().names().any(|x| x == name), "{id} {name}");
                n += 1;
            }
        }
        assert!(n > 10);
    }

    #[test]
    fn only_qwen4_has_a_penalty() {
        for v in Catalog::parse(EMBEDDED).unwrap().variants() {
            assert_eq!(v.model.presence_penalty, (v.model.id == "qwen4").then(|| 0.into()), "{}", v.id);
        }
    }

    #[test]
    fn mistakes_are_refused() {
        let all = std::str::from_utf8(EMBEDDED).unwrap();
        for (from, to) in [("https://huggingface.co\",\n \"files", "http://huggingface.co\",\n \"files"), ("\"revision\": \"3aa11e", "\"revision\": \"Zaa11e"), ("\"sha256\": \"638bff", "\"sha256\": \"38bff")] {
            assert!(all.contains(from), "{from}");
            assert!(Catalog::parse(all.replace(from, to).as_bytes()).is_err(), "{to}");
        }
    }
}
