//! Asks the model something: to know that it answers, and nothing is kept.
use std::{io::{BufRead, BufReader}, time::{Duration, Instant}};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{App, catalog::Variant, engine::Run, error::{Error, Kind, Result}, http, i18n, or_default, stop::Stop};

/// Who speaks, and what is said.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Message {
    pub mine: bool,
    pub text: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Speed {
    pub tokens: i64,
    pub seconds: f64,
    /// Tokens a second once it writes; 0: too short to say.
    pub rate: f64,
}

/// What came: whole, or up to where it stopped.
#[derive(Clone, Debug, Default)]
pub struct Answer {
    pub text: String,
    pub speed: Option<Speed>,
    /// Stopped by the limit of the model.
    pub full: bool,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Refusal {
    message: String,
    #[serde(rename = "type", deserialize_with = "or_default")]
    kind: String,
    code: Value,
}

impl Refusal {
    fn error(&self) -> Error {
        let long = [self.kind.as_str(), self.code.as_str().unwrap_or_default()].iter().any(|x| matches!(*x, "exceed_context_size_error" | "context_length_exceeded"));
        Error::new(if long { Kind::Long } else { Kind::Server }, format!("the server refused: {}", self.message))
    }
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Piece {
    #[serde(deserialize_with = "or_default")]
    choices: Vec<Part>,
    usage: Option<Usage>,
    error: Option<Refusal>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Part {
    #[serde(deserialize_with = "or_default")]
    delta: Delta,
    #[serde(deserialize_with = "or_default")]
    finish_reason: String,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Delta {
    #[serde(deserialize_with = "or_default")]
    content: String,
    #[serde(deserialize_with = "or_default")]
    reasoning_content: String,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Usage {
    completion_tokens: i64,
}

/// Sends the exchange to the model that runs; each piece of the answer goes to out as it comes, with what the model thinks apart.  What
/// came is given even with an error.  most: tokens; 0: no limit.
pub fn ask(stop: &Stop, r: &Run, v: Option<&Variant>, l: &[Message], most: i64, out: &mut dyn FnMut(&str, &str)) -> (Answer, Result<()>) {
    let mut a = Answer::default();
    let r = hear(stop, r, v, l, most, out, &mut a);
    (a, r)
}

fn hear(stop: &Stop, r: &Run, v: Option<&Variant>, l: &[Message], most: i64, out: &mut dyn FnMut(&str, &str), a: &mut Answer) -> Result<()> {
    let messages: Vec<Value> = l.iter().map(|m| json!({"role": if m.mine { "user" } else { "assistant" }, "content": m.text})).collect();
    let mut body = json!({"model": r.name, "stream": true, "stream_options": {"include_usage": true}, "messages": messages, "ephemeral": true});
    if most > 0 {
        body["max_tokens"] = most.into();
    }
    if let Some(m) = v.map(|v| &v.model) {
        if !m.reasoning.is_empty() {
            body["reasoning_effort"] = m.reasoning.as_str().into();
            if m.reasoning == "none" {
                body["chat_template_kwargs"] = json!({"enable_thinking": false});
            }
        }
        if let Some(p) = &m.presence_penalty {
            body["presence_penalty"] = p.clone().into();
        }
    }
    let _still = crate::awake::Awake::new();
    let start = Instant::now();
    let mut h = http::local(stop, r.port, "/v1/chat/completions", Some(&serde_json::to_vec(&body)?), Duration::from_secs(30 * 60))?;
    if h.status != 200 {
        #[derive(Deserialize)]
        struct Said {
            error: Refusal,
        }
        let b = h.all(4096).unwrap_or_default();
        return Err(match serde_json::from_slice::<Said>(&b) {
            Ok(s) if !s.error.message.is_empty() => s.error.error(),
            _ => Error::new(Kind::Server, format!("the server refused: {}", h.status)),
        });
    }
    let (mut first, mut last, mut tokens, mut whole) = (None, start, 0, false);
    let (mut h, mut line) = (BufReader::new(h), Vec::new());
    loop {
        line.clear();
        if h.read_until(b'\n', &mut line).map_err(http::lost)? == 0 {
            break;
        }
        let text = String::from_utf8_lossy(&line);
        let Some(data) = text.trim().strip_prefix("data:").map(str::trim) else { continue };
        if data == "[DONE]" {
            whole = true;
            break;
        }
        let Ok(e) = serde_json::from_str::<Piece>(data) else { continue };
        if let Some(e) = e.error {
            return Err(e.error());
        }
        if let Some(u) = e.usage {
            tokens = u.completion_tokens;
        }
        for k in e.choices {
            a.full |= k.finish_reason == "length";
            if k.delta.content.is_empty() && k.delta.reasoning_content.is_empty() {
                continue;
            }
            last = Instant::now();
            first.get_or_insert(last);
            a.text += &k.delta.content;
            out(&k.delta.content, &k.delta.reasoning_content);
        }
    }
    let Some(first) = first else { return Err(Error::new(Kind::Server, "the server refused: empty answer")) };
    if !whole {
        return Err(Error::new(Kind::Server, "unexpected end of the answer"));
    }
    let writes = (last - first).as_secs_f64();
    a.speed = Some(Speed { tokens, seconds: (last - start).as_secs_f64(), rate: if tokens > 8 && writes > 0.2 { (tokens - 1) as f64 / writes } else { 0.0 } });
    Ok(())
}

impl App {
    /// What is written under an answer.
    pub fn speed_line(&self, s: Option<&Speed>) -> String {
        let Some(s) = s else { return String::new() };
        let mut l = Vec::new();
        if s.rate > 0.0 {
            l.push(self.t("rate", &[&((s.rate + 0.5) as i64)]));
        }
        match s.tokens {
            1 => l.push(self.t("token_one", &[&1])),
            n if n > 0 => l.push(self.t("tokens", &[&i18n::number(self.lang(), n)])),
            _ => {}
        }
        l.push(format!("{} s", i18n::decimal(self.lang(), s.seconds)));
        l.join(" · ")
    }
}
