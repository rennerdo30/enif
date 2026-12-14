//! External provider helpers: model discovery and validation.

use std::collections::BTreeMap;
use std::time::Duration;

use enif_core::{ProviderKind, ProviderModel};
use serde_json::Value;

use crate::translate::{anthropic, error_message, gemini};

const DISCOVERY_TIMEOUT: Duration = Duration::from_secs(15);
const GEMINI_PAGE_SIZE: &str = "1000";
const TOKENS_PER_MILLION: f64 = 1_000_000.0;
pub const MAX_NAME_CHARS: usize = 48;

/// Provider names become model prefixes (`<name>/<model>`), so they cannot contain `/`.
pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.chars().count() <= MAX_NAME_CHARS
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

pub fn valid_base_url(url: &str) -> bool {
    reqwest::Url::parse(url)
        .is_ok_and(|u| matches!(u.scheme(), "http" | "https") && u.host_str().is_some())
}

/// Lists the models a provider offers (OpenRouter also reports prices and context sizes).
pub async fn discover(
    http: &reqwest::Client,
    kind: ProviderKind,
    base_url: &str,
    api_key: Option<&str>,
    headers: &BTreeMap<String, String>,
) -> Result<Vec<ProviderModel>, String> {
    let base = base_url.trim().trim_end_matches('/');
    let key = api_key.map(str::trim).filter(|k| !k.is_empty());
    let mut req = match kind {
        ProviderKind::OpenAi => {
            let r = http.get(format!("{base}/models"));
            match key {
                Some(k) => r.bearer_auth(k),
                None => r,
            }
        }
        ProviderKind::Anthropic => {
            let r = http
                .get(format!("{base}/models"))
                .query(&[("limit", "1000")])
                .header(anthropic::VERSION_HEADER, anthropic::API_VERSION);
            match key {
                Some(k) => r.header(anthropic::KEY_HEADER, k),
                None => r,
            }
        }
        ProviderKind::Gemini => {
            let r = http
                .get(format!("{base}/models"))
                .query(&[("pageSize", GEMINI_PAGE_SIZE)]);
            match key {
                Some(k) => r.header(gemini::KEY_HEADER, k),
                None => r,
            }
        }
    };
    for (name, value) in headers {
        req = req.header(name, value);
    }
    let resp = req
        .timeout(DISCOVERY_TIMEOUT)
        .send()
        .await
        .map_err(|e| crate::cluster::describe_send_error(&e))?;
    let status = resp.status();
    let bytes = resp.bytes().await.map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(format!(
            "HTTP {}: {}",
            status.as_u16(),
            error_message(&bytes)
        ));
    }
    let body: Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("Unexpected answer: {e}"))?;
    let mut models = parse_models(kind, &body);
    models.sort_by(|a, b| a.id.cmp(&b.id));
    models.dedup_by(|a, b| a.id == b.id);
    Ok(models)
}

fn per_million(v: Option<&Value>) -> Option<f64> {
    let per_token = match v? {
        Value::String(s) => s.parse::<f64>().ok()?,
        Value::Number(n) => n.as_f64()?,
        _ => return None,
    };
    (per_token >= 0.0).then_some(per_token * TOKENS_PER_MILLION)
}

fn parse_models(kind: ProviderKind, body: &Value) -> Vec<ProviderModel> {
    match kind {
        ProviderKind::OpenAi | ProviderKind::Anthropic => body
            .get("data")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|m| {
                Some(ProviderModel {
                    id: m.get("id")?.as_str()?.to_string(),
                    input_price_per_mtok: per_million(m.pointer("/pricing/prompt")),
                    output_price_per_mtok: per_million(m.pointer("/pricing/completion")),
                    cached_price_per_mtok: per_million(m.pointer("/pricing/input_cache_read")),
                    context_length: m
                        .get("context_length")
                        .or_else(|| m.get("context_window"))
                        .and_then(Value::as_u64),
                })
            })
            .collect(),
        ProviderKind::Gemini => body
            .get("models")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter(|m| {
                m.get("supportedGenerationMethods")
                    .and_then(Value::as_array)
                    .is_some_and(|ms| ms.iter().any(|x| x == "generateContent"))
            })
            .filter_map(|m| {
                let name = m.get("name")?.as_str()?;
                Some(ProviderModel {
                    id: name.strip_prefix("models/").unwrap_or(name).to_string(),
                    context_length: m.get("inputTokenLimit").and_then(Value::as_u64),
                    ..ProviderModel::default()
                })
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_model_lists_with_prices() {
        let openrouter = json!({ "data": [
            { "id": "meta/llama-4", "context_length": 131072, "pricing": { "prompt": "0.0000002", "completion": "0.0000006" } },
            { "id": "free/model", "pricing": { "prompt": "0", "completion": "0" } }
        ]});
        let models = parse_models(ProviderKind::OpenAi, &openrouter);
        assert_eq!(models[0].id, "meta/llama-4");
        assert!((models[0].input_price_per_mtok.unwrap() - 0.2).abs() < 1e-9);
        assert!((models[0].output_price_per_mtok.unwrap() - 0.6).abs() < 1e-9);
        assert_eq!(models[0].context_length, Some(131_072));
        assert_eq!(models[1].input_price_per_mtok, Some(0.0));

        let gemini = json!({ "models": [
            { "name": "models/gemini-x", "inputTokenLimit": 1000000, "supportedGenerationMethods": ["generateContent", "countTokens"] },
            { "name": "models/embedding-x", "supportedGenerationMethods": ["embedContent"] }
        ]});
        let models = parse_models(ProviderKind::Gemini, &gemini);
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "gemini-x");
    }

    #[test]
    fn validates_names_and_urls() {
        assert!(valid_name("open-router_1.x"));
        assert!(!valid_name("has/slash"));
        assert!(!valid_name(""));
        assert!(valid_base_url("https://api.example.com/v1"));
        assert!(!valid_base_url("ftp://x"));
    }
}
