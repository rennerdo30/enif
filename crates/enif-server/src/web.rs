//! Serves the embedded single-page web UI (`web/dist`, built with `npm run build` in `web/`).

use axum::Router;
use axum::http::{HeaderValue, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use rust_embed::RustEmbed;

#[derive(RustEmbed)]
#[folder = "../../web/dist/"]
#[allow_missing = true]
struct WebAssets;

const INDEX: &str = "index.html";
/// Hashed build assets never change, so browsers may cache them for a year.
const IMMUTABLE_CACHE: &str = "public, max-age=31536000, immutable";
const NO_CACHE: &str = "no-cache";
/// `media-src blob:` lets the Playground play speech it fetched from `/v1/audio/speech`.
const CSP: &str = "default-src 'self'; img-src 'self' data:; media-src 'self' blob:; \
                   style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; \
                   base-uri 'none'; form-action 'self'";
const MISSING_UI: &str = "<!doctype html><meta charset=utf-8><title>Enif</title>\
<body style=\"font-family:sans-serif;max-width:40rem;margin:4rem auto;line-height:1.5\">\
<h1>Enif web UI not built</h1><p>This binary was compiled without the web UI. Build it with \
<code>npm ci &amp;&amp; npm run build</code> in <code>web/</code>, then rebuild Enif. The \
OpenAI-compatible API is available at <code>/v1</code>.</p>";

pub fn routes() -> Router {
    Router::new().fallback(serve_asset)
}

async fn serve_asset(uri: Uri) -> Response {
    let path = uri.path().trim_start_matches('/');
    if path.starts_with("api/") || path.starts_with("v1/") || path.starts_with("enif/") {
        return (
            StatusCode::NOT_FOUND,
            axum::Json(serde_json::json!({ "error": "Not found" })),
        )
            .into_response();
    }
    let (file, name) = match WebAssets::get(path).filter(|_| !path.is_empty()) {
        Some(file) => (file, path),
        // Client-side routes (`/models`, `/settings`, ...) all render the SPA shell.
        None => match WebAssets::get(INDEX) {
            Some(file) => (file, INDEX),
            None => return with_security_headers(axum::response::Html(MISSING_UI).into_response()),
        },
    };
    let mime = file.metadata.mimetype().to_string();
    let cache = if name.starts_with("assets/") {
        IMMUTABLE_CACHE
    } else {
        NO_CACHE
    };
    let mut resp = (
        [
            (header::CONTENT_TYPE, mime),
            (header::CACHE_CONTROL, cache.to_string()),
        ],
        file.data,
    )
        .into_response();
    if name == INDEX {
        resp = with_security_headers(resp);
    }
    resp
}

fn with_security_headers(mut resp: Response) -> Response {
    let headers = resp.headers_mut();
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(CSP),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("same-origin"),
    );
    resp
}
