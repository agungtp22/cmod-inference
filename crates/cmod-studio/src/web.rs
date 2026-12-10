//! `/studio/v1/web/*`: web search and page reading for the UI's built-in `web_search` and
//! `web_fetch` tools.
//!
//! Search goes through the official search APIs configured on the server (no scraping), tried
//! in this order until one answers with results:
//! - `CMOD_SEARXNG_URL`: a SearXNG instance (JSON format enabled), e.g. `http://localhost:8888`;
//! - `CMOD_BRAVE_API_KEY`: Brave Search API;
//! - `CMOD_TAVILY_API_KEY`: Tavily.
//!
//! Fetch reads public `http(s)` pages only: a host that resolves to a loopback, private,
//! link-local or otherwise non-public address is refused (every redirect is checked too, and the
//! connection goes to the address that was checked), so a model can't reach the LAN through it.

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::api::{ApiError, ApiResult};
use crate::Studio;

const USER_AGENT: &str = concat!("cmod-studio/", env!("CARGO_PKG_VERSION"));
const TIMEOUT: Duration = Duration::from_secs(20);
const MAX_RESULTS: u32 = 10;
const MAX_PAGE_BYTES: usize = 3 << 20;
const DEFAULT_PAGE_CHARS: usize = 12_000;
const MAX_PAGE_CHARS: usize = 50_000;
const MAX_REDIRECTS: usize = 5;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Provider {
    Searxng(String),
    Brave(String),
    Tavily(String),
}

impl Provider {
    fn name(&self) -> &'static str {
        match self {
            Provider::Searxng(_) => "searxng",
            Provider::Brave(_) => "brave",
            Provider::Tavily(_) => "tavily",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct WebConfig {
    /// Configured providers, in the order they are tried.
    pub providers: Vec<Provider>,
}

impl WebConfig {
    pub fn from_env() -> Self {
        let var = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        let providers: Vec<Provider> = [
            var("CMOD_SEARXNG_URL").map(|u| Provider::Searxng(u.trim_end_matches('/').to_string())),
            var("CMOD_BRAVE_API_KEY").map(Provider::Brave),
            var("CMOD_TAVILY_API_KEY").map(Provider::Tavily),
        ]
        .into_iter()
        .flatten()
        .collect();
        if providers.is_empty() {
            tracing::info!(
                "cmod-studio: web search nonaktif (set CMOD_SEARXNG_URL, CMOD_BRAVE_API_KEY atau CMOD_TAVILY_API_KEY)"
            );
        } else {
            let names: Vec<&str> = providers.iter().map(Provider::name).collect();
            tracing::info!(providers = %names.join(" > "), "cmod-studio: web search aktif");
        }
        Self { providers }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

fn client() -> Result<reqwest::Client, ApiError> {
    reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))
}

fn upstream(e: impl std::fmt::Display) -> ApiError {
    ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", e.to_string())
}

pub async fn status(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    let names: Vec<&str> = s.web.providers.iter().map(Provider::name).collect();
    Ok(Json(json!({ "enabled": !names.is_empty(), "provider": names.first(), "providers": names })))
}

#[derive(Deserialize)]
pub struct SearchReq {
    query: String,
    max_results: Option<u32>,
}

pub async fn search(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<SearchReq>,
) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    if s.web.providers.is_empty() {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable_error",
            "web search is not configured on the server (CMOD_SEARXNG_URL, CMOD_BRAVE_API_KEY or CMOD_TAVILY_API_KEY)",
        ));
    }
    let query = req.query.trim();
    if query.is_empty() || query.chars().count() > 400 {
        return Err(ApiError::bad_request("query must be 1-400 characters"));
    }
    let n = req.max_results.unwrap_or(5).clamp(1, MAX_RESULTS);
    // First provider that answers with results; the last error if none does.
    let (mut last_err, mut answered) = (None, false);
    for provider in &s.web.providers {
        match run_search(provider, query, n).await {
            Ok(results) if !results.is_empty() => {
                return Ok(Json(json!({ "provider": provider.name(), "query": query, "results": results })));
            }
            Ok(_) => answered = true,
            Err(e) => {
                tracing::warn!(provider = provider.name(), "web search gagal: {}", e.message());
                last_err = Some(e);
            }
        }
    }
    match last_err {
        Some(e) if !answered => Err(e),
        _ => Ok(Json(json!({ "provider": Value::Null, "query": query, "results": [] }))),
    }
}

async fn run_search(provider: &Provider, query: &str, n: u32) -> ApiResult<Vec<SearchResult>> {
    let c = client()?;
    let body: Value = match provider {
        Provider::Searxng(base) => c
            .get(format!("{base}/search"))
            .query(&[("q", query), ("format", "json")])
            .send()
            .await
            .map_err(upstream)?
            .error_for_status()
            .map_err(upstream)?
            .json()
            .await
            .map_err(upstream)?,
        Provider::Brave(key) => c
            .get("https://api.search.brave.com/res/v1/web/search")
            .query(&[("q", query), ("count", &n.to_string())])
            .header("X-Subscription-Token", key)
            .header("Accept", "application/json")
            .send()
            .await
            .map_err(upstream)?
            .error_for_status()
            .map_err(upstream)?
            .json()
            .await
            .map_err(upstream)?,
        Provider::Tavily(key) => c
            .post("https://api.tavily.com/search")
            .bearer_auth(key)
            .json(&json!({ "query": query, "max_results": n }))
            .send()
            .await
            .map_err(upstream)?
            .error_for_status()
            .map_err(upstream)?
            .json()
            .await
            .map_err(upstream)?,
    };
    let mut out = parse_results(provider, &body);
    out.truncate(n as usize);
    Ok(out)
}

/// Results of a provider's JSON answer (SearXNG `results[]`, Brave `web.results[]`, Tavily
/// `results[]`); snippets lose their HTML highlighting.
fn parse_results(provider: &Provider, body: &Value) -> Vec<SearchResult> {
    let (list, snippet_key) = match provider {
        Provider::Searxng(_) => (body.get("results"), "content"),
        Provider::Brave(_) => (body.pointer("/web/results"), "description"),
        Provider::Tavily(_) => (body.get("results"), "content"),
    };
    let s = |v: &Value, k: &str| v.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    list.and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|r| {
                    let url = s(r, "url");
                    (!url.is_empty()).then(|| SearchResult {
                        title: html_to_text(&s(r, "title")).1.trim().to_string(),
                        url,
                        snippet: html_to_text(&s(r, snippet_key)).1.trim().to_string(),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

#[derive(Deserialize)]
pub struct FetchReq {
    url: String,
    max_chars: Option<usize>,
}

pub async fn fetch(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<FetchReq>,
) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    let max_chars = req.max_chars.unwrap_or(DEFAULT_PAGE_CHARS).clamp(500, MAX_PAGE_CHARS);
    let mut url = reqwest::Url::parse(req.url.trim()).map_err(|e| ApiError::bad_request(format!("invalid url: {e}")))?;
    for _ in 0..=MAX_REDIRECTS {
        let addr = public_addr(&url).await?;
        let host = url.host_str().unwrap_or_default().to_string();
        // Connect to the address that was checked (no second DNS answer in between).
        let c = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .timeout(TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .resolve(&host, addr)
            .build()
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
        let mut resp = c.get(url.clone()).header("Accept", "text/html,text/plain;q=0.9,*/*;q=0.5").send().await.map_err(upstream)?;
        if resp.status().is_redirection() {
            let loc = resp
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| upstream("redirect without location"))?;
            url = url.join(loc).map_err(upstream)?;
            continue;
        }
        if !resp.status().is_success() {
            return Err(upstream(format!("{} answered {}", url, resp.status())));
        }
        let ctype = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_html = ctype.contains("html") || ctype.is_empty();
        if !is_html && !ctype.starts_with("text/") && !ctype.contains("json") && !ctype.contains("xml") {
            return Err(upstream(format!("unsupported content type: {ctype}")));
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = resp.chunk().await.map_err(upstream)? {
            bytes.extend_from_slice(&chunk);
            if bytes.len() >= MAX_PAGE_BYTES {
                break;
            }
        }
        let raw = String::from_utf8_lossy(&bytes);
        let (title, text) = if is_html { html_to_text(&raw) } else { (String::new(), raw.into_owned()) };
        let truncated = text.chars().count() > max_chars;
        let text: String = text.chars().take(max_chars).collect();
        return Ok(Json(json!({ "url": url.as_str(), "title": title, "text": text, "truncated": truncated })));
    }
    Err(upstream("too many redirects"))
}

/// The address to connect to for `url`, if it is `http(s)` and every address its host resolves
/// to is public.
async fn public_addr(url: &reqwest::Url) -> ApiResult<SocketAddr> {
    checked_addr(url, false).await
}

/// The address to connect to for `url` (`http(s)` only). Unless `allow_private`, every address
/// the host resolves to must be public.
async fn checked_addr(url: &reqwest::Url, allow_private: bool) -> ApiResult<SocketAddr> {
    if !matches!(url.scheme(), "http" | "https") {
        return Err(ApiError::bad_request("only http and https URLs can be fetched"));
    }
    let host = url.host_str().ok_or_else(|| ApiError::bad_request("url has no host"))?;
    let port = url.port_or_known_default().unwrap_or(80);
    let host = host.trim_start_matches('[').trim_end_matches(']');
    let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host, port))
        .await
        .map_err(|e| ApiError::bad_request(format!("cannot resolve {host}: {e}")))?
        .collect();
    if addrs.is_empty() {
        return Err(ApiError::bad_request(format!("cannot resolve {host}")));
    }
    if let Some(a) = addrs.iter().find(|a| !allow_private && !is_public(a.ip())) {
        return Err(ApiError::new(
            StatusCode::FORBIDDEN,
            "permission_error",
            format!("{host} resolves to a non-public address ({}); only public sites can be fetched", a.ip()),
        ));
    }
    Ok(addrs[0])
}

/// Hosts that may be downloaded from even though they resolve to a private address
/// (`CMOD_DOC_FETCH_HOSTS`, comma separated), e.g. an internal document server whose links an MCP
/// tool returns. Matched exactly, case-insensitively.
pub fn private_doc_hosts() -> Vec<String> {
    std::env::var("CMOD_DOC_FETCH_HOSTS")
        .unwrap_or_default()
        .split(',')
        .map(|h| h.trim().trim_end_matches('.').to_ascii_lowercase())
        .filter(|h| !h.is_empty())
        .collect()
}

/// A file downloaded by [`download`].
pub struct Download {
    pub url: reqwest::Url,
    pub content_type: String,
    pub bytes: Vec<u8>,
}

/// Downloads `url` (following up to [`MAX_REDIRECTS`] redirects, each one checked): public hosts,
/// plus the hosts in `private_ok` at any address. Fails if the body is larger than `max_bytes`.
pub async fn download(url: &str, max_bytes: usize, private_ok: &[String]) -> ApiResult<Download> {
    let mut url = reqwest::Url::parse(url.trim()).map_err(|e| ApiError::bad_request(format!("invalid url: {e}")))?;
    for _ in 0..=MAX_REDIRECTS {
        let host = url.host_str().unwrap_or_default().trim_end_matches('.').to_ascii_lowercase();
        let addr = checked_addr(&url, private_ok.iter().any(|h| *h == host)).await?;
        let c = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .timeout(Duration::from_secs(60))
            .redirect(reqwest::redirect::Policy::none())
            .resolve(url.host_str().unwrap_or_default(), addr)
            .build()
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
        let mut resp = c.get(url.clone()).send().await.map_err(upstream)?;
        if resp.status().is_redirection() {
            let loc = resp
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| upstream("redirect without location"))?;
            url = url.join(loc).map_err(upstream)?;
            continue;
        }
        if !resp.status().is_success() {
            return Err(upstream(format!("{} answered {}", url, resp.status())));
        }
        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mut bytes = Vec::new();
        while let Some(chunk) = resp.chunk().await.map_err(upstream)? {
            bytes.extend_from_slice(&chunk);
            if bytes.len() > max_bytes {
                return Err(ApiError::new(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "invalid_request_error",
                    format!("the file is larger than {} MB", max_bytes >> 20),
                ));
            }
        }
        return Ok(Download { url, content_type, bytes });
    }
    Err(upstream("too many redirects"))
}

fn is_public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            let o = v.octets();
            !(v.is_loopback()
                || v.is_private()
                || v.is_link_local()
                || v.is_unspecified()
                || v.is_broadcast()
                || v.is_documentation()
                || v.is_multicast()
                || o[0] == 0
                || (o[0] == 100 && (o[1] & 0xC0) == 64) // 100.64.0.0/10 (CGNAT)
                || (o[0] == 192 && o[1] == 0 && o[2] == 0) // 192.0.0.0/24
                || (o[0] == 198 && (o[1] & 0xFE) == 18) // 198.18.0.0/15
                || o[0] >= 240)
        }
        IpAddr::V6(v) => {
            if let Some(v4) = v.to_ipv4_mapped() {
                return is_public(IpAddr::V4(v4));
            }
            let s = v.segments();
            !(v.is_loopback()
                || v.is_unspecified()
                || v.is_multicast()
                || (s[0] & 0xFE00) == 0xFC00 // unique local fc00::/7
                || (s[0] & 0xFFC0) == 0xFE80 // link local fe80::/10
                || (s[0] == 0x2001 && s[1] == 0x0DB8)) // documentation
        }
    }
}

/// `(title, readable text)` of an HTML document: scripts, styles and other non-content elements
/// dropped, block elements on their own lines, entities decoded, whitespace collapsed.
pub fn html_to_text(html: &str) -> (String, String) {
    const SKIP: [&str; 8] = ["script", "style", "noscript", "svg", "template", "iframe", "head", "nav"];
    const BLOCK: [&str; 22] = [
        "p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "header", "footer", "h1", "h2",
        "h3", "h4", "h5", "h6", "blockquote", "pre", "hr", "main",
    ];
    let lower = html.to_ascii_lowercase();
    let title = lower
        .find("<title")
        .and_then(|i| lower[i..].find('>').map(|j| i + j + 1))
        .and_then(|start| lower[start..].find("</title").map(|end| decode_entities(&html[start..start + end])))
        .map(|t| t.split_whitespace().collect::<Vec<_>>().join(" "))
        .unwrap_or_default();
    let mut out = String::with_capacity(html.len() / 3);
    let mut i = 0usize;
    let b = html.as_bytes();
    while i < b.len() {
        if b[i] == b'<' {
            if lower[i..].starts_with("<!--") {
                i = lower[i..].find("-->").map_or(b.len(), |j| i + j + 3);
                continue;
            }
            let end = match lower[i..].find('>') {
                Some(j) => i + j,
                None => break,
            };
            let tag = &lower[i + 1..end];
            let closing = tag.starts_with('/');
            let name: String = tag.trim_start_matches('/').chars().take_while(|c| c.is_ascii_alphanumeric()).collect();
            if !closing && SKIP.contains(&name.as_str()) && !tag.ends_with('/') {
                let close = format!("</{name}");
                i = lower[end..].find(&close).map_or(b.len(), |j| {
                    let k = end + j;
                    lower[k..].find('>').map_or(b.len(), |m| k + m + 1)
                });
                continue;
            }
            if BLOCK.contains(&name.as_str()) || name == "td" || name == "th" {
                out.push(if name == "td" || name == "th" { ' ' } else { '\n' });
            }
            i = end + 1;
        } else {
            let next = lower[i..].find('<').map_or(b.len(), |j| i + j);
            out.push_str(&decode_entities(&html[i..next]));
            i = next;
        }
    }
    // collapse spaces inside lines, drop blank lines
    let lines: Vec<String> = out
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect();
    (title, lines.join("\n"))
}

fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let Some(end) = rest.char_indices().take(12).find(|&(_, c)| c == ';').map(|(k, _)| k) else {
            out.push('&');
            rest = &rest[1..];
            continue;
        };
        let ent = &rest[1..end];
        let ch = match ent {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" | "#39" => Some('\''),
            "nbsp" => Some(' '),
            "mdash" => Some('—'),
            "ndash" => Some('–'),
            "hellip" => Some('…'),
            _ if ent.starts_with("#x") || ent.starts_with("#X") => u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32),
            _ if ent.starts_with('#') => ent[1..].parse::<u32>().ok().and_then(char::from_u32),
            _ => None,
        };
        match ch {
            Some(c) => {
                out.push(c);
                rest = &rest[end + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn download_needs_allowlist_for_private_hosts() {
        let app = axum::Router::new().route(
            "/f/doc.pdf",
            axum::routing::get(|| async { ([(reqwest::header::CONTENT_TYPE, "application/pdf")], "%PDF-1.4 hi") }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let url = format!("http://localhost:{port}/f/doc.pdf");
        let err = download(&url, 1 << 20, &[]).await.err().expect("private host refused");
        assert!(err.message().contains("non-public"), "{}", err.message());
        let d = download(&url, 1 << 20, &["localhost".into()]).await.unwrap_or_else(|e| panic!("{}", e.message()));
        assert_eq!(d.bytes, b"%PDF-1.4 hi");
        assert_eq!(d.content_type, "application/pdf");
        let big = download(&url, 4, &["localhost".into()]).await.err().expect("size limit");
        assert!(big.message().contains("larger"), "{}", big.message());
    }

    #[test]
    fn html_to_text_keeps_content_only() {
        let html = r#"<html><head><title>Hello &amp; World</title><style>p{x}</style></head>
            <body><nav>menu</nav><script>alert(1)</script><h1>Head</h1><p>One&nbsp;two <b>three</b></p>
            <!-- note --><ul><li>a</li><li>b &#x41;&#66;</li></ul><table><tr><td>c1</td><td>c2</td></tr></table></body></html>"#;
        let (title, text) = html_to_text(html);
        assert_eq!(title, "Hello & World");
        assert_eq!(text, "Head\nOne two three\na\nb AB\nc1 c2");
    }

    #[test]
    fn only_public_addresses_pass() {
        for ip in ["127.0.0.1", "10.1.2.3", "192.168.220.200", "172.16.0.1", "169.254.1.1", "100.64.0.1", "0.0.0.0", "::1", "fd00::1", "fe80::1", "::ffff:127.0.0.1"] {
            assert!(!is_public(ip.parse().unwrap()), "{ip}");
        }
        for ip in ["93.184.216.34", "1.1.1.1", "2606:4700::1111"] {
            assert!(is_public(ip.parse().unwrap()), "{ip}");
        }
    }

    #[test]
    fn provider_answers_parse() {
        let sx = json!({ "results": [{ "title": "A", "url": "https://a.example", "content": "about <b>a</b>" }, { "title": "no url" }] });
        assert_eq!(
            parse_results(&Provider::Searxng("x".into()), &sx),
            vec![SearchResult { title: "A".into(), url: "https://a.example".into(), snippet: "about a".into() }]
        );
        let br = json!({ "web": { "results": [{ "title": "B &amp; C", "url": "https://b.example", "description": "<strong>b</strong> text" }] } });
        let r = parse_results(&Provider::Brave("k".into()), &br);
        assert_eq!((r[0].title.as_str(), r[0].snippet.as_str()), ("B & C", "b text"));
        let tv = json!({ "results": [{ "title": "T", "url": "https://t.example", "content": "tavily" }] });
        assert_eq!(parse_results(&Provider::Tavily("k".into()), &tv)[0].snippet, "tavily");
    }
}
