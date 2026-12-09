//! Zero-latency usage observer for OpenAI and Anthropic inference responses.
//!
//! Wraps streaming (`text/event-stream`) and non-streaming (`application/json`) responses passing
//! through studio middleware, extracts `input_tokens`, `cached_tokens`, `output_tokens`, `model`,
//! `ttft_ms`, and `duration_ms`, and persists one `usage_events` row per request scoped to the
//! caller's tenant/account.

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::body::{Body, BodyDataStream, Bytes};
use axum::http::{header, Method};
use axum::response::Response;
use futures::Stream;
use serde_json::Value;

use crate::db::{Db, UsageEventInput};

const MAX_JSON_INSPECT_BYTES: usize = 16 << 20;
const MAX_LINE_BUF_BYTES: usize = 1 << 20;

pub fn is_inference_request(method: &Method, path: &str) -> bool {
    *method == Method::POST
        && matches!(path, "/v1/chat/completions" | "/v1/messages" | "/v1/completions")
}

pub struct UsageCtx {
    pub db: Arc<Db>,
    pub tenant: String,
    pub username: String,
    pub via: String,
    pub key_name: String,
    pub endpoint: String,
    pub started: Instant,
    pub status: i64,
}

#[derive(Default)]
struct UsageAcc {
    model: String,
    input_tokens: i64,
    cached_tokens: i64,
    output_tokens: i64,
    ttft_ms: Option<i64>,
    line_buf: Vec<u8>,
}

impl UsageAcc {
    fn ingest_json_value(&mut self, v: &Value, elapsed_ms: Option<i64>) {
        if self.model.is_empty() {
            if let Some(m) = v
                .get("model")
                .and_then(Value::as_str)
                .or_else(|| v.get("message").and_then(|m| m.get("model")).and_then(Value::as_str))
            {
                if !m.is_empty() {
                    self.model = m.to_string();
                }
            }
        }

        // Track TTFT on first streamed token delta
        if self.ttft_ms.is_none() {
            if let Some(ms) = elapsed_ms {
                let has_openai_delta = v
                    .get("choices")
                    .and_then(Value::as_array)
                    .and_then(|a| a.first())
                    .is_some_and(|c| {
                        let d = c.get("delta");
                        d.and_then(|x| x.get("content")).and_then(Value::as_str).is_some_and(|s| !s.is_empty())
                            || d.and_then(|x| x.get("reasoning_content")).and_then(Value::as_str).is_some_and(|s| !s.is_empty())
                            || d.and_then(|x| x.get("tool_calls")).and_then(Value::as_array).is_some_and(|a| !a.is_empty())
                            || c.get("text").and_then(Value::as_str).is_some_and(|s| !s.is_empty())
                    });
                let has_anthropic_delta = v.get("type").and_then(Value::as_str) == Some("content_block_delta")
                    && v.get("delta").is_some_and(|d| {
                        d.get("text").and_then(Value::as_str).is_some_and(|s| !s.is_empty())
                            || d.get("thinking").and_then(Value::as_str).is_some_and(|s| !s.is_empty())
                            || d.get("partial_json").and_then(Value::as_str).is_some_and(|s| !s.is_empty())
                    });
                if has_openai_delta || has_anthropic_delta {
                    self.ttft_ms = Some(ms);
                }
            }
        }

        // OpenAI / Anthropic top-level `usage`
        if let Some(u) = v.get("usage").and_then(Value::as_object) {
            self.ingest_usage_obj(u);
        }
        // Anthropic `message_start` nests usage under `message.usage`
        if let Some(u) = v.get("message").and_then(|m| m.get("usage")).and_then(Value::as_object) {
            self.ingest_usage_obj(u);
        }
    }

    fn ingest_usage_obj(&mut self, u: &serde_json::Map<String, Value>) {
        if let Some(p) = u.get("prompt_tokens").and_then(Value::as_i64) {
            self.input_tokens = self.input_tokens.max(p);
        }
        if let Some(i) = u.get("input_tokens").and_then(Value::as_i64) {
            self.input_tokens = self.input_tokens.max(i);
        }
        if let Some(c) = u.get("completion_tokens").and_then(Value::as_i64) {
            self.output_tokens = self.output_tokens.max(c);
        }
        if let Some(o) = u.get("output_tokens").and_then(Value::as_i64) {
            self.output_tokens = self.output_tokens.max(o);
        }
        if let Some(cac) = u
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(Value::as_i64)
        {
            self.cached_tokens = self.cached_tokens.max(cac);
        }
        if let Some(cac) = u.get("cache_read_input_tokens").and_then(Value::as_i64) {
            self.cached_tokens = self.cached_tokens.max(cac);
            if self.input_tokens < cac {
                self.input_tokens = cac;
            }
        }
    }

    fn feed_sse_chunk(&mut self, chunk: &[u8], elapsed_ms: i64) {
        if self.line_buf.len() + chunk.len() > MAX_LINE_BUF_BYTES {
            self.line_buf.clear();
            return;
        }
        self.line_buf.extend_from_slice(chunk);
        while let Some(pos) = self.line_buf.iter().position(|&b| b == b'\n') {
            let line = self.line_buf.drain(..=pos).collect::<Vec<u8>>();
            self.process_sse_line(&line, elapsed_ms);
        }
    }

    fn finish_sse(&mut self, elapsed_ms: i64) {
        if !self.line_buf.is_empty() {
            let line = std::mem::take(&mut self.line_buf);
            self.process_sse_line(&line, elapsed_ms);
        }
    }

    fn process_sse_line(&mut self, raw: &[u8], elapsed_ms: i64) {
        let Ok(s) = std::str::from_utf8(raw) else { return };
        let trimmed = s.trim();
        let Some(data) = trimmed.strip_prefix("data:") else { return };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            return;
        }
        if let Ok(v) = serde_json::from_str::<Value>(data) {
            self.ingest_json_value(&v, Some(elapsed_ms));
        }
    }

    fn feed_json(&mut self, body: &[u8]) {
        if let Ok(v) = serde_json::from_slice::<Value>(body) {
            self.ingest_json_value(&v, None);
        }
    }

    fn flush(mut self, ctx: &UsageCtx) {
        let dur = ctx.started.elapsed().as_millis() as i64;
        self.finish_sse(dur);
        // Only record events that carried usage or errored on an inference endpoint.
        if self.input_tokens == 0 && self.output_tokens == 0 && ctx.status < 400 {
            return;
        }
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
        let ev = UsageEventInput {
            ts,
            tenant: ctx.tenant.clone(),
            username: ctx.username.clone(),
            via: ctx.via.clone(),
            key_name: ctx.key_name.clone(),
            endpoint: ctx.endpoint.clone(),
            model: self.model,
            input_tokens: self.input_tokens,
            cached_tokens: self.cached_tokens,
            output_tokens: self.output_tokens,
            duration_ms: dur,
            ttft_ms: self.ttft_ms.unwrap_or(0),
            status: ctx.status,
        };
        let db = ctx.db.clone();
        tokio::task::spawn_blocking(move || {
            if let Err(e) = db.usage_record(&ev) {
                tracing::warn!("studio: failed to record usage: {e:#}");
            }
        });
    }
}

struct UsageStream {
    inner: BodyDataStream,
    ctx: UsageCtx,
    acc: Option<UsageAcc>,
}

impl Stream for UsageStream {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match Pin::new(&mut this.inner).poll_next(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Some(Ok(chunk))) => {
                if let Some(acc) = this.acc.as_mut() {
                    let ms = this.ctx.started.elapsed().as_millis() as i64;
                    acc.feed_sse_chunk(&chunk, ms);
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(e))) => {
                if let Some(acc) = this.acc.take() {
                    acc.flush(&this.ctx);
                }
                Poll::Ready(Some(Err(e)))
            }
            Poll::Ready(None) => {
                if let Some(acc) = this.acc.take() {
                    acc.flush(&this.ctx);
                }
                Poll::Ready(None)
            }
        }
    }
}

impl Drop for UsageStream {
    fn drop(&mut self) {
        if let Some(acc) = self.acc.take() {
            acc.flush(&self.ctx);
        }
    }
}

/// Inspects an inference response (SSE stream or JSON) to record per-account token usage without
/// delaying streamed chunks or mutating the response body.
pub async fn observe_response(ctx: UsageCtx, res: Response) -> Response {
    let ct = res
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ct.contains("text/event-stream") {
        let (parts, body) = res.into_parts();
        let stream = UsageStream { inner: body.into_data_stream(), ctx, acc: Some(UsageAcc::default()) };
        return Response::from_parts(parts, Body::from_stream(stream));
    }

    if ct.contains("application/json") {
        let (parts, body) = res.into_parts();
        match axum::body::to_bytes(body, MAX_JSON_INSPECT_BYTES).await {
            Ok(bytes) => {
                let mut acc = UsageAcc::default();
                acc.feed_json(&bytes);
                acc.flush(&ctx);
                return Response::from_parts(parts, Body::from(bytes));
            }
            Err(_) => {
                return Response::from_parts(parts, Body::empty());
            }
        }
    }

    res
}
