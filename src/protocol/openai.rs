use std::convert::Infallible;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use crate::auth::{authorize, extract_priority, resolve_tenant_id};
use crate::ir::tokens::{auto_prune_old_tool_results, check_context_window};
use crate::ir::{
    parse_data_image_url, CanonicalMessage, CanonicalRequest, CanonicalStreamEvent, ContentPart,
    ReasoningEffort, ResponseFormat, Role, SamplingParams, SystemBlock, ToolChoice, ToolDefinition,
};
use crate::presets::{builtin_presets, find_preset};
use crate::AppState;

#[derive(Debug, Deserialize)]
pub struct OpenAiChatRequest {
    #[serde(default)]
    pub model: String,
    pub messages: Vec<Value>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub presence_penalty: Option<f64>,
    #[serde(default)]
    pub frequency_penalty: Option<f64>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stop: Option<Value>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub response_format: Option<Value>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub think: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    #[serde(default)]
    pub verbose: bool,
}

fn openai_error(status: StatusCode, err_type: &str, code: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": err_type,
                "code": code,
            }
        })),
    )
        .into_response()
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn parse_openai_to_canonical(
    req: OpenAiChatRequest,
    default_model: &str,
    default_non_thinking: bool,
    priority: crate::ir::PriorityLane,
) -> Result<CanonicalRequest, String> {
    let mut system = Vec::new();
    let mut messages = Vec::new();

    for raw in req.messages {
        let role_str = raw
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user");

        match role_str {
            "system" | "developer" => {
                let text = extract_text_content(raw.get("content"));
                if !text.is_empty() {
                    system.push(SystemBlock {
                        text,
                        cacheable: true,
                    });
                }
            }
            "user" => {
                let parts = parse_openai_content_parts(raw.get("content"))?;
                messages.push(CanonicalMessage {
                    role: Role::User,
                    parts,
                });
            }
            "assistant" => {
                let mut parts = Vec::new();
                let text = extract_text_content(raw.get("content"));
                if !text.is_empty() {
                    parts.push(ContentPart::Text { text });
                }
                if let Some(tcs) = raw.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        let id = tc
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("call_1")
                            .to_string();
                        let func = tc.get("function").unwrap_or(&Value::Null);
                        let name = func
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        let args_str = func
                            .get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("{}");
                        let arguments = serde_json::from_str::<Value>(args_str)
                            .unwrap_or_else(|_| json!({ "raw": args_str }));
                        parts.push(ContentPart::ToolUse {
                            id,
                            name,
                            arguments,
                        });
                    }
                }
                messages.push(CanonicalMessage {
                    role: Role::Assistant,
                    parts,
                });
            }
            "tool" => {
                let tool_call_id = raw
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let parsed = parse_openai_content_parts(raw.get("content"))?;
                let mut texts = Vec::new();
                let mut images = Vec::new();
                for p in parsed {
                    match p {
                        ContentPart::Text { text } => texts.push(text),
                        img @ ContentPart::Image { .. } => images.push(img),
                        _ => {}
                    }
                }
                let mut parts = vec![ContentPart::ToolResult {
                    tool_call_id,
                    content: texts.join("\n"),
                    is_error: false,
                }];
                parts.extend(images);
                messages.push(CanonicalMessage {
                    role: Role::Tool,
                    parts,
                });
            }
            other => {
                return Err(format!("Role OpenAI tidak didukung: {other}"));
            }
        }
    }

    let mut tools = Vec::new();
    if let Some(raw_tools) = req.tools {
        for t in raw_tools {
            let func = t.get("function").unwrap_or(&t);
            let name = func
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| "Tool OpenAI wajib memiliki function.name".to_string())?
                .to_string();
            let description = func
                .get("description")
                .and_then(Value::as_str)
                .map(|s| s.to_string());
            let input_schema = func
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
            tools.push(ToolDefinition {
                name,
                description,
                input_schema,
            });
        }
    }

    let tool_choice = req.tool_choice.and_then(|tc| match tc {
        Value::String(s) => match s.as_str() {
            "auto" => Some(ToolChoice::Auto),
            "none" => Some(ToolChoice::None),
            "required" => Some(ToolChoice::Required),
            _ => None,
        },
        Value::Object(map) => map
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .map(|n| ToolChoice::Named {
                name: n.to_string(),
            }),
        _ => None,
    });

    let response_format = match req.response_format {
        None => ResponseFormat::Text,
        Some(rf) => match rf.get("type").and_then(Value::as_str) {
            Some("json_object") => ResponseFormat::JsonObject,
            Some("json_schema") => {
                let js = rf.get("json_schema").unwrap_or(&Value::Null);
                let name = js
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("response")
                    .to_string();
                let schema = js
                    .get("schema")
                    .cloned()
                    .unwrap_or_else(|| json!({ "type": "object" }));
                let strict = js.get("strict").and_then(Value::as_bool).unwrap_or(true);
                ResponseFormat::JsonSchema {
                    name,
                    schema,
                    strict,
                }
            }
            _ => ResponseFormat::Text,
        },
    };

    let stop = match req.stop {
        Some(Value::String(s)) => vec![s],
        Some(Value::Array(arr)) => arr
            .into_iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    };

    let requested_model = if req.model.trim().is_empty() {
        default_model.to_string()
    } else {
        req.model.trim().to_string()
    };

    let preset = find_preset(&requested_model);
    let temperature = req
        .temperature
        .or_else(|| preset.as_ref().map(|p| p.default_temperature));
    // `reasoning_effort` (OpenAI, Zed) or `chat_template_kwargs.reasoning_effort` (llama.cpp
    // style): `none` turns thinking off, a level turns it on at that depth. Unknown values are
    // ignored.
    let effort = req
        .reasoning_effort
        .as_deref()
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|kw| kw.get("reasoning_effort").and_then(Value::as_str))
        })
        .and_then(ReasoningEffort::parse);
    let explicit_enable_thinking = req
        .enable_thinking
        .or(req.think)
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|kw| kw.get("enable_thinking").and_then(Value::as_bool))
        })
        .or_else(|| effort.map(|level| level.is_some()));
    let non_thinking = match explicit_enable_thinking {
        Some(enabled) => !enabled,
        None => {
            default_non_thinking
                || preset.as_ref().map(|p| p.non_thinking).unwrap_or(false)
                || !matches!(response_format, ResponseFormat::Text)
        }
    };

    let prefix_hash = CanonicalRequest::compute_prefix_hash(&system, &tools);

    Ok(CanonicalRequest {
        request_id: format!("chatcmpl-{}", Uuid::new_v4().simple()),
        model: requested_model,
        system,
        messages,
        tools,
        tool_choice,
        response_format,
        sampling: SamplingParams {
            temperature,
            top_p: req.top_p,
            max_tokens: req.max_completion_tokens.or(req.max_tokens),
            stop,
            non_thinking,
            reasoning_effort: if non_thinking { None } else { effort.flatten() },
            top_k: req.top_k,
            presence_penalty: req.presence_penalty,
            frequency_penalty: req.frequency_penalty,
        },
        stream: req.stream,
        priority,
        prefix_hash,
        tenant_id: "default".to_string(),
        assigned_slot: None,
    })
}

fn extract_text_content(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn parse_openai_content_parts(val: Option<&Value>) -> Result<Vec<ContentPart>, String> {
    match val {
        Some(Value::String(s)) => Ok(vec![ContentPart::Text { text: s.clone() }]),
        Some(Value::Array(arr)) => {
            let mut parts = Vec::new();
            for item in arr {
                match item.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        let text = item
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        parts.push(ContentPart::Text { text });
                    }
                    Some("image_url") => {
                        let url = item
                            .get("image_url")
                            .and_then(|iu| iu.get("url").and_then(Value::as_str).or_else(|| iu.as_str()))
                            .ok_or_else(|| "image_url wajib memiliki field url".to_string())?;
                        let (mime_type, base64) = parse_data_image_url(url)?;
                        parts.push(ContentPart::Image { mime_type, base64 });
                    }
                    _ => {}
                }
            }
            Ok(parts)
        }
        _ => Ok(Vec::new()),
    }
}

pub async fn list_models(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if !authorize(&headers, &state.config.server.api_keys) {
        return openai_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "invalid_api_key",
            "API key tidak valid atau tidak diberikan",
        );
    }

    let created = unix_ts();
    let mut data = vec![json!({
        "id": state.config.backend.model,
        "object": "model",
        "created": created,
        "owned_by": "cmod-inference",
        "context_length": state.config.backend.max_model_len,
    })];

    for p in builtin_presets() {
        if p.id != state.config.backend.model {
            data.push(json!({
                "id": p.id,
                "object": "model",
                "created": created,
                "owned_by": "cmod-inference-preset",
                "context_length": state.config.backend.max_model_len,
                "multimodal": p.multimodal,
            }));
        }
    }

    Json(json!({
        "object": "list",
        "data": data,
    }))
    .into_response()
}

pub async fn get_model(
    State(state): State<AppState>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !authorize(&headers, &state.config.server.api_keys) {
        return openai_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "invalid_api_key",
            "API key tidak valid atau tidak diberikan",
        );
    }
    Json(json!({
        "id": id,
        "object": "model",
        "created": unix_ts(),
        "owned_by": "cmod-inference",
        "context_length": state.config.backend.max_model_len,
    }))
    .into_response()
}

pub async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<OpenAiChatRequest>,
) -> Response {
    if !authorize(&headers, &state.config.server.api_keys) {
        return openai_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "invalid_api_key",
            "API key tidak valid atau tidak diberikan",
        );
    }

    let verbose = body.verbose
        || headers
            .get("x-cmod-verbose")
            .and_then(|v| v.to_str().ok())
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
    let priority = extract_priority(&headers);
    let mut canonical = match parse_openai_to_canonical(
        body,
        state.backend.default_model(),
        state.config.backend.default_non_thinking,
        priority,
    ) {
        Ok(req) => req,
        Err(msg) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_request",
                msg,
            );
        }
    };
    canonical.tenant_id = resolve_tenant_id(&headers, &state.config.server.api_keys);

    let pruned = auto_prune_old_tool_results(&mut canonical, state.config.backend.max_model_len);
    if pruned > 0 {
        tracing::info!(
            pruned_tool_results = pruned,
            max_model_len = state.config.backend.max_model_len,
            "Auto-pruned old tool_result blocks to fit context window"
        );
    }

    if let Err(msg) = check_context_window(&mut canonical, state.config.backend.max_model_len) {
        tracing::warn!(%msg, "request ditolak: context penuh");
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "context_length_exceeded",
            msg,
        );
    }

    let (permit, assigned_slot) = match state
        .scheduler
        .acquire_with_slot(canonical.priority, &canonical.prefix_hash)
        .await
    {
        Ok(pair) => pair,
        Err(msg) => {
            return openai_error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "queue_full",
                msg,
            );
        }
    };
    canonical.assigned_slot = Some(assigned_slot);
    let record_proto_telemetry = !state.backend.reports_native_telemetry();
    let proto_slot = assigned_slot as usize;
    let proto_lane = match canonical.priority {
        crate::ir::PriorityLane::Interactive => "interactive",
        crate::ir::PriorityLane::Batch => "batch",
    };
    let proto_prefix = canonical.prefix_hash.clone();
    let proto_req_id = canonical.request_id.clone();
    let proto_model = canonical.model.clone();
    let proto_started = std::time::Instant::now();
    if record_proto_telemetry {
        state.telemetry.mark_slot_reading(
            proto_slot,
            &proto_req_id,
            &proto_model,
            proto_lane,
            0,
            0,
        );
    }

    if canonical.stream {
        let model_name = canonical.model.clone();
        let req_id = canonical.request_id.clone();
        // Repair tool-call args the native parser typed as numbers where the schema wants strings.
        let mut arg_fix = crate::ir::tool_args::ToolArgCoercer::new(&canonical.tools);
        let stream = match state.backend.chat_stream(canonical).await {
            Ok(s) => Box::pin(s.map(move |r| r.map(|ev| arg_fix.fix_event(ev)))) as crate::backend::EventStream,
            Err(err) => {
                if record_proto_telemetry {
                    state.telemetry.record_request(crate::telemetry::make_request_record(
                        proto_req_id,
                        "error",
                        proto_slot,
                        proto_lane,
                        proto_model,
                        0,
                        0,
                        0,
                        0,
                        0.0,
                        proto_started.elapsed().as_millis() as u64,
                        "error",
                    ));
                    state.telemetry.mark_slot_idle(proto_slot, 0, Some(&proto_prefix));
                }
                return openai_error(
                    StatusCode::BAD_GATEWAY,
                    "backend_error",
                    "upstream_error",
                    err.to_string(),
                );
            }
        };

        let created = unix_ts();
        let telemetry = state.telemetry.clone();
        let sse_stream = async_stream::stream! {
            let _permit = permit;
            let mut stream = stream;
            let mut cur_id = req_id;
            let mut cur_model = model_name;
            let mut sent_role = false;
            let mut proto_usage = crate::ir::UsageStats::default();
            let mut first_tok_ms: Option<u64> = None;
            let mut first_tok_at: Option<std::time::Instant> = None;
            let mut delta_chunks: u64 = 0;

            while let Some(item) = stream.next().await {
                match item {
                    Ok(CanonicalStreamEvent::Start { id, model }) => {
                        cur_id = id;
                        cur_model = model;
                        if !sent_role {
                            sent_role = true;
                            let payload = json!({
                                "id": cur_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": cur_model,
                                "choices": [{
                                    "index": 0,
                                    "delta": { "role": "assistant" },
                                    "finish_reason": Value::Null
                                }]
                            });
                            yield Ok::<Event, Infallible>(Event::default().data(payload.to_string()));
                        }
                    }
                    Ok(CanonicalStreamEvent::ThinkingDelta(think)) => {
                        if record_proto_telemetry {
                            if first_tok_ms.is_none() {
                                first_tok_ms = Some(proto_started.elapsed().as_millis() as u64);
                                first_tok_at = Some(std::time::Instant::now());
                            }
                            delta_chunks += 1;
                            let secs = first_tok_at.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.001).max(0.001);
                            telemetry.update_slot_generating(proto_slot, delta_chunks, delta_chunks as f64 / secs, delta_chunks);
                        }
                        let payload = json!({
                            "id": cur_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": cur_model,
                            "choices": [{
                                "index": 0,
                                "delta": { "reasoning_content": think },
                                "finish_reason": Value::Null
                            }]
                        });
                        yield Ok::<Event, Infallible>(Event::default().data(payload.to_string()));
                    }
                    Ok(CanonicalStreamEvent::TextDelta(text)) => {
                        if record_proto_telemetry {
                            if first_tok_ms.is_none() {
                                first_tok_ms = Some(proto_started.elapsed().as_millis() as u64);
                                first_tok_at = Some(std::time::Instant::now());
                            }
                            delta_chunks += 1;
                            let secs = first_tok_at.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.001).max(0.001);
                            telemetry.update_slot_generating(proto_slot, delta_chunks, delta_chunks as f64 / secs, delta_chunks);
                        }
                        let payload = json!({
                            "id": cur_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": cur_model,
                            "choices": [{
                                "index": 0,
                                "delta": { "content": text },
                                "finish_reason": Value::Null
                            }]
                        });
                        yield Ok::<Event, Infallible>(Event::default().data(payload.to_string()));
                    }
                    Ok(CanonicalStreamEvent::ToolCallStart { index, id, name }) => {
                        let payload = json!({
                            "id": cur_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": cur_model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": index,
                                        "id": id,
                                        "type": "function",
                                        "function": { "name": name, "arguments": "" }
                                    }]
                                },
                                "finish_reason": Value::Null
                            }]
                        });
                        yield Ok::<Event, Infallible>(Event::default().data(payload.to_string()));
                    }
                    Ok(CanonicalStreamEvent::ToolCallDelta { index, arguments_delta }) => {
                        let payload = json!({
                            "id": cur_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": cur_model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": index,
                                        "function": { "arguments": arguments_delta }
                                    }]
                                },
                                "finish_reason": Value::Null
                            }]
                        });
                        yield Ok::<Event, Infallible>(Event::default().data(payload.to_string()));
                    }
                    Ok(CanonicalStreamEvent::Usage(u)) => {
                        proto_usage = u.clone();
                        let payload = json!({
                            "id": cur_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": cur_model,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": u.input_tokens,
                                "completion_tokens": u.output_tokens,
                                "total_tokens": u.input_tokens + u.output_tokens,
                                "prompt_tokens_details": {
                                    "cached_tokens": u.cached_input_tokens
                                }
                            }
                        });
                        yield Ok::<Event, Infallible>(Event::default().data(payload.to_string()));
                    }
                    Ok(CanonicalStreamEvent::Done { stop_reason }) => {
                        if record_proto_telemetry {
                            let dur = proto_started.elapsed().as_millis() as u64;
                            let out_tok = proto_usage.output_tokens.max(delta_chunks);
                            let prefill_ms = first_tok_ms.unwrap_or(dur);
                            let dec_secs = first_tok_at.map(|t| t.elapsed().as_secs_f64()).unwrap_or(dur as f64 / 1000.0).max(0.001);
                            let tps = if out_tok > 0 { out_tok as f64 / dec_secs } else { 0.0 };
                            telemetry.record_request(crate::telemetry::make_request_record(
                                cur_id.clone(),
                                "done",
                                proto_slot,
                                proto_lane,
                                cur_model.clone(),
                                proto_usage.input_tokens,
                                proto_usage.cached_input_tokens,
                                out_tok,
                                prefill_ms,
                                tps,
                                dur,
                                stop_reason.as_openai_str(),
                            ));
                            telemetry.mark_slot_idle(proto_slot, proto_usage.input_tokens + out_tok, Some(&proto_prefix));
                        }
                        let payload = json!({
                            "id": cur_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": cur_model,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": stop_reason.as_openai_str()
                            }]
                        });
                        yield Ok::<Event, Infallible>(Event::default().data(payload.to_string()));
                        yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
                    }
                    Err(err) => {
                        if record_proto_telemetry {
                            telemetry.record_request(crate::telemetry::make_request_record(
                                cur_id.clone(),
                                "error",
                                proto_slot,
                                proto_lane,
                                cur_model.clone(),
                                proto_usage.input_tokens,
                                proto_usage.cached_input_tokens,
                                delta_chunks,
                                first_tok_ms.unwrap_or(0),
                                0.0,
                                proto_started.elapsed().as_millis() as u64,
                                "error",
                            ));
                            telemetry.mark_slot_idle(proto_slot, 0, Some(&proto_prefix));
                        }
                        let payload = json!({ "error": { "message": err.to_string(), "type": "stream_error" } });
                        yield Ok::<Event, Infallible>(Event::default().data(payload.to_string()));
                        yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
                        break;
                    }
                }
            }
        };

        Sse::new(sse_stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let _permit = permit;
        let started_at = proto_started;
        let thinking_enabled = !canonical.sampling.non_thinking;
        let assigned_slot = canonical.assigned_slot;
        let prefix_hash = canonical.prefix_hash.clone();
        let arg_fix = crate::ir::tool_args::ToolArgCoercer::new(&canonical.tools);
        match state.backend.chat_complete(canonical).await {
            Ok(mut resp) => {
                resp.tool_calls.iter_mut().for_each(|tc| arg_fix.fix_call(tc));
                let elapsed_ms = started_at.elapsed().as_millis() as u64;
                if record_proto_telemetry {
                    let tps = if elapsed_ms > 0 {
                        (resp.usage.output_tokens as f64) / (elapsed_ms as f64 / 1000.0)
                    } else {
                        0.0
                    };
                    state.telemetry.record_request(crate::telemetry::make_request_record(
                        resp.id.clone(),
                        "done",
                        proto_slot,
                        proto_lane,
                        resp.model.clone(),
                        resp.usage.input_tokens,
                        resp.usage.cached_input_tokens,
                        resp.usage.output_tokens,
                        0,
                        tps,
                        elapsed_ms,
                        resp.stop_reason.as_openai_str(),
                    ));
                    state.telemetry.mark_slot_idle(
                        proto_slot,
                        resp.usage.input_tokens + resp.usage.output_tokens,
                        Some(&prefix_hash),
                    );
                }
                let mut msg = serde_json::Map::new();
                msg.insert("role".to_string(), json!("assistant"));
                if resp.text.is_empty() && !resp.tool_calls.is_empty() {
                    msg.insert("content".to_string(), Value::Null);
                } else {
                    msg.insert("content".to_string(), json!(resp.text));
                }
                if let Some(thinking) = resp.thinking {
                    msg.insert("reasoning_content".to_string(), json!(thinking));
                }
                if !resp.tool_calls.is_empty() {
                    let tcs: Vec<Value> = resp
                        .tool_calls
                        .iter()
                        .map(|tc| {
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_string()),
                                }
                            })
                        })
                        .collect();
                    msg.insert("tool_calls".to_string(), Value::Array(tcs));
                }

                let mut body = json!({
                    "id": resp.id,
                    "object": "chat.completion",
                    "created": unix_ts(),
                    "model": resp.model,
                    "choices": [{
                        "index": 0,
                        "message": Value::Object(msg),
                        "finish_reason": resp.stop_reason.as_openai_str(),
                    }],
                    "usage": {
                        "prompt_tokens": resp.usage.input_tokens,
                        "completion_tokens": resp.usage.output_tokens,
                        "total_tokens": resp.usage.input_tokens + resp.usage.output_tokens,
                        "prompt_tokens_details": {
                            "cached_tokens": resp.usage.cached_input_tokens,
                        }
                    }
                });
                if verbose {
                    let tps = if elapsed_ms > 0 {
                        (resp.usage.output_tokens as f64) / (elapsed_ms as f64 / 1000.0)
                    } else {
                        0.0
                    };
                    body["cmod_verbose"] = json!({
                        "backend": state.backend.kind_name(),
                        "elapsed_ms": elapsed_ms,
                        "tokens_per_sec": (tps * 10.0).round() / 10.0,
                        "thinking_enabled": thinking_enabled,
                        "assigned_slot": assigned_slot,
                        "prefix_hash": prefix_hash,
                        "cached_tokens": resp.usage.cached_input_tokens,
                    });
                }

                Json(body).into_response()
            }
            Err(err) => {
                if record_proto_telemetry {
                    state.telemetry.record_request(crate::telemetry::make_request_record(
                        proto_req_id,
                        "error",
                        proto_slot,
                        proto_lane,
                        proto_model,
                        0,
                        0,
                        0,
                        0,
                        0.0,
                        started_at.elapsed().as_millis() as u64,
                        "error",
                    ));
                    state.telemetry.mark_slot_idle(proto_slot, 0, Some(&prefix_hash));
                }
                openai_error(
                    StatusCode::BAD_GATEWAY,
                    "backend_error",
                    "upstream_error",
                    err.to_string(),
                )
            }
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct OpenAiEmbeddingsRequest {
    #[serde(default)]
    pub model: String,
    pub input: Value,
}

pub async fn embeddings(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<OpenAiEmbeddingsRequest>,
) -> Response {
    if !authorize(&headers, &state.config.server.api_keys) {
        return openai_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "invalid_api_key",
            "API key tidak valid atau tidak diberikan",
        );
    }

    let inputs: Vec<String> = match body.input {
        Value::String(s) => vec![s],
        Value::Array(arr) => arr
            .into_iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    };
    if inputs.is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_input",
            "Field 'input' wajib berupa string atau array of string yang tidak kosong",
        );
    }

    let priority = extract_priority(&headers);
    let _permit = match state.scheduler.acquire(priority).await {
        Ok(p) => p,
        Err(msg) => {
            return openai_error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "queue_full",
                msg,
            );
        }
    };

    match state.backend.embeddings(body.model, inputs).await {
        Ok(resp) => {
            let data: Vec<Value> = resp
                .embeddings
                .into_iter()
                .enumerate()
                .map(|(index, embedding)| {
                    json!({
                        "object": "embedding",
                        "index": index,
                        "embedding": embedding,
                    })
                })
                .collect();
            Json(json!({
                "object": "list",
                "data": data,
                "model": resp.model,
                "usage": {
                    "prompt_tokens": resp.prompt_tokens,
                    "total_tokens": resp.prompt_tokens,
                }
            }))
            .into_response()
        }
        Err(err) => openai_error(
            StatusCode::BAD_GATEWAY,
            "backend_error",
            "embeddings_error",
            err.to_string(),
        ),
    }
}

#[cfg(test)]
mod effort_tests {
    use super::*;

    fn parse(body: Value, default_non_thinking: bool) -> SamplingParams {
        let req: OpenAiChatRequest = serde_json::from_value(body).unwrap();
        parse_openai_to_canonical(req, "qwen4", default_non_thinking, crate::ir::PriorityLane::Interactive).unwrap().sampling
    }

    fn body(extra: Value) -> Value {
        let mut b = json!({ "model": "qwen4", "messages": [{ "role": "user", "content": "hi" }] });
        b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        b
    }

    #[test]
    fn reasoning_effort_sets_level_or_turns_thinking_off() {
        let s = parse(body(json!({ "reasoning_effort": "low" })), false);
        assert!(!s.non_thinking);
        assert_eq!(s.reasoning_effort, Some(ReasoningEffort::Low));

        let s = parse(body(json!({ "reasoning_effort": "max" })), false);
        assert_eq!(s.reasoning_effort, Some(ReasoningEffort::Xhigh));

        let s = parse(body(json!({ "reasoning_effort": "none" })), false);
        assert!(s.non_thinking);
        assert_eq!(s.reasoning_effort, None);

        // a level turns thinking on even when the server default is off (--no-think)
        let s = parse(body(json!({ "reasoning_effort": "medium" })), true);
        assert!(!s.non_thinking);
        assert_eq!(s.reasoning_effort, Some(ReasoningEffort::High));

        // llama.cpp style
        let s = parse(body(json!({ "chat_template_kwargs": { "reasoning_effort": "low" } })), false);
        assert_eq!(s.reasoning_effort, Some(ReasoningEffort::Low));
    }

    #[test]
    fn explicit_enable_thinking_wins_and_unknown_effort_is_ignored() {
        let s = parse(body(json!({ "enable_thinking": false, "reasoning_effort": "high" })), false);
        assert!(s.non_thinking);
        assert_eq!(s.reasoning_effort, None);

        let s = parse(body(json!({ "enable_thinking": true, "reasoning_effort": "low" })), false);
        assert_eq!(s.reasoning_effort, Some(ReasoningEffort::Low));

        let s = parse(body(json!({ "reasoning_effort": "turbo" })), false);
        assert!(!s.non_thinking);
        assert_eq!(s.reasoning_effort, None);
    }
}
