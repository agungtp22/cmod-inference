//! Standard **Model Context Protocol (MCP)** Streamable HTTP JSON-RPC 2.0 server at
//! `POST /studio/v1/mcp` exposing cmod Studio's Knowledge Base (`kb_list_docs`, `kb_search`,
//! `kb_read_page`, `kb_query_table`, `kb_query_tariffs`) to external clients (Cursor, Claude,
//! n8n, internal bots, and custom agents) authenticated via `Authorization: Bearer <API_KEY>`.

use std::sync::Arc;

use axum::extract::State;
use axum::http::HeaderMap;
use axum::Json;
use serde_json::{json, Value};

use crate::knowledge;
use crate::Studio;

fn mcp_tools_schema() -> Value {
    json!([
        {
            "name": "kb_list_docs",
            "description": "List all indexed Knowledge Base documents with their IDs, categories, auto-profiles, and SQL table schemas.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "kb_search",
            "description": "Hybrid FTS5 (Indonesian-English medical synonyms) + BGE-M3 RAM Vector + BGE-Reranker search across all Knowledge Base documents.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Search query" },
                    "doc_id": { "type": "string", "description": "Optional doc_id to restrict search to one document" },
                    "category": { "type": "string", "description": "Optional category filter (e.g. 'Tarif RS', 'Master Provider', 'Polis', 'SOP')" },
                    "limit": { "type": "integer", "description": "Max passages to return (1-20, default 8)" }
                },
                "required": ["query"]
            }
        },
        {
            "name": "kb_read_page",
            "description": "Read the full unbroken text of a specific page (and optional ±1 neighbor pages) of a Knowledge Base document.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "doc_id": { "type": "string", "description": "Document ID (e.g. kb_xxx)" },
                    "page": { "type": "integer", "description": "1-based page number" },
                    "radius": { "type": "integer", "description": "0 (this page only) or 1 (page-1..page+1)" }
                },
                "required": ["doc_id", "page"]
            }
        },
        {
            "name": "kb_query_table",
            "description": "Run a read-only SQL SELECT against the structured SQLite table 'data' of a CSV/TSV/Excel document (such as PROVIDER.csv).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "doc_id": { "type": "string", "description": "Document ID of the CSV/TSV/Excel file" },
                    "sql": { "type": "string", "description": "Read-only SQL SELECT query on table 'data'" },
                    "limit": { "type": "integer", "description": "Max rows (1-200, default 50)" }
                },
                "required": ["doc_id", "sql"]
            }
        },
        {
            "name": "kb_query_tariffs",
            "description": "Run a read-only SQL SELECT against the unified structured hospital tariff table 'tariffs(doc_id, hospital, section, code, item_name, class_name, price, page_label)' across ALL indexed Tarif RS PDFs (for MIN/MAX/AVG/ORDER BY price analytics).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "sql": { "type": "string", "description": "Read-only SQL SELECT on view 'tariffs' (e.g. \"SELECT hospital, item_name, class_name, price FROM tariffs WHERE item_name LIKE '%Sectio%' ORDER BY price ASC LIMIT 20\")" },
                    "limit": { "type": "integer", "description": "Max rows (1-200, default 50)" }
                },
                "required": ["sql"]
            }
        }
    ])
}

fn rpc_ok(id: Value, result: Value) -> Json<Value> {
    Json(json!({ "jsonrpc": "2.0", "id": id, "result": result }))
}

fn rpc_err(id: Value, code: i64, msg: impl Into<String>) -> Json<Value> {
    Json(json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": msg.into() } }))
}

/// `POST /studio/v1/mcp` — Streamable HTTP JSON-RPC 2.0 MCP endpoint.
pub async fn handle_mcp(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<Value>,
) -> Json<Value> {
    let id = req.get("id").cloned().unwrap_or(Value::Null);
    if let Err(e) = s.tenant(&headers) {
        return rpc_err(id, -32001, format!("unauthorized: {}", e.message()));
    }
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    match method {
        "initialize" => rpc_ok(
            id,
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "cmod-studio-knowledge", "version": env!("CARGO_PKG_VERSION") }
            }),
        ),
        "notifications/initialized" | "ping" => rpc_ok(id, json!({})),
        "tools/list" => rpc_ok(id, json!({ "tools": mcp_tools_schema() })),
        "tools/call" => {
            let params = req.get("params").cloned().unwrap_or(Value::Null);
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let res: Result<Value, String> = match name {
                "kb_list_docs" => knowledge::list_docs(State(Arc::clone(&s)), headers)
                    .await
                    .map(|j| j.0)
                    .map_err(|e| e.message().to_string()),
                "kb_search" => match serde_json::from_value(args) {
                    Ok(q) => knowledge::search(State(Arc::clone(&s)), headers, Json(q))
                        .await
                        .map(|j| j.0)
                        .map_err(|e| e.message().to_string()),
                    Err(e) => Err(format!("invalid arguments: {e}")),
                },
                "kb_read_page" => match serde_json::from_value(args) {
                    Ok(q) => knowledge::read_page(State(Arc::clone(&s)), headers, Json(q))
                        .await
                        .map(|j| j.0)
                        .map_err(|e| e.message().to_string()),
                    Err(e) => Err(format!("invalid arguments: {e}")),
                },
                "kb_query_table" => match serde_json::from_value(args) {
                    Ok(q) => knowledge::query_table(State(Arc::clone(&s)), headers, Json(q))
                        .await
                        .map(|j| j.0)
                        .map_err(|e| e.message().to_string()),
                    Err(e) => Err(format!("invalid arguments: {e}")),
                },
                "kb_query_tariffs" => match serde_json::from_value(args) {
                    Ok(q) => knowledge::query_tariffs(State(Arc::clone(&s)), headers, Json(q))
                        .await
                        .map(|j| j.0)
                        .map_err(|e| e.message().to_string()),
                    Err(e) => Err(format!("invalid arguments: {e}")),
                },
                _ => Err(format!("unknown tool: {name}")),
            };
            match res {
                Ok(val) => {
                    let text = serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
                    rpc_ok(
                        id,
                        json!({
                            "content": [{ "type": "text", "text": text }],
                            "isError": false
                        }),
                    )
                }
                Err(msg) => rpc_ok(
                    id,
                    json!({
                        "content": [{ "type": "text", "text": msg }],
                        "isError": true
                    }),
                ),
            }
        }
        other => rpc_err(id, -32601, format!("method not found: {other}")),
    }
}
