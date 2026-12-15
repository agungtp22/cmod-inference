use serde_json::{json, Value};

use crate::ir::{CanonicalStreamEvent, ToolChoice, ToolDefinition};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const GEMMA4_THINK_OPEN: &str = "<|channel>thought";
const GEMMA4_THINK_CLOSE: &str = "<channel|>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";
const GEMMA4_TOOL_OPEN: &str = "<|tool_call>";
const GEMMA4_TOOL_CLOSE: &str = "<tool_call|>";
const FUNC_OPEN: &str = "<function=";
const FUNC_CLOSE: &str = "</function>";
const MISTRAL_TOOLS_OPEN: &str = "[TOOL_CALLS]";
// DeepSeek V3 / V3.1 / R1 native Unicode tool call tokens
const DEEPSEEK_CALLS_OPEN: &str = "<｜tool▁calls▁begin｜>";
const DEEPSEEK_CALLS_CLOSE: &str = "<｜tool▁calls▁end｜>";
const DEEPSEEK_CALL_OPEN: &str = "<｜tool▁call▁begin｜>";
const DEEPSEEK_CALL_SEP: &str = "<｜tool▁sep｜>";
const DEEPSEEK_CALL_CLOSE: &str = "<｜tool▁call▁end｜>";
// Kimi-K2 native tool call tokens
const KIMI_CALL_OPEN: &str = "<|tool_call_begin|>";
const KIMI_CALL_ARG_SEP: &str = "<|tool_call_argument_begin|>";
const KIMI_CALL_CLOSE: &str = "<|tool_call_end|>";
// OpenAI gpt-oss Harmony channel tokens
const HARMONY_ANALYSIS_OPEN: &str = "<|channel|>analysis<|message|>";
const HARMONY_FINAL_OPEN: &str = "<|channel|>final<|message|>";
const HARMONY_COMMENTARY_OPEN: &str = "<|channel|>commentary to=";
const HARMONY_END: &str = "<|end|>";
const HARMONY_CALL_END: &str = "<|call|>";

/// Format tool definitions into a deterministic system prompt block for native GGUF models
/// (compatible with Qwen / Hermes / Llama / Gemma instruction-tuned models).
pub fn format_tools_system_block(
    tools: &[ToolDefinition],
    choice: Option<&ToolChoice>,
) -> Option<String> {
    if tools.is_empty() || matches!(choice, Some(ToolChoice::None)) {
        return None;
    }

    let mut defs = Vec::with_capacity(tools.len());
    for t in tools {
        defs.push(json!({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description.as_deref().unwrap_or(""),
                "parameters": t.input_schema,
            }
        }));
    }

    let defs_lines = defs
        .iter()
        .filter_map(|d| serde_json::to_string(d).ok())
        .collect::<Vec<_>>()
        .join("\n");

    let policy = match choice {
        Some(ToolChoice::Required) => {
            "You MUST call at least one function from the tools list above."
        }
        Some(ToolChoice::Named { name }) => {
            return Some(format!(
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                 You are provided with function signatures within <tools></tools> XML tags:\n\
                 <tools>\n{defs_lines}\n</tools>\n\n\
                 You MUST call the function `{name}` using <tool_call></tool_call> XML tags:\n\
                 <tool_call>\n{{\"name\": \"{name}\", \"arguments\": <args-json-object>}}\n</tool_call>"
            ));
        }
        _ => "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:",
    };

    Some(format!(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n{defs_lines}\n</tools>\n\n\
         {policy}\n\
         <tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>"
    ))
}

/// Format tool definitions in Google Gemma 4 native `<|tool>declaration:...<tool|>` syntax,
/// matching the official `tokenizer.chat_template` (UPPERCASE types, sorted keys, filtered schema).
pub fn format_gemma4_tools_block(
    tools: &[ToolDefinition],
    choice: Option<&ToolChoice>,
) -> Option<String> {
    if tools.is_empty() || matches!(choice, Some(ToolChoice::None)) {
        return None;
    }
    let mut out = String::new();
    for t in tools {
        let desc = t.description.as_deref().unwrap_or("");
        out.push_str(&format!(
            "<|tool>declaration:{}{{description:<|\"|>{}<|\"|>",
            t.name, desc
        ));
        if let Some(params_obj) = t.input_schema.as_object() {
            if !params_obj.is_empty() {
                out.push_str(",parameters:{");
                let mut need_comma = false;
                if let Some(props) = params_obj.get("properties").and_then(|v| v.as_object()) {
                    if !props.is_empty() {
                        out.push_str("properties:{");
                        out.push_str(&format_gemma4_properties(props));
                        out.push('}');
                        need_comma = true;
                    }
                }
                if let Some(req) = params_obj.get("required").and_then(|v| v.as_array()) {
                    if !req.is_empty() {
                        if need_comma {
                            out.push(',');
                        }
                        out.push_str("required:[");
                        for (i, item) in req.iter().enumerate() {
                            if i > 0 {
                                out.push(',');
                            }
                            if let Some(s) = item.as_str() {
                                out.push_str(&format!("<|\"|>{s}<|\"|>"));
                            }
                        }
                        out.push(']');
                        need_comma = true;
                    }
                }
                if let Some(ty) = params_obj.get("type").and_then(|v| v.as_str()) {
                    if need_comma {
                        out.push(',');
                    }
                    out.push_str(&format!("type:<|\"|>{}<|\"|>", ty.to_ascii_uppercase()));
                }
                out.push('}');
            }
        }
        out.push_str("}<tool|>");
    }
    Some(out)
}

fn format_gemma4_properties(props: &serde_json::Map<String, Value>) -> String {
    let mut keys: Vec<&String> = props.keys().collect();
    keys.sort();
    let mut out = String::new();
    for (idx, k) in keys.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(k);
        out.push_str(":{");
        if let Some(val) = props.get(*k).and_then(|v| v.as_object()) {
            let mut need_comma = false;
            if let Some(d) = val.get("description").and_then(|v| v.as_str()) {
                if !d.is_empty() {
                    out.push_str(&format!("description:<|\"|>{d}<|\"|>"));
                    need_comma = true;
                }
            }
            let ty_upper = val
                .get("type")
                .and_then(|v| v.as_str())
                .map(|s| s.to_ascii_uppercase());
            if ty_upper.as_deref() == Some("STRING") {
                if let Some(en) = val.get("enum") {
                    if need_comma {
                        out.push(',');
                    }
                    out.push_str("enum:");
                    out.push_str(&format_gemma4_arg(en, true));
                    need_comma = true;
                }
            } else if ty_upper.as_deref() == Some("ARRAY") {
                if let Some(items) = val.get("items").and_then(|v| v.as_object()) {
                    if !items.is_empty() {
                        if need_comma {
                            out.push(',');
                        }
                        out.push_str("items:{");
                        let mut ikeys: Vec<&String> = items.keys().collect();
                        ikeys.sort();
                        let mut first_item = true;
                        for ik in ikeys {
                            let iv = &items[ik];
                            if iv.is_null() {
                                continue;
                            }
                            if !first_item {
                                out.push(',');
                            }
                            first_item = false;
                            if ik == "properties" {
                                out.push_str("properties:{");
                                if let Some(ip) = iv.as_object() {
                                    out.push_str(&format_gemma4_properties(ip));
                                }
                                out.push('}');
                            } else if ik == "required" {
                                out.push_str("required:[");
                                if let Some(arr) = iv.as_array() {
                                    for (ri, r) in arr.iter().enumerate() {
                                        if ri > 0 {
                                            out.push(',');
                                        }
                                        if let Some(s) = r.as_str() {
                                            out.push_str(&format!("<|\"|>{s}<|\"|>"));
                                        }
                                    }
                                }
                                out.push(']');
                            } else if ik == "type" {
                                if let Some(s) = iv.as_str() {
                                    out.push_str(&format!("type:<|\"|>{}<|\"|>", s.to_ascii_uppercase()));
                                } else {
                                    out.push_str("type:");
                                    out.push_str(&format_gemma4_arg(iv, true));
                                }
                            } else {
                                out.push_str(ik);
                                out.push(':');
                                out.push_str(&format_gemma4_arg(iv, true));
                            }
                        }
                        out.push('}');
                        need_comma = true;
                    }
                }
            }
            if val.get("nullable").and_then(|v| v.as_bool()).unwrap_or(false) {
                if need_comma {
                    out.push(',');
                }
                out.push_str("nullable:true");
                need_comma = true;
            }
            if ty_upper.as_deref() == Some("OBJECT") {
                if let Some(sub_props) = val.get("properties").and_then(|v| v.as_object()) {
                    if need_comma {
                        out.push(',');
                    }
                    out.push_str("properties:{");
                    out.push_str(&format_gemma4_properties(sub_props));
                    out.push('}');
                    need_comma = true;
                }
                if let Some(req) = val.get("required").and_then(|v| v.as_array()) {
                    if !req.is_empty() {
                        if need_comma {
                            out.push(',');
                        }
                        out.push_str("required:[");
                        for (ri, r) in req.iter().enumerate() {
                            if ri > 0 {
                                out.push(',');
                            }
                            if let Some(s) = r.as_str() {
                                out.push_str(&format!("<|\"|>{s}<|\"|>"));
                            }
                        }
                        out.push(']');
                        need_comma = true;
                    }
                }
            }
            if let Some(ty) = ty_upper {
                if need_comma {
                    out.push(',');
                }
                out.push_str(&format!("type:<|\"|>{ty}<|\"|>"));
            }
        }
        out.push('}');
    }
    out
}

fn format_gemma4_arg(v: &Value, escape_keys: bool) -> String {
    match v {
        Value::String(s) => format!("<|\"|>{s}<|\"|>"),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::Null => "null".to_string(),
        Value::Array(arr) => {
            let items: Vec<String> = arr.iter().map(|x| format_gemma4_arg(x, escape_keys)).collect();
            format!("[{}]", items.join(","))
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut parts = Vec::with_capacity(keys.len());
            for k in keys {
                let val = &map[k];
                if escape_keys {
                    parts.push(format!("<|\"|>{k}<|\"|>:{}", format_gemma4_arg(val, escape_keys)));
                } else {
                    parts.push(format!("{k}:{}", format_gemma4_arg(val, escape_keys)));
                }
            }
            format!("{{{}}}", parts.join(","))
        }
    }
}

/// Format an assistant tool call in official Gemma 4 `<|tool_call>call:name{...}<tool_call|>` DSL.
pub fn format_gemma4_tool_call(name: &str, arguments: &Value) -> String {
    match arguments {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut parts = Vec::with_capacity(keys.len());
            for k in keys {
                parts.push(format!("{k}:{}", format_gemma4_arg(&map[k], false)));
            }
            format!("<|tool_call>call:{name}{{{}}}<tool_call|>", parts.join(","))
        }
        Value::String(s) => {
            if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(s) {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                let mut parts = Vec::with_capacity(keys.len());
                for k in keys {
                    parts.push(format!("{k}:{}", format_gemma4_arg(&map[k], false)));
                }
                format!("<|tool_call>call:{name}{{{}}}<tool_call|>", parts.join(","))
            } else {
                let trimmed = s.trim();
                let inner = trimmed
                    .strip_prefix('{')
                    .and_then(|x| x.strip_suffix('}'))
                    .unwrap_or(trimmed);
                format!("<|tool_call>call:{name}{{{inner}}}<tool_call|>")
            }
        }
        _ => format!("<|tool_call>call:{name}{{}}<tool_call|>"),
    }
}

/// Format a tool result in official Gemma 4 `<|tool_response>response:name{...}<tool_response|>` DSL.
pub fn format_gemma4_tool_response(name: &str, content: &str) -> String {
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(content) {
        let mut keys: Vec<&String> = map.keys().collect();
        keys.sort();
        let mut parts = Vec::with_capacity(keys.len());
        for k in keys {
            parts.push(format!("{k}:{}", format_gemma4_arg(&map[k], false)));
        }
        format!("<|tool_response>response:{name}{{{}}}<tool_response|>", parts.join(","))
    } else {
        format!("<|tool_response>response:{name}{{value:<|\"|>{content}<|\"|>}}<tool_response|>")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParseState {
    Normal,
    InThink,
    InToolCall,
    InGemmaToolCall,
    InFuncCall,
    InMistralTools,
    InDeepSeekToolCall,
    InKimiToolCall,
    InHarmonyToolCall,
}

/// Incremental streaming parser that separates `<think>...</think>` / `<|channel>thought...<channel|>`
/// into `ThinkingDelta`, `<tool_call>` / `<|tool_call>` / `<function=` / `[TOOL_CALLS]` into
/// `ToolCallStart` + `ToolCallDelta`, and everything else into `TextDelta`.
pub struct NativeOutputParser {
    state: ParseState,
    buf: String,
    tool_buf: String,
    tool_count: usize,
    /// Per-response part of the tool call ids: a conversation sends every earlier call id back,
    /// so ids must not repeat across responses (clients pair results with calls by id).
    id_nonce: String,
}

/// A process-unique, hard-to-collide tag for one response's tool call ids.
fn call_id_nonce() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    static BASE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let base = *BASE.get_or_init(|| {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
    });
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    // splitmix64 of base + n: distinct per response, unlike across restarts
    let mut z = base.wrapping_add(n.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    format!("{:012x}", (z ^ (z >> 31)) & 0xFFFF_FFFF_FFFF)
}

impl Default for NativeOutputParser {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeOutputParser {
    pub fn new() -> Self {
        Self {
            state: ParseState::Normal,
            buf: String::new(),
            tool_buf: String::new(),
            tool_count: 0,
            id_nonce: call_id_nonce(),
        }
    }

    fn call_id(&self, idx: usize) -> String {
        format!("call_{}_{}", self.id_nonce, idx + 1)
    }

    /// Use when the prompt template itself already ended with an opening thought tag
    /// (e.g. `<think>\n` or Gemma 4's `<|channel>thought\n`).
    pub fn new_in_think() -> Self {
        Self {
            state: ParseState::InThink,
            buf: String::new(),
            tool_buf: String::new(),
            tool_count: 0,
            id_nonce: call_id_nonce(),
        }
    }

    pub fn had_tool_calls(&self) -> bool {
        self.tool_count > 0
    }

    pub fn push(&mut self, chunk: &str) -> Vec<CanonicalStreamEvent> {
        self.buf.push_str(chunk);
        let mut events = Vec::new();

        loop {
            match self.state {
                ParseState::Normal => {
                    let next_think = self.buf.find(THINK_OPEN);
                    let next_gemma_think = self.buf.find(GEMMA4_THINK_OPEN);
                    let next_tool = self.buf.find(TOOL_OPEN);
                    let next_gemma_tool = self.buf.find(GEMMA4_TOOL_OPEN);
                    let next_func = self.buf.find(FUNC_OPEN);
                    let next_mistral = self.buf.find(MISTRAL_TOOLS_OPEN);
                    let next_ds_call = self.buf.find(DEEPSEEK_CALL_OPEN);
                    let next_ds_wrap_open = self.buf.find(DEEPSEEK_CALLS_OPEN);
                    let next_ds_wrap_close = self.buf.find(DEEPSEEK_CALLS_CLOSE);
                    let next_kimi = self.buf.find(KIMI_CALL_OPEN);
                    let next_harmony_think = self.buf.find(HARMONY_ANALYSIS_OPEN);
                    let next_harmony_final = self.buf.find(HARMONY_FINAL_OPEN);
                    let next_harmony_tool = self.buf.find(HARMONY_COMMENTARY_OPEN);

                    // Pick earliest opening tag among all supported open-weight formats
                    let earliest = [
                        next_think.map(|i| (i, 0u8)),
                        next_tool.map(|i| (i, 1u8)),
                        next_func.map(|i| (i, 2u8)),
                        next_mistral.map(|i| (i, 3u8)),
                        next_gemma_think.map(|i| (i, 4u8)),
                        next_gemma_tool.map(|i| (i, 5u8)),
                        next_ds_call.map(|i| (i, 6u8)),
                        next_ds_wrap_open.map(|i| (i, 7u8)),
                        next_ds_wrap_close.map(|i| (i, 8u8)),
                        next_kimi.map(|i| (i, 9u8)),
                        next_harmony_think.map(|i| (i, 10u8)),
                        next_harmony_final.map(|i| (i, 11u8)),
                        next_harmony_tool.map(|i| (i, 12u8)),
                    ]
                    .into_iter()
                    .flatten()
                    .min_by_key(|(i, _)| *i);

                    match earliest {
                        Some((ti, 0)) => {
                            let before = self.buf[..ti].to_string();
                            self.buf.drain(..ti + THINK_OPEN.len());
                            if !before.is_empty() {
                                events.push(CanonicalStreamEvent::TextDelta(before));
                            }
                            self.state = ParseState::InThink;
                        }
                        Some((gi, 4)) => {
                            let before = self.buf[..gi].to_string();
                            self.buf.drain(..gi + GEMMA4_THINK_OPEN.len());
                            if !before.is_empty() {
                                events.push(CanonicalStreamEvent::TextDelta(before));
                            }
                            self.state = ParseState::InThink;
                        }
                        Some((hi, 10)) => {
                            let before = self.buf[..hi].to_string();
                            self.buf.drain(..hi + HARMONY_ANALYSIS_OPEN.len());
                            if !before.is_empty() {
                                events.push(CanonicalStreamEvent::TextDelta(before));
                            }
                            self.state = ParseState::InThink;
                        }
                        Some((ci, 1)) => {
                            let before = self.buf[..ci].to_string();
                            self.buf.drain(..ci + TOOL_OPEN.len());
                            if !before.is_empty() {
                                events.push(CanonicalStreamEvent::TextDelta(before));
                            }
                            self.tool_buf.clear();
                            self.state = ParseState::InToolCall;
                        }
                        Some((gi, 5)) => {
                            let before = self.buf[..gi].to_string();
                            self.buf.drain(..gi + GEMMA4_TOOL_OPEN.len());
                            if !before.is_empty() {
                                events.push(CanonicalStreamEvent::TextDelta(before));
                            }
                            self.tool_buf.clear();
                            self.state = ParseState::InGemmaToolCall;
                        }
                        Some((fi, 2)) => {
                            let before = self.buf[..fi].to_string();
                            self.buf.drain(..fi + FUNC_OPEN.len());
                            if !before.is_empty() {
                                events.push(CanonicalStreamEvent::TextDelta(before));
                            }
                            self.tool_buf.clear();
                            self.state = ParseState::InFuncCall;
                        }
                        Some((mi, 3)) => {
                            let before = self.buf[..mi].to_string();
                            self.buf.drain(..mi + MISTRAL_TOOLS_OPEN.len());
                            if !before.is_empty() {
                                events.push(CanonicalStreamEvent::TextDelta(before));
                            }
                            self.tool_buf.clear();
                            self.state = ParseState::InMistralTools;
                        }
                        Some((di, 6)) => {
                            let before = self.buf[..di].to_string();
                            self.buf.drain(..di + DEEPSEEK_CALL_OPEN.len());
                            if !before.is_empty() {
                                events.push(CanonicalStreamEvent::TextDelta(before));
                            }
                            self.tool_buf.clear();
                            self.state = ParseState::InDeepSeekToolCall;
                        }
                        Some((di, 7)) => {
                            let before = self.buf[..di].to_string();
                            self.buf.drain(..di + DEEPSEEK_CALLS_OPEN.len());
                            if !before.is_empty() {
                                events.push(CanonicalStreamEvent::TextDelta(before));
                            }
                        }
                        Some((di, 8)) => {
                            let before = self.buf[..di].to_string();
                            self.buf.drain(..di + DEEPSEEK_CALLS_CLOSE.len());
                            if !before.is_empty() {
                                events.push(CanonicalStreamEvent::TextDelta(before));
                            }
                        }
                        Some((ki, 9)) => {
                            let before = self.buf[..ki].to_string();
                            self.buf.drain(..ki + KIMI_CALL_OPEN.len());
                            if !before.is_empty() {
                                events.push(CanonicalStreamEvent::TextDelta(before));
                            }
                            self.tool_buf.clear();
                            self.state = ParseState::InKimiToolCall;
                        }
                        Some((hi, 11)) => {
                            let before = self.buf[..hi].to_string();
                            self.buf.drain(..hi + HARMONY_FINAL_OPEN.len());
                            if !before.is_empty() {
                                events.push(CanonicalStreamEvent::TextDelta(before));
                            }
                        }
                        Some((hi, 12)) => {
                            let before = self.buf[..hi].to_string();
                            self.buf.drain(..hi + HARMONY_COMMENTARY_OPEN.len());
                            if !before.is_empty() {
                                events.push(CanonicalStreamEvent::TextDelta(before));
                            }
                            self.tool_buf.clear();
                            self.state = ParseState::InHarmonyToolCall;
                        }
                        _ => {
                            let keep = longest_tag_prefix(
                                &self.buf,
                                &[
                                    THINK_OPEN,
                                    GEMMA4_THINK_OPEN,
                                    TOOL_OPEN,
                                    GEMMA4_TOOL_OPEN,
                                    FUNC_OPEN,
                                    MISTRAL_TOOLS_OPEN,
                                    DEEPSEEK_CALL_OPEN,
                                    DEEPSEEK_CALLS_OPEN,
                                    DEEPSEEK_CALLS_CLOSE,
                                    KIMI_CALL_OPEN,
                                    HARMONY_ANALYSIS_OPEN,
                                    HARMONY_FINAL_OPEN,
                                    HARMONY_COMMENTARY_OPEN,
                                ],
                            );
                            let emit_len = self.buf.len().saturating_sub(keep);
                            if emit_len > 0 {
                                let out = self.buf[..emit_len].to_string();
                                self.buf.drain(..emit_len);
                                events.push(CanonicalStreamEvent::TextDelta(out));
                            }
                            break;
                        }
                    }
                }
                ParseState::InThink => {
                    // Recover cleanly if a thinking model emits `<tool_call>` or `<function=`
                    // while forgetting to close `</think>` / `<channel|>` / `<|end|>` first.
                    let next_close = self.buf.find(THINK_CLOSE);
                    let next_gemma_close = self.buf.find(GEMMA4_THINK_CLOSE);
                    let next_harmony_end = self.buf.find(HARMONY_END);
                    let next_tool = self.buf.find(TOOL_OPEN);
                    let next_func = self.buf.find(FUNC_OPEN);
                    let earliest = [
                        next_close.map(|i| (i, 0u8)),
                        next_tool.map(|i| (i, 1u8)),
                        next_func.map(|i| (i, 2u8)),
                        next_gemma_close.map(|i| (i, 3u8)),
                        next_harmony_end.map(|i| (i, 4u8)),
                    ]
                    .into_iter()
                    .flatten()
                    .min_by_key(|(i, _)| *i);

                    match earliest {
                        Some((end, 0)) => {
                            let think_txt = self.buf[..end].to_string();
                            self.buf.drain(..end + THINK_CLOSE.len());
                            if !think_txt.is_empty() {
                                events.push(CanonicalStreamEvent::ThinkingDelta(think_txt));
                            }
                            self.state = ParseState::Normal;
                        }
                        Some((end, 3)) => {
                            let think_txt = self.buf[..end].to_string();
                            self.buf.drain(..end + GEMMA4_THINK_CLOSE.len());
                            if !think_txt.is_empty() {
                                events.push(CanonicalStreamEvent::ThinkingDelta(think_txt));
                            }
                            self.state = ParseState::Normal;
                        }
                        Some((end, 4)) => {
                            let think_txt = self.buf[..end].to_string();
                            self.buf.drain(..end + HARMONY_END.len());
                            if !think_txt.is_empty() {
                                events.push(CanonicalStreamEvent::ThinkingDelta(think_txt));
                            }
                            self.state = ParseState::Normal;
                        }
                        Some((ci, 1)) => {
                            let think_txt = self.buf[..ci].to_string();
                            self.buf.drain(..ci + TOOL_OPEN.len());
                            if !think_txt.is_empty() {
                                events.push(CanonicalStreamEvent::ThinkingDelta(think_txt));
                            }
                            self.tool_buf.clear();
                            self.state = ParseState::InToolCall;
                        }
                        Some((fi, 2)) => {
                            let think_txt = self.buf[..fi].to_string();
                            self.buf.drain(..fi + FUNC_OPEN.len());
                            if !think_txt.is_empty() {
                                events.push(CanonicalStreamEvent::ThinkingDelta(think_txt));
                            }
                            self.tool_buf.clear();
                            self.state = ParseState::InFuncCall;
                        }
                        _ => {
                            let keep = longest_tag_prefix(
                                &self.buf,
                                &[
                                    THINK_CLOSE,
                                    GEMMA4_THINK_CLOSE,
                                    HARMONY_END,
                                    TOOL_OPEN,
                                    FUNC_OPEN,
                                ],
                            );
                            let emit_len = self.buf.len().saturating_sub(keep);
                            if emit_len > 0 {
                                let out = self.buf[..emit_len].to_string();
                                self.buf.drain(..emit_len);
                                events.push(CanonicalStreamEvent::ThinkingDelta(out));
                            }
                            break;
                        }
                    }
                }
                ParseState::InToolCall => {
                    if let Some(end) = self.buf.find(TOOL_CLOSE) {
                        self.tool_buf.push_str(&self.buf[..end]);
                        self.buf.drain(..end + TOOL_CLOSE.len());
                        self.emit_tool_call(&mut events);
                        self.state = ParseState::Normal;
                    } else {
                        let keep = longest_tag_prefix(&self.buf, &[TOOL_CLOSE]);
                        let take_len = self.buf.len().saturating_sub(keep);
                        if take_len > 0 {
                            self.tool_buf.push_str(&self.buf[..take_len]);
                            self.buf.drain(..take_len);
                        }
                        break;
                    }
                }
                ParseState::InGemmaToolCall => {
                    if let Some(end) = self.buf.find(GEMMA4_TOOL_CLOSE) {
                        self.tool_buf.push_str(&self.buf[..end]);
                        self.buf.drain(..end + GEMMA4_TOOL_CLOSE.len());
                        self.emit_gemma4_tool_call(&mut events);
                        self.state = ParseState::Normal;
                    } else {
                        let keep = longest_tag_prefix(&self.buf, &[GEMMA4_TOOL_CLOSE]);
                        let take_len = self.buf.len().saturating_sub(keep);
                        if take_len > 0 {
                            self.tool_buf.push_str(&self.buf[..take_len]);
                            self.buf.drain(..take_len);
                        }
                        break;
                    }
                }
                ParseState::InFuncCall => {
                    if let Some(end) = self.buf.find(FUNC_CLOSE) {
                        self.tool_buf.push_str(&self.buf[..end]);
                        self.buf.drain(..end + FUNC_CLOSE.len());
                        self.emit_func_call(&mut events);
                        self.state = ParseState::Normal;
                    } else {
                        let keep = longest_tag_prefix(&self.buf, &[FUNC_CLOSE]);
                        let take_len = self.buf.len().saturating_sub(keep);
                        if take_len > 0 {
                            self.tool_buf.push_str(&self.buf[..take_len]);
                            self.buf.drain(..take_len);
                        }
                        break;
                    }
                }
                ParseState::InMistralTools => {
                    self.tool_buf.push_str(&self.buf);
                    self.buf.clear();
                    break;
                }
                ParseState::InDeepSeekToolCall => {
                    if let Some(end) = self.buf.find(DEEPSEEK_CALL_CLOSE) {
                        self.tool_buf.push_str(&self.buf[..end]);
                        self.buf.drain(..end + DEEPSEEK_CALL_CLOSE.len());
                        self.emit_deepseek_tool_call(&mut events);
                        self.state = ParseState::Normal;
                    } else {
                        let keep = longest_tag_prefix(&self.buf, &[DEEPSEEK_CALL_CLOSE]);
                        let take_len = self.buf.len().saturating_sub(keep);
                        if take_len > 0 {
                            self.tool_buf.push_str(&self.buf[..take_len]);
                            self.buf.drain(..take_len);
                        }
                        break;
                    }
                }
                ParseState::InKimiToolCall => {
                    if let Some(end) = self.buf.find(KIMI_CALL_CLOSE) {
                        self.tool_buf.push_str(&self.buf[..end]);
                        self.buf.drain(..end + KIMI_CALL_CLOSE.len());
                        self.emit_kimi_tool_call(&mut events);
                        self.state = ParseState::Normal;
                    } else {
                        let keep = longest_tag_prefix(&self.buf, &[KIMI_CALL_CLOSE]);
                        let take_len = self.buf.len().saturating_sub(keep);
                        if take_len > 0 {
                            self.tool_buf.push_str(&self.buf[..take_len]);
                            self.buf.drain(..take_len);
                        }
                        break;
                    }
                }
                ParseState::InHarmonyToolCall => {
                    let next_call = self.buf.find(HARMONY_CALL_END);
                    let next_end = self.buf.find(HARMONY_END);
                    let earliest = [
                        next_call.map(|i| (i, HARMONY_CALL_END.len())),
                        next_end.map(|i| (i, HARMONY_END.len())),
                    ]
                    .into_iter()
                    .flatten()
                    .min_by_key(|(i, _)| *i);

                    if let Some((end, tag_len)) = earliest {
                        self.tool_buf.push_str(&self.buf[..end]);
                        self.buf.drain(..end + tag_len);
                        self.emit_harmony_tool_call(&mut events);
                        self.state = ParseState::Normal;
                    } else {
                        let keep = longest_tag_prefix(&self.buf, &[HARMONY_CALL_END, HARMONY_END]);
                        let take_len = self.buf.len().saturating_sub(keep);
                        if take_len > 0 {
                            self.tool_buf.push_str(&self.buf[..take_len]);
                            self.buf.drain(..take_len);
                        }
                        break;
                    }
                }
            }
        }

        events
    }

    pub fn finish(&mut self) -> Vec<CanonicalStreamEvent> {
        let mut events = Vec::new();
        match self.state {
            ParseState::Normal => {
                if !self.buf.is_empty() {
                    events.push(CanonicalStreamEvent::TextDelta(std::mem::take(&mut self.buf)));
                }
            }
            ParseState::InThink => {
                if !self.buf.is_empty() {
                    events.push(CanonicalStreamEvent::ThinkingDelta(std::mem::take(
                        &mut self.buf,
                    )));
                }
            }
            ParseState::InToolCall => {
                self.tool_buf.push_str(&self.buf);
                self.buf.clear();
                self.emit_tool_call(&mut events);
            }
            ParseState::InGemmaToolCall => {
                self.tool_buf.push_str(&self.buf);
                self.buf.clear();
                self.emit_gemma4_tool_call(&mut events);
            }
            ParseState::InFuncCall => {
                self.tool_buf.push_str(&self.buf);
                self.buf.clear();
                self.emit_func_call(&mut events);
            }
            ParseState::InMistralTools => {
                self.tool_buf.push_str(&self.buf);
                self.buf.clear();
                self.emit_mistral_tools(&mut events);
            }
            ParseState::InDeepSeekToolCall => {
                self.tool_buf.push_str(&self.buf);
                self.buf.clear();
                self.emit_deepseek_tool_call(&mut events);
            }
            ParseState::InKimiToolCall => {
                self.tool_buf.push_str(&self.buf);
                self.buf.clear();
                self.emit_kimi_tool_call(&mut events);
            }
            ParseState::InHarmonyToolCall => {
                self.tool_buf.push_str(&self.buf);
                self.buf.clear();
                self.emit_harmony_tool_call(&mut events);
            }
        }
        events
    }

    fn emit_tool_call(&mut self, events: &mut Vec<CanonicalStreamEvent>) {
        let raw = self.tool_buf.trim().to_string();
        self.tool_buf.clear();
        if raw.is_empty() {
            return;
        }
        // Handle nested `<tool_call><function=NAME>{...}</function></tool_call>` (MiMo-V2.6 / Qwen3.5)
        if let Some(rest) = raw.strip_prefix(FUNC_OPEN) {
            let inner = rest.strip_suffix(FUNC_CLOSE).unwrap_or(rest).trim();
            self.tool_buf = inner.to_string();
            self.emit_func_call(events);
            return;
        }
        // Handle GLM-4.5 `<tool_call>NAME\n<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`
        if raw.contains("<arg_key>") {
            if let Some((name_part, args_part)) = raw.split_once("<arg_key>") {
                let name = name_part.trim();
                let args_raw = format!("<arg_key>{args_part}");
                if !name.is_empty() {
                    if let Some(args_val) = parse_glm_arg_pairs(&args_raw) {
                        let idx = self.tool_count;
                        self.tool_count += 1;
                        let id = self.call_id(idx);
                        let args_str = serde_json::to_string(&args_val)
                            .unwrap_or_else(|_| "{}".to_string());
                        events.push(CanonicalStreamEvent::ToolCallStart {
                            index: idx,
                            id,
                            name: name.to_string(),
                        });
                        events.push(CanonicalStreamEvent::ToolCallDelta {
                            index: idx,
                            arguments_delta: args_str,
                        });
                        return;
                    }
                }
            }
        }
        if let Some(parsed) = parse_json_lenient(&raw) {
            if let Some(name) = parsed.get("name").and_then(Value::as_str) {
                let idx = self.tool_count;
                self.tool_count += 1;
                let id = self.call_id(idx);
                let args = parsed
                    .get("arguments")
                    .or_else(|| parsed.get("input"))
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let args_str = serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_string());
                events.push(CanonicalStreamEvent::ToolCallStart {
                    index: idx,
                    id,
                    name: name.to_string(),
                });
                events.push(CanonicalStreamEvent::ToolCallDelta {
                    index: idx,
                    arguments_delta: args_str,
                });
                return;
            }
        }
        // Fallback: if invalid JSON inside <tool_call>, return raw text rather than dropping it
        events.push(CanonicalStreamEvent::TextDelta(raw));
    }

    /// Parse Google Gemma 4 native `<|tool_call>call:NAME{key:<|"|>val<|"|>,...}<tool_call|>` format.
    fn emit_gemma4_tool_call(&mut self, events: &mut Vec<CanonicalStreamEvent>) {
        let raw = self.tool_buf.trim().to_string();
        self.tool_buf.clear();
        if raw.is_empty() {
            return;
        }
        let body = raw.strip_prefix("call:").unwrap_or(&raw).trim();
        let body = body.strip_prefix("default_api:").unwrap_or(body).trim();
        if let Some((name_part, args_rest)) = body.split_once('{') {
            let name = name_part.trim();
            let args_with_braces = format!("{{{args_rest}");
            if !name.is_empty() {
                let json_like = gemma4_args_to_json(&args_with_braces);
                if let Some(args_val) = parse_json_lenient(&json_like) {
                    let idx = self.tool_count;
                    self.tool_count += 1;
                    let id = self.call_id(idx);
                    let args_str =
                        serde_json::to_string(&args_val).unwrap_or_else(|_| "{}".to_string());
                    events.push(CanonicalStreamEvent::ToolCallStart {
                        index: idx,
                        id,
                        name: name.to_string(),
                    });
                    events.push(CanonicalStreamEvent::ToolCallDelta {
                        index: idx,
                        arguments_delta: args_str,
                    });
                    return;
                }
            }
        }
        events.push(CanonicalStreamEvent::TextDelta(raw));
    }

    /// Parse `<function=tool_name>{...json args...}</function>` OR
    /// `<function=tool_name><parameter=key>val</parameter>...</function>`
    /// formats used by MiMo-V2.6, Qwen3.5, and Qwen3-Coder.
    fn emit_func_call(&mut self, events: &mut Vec<CanonicalStreamEvent>) {
        let raw = self.tool_buf.trim().to_string();
        self.tool_buf.clear();
        if let Some((name_part, args_part)) = raw.split_once('>') {
            let name = name_part.trim();
            let args_raw = args_part.trim();
            if !name.is_empty() {
                let args_val = parse_json_lenient(args_raw)
                    .or_else(|| parse_xml_parameters(args_raw));
                if let Some(args_val) = args_val {
                    let idx = self.tool_count;
                    self.tool_count += 1;
                    let id = self.call_id(idx);
                    let args_str =
                        serde_json::to_string(&args_val).unwrap_or_else(|_| "{}".to_string());
                    events.push(CanonicalStreamEvent::ToolCallStart {
                        index: idx,
                        id,
                        name: name.to_string(),
                    });
                    events.push(CanonicalStreamEvent::ToolCallDelta {
                        index: idx,
                        arguments_delta: args_str,
                    });
                    return;
                }
            }
        }
        if !raw.is_empty() {
            events.push(CanonicalStreamEvent::TextDelta(format!("<function={raw}")));
        }
    }

    /// Parse Mistral/Devstral `[TOOL_CALLS] [{"name":"...","arguments":{...}}]` or
    /// `[TOOL_CALLS] func_name[ARGS]{...}` format.
    fn emit_mistral_tools(&mut self, events: &mut Vec<CanonicalStreamEvent>) {
        let raw = self.tool_buf.trim().to_string();
        self.tool_buf.clear();
        if raw.is_empty() {
            return;
        }
        // Format A: JSON array `[{"name": "...", "arguments": {...}}]` or single object `{...}`
        if let Ok(parsed) = serde_json::from_str::<Value>(&raw) {
            let items: Vec<&Value> = match &parsed {
                Value::Array(arr) => arr.iter().collect(),
                Value::Object(_) => vec![&parsed],
                _ => Vec::new(),
            };
            let mut emitted = false;
            for item in items {
                if let Some(name) = item.get("name").and_then(Value::as_str) {
                    let idx = self.tool_count;
                    self.tool_count += 1;
                    let id = self.call_id(idx);
                    let args = item
                        .get("arguments")
                        .or_else(|| item.get("parameters"))
                        .cloned()
                        .unwrap_or_else(|| json!({}));
                    let args_str =
                        serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_string());
                    events.push(CanonicalStreamEvent::ToolCallStart {
                        index: idx,
                        id,
                        name: name.to_string(),
                    });
                    events.push(CanonicalStreamEvent::ToolCallDelta {
                        index: idx,
                        arguments_delta: args_str,
                    });
                    emitted = true;
                }
            }
            if emitted {
                return;
            }
        }
        // Format B (Mistral v3 / Ministral-3): one or more `func_name[ARGS]{"key":"val"}`
        // segments separated by `[TOOL_CALLS]` (also strips duplicate leading `[TOOL_CALLS]`).
        let mut emitted_any = false;
        for segment in raw.split(MISTRAL_TOOLS_OPEN) {
            let seg = segment.trim();
            if seg.is_empty() {
                continue;
            }
            if let Some((name_part, args_part)) = seg.split_once("[ARGS]") {
                let name = name_part.trim().trim_start_matches(MISTRAL_TOOLS_OPEN).trim();
                let args_raw = args_part.trim();
                if !name.is_empty() {
                    if let Some(args_val) = parse_json_lenient(args_raw) {
                        let idx = self.tool_count;
                        self.tool_count += 1;
                        let id = self.call_id(idx);
                        let args_str =
                            serde_json::to_string(&args_val).unwrap_or_else(|_| "{}".to_string());
                        events.push(CanonicalStreamEvent::ToolCallStart {
                            index: idx,
                            id,
                            name: name.to_string(),
                        });
                        events.push(CanonicalStreamEvent::ToolCallDelta {
                            index: idx,
                            arguments_delta: args_str,
                        });
                        emitted_any = true;
                    }
                }
            }
        }
        if emitted_any {
            return;
        }
        // Fallback: if `[TOOL_CALLS]` was followed by prose + `<tool_call>...</tool_call>`,
        // re-parse the segment so embedded `<tool_call>` tags are still extracted cleanly.
        if raw.contains(TOOL_OPEN) || raw.contains(FUNC_OPEN) {
            let mut sub = NativeOutputParser::new();
            sub.tool_count = self.tool_count;
            let mut sub_events = sub.push(&raw);
            sub_events.extend(sub.finish());
            self.tool_count = sub.tool_count;
            events.extend(sub_events);
            return;
        }
        events.push(CanonicalStreamEvent::TextDelta(raw));
    }

    /// Parse DeepSeek V3 / V3.1 / R1 native `<｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME\n```json\n{...}\n```<｜tool▁call▁end｜>`.
    fn emit_deepseek_tool_call(&mut self, events: &mut Vec<CanonicalStreamEvent>) {
        let raw = self.tool_buf.trim().to_string();
        self.tool_buf.clear();
        if raw.is_empty() {
            return;
        }
        let body = raw
            .split_once(DEEPSEEK_CALL_SEP)
            .map(|(_, after)| after.trim())
            .unwrap_or(raw.as_str());
        if let Some((name_line, rest)) = body.split_once('\n') {
            let name = name_line.trim();
            let args_candidate = rest
                .trim()
                .strip_prefix("```json")
                .or_else(|| rest.trim().strip_prefix("```"))
                .and_then(|s| s.strip_suffix("```"))
                .map(str::trim)
                .unwrap_or_else(|| rest.trim());
            if !name.is_empty() {
                if let Some(args_val) = parse_json_lenient(args_candidate) {
                    let idx = self.tool_count;
                    self.tool_count += 1;
                    let id = self.call_id(idx);
                    let args_str =
                        serde_json::to_string(&args_val).unwrap_or_else(|_| "{}".to_string());
                    events.push(CanonicalStreamEvent::ToolCallStart {
                        index: idx,
                        id,
                        name: name.to_string(),
                    });
                    events.push(CanonicalStreamEvent::ToolCallDelta {
                        index: idx,
                        arguments_delta: args_str,
                    });
                    return;
                }
            }
        }
        events.push(CanonicalStreamEvent::TextDelta(raw));
    }

    /// Parse Kimi-K2 `<|tool_call_begin|>functions.NAME:0<|tool_call_argument_begin|>{...}<|tool_call_end|>`.
    fn emit_kimi_tool_call(&mut self, events: &mut Vec<CanonicalStreamEvent>) {
        let raw = self.tool_buf.trim().to_string();
        self.tool_buf.clear();
        if let Some((id_part, args_part)) = raw.split_once(KIMI_CALL_ARG_SEP) {
            let name_clean = id_part
                .trim()
                .strip_prefix("functions.")
                .unwrap_or_else(|| id_part.trim());
            let name = name_clean
                .split_once(':')
                .map(|(n, _)| n)
                .unwrap_or(name_clean)
                .trim();
            if !name.is_empty() {
                if let Some(args_val) = parse_json_lenient(args_part.trim()) {
                    let idx = self.tool_count;
                    self.tool_count += 1;
                    let id = self.call_id(idx);
                    let args_str =
                        serde_json::to_string(&args_val).unwrap_or_else(|_| "{}".to_string());
                    events.push(CanonicalStreamEvent::ToolCallStart {
                        index: idx,
                        id,
                        name: name.to_string(),
                    });
                    events.push(CanonicalStreamEvent::ToolCallDelta {
                        index: idx,
                        arguments_delta: args_str,
                    });
                    return;
                }
            }
        }
        if !raw.is_empty() {
            events.push(CanonicalStreamEvent::TextDelta(raw));
        }
    }

    /// Parse OpenAI `gpt-oss` Harmony `<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>{...}<|call|>`.
    fn emit_harmony_tool_call(&mut self, events: &mut Vec<CanonicalStreamEvent>) {
        let raw = self.tool_buf.trim().to_string();
        self.tool_buf.clear();
        if let Some((header, msg_body)) = raw.split_once("<|message|>") {
            let target = header.split_whitespace().next().unwrap_or("").trim();
            let name = target.strip_prefix("functions.").unwrap_or(target).trim();
            if !name.is_empty() {
                if let Some(args_val) = parse_json_lenient(msg_body.trim()) {
                    let idx = self.tool_count;
                    self.tool_count += 1;
                    let id = self.call_id(idx);
                    let args_str =
                        serde_json::to_string(&args_val).unwrap_or_else(|_| "{}".to_string());
                    events.push(CanonicalStreamEvent::ToolCallStart {
                        index: idx,
                        id,
                        name: name.to_string(),
                    });
                    events.push(CanonicalStreamEvent::ToolCallDelta {
                        index: idx,
                        arguments_delta: args_str,
                    });
                    return;
                }
            }
        }
        if !raw.is_empty() {
            events.push(CanonicalStreamEvent::TextDelta(raw));
        }
    }
}

/// Parse GLM-4.5 `<arg_key>k</arg_key><arg_value>v</arg_value>` pairs into a JSON object.
fn parse_glm_arg_pairs(raw: &str) -> Option<Value> {
    const K_OPEN: &str = "<arg_key>";
    const K_CLOSE: &str = "</arg_key>";
    const V_OPEN: &str = "<arg_value>";
    const V_CLOSE: &str = "</arg_value>";
    let mut map = serde_json::Map::new();
    let mut rest = raw;
    while let Some(ks) = rest.find(K_OPEN) {
        let after_k = &rest[ks + K_OPEN.len()..];
        let (key, after_kc) = after_k.split_once(K_CLOSE)?;
        let vs = after_kc.find(V_OPEN)?;
        let after_v = &after_kc[vs + V_OPEN.len()..];
        let (val_raw, remaining) = match after_v.find(V_CLOSE) {
            Some(end) => (&after_v[..end], &after_v[end + V_CLOSE.len()..]),
            None => (after_v, ""),
        };
        let trimmed = val_raw.trim();
        let parsed = match serde_json::from_str::<Value>(trimmed) {
            Ok(v @ (Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_))) => v,
            _ => Value::String(trimmed.to_string()),
        };
        if !key.trim().is_empty() {
            map.insert(key.trim().to_string(), parsed);
        }
        rest = remaining;
    }
    if map.is_empty() {
        None
    } else {
        Some(Value::Object(map))
    }
}

/// Fallback extractor for models (e.g. MiMo-V2.6, Qwen, Llama) that occasionally emit a
/// bare JSON tool call `{"name": "...", "arguments": {...}}` without `<tool_call>` tags
/// after several turns of tool use. Only matches when `"name"` is in `allowed_tools`
/// to prevent false positives on ordinary JSON prose.
pub fn extract_bare_tool_calls(
    raw_output: &str,
    allowed_tools: &[&str],
) -> Vec<(String, String)> {
    if allowed_tools.is_empty() {
        return Vec::new();
    }
    // Strip any `<think>...</think>` prefix so we only inspect the visible answer.
    let body = if let Some(idx) = raw_output.rfind(THINK_CLOSE) {
        &raw_output[idx + THINK_CLOSE.len()..]
    } else {
        raw_output
    };
    let trimmed = body.trim();
    // Unwrap optional ```json ... ``` code fences.
    let candidate = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .and_then(|s| s.strip_suffix("```"))
        .map(str::trim)
        .unwrap_or(trimmed);

    // Find the first `{` or `[` to tolerate a short preamble sentence before the JSON object.
    let json_slice = match candidate.find(['{', '[']) {
        Some(start) => &candidate[start..],
        None => return Vec::new(),
    };

    let parsed: Value = match parse_json_lenient(json_slice) {
        Some(v) => v,
        None => return Vec::new(),
    };

    let items: Vec<&Value> = match &parsed {
        Value::Object(_) => vec![&parsed],
        Value::Array(arr) => arr.iter().collect(),
        _ => return Vec::new(),
    };

    let mut out = Vec::new();
    for item in items {
        let Some(name) = item.get("name").and_then(Value::as_str) else {
            continue;
        };
        if !allowed_tools.contains(&name) {
            continue;
        }
        let Some(args) = item
            .get("arguments")
            .or_else(|| item.get("parameters"))
            .or_else(|| item.get("input"))
        else {
            continue;
        };
        if args.is_object() {
            let args_str = serde_json::to_string(args).unwrap_or_else(|_| "{}".to_string());
            out.push((name.to_string(), args_str));
        }
    }
    out
}

/// Strict `serde_json::from_str` first; if that fails (common on 7B–9B models writing
/// unescaped shell quotes like `echo "EXIT=$?"` or dropping a closing `}` / adding a stray `)`),
/// attempt a deterministic structural repair and re-parse.
fn parse_json_lenient(raw: &str) -> Option<Value> {
    if let Ok(v) = serde_json::from_str::<Value>(raw) {
        return Some(v);
    }
    let repaired = repair_broken_json(raw);
    serde_json::from_str::<Value>(&repaired).ok()
}

fn repair_broken_json(raw: &str) -> String {
    // Strip stray trailing punctuation outside the JSON object/array (e.g. `]})` -> `]}`)
    let trimmed = raw
        .trim()
        .trim_end_matches(|c: char| !matches!(c, '}' | ']' | '"' | '0'..='9' | 'e' | 'l'));

    let chars: Vec<char> = trimmed.chars().collect();
    let mut out = String::with_capacity(trimmed.len() + 16);
    let mut in_string = false;
    let mut escaped = false;
    let mut open_braces: i32 = 0;
    let mut open_brackets: i32 = 0;

    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if in_string {
            if escaped {
                out.push(ch);
                escaped = false;
            } else if ch == '\\' {
                out.push(ch);
                escaped = true;
            } else if ch == '"' {
                // Decide whether this `"` genuinely closes the JSON string or is an unescaped quote inside it.
                let mut j = i + 1;
                while j < chars.len() && chars[j].is_whitespace() {
                    j += 1;
                }
                let is_closing = if j >= chars.len() {
                    true
                } else {
                    match chars[j] {
                        ':' | '}' | ']' => true,
                        ',' => {
                            // After `,`, a valid JSON separator is followed by a value/key start
                            let mut k = j + 1;
                            while k < chars.len() && chars[k].is_whitespace() {
                                k += 1;
                            }
                            k < chars.len()
                                && matches!(
                                    chars[k],
                                    '"' | '{' | '[' | '-' | '0'..='9' | 't' | 'f' | 'n'
                                )
                        }
                        _ => false,
                    }
                };
                if is_closing {
                    out.push('"');
                    in_string = false;
                } else {
                    out.push('\\');
                    out.push('"');
                }
            } else if ch == '\n' {
                out.push_str("\\n");
            } else if ch == '\r' {
                out.push_str("\\r");
            } else if ch == '\t' {
                out.push_str("\\t");
            } else {
                out.push(ch);
            }
        } else {
            match ch {
                '"' => {
                    in_string = true;
                    out.push(ch);
                }
                '{' => {
                    open_braces += 1;
                    out.push(ch);
                }
                '}' => {
                    open_braces -= 1;
                    out.push(ch);
                }
                '[' => {
                    open_brackets += 1;
                    out.push(ch);
                }
                ']' => {
                    open_brackets -= 1;
                    out.push(ch);
                }
                _ => out.push(ch),
            }
        }
        i += 1;
    }

    if in_string {
        out.push('"');
    }
    while open_brackets > 0 {
        out.push(']');
        open_brackets -= 1;
    }
    while open_braces > 0 {
        out.push('}');
        open_braces -= 1;
    }
    out
}

/// Convert Gemma 4's `{key:<|"|>val<|"|>,num:10}` argument syntax into standard JSON.
fn gemma4_args_to_json(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 16);
    let mut rest = raw;
    let mut in_gemma_str = false;

    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix("<|\"|>") {
            out.push('"');
            in_gemma_str = !in_gemma_str;
            rest = after;
            continue;
        }
        let ch = rest.chars().next().unwrap();
        let ch_len = ch.len_utf8();
        if in_gemma_str {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                _ => out.push(ch),
            }
            rest = &rest[ch_len..];
        } else if ch == '{' || ch == ',' {
            out.push(ch);
            rest = &rest[ch_len..];
            // Quote unquoted identifier keys immediately following `{` or `,`
            let ws_len = rest.len() - rest.trim_start().len();
            out.push_str(&rest[..ws_len]);
            rest = &rest[ws_len..];
            if let Some(colon_pos) = rest.find(':') {
                let key_cand = rest[..colon_pos].trim();
                if !key_cand.is_empty()
                    && !key_cand.starts_with('"')
                    && key_cand
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
                {
                    out.push('"');
                    out.push_str(key_cand);
                    out.push('"');
                    out.push(':');
                    rest = &rest[colon_pos + 1..];
                }
            }
        } else {
            out.push(ch);
            rest = &rest[ch_len..];
        }
    }
    out
}

fn parse_xml_parameters(raw: &str) -> Option<Value> {
    const P_OPEN: &str = "<parameter=";
    const P_CLOSE: &str = "</parameter>";
    let mut map = serde_json::Map::new();
    let mut rest = raw;

    while let Some(start) = rest.find(P_OPEN) {
        let after_open = &rest[start + P_OPEN.len()..];
        let (key_part, after_gt) = after_open.split_once('>')?;
        let key = key_part.trim();
        let (val_part, remaining) = match after_gt.find(P_CLOSE) {
            Some(end) => (&after_gt[..end], &after_gt[end + P_CLOSE.len()..]),
            None => (after_gt, ""),
        };
        let trimmed = val_part.trim();
        // Preserve strings unless the value is a JSON boolean/number/array/object
        let parsed = match serde_json::from_str::<Value>(trimmed) {
            // An all-digit value too big for i64/u64 parses as a lossy f64 (a 20-digit card
            // number would lose digits); keep the exact text instead.
            Ok(Value::Number(n)) if n.is_f64() && trimmed.trim_start_matches('-').bytes().all(|b| b.is_ascii_digit()) => {
                Value::String(trimmed.to_string())
            }
            Ok(v @ (Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_))) => v,
            _ => Value::String(trimmed.to_string()),
        };
        if !key.is_empty() {
            map.insert(key.to_string(), parsed);
        }
        rest = remaining;
    }

    if map.is_empty() && !raw.trim().is_empty() {
        None
    } else {
        Some(Value::Object(map))
    }
}

fn longest_tag_prefix(buf: &str, tags: &[&str]) -> usize {
    let mut best = 0usize;
    for tag in tags {
        let max_check = buf.len().min(tag.len().saturating_sub(1));
        for len in (1..=max_check).rev() {
            if buf.is_char_boundary(buf.len() - len)
                && tag.is_char_boundary(len)
                && buf.ends_with(&tag[..len])
            {
                best = best.max(len);
                break;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xml_parameters_keep_oversized_integers_exact() {
        let v = parse_xml_parameters(
            "<parameter=cardno>\n50002025310642791234\n</parameter><parameter=page>\n2\n</parameter><parameter=code>\n01\n</parameter>",
        )
        .unwrap();
        assert_eq!(v["cardno"], Value::String("50002025310642791234".into()));
        assert_eq!(v["page"], serde_json::json!(2));
        assert_eq!(v["code"], Value::String("01".into()));
    }

    #[test]
    fn splits_think_text_and_tool_calls_across_chunk_boundaries() {
        let mut parser = NativeOutputParser::new();
        let chunks = [
            "<thi",
            "nk>Cek kode ",
            "benefit</thi",
            "nk>Saya cek dulu.<tool_",
            "call>{\"name\":\"lookup_benefit\",",
            "\"arguments\":{\"code\":\"06\"}}</tool_call>",
        ];

        let mut thinking = String::new();
        let mut text = String::new();
        let mut tool_name = String::new();
        let mut tool_args = String::new();

        for c in chunks {
            for ev in parser.push(c) {
                match ev {
                    CanonicalStreamEvent::ThinkingDelta(d) => thinking.push_str(&d),
                    CanonicalStreamEvent::TextDelta(d) => text.push_str(&d),
                    CanonicalStreamEvent::ToolCallStart { name, .. } => tool_name = name,
                    CanonicalStreamEvent::ToolCallDelta { arguments_delta, .. } => {
                        tool_args.push_str(&arguments_delta)
                    }
                    _ => {}
                }
            }
        }
        for ev in parser.finish() {
            if let CanonicalStreamEvent::TextDelta(d) = ev {
                text.push_str(&d);
            }
        }

        assert_eq!(thinking, "Cek kode benefit");
        assert_eq!(text, "Saya cek dulu.");
        assert_eq!(tool_name, "lookup_benefit");
        assert_eq!(tool_args, "{\"code\":\"06\"}");
        assert!(parser.had_tool_calls());
    }

    #[test]
    fn parses_mimo_qwen35_xml_parameter_tool_calls() {
        let mut parser = NativeOutputParser::new();
        let input = "<tool_call><function=list_directory><parameter=path>/Users/test/agentcode</parameter></function></tool_call>";
        let mut events = parser.push(input);
        events.extend(parser.finish());
        assert!(parser.had_tool_calls());
        let mut name = String::new();
        let mut args = String::new();
        for ev in events {
            match ev {
                CanonicalStreamEvent::ToolCallStart { name: n, .. } => name = n,
                CanonicalStreamEvent::ToolCallDelta { arguments_delta, .. } => args.push_str(&arguments_delta),
                _ => {}
            }
        }
        assert_eq!(name, "list_directory");
        assert_eq!(args, "{\"path\":\"/Users/test/agentcode\"}");
    }

    #[test]
    fn extracts_bare_json_tool_call_only_for_declared_tools() {
        let raw = "<think>Check git status</think>\n{\"id\":\"call_native_1\",\"name\":\"terminal\",\"arguments\":{\"command\":\"git status\",\"cd\":\"/tmp\"}}";
        let calls = extract_bare_tool_calls(raw, &["list_directory", "terminal"]);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "terminal");
        assert!(calls[0].1.contains("\"command\":\"git status\""));

        // Must NOT trigger for undeclared tool names
        let none = extract_bare_tool_calls(raw, &["list_directory"]);
        assert!(none.is_empty());
    }

    #[test]
    fn repairs_unescaped_shell_quotes_and_stray_closing_paren_in_tool_json() {
        let raw = r#"The module cache has the key packages cached.
{"name":"terminal","arguments":{"command":"GOFLAGS=-mod=mod go mod download github.com/go-redis/redis/v8 2>&1 | head -20; echo "EXIT=$?"","cd":"/Users/agungpambudi/Development/iseng/agentcode/api","timeout_ms":60000,"allow_hosts":["proxy.golang.org","sum.golang.org"]})"#;
        let calls = extract_bare_tool_calls(raw, &["terminal", "list_directory"]);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "terminal");
        let args: Value = serde_json::from_str(&calls[0].1).expect("repaired args valid json");
        assert_eq!(
            args["command"].as_str().unwrap(),
            r#"GOFLAGS=-mod=mod go mod download github.com/go-redis/redis/v8 2>&1 | head -20; echo "EXIT=$?""#
        );
        assert_eq!(args["timeout_ms"].as_i64().unwrap(), 60000);
    }

    #[test]
    fn parses_multiple_and_duplicate_mistral_tool_calls_and_embedded_xml() {
        let mut p1 = NativeOutputParser::new();
        let mut ev1 = p1.push(
            "[TOOL_CALLS][TOOL_CALLS]find_path[ARGS]{\"glob\":\"*.go\"}[TOOL_CALLS]list_directory[ARGS]{\"path\":\".\"}",
        );
        ev1.extend(p1.finish());
        let names: Vec<String> = ev1
            .into_iter()
            .filter_map(|e| match e {
                CanonicalStreamEvent::ToolCallStart { name, .. } => Some(name),
                _ => None,
            })
            .collect();
        assert_eq!(names, vec!["find_path", "list_directory"]);

        let mut p2 = NativeOutputParser::new();
        let mut ev2 = p2.push(
            "[TOOL_CALLS]I will list the root directory.<tool_call>\n{\"name\":\"list_directory\",\"arguments\":{\"path\":\"agentcode\"}}\n</tool_call>",
        );
        ev2.extend(p2.finish());
        assert!(p2.had_tool_calls());
        let names2: Vec<String> = ev2
            .into_iter()
            .filter_map(|e| match e {
                CanonicalStreamEvent::ToolCallStart { name, .. } => Some(name),
                _ => None,
            })
            .collect();
        assert_eq!(names2, vec!["list_directory"]);
    }

    #[test]
    fn parses_gemma4_native_thought_and_tool_calls() {
        let mut p = NativeOutputParser::new_in_think();
        let input = "Checking Go version<channel|><|tool_call>call:terminal{cd:<|\"|>/tmp/app<|\"|>,command:<|\"|>go version<|\"|>,timeout_ms:5000}<tool_call|>";
        let mut events = p.push(input);
        events.extend(p.finish());
        assert!(p.had_tool_calls());
        let mut thinking = String::new();
        let mut name = String::new();
        let mut args = String::new();
        for ev in events {
            match ev {
                CanonicalStreamEvent::ThinkingDelta(d) => thinking.push_str(&d),
                CanonicalStreamEvent::ToolCallStart { name: n, .. } => name = n,
                CanonicalStreamEvent::ToolCallDelta { arguments_delta, .. } => {
                    args.push_str(&arguments_delta)
                }
                _ => {}
            }
        }
        assert_eq!(thinking, "Checking Go version");
        assert_eq!(name, "terminal");
        let parsed: Value = serde_json::from_str(&args).unwrap();
        assert_eq!(parsed["command"], "go version");
        assert_eq!(parsed["cd"], "/tmp/app");
        assert_eq!(parsed["timeout_ms"], 5000);
    }

    #[test]
    fn parses_deepseek_v3_kimi_k2_glm45_and_harmony_gpt_oss() {
        // 1. DeepSeek V3 / R1 native
        let mut ds = NativeOutputParser::new();
        let mut ev_ds = ds.push(
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>terminal\n```json\n{\"command\":\"go test ./...\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
        );
        ev_ds.extend(ds.finish());
        assert!(ds.had_tool_calls());

        // 2. Kimi-K2
        let mut km = NativeOutputParser::new();
        let mut ev_km = km.push(
            "<|tool_call_begin|>functions.read_file:0<|tool_call_argument_begin|>{\"path\":\"main.go\"}<|tool_call_end|>",
        );
        ev_km.extend(km.finish());
        assert!(km.had_tool_calls());

        // 3. GLM-4.5
        let mut glm = NativeOutputParser::new();
        let mut ev_glm = glm.push(
            "<tool_call>list_directory\n<arg_key>path</arg_key><arg_value>/tmp</arg_value></tool_call>",
        );
        ev_glm.extend(glm.finish());
        assert!(glm.had_tool_calls());

        // 4. OpenAI gpt-oss Harmony
        let mut hm = NativeOutputParser::new();
        let mut ev_hm = hm.push(
            "<|channel|>analysis<|message|>Need git status<|end|><|channel|>commentary to=functions.terminal <|constrain|>json<|message|>{\"command\":\"git status\"}<|call|>",
        );
        ev_hm.extend(hm.finish());
        assert!(hm.had_tool_calls());
        assert!(ev_hm.iter().any(|e| matches!(e, CanonicalStreamEvent::ThinkingDelta(t) if t.contains("Need git status"))));
    }

    #[test]
    fn tool_call_ids_differ_between_responses() {
        let (a, b) = (NativeOutputParser::new(), NativeOutputParser::new_in_think());
        assert_ne!(a.call_id(0), b.call_id(0));
        assert!(a.call_id(1).starts_with("call_") && a.call_id(1).ends_with("_2"));
    }
}
