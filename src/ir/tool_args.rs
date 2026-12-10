//! Schema-aware repair of tool-call arguments produced by native output parsers.
//!
//! XML-style tool calls (`<parameter=cardno>5000202531064279</parameter>`, Qwen/MiMo) carry raw
//! text, and the parser has no schema, so numeric-looking text becomes a JSON number. A tool
//! whose schema says `"type": "string"` (card numbers, IDs, codes) then rejects the call — the
//! model retries, gives up, and tells the user the record does not exist. This module converts
//! such values back to strings using the request's tool schemas.

use std::collections::HashMap;

use serde_json::Value;

use super::{CanonicalStreamEvent, CanonicalToolCall, ToolDefinition};

fn type_allows(schema: &Value, ty: &str) -> bool {
    match schema.get("type") {
        Some(Value::String(t)) => t == ty,
        Some(Value::Array(ts)) => ts.iter().any(|t| t.as_str() == Some(ty)),
        _ => false,
    }
}

/// Wants a string and does not also accept the value's current JSON type.
fn wants_string_only(schema: &Value, v: &Value) -> bool {
    if !type_allows(schema, "string") {
        return false;
    }
    match v {
        Value::Number(n) => {
            !(type_allows(schema, "number") || (n.is_i64() || n.is_u64()) && type_allows(schema, "integer"))
        }
        Value::Bool(_) => !type_allows(schema, "boolean"),
        _ => false,
    }
}

/// Recursively rewrites numbers/booleans to strings wherever `schema` only allows a string.
pub fn coerce_to_schema(v: &mut Value, schema: &Value) {
    match v {
        Value::Object(map) => {
            let Some(props) = schema.get("properties").and_then(Value::as_object) else {
                return;
            };
            for (k, val) in map.iter_mut() {
                if let Some(ps) = props.get(k) {
                    coerce_to_schema(val, ps);
                }
            }
        }
        Value::Array(items) => {
            if let Some(is) = schema.get("items") {
                for it in items.iter_mut() {
                    coerce_to_schema(it, is);
                }
            }
        }
        Value::Number(_) | Value::Bool(_) if wants_string_only(schema, v) => {
            *v = Value::String(v.to_string());
        }
        _ => {}
    }
}

/// Applies [`coerce_to_schema`] to tool calls in a response or event stream.
#[derive(Default)]
pub struct ToolArgCoercer {
    schemas: HashMap<String, Value>,
    names: HashMap<usize, String>,
}

impl ToolArgCoercer {
    pub fn new(tools: &[ToolDefinition]) -> Self {
        Self {
            schemas: tools.iter().map(|t| (t.name.clone(), t.input_schema.clone())).collect(),
            names: HashMap::new(),
        }
    }

    pub fn fix_call(&self, tc: &mut CanonicalToolCall) {
        if let Some(schema) = self.schemas.get(&tc.name) {
            coerce_to_schema(&mut tc.arguments, schema);
        }
    }

    /// Native backends send each call's arguments as one complete JSON delta; those are fixed.
    /// Partial fragments (upstream proxies) do not parse on their own and pass through unchanged.
    pub fn fix_event(&mut self, ev: CanonicalStreamEvent) -> CanonicalStreamEvent {
        match ev {
            CanonicalStreamEvent::ToolCallStart { index, id, name } => {
                self.names.insert(index, name.clone());
                CanonicalStreamEvent::ToolCallStart { index, id, name }
            }
            CanonicalStreamEvent::ToolCallDelta { index, arguments_delta } => {
                let schema = self.names.get(&index).and_then(|n| self.schemas.get(n));
                let fixed = schema.and_then(|schema| {
                    let mut v: Value = serde_json::from_str(&arguments_delta).ok()?;
                    if !v.is_object() {
                        return None;
                    }
                    let before = v.clone();
                    coerce_to_schema(&mut v, schema);
                    (v != before).then(|| serde_json::to_string(&v).ok()).flatten()
                });
                CanonicalStreamEvent::ToolCallDelta { index, arguments_delta: fixed.unwrap_or(arguments_delta) }
            }
            other => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> Vec<ToolDefinition> {
        vec![ToolDefinition {
            name: "get_member".into(),
            description: None,
            input_schema: json!({
                "type": "object",
                "properties": {
                    "cardno": { "type": "string" },
                    "use_v2": { "type": "boolean" },
                    "page": { "type": "integer" },
                    "id": { "type": ["string", "integer"] },
                    "codes": { "type": "array", "items": { "type": "string" } },
                    "filter": { "type": "object", "properties": { "plan_id": { "type": "string" } } }
                }
            }),
        }]
    }

    #[test]
    fn coerces_numbers_to_strings_only_where_schema_requires() {
        let mut c = ToolArgCoercer::new(&tools());
        let start = c.fix_event(CanonicalStreamEvent::ToolCallStart { index: 0, id: "c".into(), name: "get_member".into() });
        assert!(matches!(start, CanonicalStreamEvent::ToolCallStart { .. }));
        let ev = c.fix_event(CanonicalStreamEvent::ToolCallDelta {
            index: 0,
            arguments_delta: r#"{"cardno":5000202531064279,"use_v2":true,"page":2,"id":7,"codes":[1,"x"],"filter":{"plan_id":1}}"#.into(),
        });
        let CanonicalStreamEvent::ToolCallDelta { arguments_delta, .. } = ev else { panic!() };
        let v: Value = serde_json::from_str(&arguments_delta).unwrap();
        assert_eq!(v["cardno"], json!("5000202531064279"));
        assert_eq!(v["use_v2"], json!(true));
        assert_eq!(v["page"], json!(2));
        assert_eq!(v["id"], json!(7));
        assert_eq!(v["codes"], json!(["1", "x"]));
        assert_eq!(v["filter"]["plan_id"], json!("1"));
    }

    #[test]
    fn leaves_partial_fragments_and_unknown_tools_alone() {
        let mut c = ToolArgCoercer::new(&tools());
        c.fix_event(CanonicalStreamEvent::ToolCallStart { index: 0, id: "c".into(), name: "get_member".into() });
        let frag = r#"{"cardno":50002"#;
        let CanonicalStreamEvent::ToolCallDelta { arguments_delta, .. } =
            c.fix_event(CanonicalStreamEvent::ToolCallDelta { index: 0, arguments_delta: frag.into() })
        else { panic!() };
        assert_eq!(arguments_delta, frag);

        let mut tc = CanonicalToolCall { id: "x".into(), name: "other".into(), arguments: json!({"cardno": 1}) };
        c.fix_call(&mut tc);
        assert_eq!(tc.arguments, json!({"cardno": 1}));
        let mut tc = CanonicalToolCall { id: "x".into(), name: "get_member".into(), arguments: json!({"cardno": 12}) };
        c.fix_call(&mut tc);
        assert_eq!(tc.arguments, json!({"cardno": "12"}));
    }
}
