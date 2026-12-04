use axum::http::HeaderMap;

use crate::ir::PriorityLane;

pub use cmod_auth::{authorize, extract_api_key, resolve_tenant_id};

/// Read priority lane hint from `X-Cmod-Priority` header (defaults to `Interactive`).
pub fn extract_priority(headers: &HeaderMap) -> PriorityLane {
    match headers
        .get("x-cmod-priority")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("batch") | Some("background") | Some("low") => PriorityLane::Batch,
        _ => PriorityLane::Interactive,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn accepts_both_bearer_and_x_api_key() {
        let keys = vec!["secret-123".to_string()];

        let mut h_oai = HeaderMap::new();
        h_oai.insert("authorization", HeaderValue::from_static("Bearer secret-123"));
        assert!(authorize(&h_oai, &keys));

        let mut h_ant = HeaderMap::new();
        h_ant.insert("x-api-key", HeaderValue::from_static("secret-123"));
        assert!(authorize(&h_ant, &keys));

        let mut h_bad = HeaderMap::new();
        h_bad.insert("x-api-key", HeaderValue::from_static("wrong-key"));
        assert!(!authorize(&h_bad, &keys));
    }

    #[test]
    fn isolates_kv_cache_tenant_id_by_api_key_and_sub_tenant() {
        let keys = vec!["key-alpha".to_string(), "key-beta".to_string()];

        let mut h_a = HeaderMap::new();
        h_a.insert("authorization", HeaderValue::from_static("Bearer key-alpha"));
        let mut h_b = HeaderMap::new();
        h_b.insert("authorization", HeaderValue::from_static("Bearer key-beta"));

        let t_a = resolve_tenant_id(&h_a, &keys);
        let t_b = resolve_tenant_id(&h_b, &keys);
        assert!(t_a.starts_with("k_"));
        assert_ne!(t_a, t_b);

        // Even with the same X-Cmod-Tenant header, different API keys remain isolated
        h_a.insert("x-cmod-tenant", HeaderValue::from_static("finance"));
        h_b.insert("x-cmod-tenant", HeaderValue::from_static("finance"));
        assert_ne!(resolve_tenant_id(&h_a, &keys), resolve_tenant_id(&h_b, &keys));

        // Open localhost mode defaults to "default"
        let h_local = HeaderMap::new();
        assert_eq!(resolve_tenant_id(&h_local, &[]), "default");
    }
}
