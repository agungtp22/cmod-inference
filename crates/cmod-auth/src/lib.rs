//! API-key checks and tenant ids. Shared by the inference engine and cmod-studio so both
//! accept the same keys and partition data the same way.

use http::HeaderMap;
use sha2::{Digest, Sha256};

/// Constant-time byte comparison to prevent timing side-channels on API keys.
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Extract API key from either OpenAI (`Authorization: Bearer ...`) or Anthropic (`x-api-key: ...`).
pub fn extract_api_key(headers: &HeaderMap) -> Option<&str> {
    if let Some(val) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed);
        }
    }
    if let Some(val) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        let trimmed = val.trim();
        if let Some(token) = trimmed
            .strip_prefix("Bearer ")
            .or_else(|| trimmed.strip_prefix("bearer "))
        {
            let token = token.trim();
            if !token.is_empty() {
                return Some(token);
            }
        }
    }
    None
}

/// Validate request API key against configured keys. Empty configured key list means open localhost mode.
pub fn authorize(headers: &HeaderMap, configured_keys: &[String]) -> bool {
    if configured_keys.is_empty() {
        return true;
    }
    let Some(provided) = extract_api_key(headers) else {
        return false;
    };
    configured_keys
        .iter()
        .any(|expected| ct_eq(provided.as_bytes(), expected.as_bytes()))
}

fn sanitize_tenant_segment(raw: &str) -> String {
    raw.trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(32)
        .collect()
}

/// Derive a deterministic, isolated tenant identifier for L1/L2/L3 KV-Cache partitioning.
/// - When `--api-key` is configured: hashes the authenticated API key (`k_<sha256[..12]>`) so
///   different API keys can never share or probe each other's KV-cache. Optional `X-Cmod-Tenant`
///   header further sub-partitions within that key (`k_<hash>_<subtenant>`).
/// - When `--api-key` is empty (open localhost): uses sanitized `X-Cmod-Tenant` if present,
///   otherwise `"default"`.
pub fn resolve_tenant_id(headers: &HeaderMap, configured_keys: &[String]) -> String {
    let sub_tenant = headers
        .get("x-cmod-tenant")
        .and_then(|v| v.to_str().ok())
        .map(sanitize_tenant_segment)
        .filter(|s| !s.is_empty());

    if !configured_keys.is_empty() {
        if let Some(key) = extract_api_key(headers) {
            let mut hasher = Sha256::new();
            hasher.update(key.as_bytes());
            let hex = format!("{:x}", hasher.finalize());
            let key_fp = &hex[..12];
            return match sub_tenant {
                Some(sub) => format!("k_{key_fp}_{sub}"),
                None => format!("k_{key_fp}"),
            };
        }
    }

    sub_tenant.unwrap_or_else(|| "default".to_string())
}
