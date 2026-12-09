//! Startup self-check: a few greedy prompts with one right answer, run before the server takes
//! requests. On a machine with faulty RAM, weights have been corrupted on their way to VRAM
//! (one start answered "I!!!!!!…" to an easy question until the next restart); this catches it
//! before anyone is served.

use std::path::PathBuf;

use anyhow::{bail, Result};

use crate::backend::InferenceBackend;
use crate::ir::{
    CanonicalMessage, CanonicalRequest, ContentPart, PriorityLane, ResponseFormat, Role, SamplingParams,
};

/// (prompt, expected substring, lowercase)
const CHECKS: &[(&str, &str)] = &[
    ("Apa ibu kota Jepang? Jawab dengan satu kata saja.", "tokyo"),
    ("What is the capital of France? Answer with one word.", "paris"),
    ("Berapa 17 + 25? Jawab dengan angka saja.", "42"),
];

/// Runs every check; the error lists each wrong answer.
pub async fn run(backend: &dyn InferenceBackend) -> Result<()> {
    let fake = std::env::var("CMOD_SELFCHECK_FAKE_FAIL").is_ok_and(|v| v == "1");
    let mut bad = Vec::new();
    for (i, (prompt, want)) in CHECKS.iter().enumerate() {
        let req = CanonicalRequest {
            request_id: format!("selfcheck-{i}"),
            model: backend.default_model().to_string(),
            system: Vec::new(),
            messages: vec![CanonicalMessage { role: Role::User, parts: vec![ContentPart::Text { text: prompt.to_string() }] }],
            tools: Vec::new(),
            tool_choice: None,
            response_format: ResponseFormat::Text,
            sampling: SamplingParams { temperature: Some(0.0), max_tokens: Some(16), non_thinking: true, ..Default::default() },
            stream: false,
            priority: PriorityLane::Interactive,
            prefix_hash: String::new(),
            tenant_id: "selfcheck".into(),
            assigned_slot: None,
        };
        let text = backend.chat_complete(req).await?.text;
        if fake || !text.to_lowercase().contains(want) {
            bad.push(format!("{prompt:?} -> {:?} (harus memuat {want:?})", text.chars().take(80).collect::<String>()));
        }
    }
    if !bad.is_empty() {
        bail!("{}", bad.join("; "));
    }
    Ok(())
}

fn counter_path(port: u16) -> PathBuf {
    std::env::temp_dir().join(format!("cmod-selfcheck-{port}.fail"))
}

/// Consecutive failed self-checks for this port, including the one just recorded.
pub fn record_failure(port: u16) -> u32 {
    let p = counter_path(port);
    let n = std::fs::read_to_string(&p).ok().and_then(|s| s.trim().parse::<u32>().ok()).unwrap_or(0) + 1;
    let _ = std::fs::write(&p, n.to_string());
    n
}

pub fn clear_failures(port: u16) {
    let _ = std::fs::remove_file(counter_path(port));
}
