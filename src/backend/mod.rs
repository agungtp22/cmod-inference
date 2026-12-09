pub mod cluster;
pub mod native_llama;
pub mod nvme_moe;
pub mod openai_upstream;
pub mod parser;
pub mod selfcheck;
pub mod supervisor;

use std::pin::Pin;

use anyhow::Result;
use futures::Stream;
use serde::Serialize;

use crate::ir::{CanonicalRequest, CanonicalResponse, CanonicalStreamEvent};

pub type EventStream = Pin<Box<dyn Stream<Item = Result<CanonicalStreamEvent>> + Send>>;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddingResponse {
    pub model: String,
    pub embeddings: Vec<Vec<f32>>,
    pub prompt_tokens: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendHealth {
    pub ready: bool,
    pub kind: String,
    pub upstream_url: String,
    pub model: String,
    pub detail: Option<String>,
}

pub trait InferenceBackend: Send + Sync {
    fn kind_name(&self) -> &'static str;

    fn default_model(&self) -> &str;

    /// Returns true if the backend itself records fine-grained prefill/decode/request
    /// telemetry directly into `TelemetryStore` (avoiding duplicate protocol-layer logs).
    fn reports_native_telemetry(&self) -> bool {
        false
    }

    fn chat_complete(
        &self,
        req: CanonicalRequest,
    ) -> Pin<Box<dyn std::future::Future<Output = Result<CanonicalResponse>> + Send + '_>>;

    fn chat_stream(
        &self,
        req: CanonicalRequest,
    ) -> Pin<Box<dyn std::future::Future<Output = Result<EventStream>> + Send + '_>>;

    fn health(
        &self,
    ) -> Pin<Box<dyn std::future::Future<Output = BackendHealth> + Send + '_>>;

    fn embeddings(
        &self,
        _model: String,
        _inputs: Vec<String>,
    ) -> Pin<Box<dyn std::future::Future<Output = Result<EmbeddingResponse>> + Send + '_>> {
        Box::pin(async {
            Err(anyhow::anyhow!(
                "Backend ini belum mendukung endpoint /v1/embeddings"
            ))
        })
    }
}
