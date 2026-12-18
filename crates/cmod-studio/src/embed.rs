//! Local multilingual text embedding (**BAAI/bge-m3**, 1024-dim) and
//! Stage-2 cross-encoder reranking (**BAAI/bge-reranker-v2-m3**).
//!
//! - When `CMOD_EMBED_URL` (e.g. `http://127.0.0.1:8798`) is configured, delegates to the
//!   dedicated GPU microservice (`cmod-embed.service` running FP16 Tensor Cores on RTX 3090)
//!   with zero CUDA-context conflict against `cmod-inference`.
//! - Falls back seamlessly to in-process CPU ONNX Runtime (`model_quantized.onnx`) if
//!   `CMOD_EMBED_URL` is unset or unreachable.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, RwLock};
use std::time::Duration;

use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;
use serde_json::json;
use tokenizers::Tokenizer;
use tokio::sync::OnceCell;

const DEFAULT_HF_BASE: &str = "https://huggingface.co";
const DEFAULT_EMBED_REPO: &str = "onnx-community/bge-m3-ONNX";
const DEFAULT_RERANK_REPO: &str = "onnx-community/bge-reranker-v2-m3-ONNX";
const MODEL_FILE_CPU: &str = "onnx/model_quantized.onnx";
const TOKENIZER_FILE: &str = "tokenizer.json";
const EMBED_MAX_SEQ_LEN: usize = 384;
const EMBED_BATCH_SIZE: usize = 16;
const RERANK_MAX_SEQ_LEN: usize = 384;
const RERANK_BATCH_SIZE: usize = 16;
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(600);
const RPC_TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Debug, Clone)]
pub struct EmbedConfig {
    pub enabled: bool,
    pub model_name: String,
    pub repo: String,
    pub expected_dim: usize,
    pub use_cls_pooling: bool,
    pub use_e5_prefix: bool,
    pub model_dir: PathBuf,
    pub model_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub auto_download: bool,
    pub hf_base: String,
    pub threads: usize,
    pub remote_url: Option<String>,
}

impl Default for EmbedConfig {
    fn default() -> Self {
        let model_dir = PathBuf::from("/tmp/cmod-studio-embed/bge-m3");
        Self {
            enabled: false,
            model_name: "bge-m3".to_string(),
            repo: DEFAULT_EMBED_REPO.to_string(),
            expected_dim: 1024,
            use_cls_pooling: true,
            use_e5_prefix: false,
            model_path: model_dir.join("model_quantized.onnx"),
            tokenizer_path: model_dir.join("tokenizer.json"),
            model_dir,
            auto_download: false,
            hf_base: DEFAULT_HF_BASE.to_string(),
            threads: 4,
            remote_url: None,
        }
    }
}

impl EmbedConfig {
    pub fn from_env(data_dir: &Path) -> Self {
        let var = |k: &str| {
            std::env::var(k)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        let enabled = !matches!(var("CMOD_EMBED").as_deref(), Some("0" | "false" | "off" | "no"));
        let repo = var("CMOD_EMBED_REPO").unwrap_or_else(|| DEFAULT_EMBED_REPO.to_string());
        let is_e5 = repo.to_ascii_lowercase().contains("e5");
        let model_name = if is_e5 {
            "multilingual-e5-small".to_string()
        } else {
            "bge-m3".to_string()
        };
        let expected_dim = var("CMOD_EMBED_DIM")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(if is_e5 { 384 } else { 1024 });
        let model_dir = var("CMOD_EMBED_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| data_dir.join("embed").join(&model_name));
        let auto_download = !matches!(
            var("CMOD_EMBED_AUTO_DOWNLOAD").as_deref(),
            Some("0" | "false" | "off" | "no")
        );
        let hf_base = var("CMOD_HF_BASE")
            .map(|u| u.trim_end_matches('/').to_string())
            .unwrap_or_else(|| DEFAULT_HF_BASE.to_string());
        let threads = var("CMOD_EMBED_THREADS")
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(1, 16))
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get().clamp(2, 8))
                    .unwrap_or(4)
            });
        let remote_url = var("CMOD_EMBED_URL").map(|u| u.trim_end_matches('/').to_string());
        let model_path = model_dir.join("model_quantized.onnx");
        let tokenizer_path = model_dir.join("tokenizer.json");
        let ready = remote_url.is_some() || (model_path.is_file() && tokenizer_path.is_file());
        tracing::info!(
            enabled = enabled,
            model = %model_name,
            dim = expected_dim,
            remote_url = ?remote_url,
            ready = ready,
            "cmod-studio: embedding engine configured"
        );
        Self {
            enabled,
            model_name,
            repo,
            expected_dim,
            use_cls_pooling: !is_e5,
            use_e5_prefix: is_e5,
            model_dir,
            model_path,
            tokenizer_path,
            auto_download,
            hf_base,
            threads,
            remote_url,
        }
    }

    pub fn is_ready(&self) -> bool {
        self.remote_url.is_some() || (self.model_path.is_file() && self.tokenizer_path.is_file())
    }

    pub fn expected_blob_bytes(&self) -> usize {
        self.expected_dim * 4
    }
}

#[derive(Debug, Clone)]
pub struct RerankConfig {
    pub enabled: bool,
    pub model_name: String,
    pub repo: String,
    pub model_dir: PathBuf,
    pub model_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub auto_download: bool,
    pub hf_base: String,
    pub threads: usize,
    pub remote_url: Option<String>,
}

impl Default for RerankConfig {
    fn default() -> Self {
        let model_dir = PathBuf::from("/tmp/cmod-studio-rerank/bge-reranker-v2-m3");
        Self {
            enabled: false,
            model_name: "bge-reranker-v2-m3".to_string(),
            repo: DEFAULT_RERANK_REPO.to_string(),
            model_path: model_dir.join("model_quantized.onnx"),
            tokenizer_path: model_dir.join("tokenizer.json"),
            model_dir,
            auto_download: false,
            hf_base: DEFAULT_HF_BASE.to_string(),
            threads: 4,
            remote_url: None,
        }
    }
}

impl RerankConfig {
    pub fn from_env(data_dir: &Path) -> Self {
        let var = |k: &str| {
            std::env::var(k)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        let enabled = !matches!(var("CMOD_RERANK").as_deref(), Some("0" | "false" | "off" | "no"));
        let repo = var("CMOD_RERANK_REPO").unwrap_or_else(|| DEFAULT_RERANK_REPO.to_string());
        let model_name = "bge-reranker-v2-m3".to_string();
        let model_dir = var("CMOD_RERANK_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| data_dir.join("rerank").join(&model_name));
        let auto_download = !matches!(
            var("CMOD_EMBED_AUTO_DOWNLOAD").as_deref(),
            Some("0" | "false" | "off" | "no")
        );
        let hf_base = var("CMOD_HF_BASE")
            .map(|u| u.trim_end_matches('/').to_string())
            .unwrap_or_else(|| DEFAULT_HF_BASE.to_string());
        let threads = var("CMOD_EMBED_THREADS")
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(1, 16))
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get().clamp(2, 8))
                    .unwrap_or(4)
            });
        let remote_url = var("CMOD_EMBED_URL").map(|u| u.trim_end_matches('/').to_string());
        let model_path = model_dir.join("model_quantized.onnx");
        let tokenizer_path = model_dir.join("tokenizer.json");
        let ready = remote_url.is_some() || (model_path.is_file() && tokenizer_path.is_file());
        tracing::info!(
            enabled = enabled,
            model = %model_name,
            remote_url = ?remote_url,
            ready = ready,
            "cmod-studio: reranker engine configured"
        );
        Self {
            enabled,
            model_name,
            repo,
            model_dir,
            model_path,
            tokenizer_path,
            auto_download,
            hf_base,
            threads,
            remote_url,
        }
    }

    pub fn is_ready(&self) -> bool {
        self.remote_url.is_some() || (self.model_path.is_file() && self.tokenizer_path.is_file())
    }
}

struct LoadedOnnx {
    session: Mutex<Session>,
    tokenizer: Tokenizer,
}

async fn download_hf_files(
    hf_base: &str,
    repo: &str,
    model_dir: &Path,
    model_path: &Path,
    tokenizer_path: &Path,
    auto_download: bool,
    label: &str,
) -> Result<(), String> {
    if model_path.is_file() && tokenizer_path.is_file() {
        return Ok(());
    }
    if !auto_download {
        return Err(format!(
            "{label} model not found in {} (and CMOD_EMBED_AUTO_DOWNLOAD=0)",
            model_dir.display()
        ));
    }
    tokio::fs::create_dir_all(model_dir)
        .await
        .map_err(|e| format!("mkdir {label} dir: {e}"))?;

    let client = reqwest::Client::builder()
        .timeout(DOWNLOAD_TIMEOUT)
        .build()
        .map_err(|e| e.to_string())?;

    for (remote, local) in [(MODEL_FILE_CPU, model_path), (TOKENIZER_FILE, tokenizer_path)] {
        if local.is_file() {
            continue;
        }
        let url = format!("{hf_base}/{repo}/resolve/main/{remote}");
        tracing::info!(%url, dst = %local.display(), "cmod-studio: downloading {label}");
        let resp = client
            .get(&url)
            .send()
            .await
            .map_err(|e| format!("download {remote}: {e}"))?
            .error_for_status()
            .map_err(|e| format!("download {remote}: {e}"))?;
        let bytes = resp.bytes().await.map_err(|e| format!("read {remote}: {e}"))?;
        let tmp = local.with_extension("part");
        tokio::fs::write(&tmp, &bytes)
            .await
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
        tokio::fs::rename(&tmp, local)
            .await
            .map_err(|e| format!("rename {}: {e}", local.display()))?;
    }
    Ok(())
}

fn load_onnx_blocking(model_path: PathBuf, tok_path: PathBuf, threads: usize, label: &str) -> Result<LoadedOnnx, String> {
    let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| format!("load {label} tokenizer: {e}"))?;
    let session = Session::builder()
        .map_err(|e| format!("ort builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("ort opt: {e}"))?
        .with_intra_threads(threads)
        .map_err(|e| format!("ort threads: {e}"))?
        .commit_from_file(&model_path)
        .map_err(|e| format!("load {label} onnx {}: {e}", model_path.display()))?;
    tracing::info!(model = %model_path.display(), device = "cpu", "cmod-studio: loaded {label} ONNX on CPU");
    Ok(LoadedOnnx {
        session: Mutex::new(session),
        tokenizer,
    })
}

#[derive(Deserialize)]
struct RemoteEmbedResp {
    embeddings: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct RemoteRerankResp {
    scores: Vec<f32>,
}

pub struct RerankEngine {
    pub config: RerankConfig,
    http: reqwest::Client,
    loaded: OnceCell<LoadedOnnx>,
}

impl Default for RerankEngine {
    fn default() -> Self {
        Self::new(RerankConfig::default())
    }
}

impl RerankEngine {
    pub fn new(config: RerankConfig) -> Self {
        let http = reqwest::Client::builder()
            .timeout(RPC_TIMEOUT)
            .build()
            .unwrap_or_default();
        Self {
            config,
            http,
            loaded: OnceCell::new(),
        }
    }

    async fn get_loaded(&self) -> Result<&LoadedOnnx, String> {
        if !self.config.enabled {
            return Err("local reranker is disabled".into());
        }
        self.loaded
            .get_or_try_init(|| async {
                download_hf_files(
                    &self.config.hf_base,
                    &self.config.repo,
                    &self.config.model_dir,
                    &self.config.model_path,
                    &self.config.tokenizer_path,
                    self.config.auto_download,
                    &self.config.model_name,
                )
                .await?;
                let mp = self.config.model_path.clone();
                let tp = self.config.tokenizer_path.clone();
                let threads = self.config.threads;
                let name = self.config.model_name.clone();
                tokio::task::spawn_blocking(move || load_onnx_blocking(mp, tp, threads, &name))
                    .await
                    .map_err(|e| e.to_string())?
            })
            .await
    }

    /// Scores `(query, passage)` pairs with the cross-encoder reranker, returning sigmoid probabilities in `(0, 1)`.
    pub async fn score_pairs(&self, query: &str, passages: &[String]) -> Result<Vec<f32>, String> {
        if passages.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(ref base) = self.config.remote_url {
            let url = format!("{base}/rerank");
            match self
                .http
                .post(&url)
                .json(&json!({ "query": query.trim(), "passages": passages }))
                .send()
                .await
            {
                Ok(resp) if resp.status().is_success() => {
                    if let Ok(parsed) = resp.json::<RemoteRerankResp>().await {
                        if parsed.scores.len() == passages.len() {
                            return Ok(parsed.scores);
                        }
                    }
                }
                Ok(resp) => {
                    tracing::warn!(status = %resp.status(), "cmod-studio: remote GPU rerank HTTP error, falling back to CPU");
                }
                Err(e) => {
                    tracing::warn!(error = %e, "cmod-studio: remote GPU rerank unreachable, falling back to CPU");
                }
            }
        }
        let loaded = self.get_loaded().await?;
        let q = query.trim().to_string();
        let mut all = Vec::with_capacity(passages.len());
        for chunk in passages.chunks(RERANK_BATCH_SIZE) {
            let scores = tokio::task::block_in_place(|| rerank_mini_batch(loaded, &q, chunk))?;
            all.extend(scores);
        }
        Ok(all)
    }
}

fn rerank_mini_batch(loaded: &LoadedOnnx, query: &str, passages: &[String]) -> Result<Vec<f32>, String> {
    let mut encodings = Vec::with_capacity(passages.len());
    let mut max_len = 1usize;
    for p in passages {
        let enc = loaded
            .tokenizer
            .encode((query, p.as_str()), true)
            .map_err(|e| format!("rerank tokenize: {e}"))?;
        let len = enc.get_ids().len().min(RERANK_MAX_SEQ_LEN);
        if len > max_len {
            max_len = len;
        }
        encodings.push(enc);
    }

    let bsz = encodings.len();
    let total = bsz * max_len;
    let mut input_ids = vec![1i64; total];
    let mut attention_mask = vec![0i64; total];
    let mut token_type_ids = vec![0i64; total];

    for (b, enc) in encodings.iter().enumerate() {
        let ids = enc.get_ids();
        let mask = enc.get_attention_mask();
        let n = ids.len().min(max_len);
        let off = b * max_len;
        for j in 0..n {
            input_ids[off + j] = ids[j] as i64;
            attention_mask[off + j] = mask[j] as i64;
            token_type_ids[off + j] = 0;
        }
    }

    let t_ids = Tensor::from_array(([bsz, max_len], input_ids))
        .map_err(|e| format!("rerank tensor input_ids: {e}"))?;
    let t_mask = Tensor::from_array(([bsz, max_len], attention_mask))
        .map_err(|e| format!("rerank tensor attention_mask: {e}"))?;
    let t_type = Tensor::from_array(([bsz, max_len], token_type_ids))
        .map_err(|e| format!("rerank tensor token_type_ids: {e}"))?;

    let mut session = loaded
        .session
        .lock()
        .map_err(|_| "rerank session lock poisoned".to_string())?;
    let needs_type_ids = session.inputs.iter().any(|i| i.name == "token_type_ids");
    let outputs = if needs_type_ids {
        session
            .run(ort::inputs!["input_ids" => t_ids, "attention_mask" => t_mask, "token_type_ids" => t_type])
            .map_err(|e| format!("rerank ort run: {e}"))?
    } else {
        session
            .run(ort::inputs!["input_ids" => t_ids, "attention_mask" => t_mask])
            .map_err(|e| format!("rerank ort run: {e}"))?
    };

    let (shape, data) = extract_f32_tensor(&outputs[0])
        .map_err(|e| format!("extract rerank logits: {e}"))?;
    let stride = if shape.len() == 2 {
        shape[1] as usize
    } else if shape.len() == 1 {
        1
    } else {
        return Err(format!("unexpected rerank output shape: {:?}", shape));
    };
    if shape[0] as usize != bsz || stride == 0 {
        return Err(format!("unexpected rerank output shape: {:?}", shape));
    }

    let mut scores = Vec::with_capacity(bsz);
    for b in 0..bsz {
        let logit = data[b * stride];
        let prob = 1.0f32 / (1.0f32 + (-logit).exp());
        scores.push(prob);
    }
    Ok(scores)
}

pub struct EmbedEngine {
    pub config: EmbedConfig,
    pub rerank: RerankEngine,
    pub vec_cache: VecCache,
    http: reqwest::Client,
    loaded: OnceCell<LoadedOnnx>,
}

impl Default for EmbedEngine {
    fn default() -> Self {
        Self::new(EmbedConfig::default(), RerankConfig::default())
    }
}

impl EmbedEngine {
    pub fn from_env(data_dir: &Path) -> Self {
        Self::new(EmbedConfig::from_env(data_dir), RerankConfig::from_env(data_dir))
    }

    pub fn new(config: EmbedConfig, rerank_config: RerankConfig) -> Self {
        let http = reqwest::Client::builder()
            .timeout(RPC_TIMEOUT)
            .build()
            .unwrap_or_default();
        let dim = config.expected_dim;
        Self {
            config,
            rerank: RerankEngine::new(rerank_config),
            vec_cache: VecCache::new(dim),
            http,
            loaded: OnceCell::new(),
        }
    }

    pub fn device_label(&self) -> String {
        if self.config.remote_url.is_some() {
            "cuda:1".to_string()
        } else {
            "cpu".to_string()
        }
    }

    async fn get_loaded(&self) -> Result<&LoadedOnnx, String> {
        if !self.config.enabled {
            return Err("local embedding is disabled".into());
        }
        self.loaded
            .get_or_try_init(|| async {
                download_hf_files(
                    &self.config.hf_base,
                    &self.config.repo,
                    &self.config.model_dir,
                    &self.config.model_path,
                    &self.config.tokenizer_path,
                    self.config.auto_download,
                    &self.config.model_name,
                )
                .await?;
                let mp = self.config.model_path.clone();
                let tp = self.config.tokenizer_path.clone();
                let threads = self.config.threads;
                let name = self.config.model_name.clone();
                tokio::task::spawn_blocking(move || load_onnx_blocking(mp, tp, threads, &name))
                    .await
                    .map_err(|e| e.to_string())?
            })
            .await
    }

    /// Embeds a search query.
    pub async fn embed_query(&self, query: &str) -> Result<Vec<f32>, String> {
        let text = if self.config.use_e5_prefix {
            format!("query: {}", query.trim())
        } else {
            query.trim().to_string()
        };
        let mut out = self.embed_batch_raw(vec![text]).await?;
        out.pop().ok_or_else(|| "empty embedding output".into())
    }

    /// Embeds a batch of document passages.
    pub async fn embed_passages(&self, passages: &[String]) -> Result<Vec<Vec<f32>>, String> {
        let texts: Vec<String> = passages
            .iter()
            .map(|p| {
                if self.config.use_e5_prefix {
                    format!("passage: {}", p.trim())
                } else {
                    p.trim().to_string()
                }
            })
            .collect();
        self.embed_batch_raw(texts).await
    }

    async fn embed_batch_raw(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, String> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(ref base) = self.config.remote_url {
            let url = format!("{base}/embed");
            match self
                .http
                .post(&url)
                .json(&json!({ "texts": &texts }))
                .send()
                .await
            {
                Ok(resp) if resp.status().is_success() => {
                    if let Ok(parsed) = resp.json::<RemoteEmbedResp>().await {
                        if parsed.embeddings.len() == texts.len() {
                            return Ok(parsed.embeddings);
                        }
                    }
                }
                Ok(resp) => {
                    tracing::warn!(status = %resp.status(), "cmod-studio: remote GPU embed HTTP error, falling back to CPU");
                }
                Err(e) => {
                    tracing::warn!(error = %e, "cmod-studio: remote GPU embed unreachable, falling back to CPU");
                }
            }
        }
        let loaded = self.get_loaded().await?;
        let use_cls = self.config.use_cls_pooling;
        let mut all = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(EMBED_BATCH_SIZE) {
            let batch_vecs = tokio::task::block_in_place(|| encode_mini_batch(loaded, chunk, use_cls))?;
            all.extend(batch_vecs);
        }
        Ok(all)
    }
}

fn encode_mini_batch(loaded: &LoadedOnnx, texts: &[String], use_cls: bool) -> Result<Vec<Vec<f32>>, String> {
    let mut encodings = Vec::with_capacity(texts.len());
    let mut max_len = 1usize;
    for t in texts {
        let enc = loaded
            .tokenizer
            .encode(t.as_str(), true)
            .map_err(|e| format!("tokenize: {e}"))?;
        let len = enc.get_ids().len().min(EMBED_MAX_SEQ_LEN);
        if len > max_len {
            max_len = len;
        }
        encodings.push(enc);
    }

    let bsz = encodings.len();
    let total = bsz * max_len;
    let mut input_ids = vec![1i64; total];
    let mut attention_mask = vec![0i64; total];
    let mut token_type_ids = vec![0i64; total];

    for (b, enc) in encodings.iter().enumerate() {
        let ids = enc.get_ids();
        let mask = enc.get_attention_mask();
        let n = ids.len().min(max_len);
        let off = b * max_len;
        for j in 0..n {
            input_ids[off + j] = ids[j] as i64;
            attention_mask[off + j] = mask[j] as i64;
            token_type_ids[off + j] = 0;
        }
    }

    let t_ids = Tensor::from_array(([bsz, max_len], input_ids))
        .map_err(|e| format!("tensor input_ids: {e}"))?;
    let t_mask = Tensor::from_array(([bsz, max_len], attention_mask.clone()))
        .map_err(|e| format!("tensor attention_mask: {e}"))?;
    let t_type = Tensor::from_array(([bsz, max_len], token_type_ids))
        .map_err(|e| format!("tensor token_type_ids: {e}"))?;

    let mut session = loaded.session.lock().map_err(|_| "embed session lock poisoned".to_string())?;
    let needs_type_ids = session.inputs.iter().any(|i| i.name == "token_type_ids");
    let outputs = if needs_type_ids {
        session
            .run(ort::inputs!["input_ids" => t_ids, "attention_mask" => t_mask, "token_type_ids" => t_type])
            .map_err(|e| format!("ort run: {e}"))?
    } else {
        session
            .run(ort::inputs!["input_ids" => t_ids, "attention_mask" => t_mask])
            .map_err(|e| format!("ort run: {e}"))?
    };

    let (shape, data) = extract_f32_tensor(&outputs[0])
        .map_err(|e| format!("extract output tensor: {e}"))?;

    let mut results = Vec::with_capacity(bsz);
    if shape.len() == 2 && shape[0] as usize == bsz {
        let dim = shape[1] as usize;
        for b in 0..bsz {
            let mut vec = data[b * dim..(b + 1) * dim].to_vec();
            l2_normalize(&mut vec);
            results.push(vec);
        }
        return Ok(results);
    }

    if shape.len() != 3 || shape[0] as usize != bsz || shape[1] as usize != max_len {
        return Err(format!("unexpected embedding output shape: {:?}", shape));
    }
    let dim = shape[2] as usize;

    for b in 0..bsz {
        let mut vec = if use_cls {
            let base = (b * max_len) * dim;
            data[base..base + dim].to_vec()
        } else {
            let mut v = vec![0.0f32; dim];
            let mut weight_sum = 0.0f32;
            for j in 0..max_len {
                let m = attention_mask[b * max_len + j] as f32;
                if m <= 0.0 {
                    continue;
                }
                weight_sum += m;
                let base = (b * max_len + j) * dim;
                for d in 0..dim {
                    v[d] += data[base + d] * m;
                }
            }
            let inv = if weight_sum > 0.0 { 1.0 / weight_sum } else { 1.0 };
            for x in &mut v {
                *x *= inv;
            }
            v
        };
        l2_normalize(&mut vec);
        results.push(vec);
    }
    Ok(results)
}

fn extract_f32_tensor(val: &ort::value::DynValue) -> Result<(Vec<i64>, Vec<f32>), String> {
    if let Ok((shape, slice)) = val.try_extract_tensor::<f32>() {
        return Ok((shape.iter().copied().collect(), slice.to_vec()));
    }
    if let Ok((shape, slice)) = val.try_extract_tensor::<half::f16>() {
        return Ok((
            shape.iter().copied().collect(),
            slice.iter().map(|x| x.to_f32()).collect(),
        ));
    }
    Err("output tensor is neither f32 nor f16".into())
}

fn l2_normalize(vec: &mut [f32]) {
    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for v in vec {
            *v /= norm;
        }
    }
}

/// Encodes an L2-normalized `f32` embedding vector as a compact little-endian byte BLOB.
pub fn vec_to_blob(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Dot product (= cosine similarity for L2-normalized vectors) between a query vector and a stored BLOB.
pub fn cosine_blob(query: &[f32], blob: &[u8]) -> f32 {
    if blob.len() != query.len() * 4 {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for (q, chunk) in query.iter().zip(blob.chunks_exact(4)) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        sum += q * v;
    }
    sum
}

struct VecEntry {
    pk: i64,
    doc_id: String,
    tenant: String,
    shared: bool,
    category: String,
}

struct VecCacheInner {
    dim: usize,
    entries: Vec<VecEntry>,
    /// Contiguous flat `f16` matrix of shape `[entries.len(), dim]` (~2 KB per 1024-dim chunk).
    data: Vec<half::f16>,
    pk_to_idx: HashMap<i64, usize>,
    loaded: bool,
}

/// Startup-preloaded, write-through in-memory `f16` vector cache backed by SQLite (`studio.db`).
/// SQLite remains the authoritative persistent store; every new embed writes to SQLite first and
/// immediately updates this RAM matrix for <5ms vector search even at 100k+ chunks.
pub struct VecCache {
    inner: RwLock<VecCacheInner>,
}

impl VecCache {
    pub fn new(dim: usize) -> Self {
        Self {
            inner: RwLock::new(VecCacheInner {
                dim: dim.max(1),
                entries: Vec::new(),
                data: Vec::new(),
                pk_to_idx: HashMap::new(),
                loaded: false,
            }),
        }
    }

    /// Bulk-loads all stored `f32` BLOB vectors from SQLite into the compact `f16` RAM matrix.
    pub fn load_from_blobs(&self, rows: Vec<(i64, String, String, bool, String, Vec<u8>)>) {
        let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let dim = g.dim;
        let expected_bytes = dim * 4;
        g.entries.clear();
        g.data.clear();
        g.pk_to_idx.clear();
        g.entries.reserve(rows.len());
        g.data.reserve(rows.len() * dim);
        for (pk, doc_id, tenant, shared, category, blob) in rows {
            if blob.len() != expected_bytes {
                continue;
            }
            let idx = g.entries.len();
            g.pk_to_idx.insert(pk, idx);
            g.entries.push(VecEntry { pk, doc_id, tenant, shared, category });
            for ch in blob.chunks_exact(4) {
                let f = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                g.data.push(half::f16::from_f32(f));
            }
        }
        g.loaded = true;
    }

    /// Write-through upsert of a newly embedded chunk right after SQLite commit.
    pub fn upsert_f32(&self, pk: i64, doc_id: String, tenant: String, shared: bool, category: String, vec: &[f32]) {
        let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let dim = g.dim;
        if vec.len() != dim {
            return;
        }
        if let Some(&idx) = g.pk_to_idx.get(&pk) {
            let base = idx * dim;
            for (d, &v) in vec.iter().enumerate() {
                g.data[base + d] = half::f16::from_f32(v);
            }
            g.entries[idx] = VecEntry { pk, doc_id, tenant, shared, category };
        } else {
            let idx = g.entries.len();
            g.pk_to_idx.insert(pk, idx);
            g.entries.push(VecEntry { pk, doc_id, tenant, shared, category });
            g.data.extend(vec.iter().map(|&v| half::f16::from_f32(v)));
        }
        g.loaded = true;
    }

    /// Removes all vectors belonging to `doc_id` when a document is deleted.
    pub fn remove_doc(&self, doc_id: &str) {
        let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let dim = g.dim;
        let mut i = 0;
        while i < g.entries.len() {
            if g.entries[i].doc_id == doc_id {
                let last = g.entries.len() - 1;
                let removed_pk = g.entries[i].pk;
                g.pk_to_idx.remove(&removed_pk);
                if i != last {
                    g.entries.swap(i, last);
                    let moved_pk = g.entries[i].pk;
                    g.pk_to_idx.insert(moved_pk, i);
                    let dst = i * dim;
                    let src = last * dim;
                    for d in 0..dim {
                        g.data[dst + d] = g.data[src + d];
                    }
                }
                g.entries.pop();
                let new_len = g.entries.len() * dim;
                g.data.truncate(new_len);
            } else {
                i += 1;
            }
        }
    }

    /// Updates `shared` or `category` metadata for a document's vectors in RAM.
    pub fn update_doc_meta(&self, doc_id: &str, shared: Option<bool>, category: Option<&str>) {
        let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
        for e in &mut g.entries {
            if e.doc_id == doc_id {
                if let Some(sh) = shared {
                    e.shared = sh;
                }
                if let Some(cat) = category {
                    e.category = cat.to_string();
                }
            }
        }
    }

    /// Runs cosine similarity over the RAM `f16` matrix. Returns `None` if not yet preloaded.
    pub fn search(
        &self,
        tenant: &str,
        query: &[f32],
        doc_id: Option<&str>,
        category: Option<&str>,
        limit: usize,
    ) -> Option<Vec<(i64, f32)>> {
        let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
        if !g.loaded || query.len() != g.dim {
            return None;
        }
        let dim = g.dim;
        let cat_low = category.map(|c| c.to_ascii_lowercase());
        let mut scored: Vec<(i64, f32)> = Vec::new();
        for (idx, e) in g.entries.iter().enumerate() {
            if !e.shared && e.tenant != tenant {
                continue;
            }
            if let Some(did) = doc_id {
                if e.doc_id != did {
                    continue;
                }
            }
            if let Some(ref cl) = cat_low {
                if e.category.to_ascii_lowercase() != *cl {
                    continue;
                }
            }
            let base = idx * dim;
            let row = &g.data[base..base + dim];
            let mut sum = 0.0f32;
            for (q, v) in query.iter().zip(row.iter()) {
                sum += q * v.to_f32();
            }
            if sum > 0.15 {
                scored.push((e.pk, sum));
            }
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(limit);
        Some(scored)
    }

    /// Returns `(vector_count, ram_bytes, is_loaded)`.
    pub fn stats(&self) -> (usize, usize, bool) {
        let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
        (g.entries.len(), g.data.len() * 2, g.loaded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_roundtrip_and_cosine_similarity() {
        let a = vec![0.6f32, 0.8, 0.0];
        let b = vec![0.6f32, 0.8, 0.0];
        let c = vec![-0.8f32, 0.6, 0.0];
        let ba = vec_to_blob(&a);
        assert!((cosine_blob(&b, &ba) - 1.0).abs() < 1e-6);
        assert!(cosine_blob(&c, &ba).abs() < 1e-6);
    }
}
