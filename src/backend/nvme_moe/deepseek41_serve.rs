//! Serving wrapper for the DeepSeek-V4.1 (`deepseek41`) NVMe-MoE CUDA engine.
//!
//! One worker thread owns the `Ds41Engine` and serves one request at a time (single slot):
//! the prompt is fed token by token, then tokens are sampled from the logits and streamed.
//! Tokenisation uses a vocab-only `LlamaModel` from shard 0 (exact tokenizer).

#[cfg(all(feature = "nvme-cuda", feature = "native"))]
mod imp {
    use std::path::Path;
    use std::pin::Pin;
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    use anyhow::{anyhow, bail, Context, Result};
    use llama_cpp_2::llama_backend::LlamaBackend;
    use llama_cpp_2::model::params::LlamaModelParams;
    use llama_cpp_2::model::LlamaModel;
    use llama_cpp_2::token::LlamaToken;
    use tokio::sync::mpsc;
    use tracing::{info, warn};

    use crate::backend::nvme_moe::deepseek41_common::{format_ds4, format_ds41};
    use crate::backend::nvme_moe::deepseek41_cuda::engine::{topk_indices, Ds41Engine, EngineOptions};
    use crate::backend::nvme_moe::deepseek4_cuda::engine::Ds4Engine;

    /// What the serving loop needs from a DeepSeek engine (deepseek41 or deepseek4).
    trait DsEngine: Send {
        fn forward_chunk(&mut self, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>>;
        fn reset(&mut self);
        fn cache_hits(&self) -> (u64, u64);
        fn seq_len(&self) -> usize;
        fn chunk_cap(&self) -> usize;
        fn max_ctx(&self) -> usize;
        fn layer_split(&self) -> usize;
        fn forward(&mut self, tok: u32, want_logits: bool) -> Result<Option<Vec<f32>>> {
            self.forward_chunk(&[tok], want_logits)
        }
    }

    macro_rules! impl_ds_engine {
        ($t:ty) => {
            impl DsEngine for $t {
                fn forward_chunk(&mut self, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
                    <$t>::forward_chunk(self, toks, want_logits)
                }
                fn reset(&mut self) {
                    <$t>::reset(self)
                }
                fn cache_hits(&self) -> (u64, u64) {
                    <$t>::cache_hits(self)
                }
                fn seq_len(&self) -> usize {
                    self.history.len()
                }
                fn chunk_cap(&self) -> usize {
                    self.chunk_cap
                }
                fn max_ctx(&self) -> usize {
                    self.max_ctx
                }
                fn layer_split(&self) -> usize {
                    self.layer_split
                }
            }
        };
    }
    impl_ds_engine!(Ds41Engine);
    impl_ds_engine!(Ds4Engine);
    use crate::backend::parser::NativeOutputParser;
    use crate::backend::{BackendHealth, EventStream, InferenceBackend};
    use crate::config::BackendConfig;
    use crate::ir::{
        CanonicalRequest, CanonicalResponse, CanonicalStreamEvent, CanonicalToolCall, StopReason, UsageStats,
    };
    use crate::telemetry::{make_request_record, TelemetryStore};

    struct GenJob {
        req: CanonicalRequest,
        tx: mpsc::UnboundedSender<Result<CanonicalStreamEvent>>,
    }

    struct Shared {
        model_id: String,
        model_path: String,
        max_ctx: usize,
        detail: Mutex<String>,
        arch: &'static str,
    }

    pub struct Ds41CudaBackend {
        shared: Arc<Shared>,
        worker_tx: std::sync::mpsc::Sender<GenJob>,
    }

    struct Vocab {
        _backend: LlamaBackend,
        model: LlamaModel,
    }
    unsafe impl Send for Vocab {}

    fn parse_gpus(spec: &str) -> Result<Vec<usize>> {
        let s = spec.trim();
        if s.is_empty() || s == "all" || s == "auto" {
            let n = cudarc::driver::CudaContext::device_count().map_err(|e| anyhow!("device_count: {e:?}"))? as usize;
            return Ok((0..n.min(2)).collect());
        }
        s.split(',')
            .map(|p| p.trim().parse::<usize>().map_err(|_| anyhow!("--gpus tidak valid: '{s}'")))
            .collect()
    }

    fn sample(logits: &[f32], temperature: f64, top_p: f64, rng: &mut u64) -> u32 {
        let ids = topk_indices(logits, 64);
        if temperature <= 0.05 || ids.is_empty() {
            return ids.first().copied().unwrap_or(0);
        }
        let max_v = logits[ids[0] as usize];
        let inv_t = (1.0 / temperature) as f32;
        let mut probs: Vec<(u32, f32)> =
            ids.iter().map(|&i| (i, ((logits[i as usize] - max_v) * inv_t).exp())).collect();
        let sum: f32 = probs.iter().map(|p| p.1).sum::<f32>().max(1e-12);
        let tp = top_p.clamp(0.05, 1.0) as f32;
        let mut cum = 0.0;
        let mut cut = probs.len();
        for (k, p) in probs.iter_mut().enumerate() {
            p.1 /= sum;
            cum += p.1;
            if cum >= tp {
                cut = k + 1;
                break;
            }
        }
        probs.truncate(cut.max(1));
        let renorm: f32 = probs.iter().map(|p| p.1).sum();
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        let u = ((*rng as f64) / (u64::MAX as f64)) as f32 * renorm;
        let mut acc = 0.0;
        for &(i, p) in &probs {
            acc += p;
            if acc >= u {
                return i;
            }
        }
        probs[0].0
    }

    impl Ds41CudaBackend {
        pub fn load(cfg: &BackendConfig, telemetry: Arc<TelemetryStore>, vram_cache_mb: usize) -> Result<Self> {
            let path = Path::new(cfg.model_path.trim());
            if !path.exists() {
                bail!("File model GGUF tidak ditemukan: {}", path.display());
            }
            let t0 = Instant::now();
            let gpus = parse_gpus(&cfg.gpus)?;
            let split = cfg.layer_split.trim().parse::<usize>().ok();
            let host_cache_mb = std::env::var("CMOD_DS41_HOST_CACHE_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(16000);
            let opt = EngineOptions {
                max_ctx: (cfg.max_model_len as usize).clamp(512, 1 << 20),
                gpus,
                split,
                host_cache_mb,
                vram_cache_mb: if vram_cache_mb > 0 { Some(vram_cache_mb) } else { None },
                io_threads: 8,
            };
            let v4 = crate::backend::nvme_moe::gguf::GgufIndex::open(path)?
                .kv
                .get("general.architecture")
                .and_then(|v| v.as_str())
                == Some("deepseek4");
            let arch: &'static str = if v4 { "deepseek4" } else { "deepseek41" };
            info!(?opt.gpus, ctx = opt.max_ctx, host_cache_mb, arch, "Memuat DeepSeek NVMe-MoE engine (CUDA)");
            let engine: Box<dyn DsEngine> =
                if v4 { Box::new(Ds4Engine::load(path, &opt)?) } else { Box::new(Ds41Engine::load(path, &opt)?) };
            let mut backend = LlamaBackend::init().context("gagal init LlamaBackend vocab")?;
            if std::env::var("CMOD_INFERENCE_LLAMA_LOGS").is_err() {
                backend.void_logs();
            }
            let vparams = LlamaModelParams::default().with_vocab_only(true).with_n_gpu_layers(0);
            let model = LlamaModel::load_from_file(&backend, path, &vparams).context("gagal memuat vocab GGUF")?;
            let vocab = Vocab { _backend: backend, model };
            let model_id = if cfg.model.is_empty() || cfg.model == "cmod-doc-extract" {
                if v4 { "deepseek-v4-flash".to_string() } else { "deepseek-v4.1-flash".to_string() }
            } else {
                cfg.model.clone()
            };
            let shared = Arc::new(Shared {
                model_id,
                model_path: cfg.model_path.clone(),
                max_ctx: engine.max_ctx(),
                detail: Mutex::new(format!("arch={arch}, split={}, ctx={}", engine.layer_split(), engine.max_ctx())),
                arch,
            });
            info!(load_ms = t0.elapsed().as_millis(), "DeepSeek-V4.1 NVMe-MoE engine (CUDA) siap!");
            let (worker_tx, rx) = std::sync::mpsc::channel::<GenJob>();
            let sh = shared.clone();
            std::thread::Builder::new()
                .name("cmod-ds41-cuda-worker".into())
                .spawn(move || worker(engine, vocab, sh, telemetry, rx))
                .context("gagal membuat worker deepseek41")?;
            Ok(Self { shared, worker_tx })
        }
    }

    fn worker(
        mut eng: Box<dyn DsEngine>,
        vocab: Vocab,
        sh: Arc<Shared>,
        telemetry: Arc<TelemetryStore>,
        rx: std::sync::mpsc::Receiver<GenJob>,
    ) {
        while let Ok(job) = rx.recv() {
            let rid = job.req.request_id.clone();
            let model = job.req.model.clone();
            let started = Instant::now();
            let tx = job.tx.clone();
            match serve_one(eng.as_mut(), &vocab, &sh, &telemetry, job) {
                Ok(()) => {}
                Err(e) => {
                    warn!("DeepSeek41 NVMe-MoE (CUDA) error: {e:#}");
                    telemetry.record_request(make_request_record(
                        rid,
                        "error",
                        0,
                        "interactive",
                        model,
                        0,
                        0,
                        0,
                        0,
                        0.0,
                        started.elapsed().as_millis() as u64,
                        "error",
                    ));
                    telemetry.mark_slot_idle(0, 0, None);
                    let _ = tx.send(Err(e));
                }
            }
            let (h, m) = eng.cache_hits();
            *sh.detail.lock().unwrap_or_else(|e| e.into_inner()) = format!(
                "arch={}, split={}, ctx={}, vram_hits={}, vram_misses={}",
                sh.arch,
                eng.layer_split(),
                eng.max_ctx(),
                h,
                m
            );
        }
    }

    fn serve_one(
        eng: &mut dyn DsEngine,
        vocab: &Vocab,
        sh: &Shared,
        telemetry: &TelemetryStore,
        job: GenJob,
    ) -> Result<()> {
        let started = Instant::now();
        let req = job.req;
        let tx = job.tx;
        let v = vocab.model.vocab();
        let prompt = if sh.arch == "deepseek4" { format_ds4(&req) } else { format_ds41(&req) };
        let ids: Vec<u32> = v.tokenize(prompt.as_bytes(), false, true).iter().map(|t| t.0 as u32).collect();
        if ids.is_empty() {
            bail!("Prompt kosong setelah tokenisasi");
        }
        if ids.len() + 1 >= sh.max_ctx {
            bail!("context_length_exceeded");
        }
        let max_new = (req.sampling.max_tokens.unwrap_or(512) as usize).min(sh.max_ctx - ids.len() - 1).max(1);
        telemetry.mark_slot_reading(0, &req.request_id, &req.model, "interactive", ids.len() as u64, 0);
        let _ = tx.send(Ok(CanonicalStreamEvent::Start { id: req.request_id.clone(), model: req.model.clone() }));
        let mut parser =
            if req.sampling.non_thinking { NativeOutputParser::new() } else { NativeOutputParser::new_in_think() };

        // Prefill in chunks (each layer loads its routed experts once per chunk).
        eng.reset();
        let pf0 = Instant::now();
        let mut logits = None;
        let mut done = 0usize;
        for c in ids.chunks(eng.chunk_cap()) {
            done += c.len();
            logits = eng.forward_chunk(c, done == ids.len())?;
            if tx.is_closed() {
                telemetry.mark_slot_idle(0, done as u64, None);
                return Ok(());
            }
        }
        let prefill_ms = pf0.elapsed().as_millis() as u64;
        let mut logits = logits.ok_or_else(|| anyhow!("logits kosong"))?;

        let temperature = req.sampling.temperature.unwrap_or(0.6);
        let top_p = req.sampling.top_p.unwrap_or(0.95);
        let mut rng: u64 = 0x9e3779b97f4a7c15 ^ (started.elapsed().as_nanos() as u64) | 1;
        let mut out = 0u64;
        let mut utf8 = Vec::new();
        let mut acc = String::new();
        let mut stop_reason = StopReason::MaxTokens;
        let dec0 = Instant::now();
        loop {
            let tok = sample(&logits, temperature, top_p, &mut rng);
            let lt = LlamaToken(tok as i32);
            if v.is_eog(lt) {
                stop_reason = StopReason::EndTurn;
                break;
            }
            out += 1;
            utf8.extend_from_slice(&v.token_to_piece(lt, true, None));
            let tps = out as f64 / dec0.elapsed().as_secs_f64().max(1e-3);
            telemetry.update_slot_generating(0, out, tps, ids.len() as u64 + out);
            let valid = match std::str::from_utf8(&utf8) {
                Ok(_) => utf8.len(),
                Err(e) => e.valid_up_to(),
            };
            if valid > 0 {
                let text = String::from_utf8_lossy(&utf8[..valid]).to_string();
                utf8.drain(..valid);
                acc.push_str(&text);
                if req.sampling.stop.iter().any(|s| !s.is_empty() && acc.ends_with(s)) {
                    stop_reason = StopReason::StopSequence;
                    break;
                }
                for ev in parser.push(&text) {
                    if tx.send(Ok(ev)).is_err() {
                        telemetry.mark_slot_idle(0, ids.len() as u64 + out, None);
                        return Ok(());
                    }
                }
            }
            if out as usize >= max_new || eng.seq_len() + 1 >= sh.max_ctx {
                break;
            }
            logits = eng.forward(tok, true)?.ok_or_else(|| anyhow!("logits kosong"))?;
        }
        for ev in parser.finish() {
            let _ = tx.send(Ok(ev));
        }
        if parser.had_tool_calls() {
            stop_reason = StopReason::ToolUse;
        }
        let decode_tps = if out > 0 { out as f64 / dec0.elapsed().as_secs_f64().max(1e-3) } else { 0.0 };
        info!(
            in_tok = ids.len(),
            out_tok = out,
            prefill_ms,
            decode_tps = format!("{decode_tps:.2}"),
            "DeepSeek41 NVMe-MoE (CUDA) request selesai"
        );
        telemetry.record_request(make_request_record(
            req.request_id.clone(),
            "done",
            0,
            "interactive",
            req.model.clone(),
            ids.len() as u64,
            0,
            out,
            prefill_ms,
            decode_tps,
            started.elapsed().as_millis() as u64,
            stop_reason.as_openai_str(),
        ));
        telemetry.mark_slot_idle(0, ids.len() as u64 + out, None);
        let _ = tx.send(Ok(CanonicalStreamEvent::Usage(UsageStats {
            input_tokens: ids.len() as u64,
            output_tokens: out,
            cached_input_tokens: 0,
        })));
        let _ = tx.send(Ok(CanonicalStreamEvent::Done { stop_reason }));
        Ok(())
    }

    impl InferenceBackend for Ds41CudaBackend {
        fn kind_name(&self) -> &'static str {
            "nvme-moe-cuda"
        }

        fn default_model(&self) -> &str {
            &self.shared.model_id
        }

        fn reports_native_telemetry(&self) -> bool {
            true
        }

        fn chat_complete(
            &self,
            req: CanonicalRequest,
        ) -> Pin<Box<dyn std::future::Future<Output = Result<CanonicalResponse>> + Send + '_>> {
            Box::pin(async move {
                use futures::StreamExt;
                let mut stream = self.chat_stream(req.clone()).await?;
                let (mut text, mut thinking) = (String::new(), String::new());
                let mut usage = UsageStats::default();
                let mut stop_reason = StopReason::EndTurn;
                let (mut id, mut model) = (req.request_id.clone(), req.model.clone());
                let mut tools: Vec<(String, String, String)> = Vec::new();
                while let Some(ev) = stream.next().await {
                    match ev? {
                        CanonicalStreamEvent::Start { id: a, model: b } => {
                            id = a;
                            model = b;
                        }
                        CanonicalStreamEvent::ThinkingDelta(d) => thinking.push_str(&d),
                        CanonicalStreamEvent::TextDelta(d) => text.push_str(&d),
                        CanonicalStreamEvent::ToolCallStart { index, id: tid, name } => {
                            while tools.len() <= index {
                                tools.push(Default::default());
                            }
                            tools[index].0 = tid;
                            tools[index].1 = name;
                        }
                        CanonicalStreamEvent::ToolCallDelta { index, arguments_delta } => {
                            if let Some(t) = tools.get_mut(index) {
                                t.2.push_str(&arguments_delta);
                            }
                        }
                        CanonicalStreamEvent::Usage(u) => usage = u,
                        CanonicalStreamEvent::Done { stop_reason: s } => stop_reason = s,
                    }
                }
                let tool_calls = tools
                    .into_iter()
                    .filter(|t| !t.1.is_empty())
                    .map(|(tid, name, args)| CanonicalToolCall {
                        id: tid,
                        name,
                        arguments: serde_json::from_str(&args).unwrap_or_else(|_| serde_json::json!({ "raw": args })),
                    })
                    .collect();
                Ok(CanonicalResponse {
                    id,
                    model,
                    text,
                    thinking: if thinking.is_empty() { None } else { Some(thinking) },
                    tool_calls,
                    stop_reason,
                    usage,
                })
            })
        }

        fn chat_stream(
            &self,
            req: CanonicalRequest,
        ) -> Pin<Box<dyn std::future::Future<Output = Result<EventStream>> + Send + '_>> {
            let sender = self.worker_tx.clone();
            Box::pin(async move {
                let (tx, mut rx) = mpsc::unbounded_channel();
                sender.send(GenJob { req, tx }).map_err(|_| anyhow!("Worker deepseek41-cuda tidak aktif"))?;
                let stream = async_stream::stream! {
                    while let Some(item) = rx.recv().await {
                        yield item;
                    }
                };
                Ok(Box::pin(stream) as EventStream)
            })
        }

        fn health(&self) -> Pin<Box<dyn std::future::Future<Output = BackendHealth> + Send + '_>> {
            let sh = self.shared.clone();
            Box::pin(async move {
                BackendHealth {
                    ready: true,
                    kind: "nvme-moe-cuda".to_string(),
                    upstream_url: format!("nvme-direct://{}", sh.model_path),
                    model: sh.model_id.clone(),
                    detail: Some(sh.detail.lock().unwrap_or_else(|e| e.into_inner()).clone()),
                }
            })
        }
    }
}

#[cfg(all(feature = "nvme-cuda", feature = "native"))]
pub use imp::Ds41CudaBackend;
