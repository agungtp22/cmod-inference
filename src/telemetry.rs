use std::collections::{BTreeMap, VecDeque};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use chrono::Local;
use serde::{Deserialize, Serialize};
use sysinfo::{Pid, ProcessesToUpdate, System};

use crate::backend::nvme_moe::cache::ExpertCacheStats;
use crate::hardware::HardwareReport;

const MAX_RECENT_REQUESTS: usize = 60;
const MAX_LOGS: usize = 80;
const MAX_HISTORY_POINTS: usize = 48;
const MAX_TRACKED_TENANTS: usize = 256;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KvPoolTelemetry {
    pub total_pages: usize,
    pub used_pages: usize,
    pub reserved_pages: usize,
    pub free_pages: usize,
    pub page_tokens: usize,
    pub pending_jobs: usize,
    pub admission_deferred_total: u64,
    pub quota_deferred_total: u64,
    pub preemptions_total: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TenantTelemetry {
    pub tenant_id: String,
    pub active_requests: usize,
    pub kv_pages_used: usize,
    pub kv_tokens_reserved: usize,
    pub requests_total: u64,
    pub input_tokens_total: u64,
    pub cached_tokens_total: u64,
    pub output_tokens_total: u64,
    pub quota_deferred_total: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SlotTelemetry {
    pub slot: usize,
    pub state: String, // "idle" | "reading" | "generating" | "error"
    pub request_id: Option<String>,
    pub model: Option<String>,
    pub lane: Option<String>,
    pub prompt_tokens: u64,
    pub prompt_processed: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub context_used: u64,
    pub live_tps: f64,
    #[serde(default)]
    pub prefill_tps: f64,
    #[serde(default)]
    pub decode_tps: f64,
    #[serde(default)]
    pub prefill_ms: u64,
    pub last_prefix: Option<String>,
    pub started_at_ms: Option<u64>,
}

impl SlotTelemetry {
    fn new(slot: usize) -> Self {
        Self {
            slot,
            state: "idle".to_string(),
            request_id: None,
            model: None,
            lane: None,
            prompt_tokens: 0,
            prompt_processed: 0,
            cached_tokens: 0,
            output_tokens: 0,
            context_used: 0,
            live_tps: 0.0,
            prefill_tps: 0.0,
            decode_tps: 0.0,
            prefill_ms: 0,
            last_prefix: None,
            started_at_ms: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RequestRecord {
    pub id: String,
    pub timestamp_ms: u64,
    pub time_label: String,
    pub status: String, // "done" | "error" | "cancelled"
    pub slot: usize,
    pub lane: String,
    pub model: String,
    pub prompt_tokens: u64,
    pub reused_tokens: u64,
    pub output_tokens: u64,
    pub prefill_ms: u64,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub duration_ms: u64,
    pub stop_reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TelemetryLogEntry {
    pub timestamp_ms: u64,
    pub time_label: String,
    pub level: String, // "info" | "warn" | "error"
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SystemMetrics {
    pub cpu_load_pct: f32,
    pub cpu_cores: usize,
    pub ram_used_mb: u64,
    pub ram_total_mb: u64,
    pub process_rss_mb: u64,
    pub gpu_name: String,
    pub gpu_load_pct: Option<f32>,
    pub gpu_temp_c: Option<f32>,
    pub gpu_power_w: Option<f32>,
    pub vram_used_mb: Option<u64>,
    pub vram_total_mb: u64,
    pub unified_memory: bool,
    pub disk_read_mbps: f64,
    pub disk_write_mbps: f64,
    /// Per-GPU readings (NVIDIA, in nvidia-smi order); the gpu_* fields above aggregate them.
    #[serde(default)]
    pub gpus: Vec<GpuMetrics>,
}

/// One GPU's reading from the system probe.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GpuMetrics {
    pub index: u32,
    pub name: String,
    pub load_pct: Option<f32>,
    pub vram_used_mb: Option<u64>,
    pub vram_total_mb: Option<u64>,
    pub temp_c: Option<f32>,
    pub power_w: Option<f32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TelemetryHistory {
    pub speed_tps: Vec<f64>,
    #[serde(default)]
    pub prefill_tps: Vec<f64>,
    #[serde(default)]
    pub decode_tps: Vec<f64>,
    pub gpu_load_pct: Vec<f32>,
    pub vram_used_mb: Vec<u64>,
    pub cpu_load_pct: Vec<f32>,
    pub disk_read_mbps: Vec<f64>,
    /// Load history per GPU, same order as `SystemMetrics::gpus`.
    #[serde(default)]
    pub gpu_load_per_gpu: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TelemetrySnapshot {
    pub model_state: String,
    pub active_speed_tps: f64,
    pub speed_phase: String,
    #[serde(default)]
    pub prefill_speed_tps: f64,
    #[serde(default)]
    pub prefill_speed_state: String,
    #[serde(default)]
    pub decode_speed_tps: f64,
    #[serde(default)]
    pub decode_speed_state: String,
    pub active_prompt_processed: u64,
    pub active_prompt_total: u64,
    pub active_output_tokens: u64,
    pub context_used: u64,
    pub context_total: u64,
    pub uptime_secs: u64,
    pub slots: Vec<SlotTelemetry>,
    pub recent_requests: Vec<RequestRecord>,
    pub logs: Vec<TelemetryLogEntry>,
    pub system: SystemMetrics,
    pub history: TelemetryHistory,
    #[serde(default)]
    pub expert_cache: Option<ExpertCacheStats>,
    #[serde(default)]
    pub kv_pool: Option<KvPoolTelemetry>,
    #[serde(default)]
    pub tenants: Vec<TenantTelemetry>,
}

struct TelemetryInner {
    started_at: Instant,
    max_model_len: u64,
    slots: Vec<SlotTelemetry>,
    recent_requests: VecDeque<RequestRecord>,
    logs: VecDeque<TelemetryLogEntry>,
    system: SystemMetrics,
    speed_history: VecDeque<f64>,
    prefill_history: VecDeque<f64>,
    decode_history: VecDeque<f64>,
    period_prefill_peak: f64,
    period_decode_peak: f64,
    gpu_history: VecDeque<f32>,
    gpu_history_per: Vec<VecDeque<f32>>,
    vram_history: VecDeque<u64>,
    cpu_history: VecDeque<f32>,
    disk_history: VecDeque<f64>,
    last_error_at: Option<Instant>,
    expert_cache: Option<ExpertCacheStats>,
    kv_pool: Option<KvPoolTelemetry>,
    tenants: BTreeMap<String, TenantTelemetry>,
}

pub struct TelemetryStore {
    inner: Mutex<TelemetryInner>,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn now_time_label() -> String {
    Local::now().format("%H:%M:%S").to_string()
}

fn push_capped<T>(deque: &mut VecDeque<T>, value: T, cap: usize) {
    if deque.len() >= cap {
        deque.pop_front();
    }
    deque.push_back(value);
}

impl TelemetryStore {
    pub fn new(hardware: &HardwareReport, parallel_slots: u32, max_model_len: u32) -> Arc<Self> {
        let slots_n = parallel_slots.clamp(1, 32) as usize;
        let gpu_name = hardware
            .gpus
            .first()
            .map(|g| g.name.clone())
            .unwrap_or_else(|| hardware.cpu_brand.clone());
        let unified_memory = hardware.os == "macos" && hardware.arch == "aarch64";

        let initial_system = SystemMetrics {
            cpu_load_pct: 0.0,
            cpu_cores: hardware.cpu_cores.max(1),
            ram_used_mb: hardware
                .total_memory_mb
                .saturating_sub(hardware.available_memory_mb),
            ram_total_mb: hardware.total_memory_mb,
            process_rss_mb: 0,
            gpu_name,
            gpu_load_pct: None,
            gpu_temp_c: None,
            gpu_power_w: None,
            vram_used_mb: None,
            vram_total_mb: hardware.total_usable_vram_mb,
            unified_memory,
            disk_read_mbps: 0.0,
            disk_write_mbps: 0.0,
            gpus: Vec::new(),
        };

        let mut logs = VecDeque::with_capacity(MAX_LOGS);
        logs.push_back(TelemetryLogEntry {
            timestamp_ms: now_ms(),
            time_label: now_time_label(),
            level: "info".to_string(),
            message: format!(
                "Telemetry engine started ({slots_n} slots, ctx {max_model_len}, {})",
                hardware.recommended_backend
            ),
        });

        Arc::new(Self {
            inner: Mutex::new(TelemetryInner {
                started_at: Instant::now(),
                max_model_len: max_model_len as u64,
                slots: (0..slots_n).map(SlotTelemetry::new).collect(),
                recent_requests: VecDeque::with_capacity(MAX_RECENT_REQUESTS),
                logs,
                system: initial_system,
                speed_history: VecDeque::with_capacity(MAX_HISTORY_POINTS),
                prefill_history: VecDeque::with_capacity(MAX_HISTORY_POINTS),
                decode_history: VecDeque::with_capacity(MAX_HISTORY_POINTS),
                period_prefill_peak: 0.0,
                period_decode_peak: 0.0,
                gpu_history: VecDeque::with_capacity(MAX_HISTORY_POINTS),
                gpu_history_per: Vec::new(),
                vram_history: VecDeque::with_capacity(MAX_HISTORY_POINTS),
                cpu_history: VecDeque::with_capacity(MAX_HISTORY_POINTS),
                disk_history: VecDeque::with_capacity(MAX_HISTORY_POINTS),
                last_error_at: None,
                expert_cache: None,
                kv_pool: None,
                tenants: BTreeMap::new(),
            }),
        })
    }

    pub fn update_expert_cache(&self, stats: ExpertCacheStats) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.expert_cache = Some(stats);
    }

    /// Updates live KV pool utilization and active per-tenant KV allocation.
    /// `tenant_active` holds `(tenant_id, active_requests, kv_pages_used, kv_tokens_reserved)`.
    pub fn update_kv_pool(
        &self,
        total_pages: usize,
        used_pages: usize,
        reserved_pages: usize,
        free_pages: usize,
        page_tokens: usize,
        pending_jobs: usize,
        tenant_active: &[(String, usize, usize, usize)],
    ) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let prev = g.kv_pool.clone().unwrap_or_default();
        g.kv_pool = Some(KvPoolTelemetry {
            total_pages,
            used_pages,
            reserved_pages,
            free_pages,
            page_tokens,
            pending_jobs,
            admission_deferred_total: prev.admission_deferred_total,
            quota_deferred_total: prev.quota_deferred_total,
            preemptions_total: prev.preemptions_total,
        });
        for t in g.tenants.values_mut() {
            t.active_requests = 0;
            t.kv_pages_used = 0;
            t.kv_tokens_reserved = 0;
        }
        for (tid, active, pages, tokens) in tenant_active {
            let entry = Self::tenant_entry_mut(&mut g.tenants, tid);
            entry.active_requests = *active;
            entry.kv_pages_used = *pages;
            entry.kv_tokens_reserved = *tokens;
        }
    }

    pub fn record_tenant_request(
        &self,
        tenant_id: &str,
        input_tokens: u64,
        cached_tokens: u64,
        output_tokens: u64,
    ) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let entry = Self::tenant_entry_mut(&mut g.tenants, tenant_id);
        entry.requests_total += 1;
        entry.input_tokens_total += input_tokens;
        entry.cached_tokens_total += cached_tokens;
        entry.output_tokens_total += output_tokens;
    }

    pub fn record_kv_admission_defer(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let pool = g.kv_pool.get_or_insert_with(KvPoolTelemetry::default);
        pool.admission_deferred_total += 1;
    }

    pub fn record_tenant_quota_defer(&self, tenant_id: &str) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let pool = g.kv_pool.get_or_insert_with(KvPoolTelemetry::default);
        pool.quota_deferred_total += 1;
        let entry = Self::tenant_entry_mut(&mut g.tenants, tenant_id);
        entry.quota_deferred_total += 1;
    }

    pub fn record_kv_preemption(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let pool = g.kv_pool.get_or_insert_with(KvPoolTelemetry::default);
        pool.preemptions_total += 1;
    }

    fn tenant_entry_mut<'a>(
        tenants: &'a mut BTreeMap<String, TenantTelemetry>,
        tenant_id: &str,
    ) -> &'a mut TenantTelemetry {
        let key = if tenant_id.is_empty() { "default" } else { tenant_id };
        if !tenants.contains_key(key) && tenants.len() >= MAX_TRACKED_TENANTS {
            if let Some(evict) = tenants
                .iter()
                .filter(|(_, v)| v.active_requests == 0)
                .min_by_key(|(_, v)| v.requests_total)
                .map(|(k, _)| k.clone())
            {
                tenants.remove(&evict);
            }
        }
        tenants.entry(key.to_string()).or_insert_with(|| TenantTelemetry {
            tenant_id: key.to_string(),
            ..Default::default()
        })
    }

    pub fn push_log(&self, level: &str, message: impl Into<String>) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        push_capped(
            &mut g.logs,
            TelemetryLogEntry {
                timestamp_ms: now_ms(),
                time_label: now_time_label(),
                level: level.to_string(),
                message: message.into(),
            },
            MAX_LOGS,
        );
    }

    pub fn mark_slot_reading(
        &self,
        slot_idx: usize,
        request_id: &str,
        model: &str,
        lane: &str,
        prompt_tokens: u64,
        cached_tokens: u64,
    ) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = g.slots.get_mut(slot_idx) {
            slot.state = "reading".to_string();
            slot.request_id = Some(request_id.to_string());
            slot.model = Some(model.to_string());
            slot.lane = Some(lane.to_string());
            slot.prompt_tokens = prompt_tokens;
            slot.prompt_processed = cached_tokens.min(prompt_tokens);
            slot.cached_tokens = cached_tokens;
            slot.output_tokens = 0;
            slot.context_used = prompt_tokens;
            slot.live_tps = 0.0;
            slot.prefill_tps = 0.0;
            slot.decode_tps = 0.0;
            slot.prefill_ms = 0;
            slot.started_at_ms = Some(now_ms());
        }
    }

    pub fn update_slot_prefill(&self, slot_idx: usize, processed_tokens: u64, live_prefill_tps: f64) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let now = now_ms();
        let mut peak = 0.0_f64;
        if let Some(slot) = g.slots.get_mut(slot_idx) {
            slot.state = "reading".to_string();
            slot.prompt_processed = processed_tokens;
            slot.context_used = processed_tokens.max(slot.context_used);
            if let Some(t0) = slot.started_at_ms {
                slot.prefill_ms = now.saturating_sub(t0);
            }
            if live_prefill_tps.is_finite() && live_prefill_tps > 0.0 {
                slot.live_tps = live_prefill_tps;
                slot.prefill_tps = live_prefill_tps;
                peak = live_prefill_tps;
            }
        }
        if peak > g.period_prefill_peak {
            g.period_prefill_peak = peak;
        }
    }

    pub fn update_slot_generating(
        &self,
        slot_idx: usize,
        output_tokens: u64,
        live_decode_tps: f64,
        context_used: u64,
    ) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let now = now_ms();
        let mut dec_peak = 0.0_f64;
        let mut pre_peak = 0.0_f64;
        if let Some(slot) = g.slots.get_mut(slot_idx) {
            if slot.state != "generating" {
                if let Some(t0) = slot.started_at_ms {
                    let ms = now.saturating_sub(t0).max(1);
                    if slot.prefill_ms == 0 {
                        slot.prefill_ms = ms;
                    }
                    if slot.prefill_tps <= 0.0 {
                        let uncached = slot.prompt_tokens.saturating_sub(slot.cached_tokens);
                        if uncached > 0 {
                            slot.prefill_tps = (uncached as f64) * 1000.0 / (slot.prefill_ms as f64);
                            pre_peak = slot.prefill_tps;
                        }
                    }
                }
            }
            slot.state = "generating".to_string();
            slot.prompt_processed = slot.prompt_tokens;
            slot.output_tokens = output_tokens;
            slot.context_used = context_used;
            if live_decode_tps.is_finite() && live_decode_tps > 0.0 {
                slot.live_tps = live_decode_tps;
                slot.decode_tps = live_decode_tps;
                dec_peak = live_decode_tps;
            }
        }
        if pre_peak > g.period_prefill_peak {
            g.period_prefill_peak = pre_peak;
        }
        if dec_peak > g.period_decode_peak {
            g.period_decode_peak = dec_peak;
        }
    }

    pub fn mark_slot_idle(
        &self,
        slot_idx: usize,
        retained_context_tokens: u64,
        last_prefix: Option<&str>,
    ) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = g.slots.get_mut(slot_idx) {
            slot.state = "idle".to_string();
            slot.request_id = None;
            slot.live_tps = 0.0;
            slot.prefill_tps = 0.0;
            slot.decode_tps = 0.0;
            slot.prefill_ms = 0;
            slot.context_used = retained_context_tokens;
            if let Some(p) = last_prefix.filter(|s| !s.is_empty()) {
                let short: String = p.chars().take(10).collect();
                slot.last_prefix = Some(short);
            }
            slot.started_at_ms = None;
        }
    }

    pub fn record_request(&self, rec: RequestRecord) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let is_err = rec.status == "error";
        if is_err {
            g.last_error_at = Some(Instant::now());
        }
        let log_msg = if is_err {
            format!(
                "slot={} model={} ERROR ({}ms)",
                rec.slot, rec.model, rec.duration_ms
            )
        } else {
            format!(
                "slot={} in={} reused={} out={} prefill={}ms decode={:.1} tok/s ({:.1}s)",
                rec.slot,
                rec.prompt_tokens,
                rec.reused_tokens,
                rec.output_tokens,
                rec.prefill_ms,
                rec.decode_tps,
                rec.duration_ms as f64 / 1000.0
            )
        };
        let level = if is_err { "error" } else { "info" };
        push_capped(
            &mut g.logs,
            TelemetryLogEntry {
                timestamp_ms: rec.timestamp_ms,
                time_label: rec.time_label.clone(),
                level: level.to_string(),
                message: log_msg,
            },
            MAX_LOGS,
        );
        if rec.prefill_tps.is_finite() && rec.prefill_tps > g.period_prefill_peak {
            g.period_prefill_peak = rec.prefill_tps;
        }
        if rec.decode_tps.is_finite() && rec.decode_tps > g.period_decode_peak {
            g.period_decode_peak = rec.decode_tps;
        }
        if g.recent_requests.len() >= MAX_RECENT_REQUESTS {
            g.recent_requests.pop_back();
        }
        g.recent_requests.push_front(rec);
    }

    pub fn record_system_sample(&self, sample: SystemMetrics) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let active_speed = compute_active_speed(&g.slots, &g.recent_requests).0;
        let (live_prefill, live_decode) = compute_live_split_speeds(&g.slots);
        let sample_prefill = if live_prefill > 0.0 { live_prefill } else { g.period_prefill_peak };
        let sample_decode = if live_decode > 0.0 { live_decode } else { g.period_decode_peak };
        g.period_prefill_peak = 0.0;
        g.period_decode_peak = 0.0;
        let gpu_pct = sample.gpu_load_pct.unwrap_or(0.0);
        let vram_mb = sample.vram_used_mb.unwrap_or(sample.process_rss_mb);
        let cpu_pct = sample.cpu_load_pct;
        let disk_mbps = sample.disk_read_mbps;

        let per: Vec<f32> = sample.gpus.iter().map(|x| x.load_pct.unwrap_or(0.0)).collect();
        g.system = sample;
        if g.gpu_history_per.len() != per.len() {
            g.gpu_history_per = vec![VecDeque::with_capacity(MAX_HISTORY_POINTS); per.len()];
        }
        for (h, v) in g.gpu_history_per.iter_mut().zip(per) {
            push_capped(h, v, MAX_HISTORY_POINTS);
        }
        push_capped(&mut g.speed_history, active_speed, MAX_HISTORY_POINTS);
        push_capped(&mut g.prefill_history, sample_prefill, MAX_HISTORY_POINTS);
        push_capped(&mut g.decode_history, sample_decode, MAX_HISTORY_POINTS);
        push_capped(&mut g.gpu_history, gpu_pct, MAX_HISTORY_POINTS);
        push_capped(&mut g.vram_history, vram_mb, MAX_HISTORY_POINTS);
        push_capped(&mut g.cpu_history, cpu_pct, MAX_HISTORY_POINTS);
        push_capped(&mut g.disk_history, disk_mbps, MAX_HISTORY_POINTS);
    }

    pub fn snapshot(&self, total_queued: usize) -> TelemetrySnapshot {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let (active_speed_tps, speed_phase) = compute_active_speed(&g.slots, &g.recent_requests);
        let (prefill_speed_tps, prefill_speed_state, decode_speed_tps, decode_speed_state) =
            compute_split_speeds(&g.slots, &g.recent_requests);

        let reading_slot = g.slots.iter().find(|s| s.state == "reading");
        let generating_slot = g.slots.iter().find(|s| s.state == "generating");

        let model_state = if reading_slot.is_some() {
            "reading".to_string()
        } else if generating_slot.is_some() {
            "generating".to_string()
        } else if total_queued > 0 {
            "queued".to_string()
        } else if g
            .last_error_at
            .map(|t| t.elapsed() < Duration::from_secs(10))
            .unwrap_or(false)
        {
            "error".to_string()
        } else {
            "idle".to_string()
        };

        let (active_prompt_processed, active_prompt_total, active_output_tokens) =
            if let Some(s) = reading_slot.or(generating_slot) {
                (s.prompt_processed, s.prompt_tokens, s.output_tokens)
            } else {
                (0, 0, 0)
            };

        let context_used = g
            .slots
            .iter()
            .map(|s| s.context_used)
            .max()
            .unwrap_or(0);

        TelemetrySnapshot {
            model_state,
            active_speed_tps,
            speed_phase,
            prefill_speed_tps,
            prefill_speed_state,
            decode_speed_tps,
            decode_speed_state,
            active_prompt_processed,
            active_prompt_total,
            active_output_tokens,
            context_used,
            context_total: g.max_model_len,
            uptime_secs: g.started_at.elapsed().as_secs(),
            slots: g.slots.clone(),
            recent_requests: g.recent_requests.iter().cloned().collect(),
            logs: g.logs.iter().cloned().collect(),
            system: g.system.clone(),
            history: TelemetryHistory {
                speed_tps: g.speed_history.iter().copied().collect(),
                prefill_tps: g.prefill_history.iter().copied().collect(),
                decode_tps: g.decode_history.iter().copied().collect(),
                gpu_load_pct: g.gpu_history.iter().copied().collect(),
                vram_used_mb: g.vram_history.iter().copied().collect(),
                cpu_load_pct: g.cpu_history.iter().copied().collect(),
                disk_read_mbps: g.disk_history.iter().copied().collect(),
                gpu_load_per_gpu: g.gpu_history_per.iter().map(|h| h.iter().copied().collect()).collect(),
            },
            expert_cache: g.expert_cache.clone(),
            kv_pool: g.kv_pool.clone(),
            tenants: g.tenants.values().cloned().collect(),
        }
    }

    /// Spawn a low-overhead 1-second background sampler for CPU, RAM, GPU utilization,
    /// VRAM/unified memory, and process disk I/O.
    pub fn spawn_sampler(self: &Arc<Self>, hardware: Arc<HardwareReport>) {
        let store = Arc::clone(self);
        tokio::spawn(async move {
            let pid = Pid::from_u32(std::process::id());
            let mut sys = System::new();
            sys.refresh_cpu_usage();
            sys.refresh_memory();
            sys.refresh_processes(ProcessesToUpdate::Some(&[pid]), true);
            let mut last_tick = Instant::now();
            let unified_memory = hardware.os == "macos" && hardware.arch == "aarch64";
            let is_nvidia = hardware
                .available_accelerators
                .iter()
                .any(|a| a == "cuda");
            let gpu_name = hardware
                .gpus
                .first()
                .map(|g| g.name.clone())
                .unwrap_or_else(|| hardware.cpu_brand.clone());
            let vram_total_mb = hardware.total_usable_vram_mb;

            let mut interval = tokio::time::interval(Duration::from_secs(1));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

            loop {
                interval.tick().await;
                let elapsed_secs = last_tick.elapsed().as_secs_f64().max(0.2);
                last_tick = Instant::now();

                sys.refresh_cpu_usage();
                sys.refresh_memory();
                sys.refresh_processes(ProcessesToUpdate::Some(&[pid]), true);

                let cpu_load_pct = sys.global_cpu_usage();
                let cpu_cores = sys.cpus().len().max(hardware.cpu_cores).max(1);
                let ram_total_mb = sys.total_memory() / 1_048_576;
                let ram_used_mb = sys.used_memory() / 1_048_576;

                let (process_rss_mb, disk_read_mbps, disk_write_mbps) =
                    if let Some(proc_) = sys.process(pid) {
                        let rss = proc_.memory() / 1_048_576;
                        let du = proc_.disk_usage();
                        let read_mbps = (du.read_bytes as f64 / 1_048_576.0) / elapsed_secs;
                        let write_mbps = (du.written_bytes as f64 / 1_048_576.0) / elapsed_secs;
                        (rss, read_mbps, write_mbps)
                    } else {
                        (0, 0.0, 0.0)
                    };

                // Run OS GPU probe on blocking pool so HTTP handlers never stall.
                let gpu_sample = tokio::task::spawn_blocking(move || {
                    probe_gpu_metrics(unified_memory, is_nvidia)
                })
                .await
                .unwrap_or_default();

                let vram_used_mb = gpu_sample.vram_used_mb.or(Some(process_rss_mb));
                let sample = SystemMetrics {
                    cpu_load_pct,
                    cpu_cores,
                    ram_used_mb,
                    ram_total_mb,
                    process_rss_mb,
                    gpu_name: gpu_name.clone(),
                    gpu_load_pct: gpu_sample.gpu_load_pct,
                    gpu_temp_c: gpu_sample.gpu_temp_c,
                    gpu_power_w: gpu_sample.gpu_power_w,
                    vram_used_mb,
                    vram_total_mb: gpu_sample.vram_total_mb.unwrap_or(vram_total_mb),
                    unified_memory,
                    disk_read_mbps,
                    disk_write_mbps,
                    gpus: gpu_sample.gpus,
                };

                store.record_system_sample(sample);
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
pub fn make_request_record(
    id: String,
    status: &str,
    slot: usize,
    lane: &str,
    model: String,
    prompt_tokens: u64,
    reused_tokens: u64,
    output_tokens: u64,
    prefill_ms: u64,
    decode_tps: f64,
    duration_ms: u64,
    stop_reason: &str,
) -> RequestRecord {
    let uncached = prompt_tokens.saturating_sub(reused_tokens);
    let prefill_tps = if uncached > 0 && prefill_ms > 0 {
        (uncached as f64) / (prefill_ms as f64 / 1000.0)
    } else {
        0.0
    };
    RequestRecord {
        id,
        timestamp_ms: now_ms(),
        time_label: now_time_label(),
        status: status.to_string(),
        slot,
        lane: lane.to_string(),
        model,
        prompt_tokens,
        reused_tokens,
        output_tokens,
        prefill_ms,
        prefill_tps,
        decode_tps,
        duration_ms,
        stop_reason: stop_reason.to_string(),
    }
}

fn compute_live_split_speeds(slots: &[SlotTelemetry]) -> (f64, f64) {
    let mut prefill_sum = 0.0;
    let mut decode_sum = 0.0;
    for s in slots {
        if s.state == "reading" {
            prefill_sum += if s.prefill_tps > 0.0 { s.prefill_tps } else { s.live_tps };
        } else if s.state == "generating" {
            decode_sum += if s.decode_tps > 0.0 { s.decode_tps } else { s.live_tps };
        }
    }
    (prefill_sum, decode_sum)
}

fn compute_split_speeds(
    slots: &[SlotTelemetry],
    recent: &VecDeque<RequestRecord>,
) -> (f64, String, f64, String) {
    let mut reading_n = 0usize;
    let mut reading_sum = 0.0;
    let mut gen_n = 0usize;
    let mut gen_sum = 0.0;
    let mut active_req_prefill = 0.0;
    for s in slots {
        if s.state == "reading" {
            reading_n += 1;
            reading_sum += if s.prefill_tps > 0.0 { s.prefill_tps } else { s.live_tps };
        } else if s.state == "generating" {
            gen_n += 1;
            gen_sum += if s.decode_tps > 0.0 { s.decode_tps } else { s.live_tps };
            if s.prefill_tps > active_req_prefill {
                active_req_prefill = s.prefill_tps;
            }
        }
    }
    let (prefill_tps, prefill_state) = if reading_n > 0 {
        let lbl = if reading_n > 1 {
            format!("reading · {reading_n} slots")
        } else {
            "reading".to_string()
        };
        (reading_sum, lbl)
    } else if active_req_prefill > 0.0 {
        (active_req_prefill, "active req".to_string())
    } else if let Some(last) = recent.iter().find(|r| r.prefill_tps > 0.0) {
        (last.prefill_tps, "last request".to_string())
    } else {
        (0.0, "idle".to_string())
    };

    let (decode_tps, decode_state) = if gen_n > 0 {
        let lbl = if gen_n > 1 {
            format!("generating · {gen_n} slots")
        } else {
            "generating".to_string()
        };
        (gen_sum, lbl)
    } else if let Some(last) = recent.iter().find(|r| r.decode_tps > 0.0) {
        (last.decode_tps, "last request".to_string())
    } else {
        (0.0, "idle".to_string())
    };

    (prefill_tps, prefill_state, decode_tps, decode_state)
}

fn compute_active_speed(
    slots: &[SlotTelemetry],
    recent: &VecDeque<RequestRecord>,
) -> (f64, String) {
    let mut reading_sum = 0.0;
    let mut reading_any = false;
    let mut gen_sum = 0.0;
    let mut gen_any = false;
    for s in slots {
        if s.state == "reading" {
            reading_any = true;
            reading_sum += s.live_tps;
        } else if s.state == "generating" {
            gen_any = true;
            gen_sum += s.live_tps;
        }
    }
    if reading_any {
        return (reading_sum, "reading the prompt".to_string());
    }
    if gen_any {
        return (gen_sum, "generating".to_string());
    }
    if let Some(last) = recent.front() {
        if last.decode_tps > 0.0 {
            return (last.decode_tps, "last decode".to_string());
        }
        if last.prefill_tps > 0.0 {
            return (last.prefill_tps, "last prefill".to_string());
        }
    }
    (0.0, "idle".to_string())
}

#[derive(Debug, Default)]
struct GpuProbe {
    gpu_load_pct: Option<f32>,
    vram_used_mb: Option<u64>,
    vram_total_mb: Option<u64>,
    gpu_temp_c: Option<f32>,
    gpu_power_w: Option<f32>,
    gpus: Vec<GpuMetrics>,
}

fn probe_gpu_metrics(apple_silicon: bool, is_nvidia: bool) -> GpuProbe {
    if is_nvidia {
        if let Some(out) = run_probe(
            "nvidia-smi",
            &[
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,index,name",
                "--format=csv,noheader,nounits",
            ],
        ) {
            return parse_nvidia_smi_metrics(&out);
        }
    }
    if apple_silicon {
        if let Some(out) = run_probe("ioreg", &["-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"]) {
            return parse_apple_ioreg_metrics(&out);
        }
    }
    GpuProbe::default()
}

fn run_probe(bin: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(bin).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn parse_apple_ioreg_metrics(output: &str) -> GpuProbe {
    let mut probe = GpuProbe::default();
    for line in output.lines() {
        if !line.contains("PerformanceStatistics") {
            continue;
        }
        if let Some(util) = extract_ioreg_u64(line, "\"Device Utilization %\"=") {
            probe.gpu_load_pct = Some((util as f32).clamp(0.0, 100.0));
        }
        if let Some(in_use_bytes) = extract_ioreg_u64(line, "\"In use system memory\"=") {
            if in_use_bytes > 0 {
                probe.vram_used_mb = Some(in_use_bytes / 1_048_576);
            }
        }
        break;
    }
    probe
}

fn extract_ioreg_u64(line: &str, key: &str) -> Option<u64> {
    let start = line.find(key)? + key.len();
    let digits: String = line[start..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse::<u64>().ok()
}

fn parse_nvidia_smi_metrics(output: &str) -> GpuProbe {
    let mut util_sum = 0.0f32;
    let mut util_cnt = 0usize;
    let mut mem_used = 0u64;
    let mut mem_total = 0u64;
    let mut max_temp: Option<f32> = None;
    let mut power_sum = 0.0f32;
    let mut power_any = false;

    let mut gpus = Vec::new();
    for (i, line) in output.lines().enumerate() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 3 {
            continue;
        }
        // columns 5.. (index, name) are optional; a name may itself contain commas
        gpus.push(GpuMetrics {
            index: parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(i as u32),
            name: if parts.len() > 6 { parts[6..].join(", ") } else { format!("GPU {i}") },
            load_pct: parts[0].parse().ok(),
            vram_used_mb: parts[1].parse().ok(),
            vram_total_mb: parts[2].parse().ok(),
            temp_c: parts.get(3).and_then(|s| s.parse().ok()),
            power_w: parts.get(4).and_then(|s| s.parse().ok()),
        });
        if let Ok(u) = parts[0].parse::<f32>() {
            util_sum += u;
            util_cnt += 1;
        }
        if let Ok(used) = parts[1].parse::<u64>() {
            mem_used += used;
        }
        if let Ok(total) = parts[2].parse::<u64>() {
            mem_total += total;
        }
        if let Some(t) = parts.get(3).and_then(|s| s.parse::<f32>().ok()) {
            max_temp = Some(max_temp.map_or(t, |cur| cur.max(t)));
        }
        if let Some(p) = parts.get(4).and_then(|s| s.parse::<f32>().ok()) {
            power_sum += p;
            power_any = true;
        }
    }

    GpuProbe {
        gpu_load_pct: (util_cnt > 0).then(|| util_sum / util_cnt as f32),
        vram_used_mb: (mem_total > 0).then_some(mem_used),
        vram_total_mb: (mem_total > 0).then_some(mem_total),
        gpu_temp_c: max_temp,
        gpu_power_w: power_any.then_some(power_sum),
        gpus,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_apple_ioreg_gpu_stats() {
        let sample = r#"      "PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=42609655808,"Tiler Utilization %"=14,"Renderer Utilization %"=39,"Device Utilization %"=88,"In use system memory"=6227702579}"#;
        let p = parse_apple_ioreg_metrics(sample);
        assert_eq!(p.gpu_load_pct, Some(88.0));
        assert_eq!(p.vram_used_mb, Some(5939));
    }

    #[test]
    fn parses_nvidia_smi_multi_gpu_stats() {
        let sample = "80, 12000, 24576, 68, 280.5\n40, 8000, 24576, 61, 190.0\n";
        let p = parse_nvidia_smi_metrics(sample);
        assert_eq!(p.gpu_load_pct, Some(60.0));
        assert_eq!(p.vram_used_mb, Some(20000));
        assert_eq!(p.vram_total_mb, Some(49152));
        assert_eq!(p.gpu_temp_c, Some(68.0));
        assert_eq!(p.gpu_power_w, Some(470.5));
        assert_eq!(p.gpus.len(), 2);
        assert_eq!(p.gpus[1].name, "GPU 1");
    }

    #[test]
    fn parses_nvidia_smi_per_gpu_with_index_and_name() {
        let sample = "12, 9000, 16303, 45, 60.2, 0, NVIDIA GeForce RTX 5080\n87, 21000, 24576, 64, 310.0, 1, NVIDIA GeForce RTX 3090\n";
        let p = parse_nvidia_smi_metrics(sample);
        assert_eq!(p.gpus.len(), 2);
        assert_eq!(p.gpus[1], GpuMetrics {
            index: 1,
            name: "NVIDIA GeForce RTX 3090".into(),
            load_pct: Some(87.0),
            vram_used_mb: Some(21000),
            vram_total_mb: Some(24576),
            temp_c: Some(64.0),
            power_w: Some(310.0),
        });
        assert_eq!(p.gpu_load_pct, Some(49.5));
        assert_eq!(p.gpu_power_w, Some(370.2));
    }

    #[test]
    fn split_prefill_and_decode_tracks_multi_slot_independently() {
        let mut s0 = SlotTelemetry::new(0);
        s0.state = "reading".into();
        s0.prefill_tps = 3500.0;
        let mut s1 = SlotTelemetry::new(1);
        s1.state = "generating".into();
        s1.prefill_tps = 2800.0;
        s1.decode_tps = 215.5;
        let slots = vec![s0, s1];
        let recent = VecDeque::new();

        let (pre, pre_st, dec, dec_st) = compute_split_speeds(&slots, &recent);
        assert_eq!(pre, 3500.0);
        assert_eq!(pre_st, "reading");
        assert_eq!(dec, 215.5);
        assert_eq!(dec_st, "generating");

        // When slot 0 finishes prefill and moves to generating, decode sums both slots
        // while prefill reports the active request's prefill speed.
        let mut slots2 = slots;
        slots2[0].state = "generating".into();
        slots2[0].decode_tps = 190.0;
        let (pre2, pre_st2, dec2, dec_st2) = compute_split_speeds(&slots2, &recent);
        assert_eq!(pre2, 3500.0);
        assert_eq!(pre_st2, "active req");
        assert!((dec2 - 405.5).abs() < 1e-6);
        assert_eq!(dec_st2, "generating · 2 slots");
    }
}
