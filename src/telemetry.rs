use std::collections::VecDeque;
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
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TelemetryHistory {
    pub speed_tps: Vec<f64>,
    pub gpu_load_pct: Vec<f32>,
    pub vram_used_mb: Vec<u64>,
    pub cpu_load_pct: Vec<f32>,
    pub disk_read_mbps: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TelemetrySnapshot {
    pub model_state: String,
    pub active_speed_tps: f64,
    pub speed_phase: String,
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
}

struct TelemetryInner {
    started_at: Instant,
    max_model_len: u64,
    slots: Vec<SlotTelemetry>,
    recent_requests: VecDeque<RequestRecord>,
    logs: VecDeque<TelemetryLogEntry>,
    system: SystemMetrics,
    speed_history: VecDeque<f64>,
    gpu_history: VecDeque<f32>,
    vram_history: VecDeque<u64>,
    cpu_history: VecDeque<f32>,
    disk_history: VecDeque<f64>,
    last_error_at: Option<Instant>,
    expert_cache: Option<ExpertCacheStats>,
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
                gpu_history: VecDeque::with_capacity(MAX_HISTORY_POINTS),
                vram_history: VecDeque::with_capacity(MAX_HISTORY_POINTS),
                cpu_history: VecDeque::with_capacity(MAX_HISTORY_POINTS),
                disk_history: VecDeque::with_capacity(MAX_HISTORY_POINTS),
                last_error_at: None,
                expert_cache: None,
            }),
        })
    }

    pub fn update_expert_cache(&self, stats: ExpertCacheStats) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.expert_cache = Some(stats);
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
            slot.started_at_ms = Some(now_ms());
        }
    }

    pub fn update_slot_prefill(&self, slot_idx: usize, processed_tokens: u64, live_prefill_tps: f64) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = g.slots.get_mut(slot_idx) {
            slot.state = "reading".to_string();
            slot.prompt_processed = processed_tokens;
            slot.context_used = processed_tokens.max(slot.context_used);
            if live_prefill_tps.is_finite() && live_prefill_tps > 0.0 {
                slot.live_tps = live_prefill_tps;
            }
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
        if let Some(slot) = g.slots.get_mut(slot_idx) {
            slot.state = "generating".to_string();
            slot.prompt_processed = slot.prompt_tokens;
            slot.output_tokens = output_tokens;
            slot.context_used = context_used;
            if live_decode_tps.is_finite() && live_decode_tps > 0.0 {
                slot.live_tps = live_decode_tps;
            }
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
        if g.recent_requests.len() >= MAX_RECENT_REQUESTS {
            g.recent_requests.pop_back();
        }
        g.recent_requests.push_front(rec);
    }

    pub fn record_system_sample(&self, sample: SystemMetrics) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let active_speed = compute_active_speed(&g.slots, &g.recent_requests).0;
        let gpu_pct = sample.gpu_load_pct.unwrap_or(0.0);
        let vram_mb = sample.vram_used_mb.unwrap_or(sample.process_rss_mb);
        let cpu_pct = sample.cpu_load_pct;
        let disk_mbps = sample.disk_read_mbps;

        g.system = sample;
        push_capped(&mut g.speed_history, active_speed, MAX_HISTORY_POINTS);
        push_capped(&mut g.gpu_history, gpu_pct, MAX_HISTORY_POINTS);
        push_capped(&mut g.vram_history, vram_mb, MAX_HISTORY_POINTS);
        push_capped(&mut g.cpu_history, cpu_pct, MAX_HISTORY_POINTS);
        push_capped(&mut g.disk_history, disk_mbps, MAX_HISTORY_POINTS);
    }

    pub fn snapshot(&self, total_queued: usize) -> TelemetrySnapshot {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let (active_speed_tps, speed_phase) = compute_active_speed(&g.slots, &g.recent_requests);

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
                gpu_load_pct: g.gpu_history.iter().copied().collect(),
                vram_used_mb: g.vram_history.iter().copied().collect(),
                cpu_load_pct: g.cpu_history.iter().copied().collect(),
                disk_read_mbps: g.disk_history.iter().copied().collect(),
            },
            expert_cache: g.expert_cache.clone(),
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
}

fn probe_gpu_metrics(apple_silicon: bool, is_nvidia: bool) -> GpuProbe {
    if is_nvidia {
        if let Some(out) = run_probe(
            "nvidia-smi",
            &[
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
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
    if let Some(amd) = probe_linux_amd_drm_metrics() {
        return amd;
    }
    GpuProbe::default()
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn build_amd_drm_probe(
    busy_pct: Option<f32>,
    vram_used_bytes: u64,
    vram_total_bytes: u64,
    gtt_used_bytes: u64,
    gtt_total_bytes: u64,
    temp_millic: Option<u64>,
    power_microw: Option<u64>,
) -> GpuProbe {
    let used_bytes = vram_used_bytes.saturating_add(gtt_used_bytes);
    let total_bytes = vram_total_bytes.saturating_add(gtt_total_bytes);
    GpuProbe {
        gpu_load_pct: busy_pct.map(|v| v.clamp(0.0, 100.0)),
        vram_used_mb: (total_bytes > 0).then_some(used_bytes / 1_048_576),
        vram_total_mb: (total_bytes > 0).then_some(total_bytes / 1_048_576),
        gpu_temp_c: temp_millic.map(|m| m as f32 / 1000.0),
        gpu_power_w: power_microw.map(|u| u as f32 / 1_000_000.0),
    }
}

#[cfg(target_os = "linux")]
fn probe_linux_amd_drm_metrics() -> Option<GpuProbe> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    for entry in entries.flatten() {
        let fname = entry.file_name();
        let fname_str = fname.to_string_lossy();
        if !fname_str.starts_with("card") || fname_str.contains('-') {
            continue;
        }
        let dev = entry.path().join("device");
        let Ok(vendor) = std::fs::read_to_string(dev.join("vendor")) else {
            continue;
        };
        if !vendor.trim().eq_ignore_ascii_case("0x1002") {
            continue;
        }
        let read_u64 = |p: std::path::PathBuf| -> Option<u64> {
            std::fs::read_to_string(p).ok()?.trim().parse::<u64>().ok()
        };
        let busy = read_u64(dev.join("gpu_busy_percent")).map(|v| v as f32);
        let vram_used = read_u64(dev.join("mem_info_vram_used")).unwrap_or(0);
        let vram_total = read_u64(dev.join("mem_info_vram_total")).unwrap_or(0);
        let gtt_used = read_u64(dev.join("mem_info_gtt_used")).unwrap_or(0);
        let gtt_total = read_u64(dev.join("mem_info_gtt_total")).unwrap_or(0);

        let mut temp_mc = None;
        let mut power_uw = None;
        if let Ok(hwmons) = std::fs::read_dir(dev.join("hwmon")) {
            for hm in hwmons.flatten() {
                let hp = hm.path();
                if temp_mc.is_none() {
                    temp_mc = read_u64(hp.join("temp1_input"));
                }
                if power_uw.is_none() {
                    power_uw = read_u64(hp.join("power1_average"))
                        .or_else(|| read_u64(hp.join("power1_input")));
                }
            }
        }
        return Some(build_amd_drm_probe(
            busy,
            vram_used,
            vram_total,
            gtt_used,
            gtt_total,
            temp_mc,
            power_uw,
        ));
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn probe_linux_amd_drm_metrics() -> Option<GpuProbe> {
    None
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

    for line in output.lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 3 {
            continue;
        }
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
    }

    #[test]
    fn builds_amd_vega7_drm_uma_plus_gtt_telemetry() {
        let p = build_amd_drm_probe(
            Some(94.0),
            480 * 1_048_576,
            512 * 1_048_576,
            3_100 * 1_048_576,
            8_192 * 1_048_576,
            Some(63_500),
            Some(32_400_000),
        );
        assert_eq!(p.gpu_load_pct, Some(94.0));
        assert_eq!(p.vram_used_mb, Some(3_580));
        assert_eq!(p.vram_total_mb, Some(8_704));
        assert_eq!(p.gpu_temp_c, Some(63.5));
        assert_eq!(p.gpu_power_w, Some(32.4));
    }
}
