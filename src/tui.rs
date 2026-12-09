use std::io;
use std::time::{Duration, Instant};

use anyhow::Result;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Cell, Clear, Paragraph, Row, Sparkline, Table, Wrap,
};
use ratatui::{Frame, Terminal};
use serde::Deserialize;

use crate::telemetry::TelemetrySnapshot;

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct StatusResponse {
    #[serde(default)]
    service: String,
    #[serde(default)]
    version: String,
    #[serde(default)]
    max_model_len: u64,
    #[serde(default)]
    kv_cache_quant: String,
    #[serde(default)]
    backend: BackendInfo,
    #[serde(default)]
    scheduler: SchedulerInfo,
    #[serde(default)]
    kv_cache: KvCacheInfo,
    #[serde(default)]
    hardware: HardwareInfo,
    #[serde(default)]
    telemetry: Option<TelemetrySnapshot>,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct BackendInfo {
    #[serde(default)]
    ready: bool,
    #[serde(default)]
    kind: String,
    #[serde(default)]
    upstream_url: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    detail: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct SchedulerInfo {
    #[serde(default)]
    interactive_slots: usize,
    #[serde(default)]
    batch_slots: usize,
    #[serde(default)]
    interactive_active: usize,
    #[serde(default)]
    interactive_queued: usize,
    #[serde(default)]
    batch_active: usize,
    #[serde(default)]
    batch_queued: usize,
    #[serde(default)]
    total_completed: u64,
    #[serde(default)]
    total_rejected: u64,
    #[serde(default)]
    tracked_prefixes: usize,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct KvCacheInfo {
    #[serde(default)]
    l1_vram_hits: u64,
    #[serde(default)]
    l2_ram_budget_mb: u64,
    #[serde(default)]
    l2_ram_used_bytes: u64,
    #[serde(default)]
    l2_entries: usize,
    #[serde(default)]
    l2_ram_hits: u64,
    #[serde(default)]
    l3_disk_dir: Option<String>,
    #[serde(default)]
    l3_disk_budget_mb: u64,
    #[serde(default)]
    l3_disk_files: usize,
    #[serde(default)]
    l3_disk_hits: u64,
    #[serde(default)]
    misses: u64,
    #[serde(default)]
    ram_evictions: u64,
    #[serde(default)]
    disk_evictions: u64,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct GpuInfo {
    #[serde(default)]
    vendor: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    vram_mb: Option<u64>,
    #[serde(default)]
    driver: Option<String>,
    #[serde(default)]
    backend_hint: String,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct HardwareInfo {
    #[serde(default)]
    recommended_backend: String,
    #[serde(default)]
    accelerators: Vec<String>,
    #[serde(default)]
    usable_vram_mb: u64,
    #[serde(default)]
    cpu_brand: String,
    #[serde(default)]
    cpu_cores: usize,
    #[serde(default)]
    total_memory_mb: u64,
    #[serde(default)]
    gpus: Vec<GpuInfo>,
}

#[derive(Clone, Copy)]
struct Theme {
    name: &'static str,
    accent: Color,
    progress: Color,
    url: Color,
    muted: Color,
    border: Color,
    warn: Color,
    error: Color,
    text: Color,
}

const THEMES: [Theme; 3] = [
    Theme {
        name: "Emerald",
        accent: Color::Rgb(52, 211, 153),
        progress: Color::Rgb(96, 165, 250),
        url: Color::Rgb(103, 232, 249),
        muted: Color::Rgb(120, 128, 142),
        border: Color::Rgb(72, 78, 90),
        warn: Color::Rgb(251, 191, 36),
        error: Color::Rgb(248, 113, 113),
        text: Color::Rgb(235, 238, 244),
    },
    Theme {
        name: "Cyan",
        accent: Color::Rgb(34, 211, 238),
        progress: Color::Rgb(129, 140, 248),
        url: Color::Rgb(52, 211, 153),
        muted: Color::Rgb(125, 133, 148),
        border: Color::Rgb(68, 76, 92),
        warn: Color::Rgb(251, 191, 36),
        error: Color::Rgb(248, 113, 113),
        text: Color::Rgb(236, 242, 248),
    },
    Theme {
        name: "Amber",
        accent: Color::Rgb(251, 191, 36),
        progress: Color::Rgb(249, 115, 22),
        url: Color::Rgb(56, 189, 248),
        muted: Color::Rgb(138, 130, 120),
        border: Color::Rgb(88, 82, 74),
        warn: Color::Rgb(251, 146, 60),
        error: Color::Rgb(248, 113, 113),
        text: Color::Rgb(245, 240, 230),
    },
];

const VIEW_NAMES: [&str; 7] = [
    "Overview",
    "Serving",
    "Requests",
    "Engine",
    "Hardware",
    "Logs",
    "Connect",
];

struct TuiApp {
    base_url: String,
    api_key: Option<String>,
    view: usize,
    theme_idx: usize,
    frozen: bool,
    show_help: bool,
    filtering: bool,
    filter_query: String,
    scroll_offset: usize,
    connected: bool,
    last_error: Option<String>,
    status: Option<StatusResponse>,
    last_fetch: Instant,
    poll_interval: Duration,
    /// `R` pressed: waiting for `y` to restart the server's systemd user service.
    restart_confirm: bool,
    /// Short message shown in the footer until the instant passes.
    notice: Option<(String, Instant)>,
}

/// systemd user unit that runs the server (`~/.config/systemd/user/cmod.service`).
fn restart_unit() -> String {
    std::env::var("CMOD_SERVICE_UNIT").unwrap_or_else(|_| "cmod".to_string())
}

impl TuiApp {
    fn theme(&self) -> Theme {
        THEMES[self.theme_idx % THEMES.len()]
    }

    async fn fetch_now(&mut self, client: &reqwest::Client) {
        let url = format!("{}/cmod/v1/status", self.base_url.trim_end_matches('/'));
        let mut req = client.get(&url);
        if let Some(ref key) = self.api_key {
            if !key.trim().is_empty() {
                req = req.header("Authorization", format!("Bearer {}", key.trim()));
            }
        }
        match req.send().await {
            Ok(resp) if resp.status().is_success() => match resp.json::<StatusResponse>().await {
                Ok(parsed) => {
                    self.status = Some(parsed);
                    self.connected = true;
                    self.last_error = None;
                }
                Err(e) => {
                    self.connected = false;
                    self.last_error = Some(format!("JSON parse error: {e}"));
                }
            },
            Ok(resp) => {
                self.connected = false;
                self.last_error = Some(format!("HTTP {} dari {}", resp.status(), url));
            }
            Err(e) => {
                self.connected = false;
                self.last_error = Some(format!("Tidak terhubung ke {} ({})", self.base_url, e));
            }
        }
        self.last_fetch = Instant::now();
    }
}

pub async fn run_tui(base_url: String, api_key: Option<String>, interval_ms: u64) -> Result<()> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_millis(1500))
        .build()?;

    let mut app = TuiApp {
        base_url: base_url.trim_end_matches('/').to_string(),
        api_key,
        view: 0,
        theme_idx: 0,
        frozen: false,
        show_help: false,
        filtering: false,
        filter_query: String::new(),
        scroll_offset: 0,
        connected: false,
        last_error: None,
        status: None,
        last_fetch: Instant::now() - Duration::from_secs(10),
        poll_interval: Duration::from_millis(interval_ms.clamp(250, 5000)),
        restart_confirm: false,
        notice: None,
    };

    app.fetch_now(&client).await;

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    let run_res = run_event_loop(&mut terminal, &mut app, &client).await;

    let _ = disable_raw_mode();
    let _ = execute!(terminal.backend_mut(), LeaveAlternateScreen);
    let _ = terminal.show_cursor();

    run_res
}

async fn run_event_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    app: &mut TuiApp,
    client: &reqwest::Client,
) -> Result<()> {
    loop {
        terminal.draw(|f| draw_ui(f, app))?;

        if !app.frozen && app.last_fetch.elapsed() >= app.poll_interval {
            app.fetch_now(client).await;
        }

        if event::poll(Duration::from_millis(80))? {
            if let Event::Key(key) = event::read()? {
                if key.kind != KeyEventKind::Press {
                    continue;
                }
                if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
                    return Ok(());
                }
                if app.restart_confirm {
                    app.restart_confirm = false;
                    if matches!(key.code, KeyCode::Char('y') | KeyCode::Char('Y')) {
                        let busy = app.status.as_ref().map(|st| {
                            let sc = &st.scheduler;
                            sc.interactive_active + sc.batch_active + sc.interactive_queued + sc.batch_queued
                        });
                        let msg = match busy {
                            Some(n) if n > 0 => format!("Batal: server sedang melayani {n} request"),
                            _ => {
                                let unit = restart_unit();
                                match std::process::Command::new("systemctl")
                                    .args(["--user", "restart", "--no-block", &unit])
                                    .stdout(std::process::Stdio::null())
                                    .stderr(std::process::Stdio::null())
                                    .status()
                                {
                                    Ok(s) if s.success() => format!("Restart {unit} dimulai (model dimuat ulang ~35 dtk)"),
                                    Ok(s) => format!("systemctl restart {unit} gagal ({s})"),
                                    Err(e) => format!("systemctl tidak bisa dijalankan: {e}"),
                                }
                            }
                        };
                        app.notice = Some((msg, Instant::now() + Duration::from_secs(8)));
                    }
                    continue;
                }
                if app.filtering {
                    match key.code {
                        KeyCode::Esc | KeyCode::Enter => {
                            app.filtering = false;
                        }
                        KeyCode::Backspace => {
                            app.filter_query.pop();
                            app.scroll_offset = 0;
                        }
                        KeyCode::Char(c) => {
                            app.filter_query.push(c);
                            app.scroll_offset = 0;
                        }
                        _ => {}
                    }
                    continue;
                }
                match key.code {
                    KeyCode::Char('q') => return Ok(()),
                    KeyCode::Char('?') => app.show_help = !app.show_help,
                    KeyCode::Esc => {
                        if app.show_help {
                            app.show_help = false;
                        } else if !app.filter_query.is_empty() {
                            app.filter_query.clear();
                        }
                    }
                    KeyCode::Char('1') => {
                        app.view = 0;
                        app.scroll_offset = 0;
                    }
                    KeyCode::Char('2') => {
                        app.view = 1;
                        app.scroll_offset = 0;
                    }
                    KeyCode::Char('3') => {
                        app.view = 2;
                        app.scroll_offset = 0;
                    }
                    KeyCode::Char('4') => {
                        app.view = 3;
                        app.scroll_offset = 0;
                    }
                    KeyCode::Char('5') => {
                        app.view = 4;
                        app.scroll_offset = 0;
                    }
                    KeyCode::Char('6') => {
                        app.view = 5;
                        app.scroll_offset = 0;
                    }
                    KeyCode::Char('7') => {
                        app.view = 6;
                        app.scroll_offset = 0;
                    }
                    KeyCode::Tab | KeyCode::Right => {
                        app.view = (app.view + 1) % VIEW_NAMES.len();
                        app.scroll_offset = 0;
                    }
                    KeyCode::BackTab | KeyCode::Left => {
                        app.view = (app.view + VIEW_NAMES.len() - 1) % VIEW_NAMES.len();
                        app.scroll_offset = 0;
                    }
                    KeyCode::Char(' ') => app.frozen = !app.frozen,
                    KeyCode::Char('r') => {
                        app.fetch_now(client).await;
                    }
                    KeyCode::Char('R') => app.restart_confirm = true,
                    KeyCode::Char('t') => {
                        app.theme_idx = (app.theme_idx + 1) % THEMES.len();
                    }
                    KeyCode::Char('/') => {
                        app.filtering = true;
                    }
                    KeyCode::Char('b') => {
                        open_in_browser(&format!("{}/#monitor", app.base_url));
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        app.scroll_offset = app.scroll_offset.saturating_add(1);
                    }
                    KeyCode::Up | KeyCode::Char('k') => {
                        app.scroll_offset = app.scroll_offset.saturating_sub(1);
                    }
                    _ => {}
                }
            }
        }
    }
}

fn open_in_browser(url: &str) {
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(url).spawn();
    #[cfg(target_os = "linux")]
    let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    #[cfg(target_os = "windows")]
    let _ = std::process::Command::new("cmd")
        .args(["/C", "start", url])
        .spawn();
}

fn draw_ui(f: &mut Frame, app: &TuiApp) {
    let area = f.area();
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), // Header + Tabs
            Constraint::Min(10),   // Main body
            Constraint::Length(1), // Footer
        ])
        .split(area);

    draw_header(f, app, chunks[0]);
    match app.view {
        0 => draw_overview(f, app, chunks[1]),
        1 => draw_serving(f, app, chunks[1]),
        2 => draw_requests(f, app, chunks[1]),
        3 => draw_engine(f, app, chunks[1]),
        4 => draw_hardware(f, app, chunks[1]),
        5 => draw_logs(f, app, chunks[1]),
        _ => draw_connect(f, app, chunks[1]),
    }
    draw_footer(f, app, chunks[2]);

    if app.show_help {
        draw_help_modal(f, app, area);
    }
}

fn draw_header(f: &mut Frame, app: &TuiApp, area: Rect) {
    let th = app.theme();
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
        ])
        .split(area);

    let (model_label, ctx_label, state_label, state_color) = if let Some(ref st) = app.status {
        let ctx_k = if st.max_model_len >= 1024 {
            format!("{}K", st.max_model_len / 1024)
        } else {
            format!("{}", st.max_model_len)
        };
        let (s_txt, s_col) = if let Some(ref tm) = st.telemetry {
            match tm.model_state.as_str() {
                "reading" => {
                    let pct = (tm.active_prompt_processed * 100)
                        .checked_div(tm.active_prompt_total)
                        .unwrap_or(0)
                        .min(100);
                    let ptps = if tm.prefill_speed_tps > 0.0 { tm.prefill_speed_tps } else { tm.active_speed_tps };
                    (
                        format!("Reading prompt · {pct}% · {ptps:.1} tok/s"),
                        th.progress,
                    )
                }
                "generating" => {
                    let dtps = if tm.decode_speed_tps > 0.0 { tm.decode_speed_tps } else { tm.active_speed_tps };
                    (
                        format!("Generating · {dtps:.1} tok/s"),
                        th.accent,
                    )
                }
                "queued" => ("Queued".to_string(), th.warn),
                "error" => ("Error".to_string(), th.error),
                _ => ("Idle · Ready".to_string(), th.accent),
            }
        } else if st.backend.ready {
            ("Ready".to_string(), th.accent)
        } else {
            ("Starting...".to_string(), th.warn)
        };
        (st.backend.model.clone(), ctx_k, s_txt, s_col)
    } else {
        (
            "disconnected".to_string(),
            "--".to_string(),
            "Offline".to_string(),
            th.error,
        )
    };

    let live_tag = if !app.connected {
        Span::styled("  [OFFLINE]", Style::default().fg(th.error).add_modifier(Modifier::BOLD))
    } else if app.frozen {
        Span::styled("  [FROZEN]", Style::default().fg(th.warn).add_modifier(Modifier::BOLD))
    } else {
        Span::styled("  [LIVE]", Style::default().fg(th.accent).add_modifier(Modifier::BOLD))
    };

    let left = Line::from(vec![
        Span::styled(
            "CMOD ",
            Style::default().fg(th.accent).add_modifier(Modifier::BOLD),
        ),
        Span::styled(VIEW_NAMES[app.view], Style::default().fg(th.accent)),
        Span::raw("   "),
        Span::styled(&app.base_url, Style::default().fg(th.url)),
        Span::raw("   "),
        Span::styled(
            format!("{model_label} {ctx_label}"),
            Style::default().fg(th.text).add_modifier(Modifier::BOLD),
        ),
    ]);

    let right = Line::from(vec![
        Span::styled("● ", Style::default().fg(state_color)),
        Span::styled(state_label, Style::default().fg(state_color)),
        live_tag,
    ]);

    let top_cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(20), Constraint::Length(38)])
        .split(rows[0]);
    f.render_widget(Paragraph::new(left), top_cols[0]);
    f.render_widget(
        Paragraph::new(right).alignment(ratatui::layout::Alignment::Right),
        top_cols[1],
    );

    let mut tab_spans = Vec::new();
    for (idx, name) in VIEW_NAMES.iter().enumerate() {
        if idx > 0 {
            tab_spans.push(Span::raw("  "));
        }
        if idx == app.view {
            tab_spans.push(Span::styled(
                format!("[{} {}]", idx + 1, name),
                Style::default().fg(th.accent).add_modifier(Modifier::BOLD),
            ));
        } else {
            tab_spans.push(Span::styled(
                format!("{} {}", idx + 1, name),
                Style::default().fg(th.muted),
            ));
        }
    }
    f.render_widget(Paragraph::new(Line::from(tab_spans)), rows[1]);

    let sep = "─".repeat(area.width as usize);
    f.render_widget(
        Paragraph::new(Span::styled(sep, Style::default().fg(th.border))),
        rows[2],
    );
}

fn draw_overview(f: &mut Frame, app: &TuiApp, area: Rect) {
    let th = app.theme();
    let Some(ref st) = app.status else {
        let msg = app
            .last_error
            .as_deref()
            .unwrap_or("Menghubungkan ke server cmod-inference...");
        let p = Paragraph::new(vec![
            Line::from(""),
            Line::from(Span::styled(
                format!("  Server cmod-inference tidak merespons di {}", app.base_url),
                Style::default().fg(th.error).add_modifier(Modifier::BOLD),
            )),
            Line::from(Span::styled(format!("  Detail: {msg}"), Style::default().fg(th.muted))),
            Line::from(""),
            Line::from(Span::styled(
                "  Jalankan server dengan:  cmod-inference serve --backend native --model-path ~/.cmod/models/<model>.gguf",
                Style::default().fg(th.text),
            )),
            Line::from(Span::styled(
                "  Monitor ini akan otomatis tersambung begitu server aktif.",
                Style::default().fg(th.muted),
            )),
        ])
        .wrap(Wrap { trim: false });
        f.render_widget(p, area);
        return;
    };

    let tm = st.telemetry.as_ref();
    // Per-GPU rows when there is more than one GPU (the cards show aggregates)
    let gpus: &[crate::telemetry::GpuMetrics] = tm.map(|t| t.system.gpus.as_slice()).unwrap_or(&[]);
    let gpu_rows = if gpus.len() > 1 { gpus.len() as u16 + 2 } else { 0 };

    let vertical = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),        // Model state + progress bar
            Constraint::Length(5),        // Row 1 metric cards
            Constraint::Length(5),        // Row 2 metric cards
            Constraint::Length(gpu_rows), // Per-GPU breakdown (multi-GPU only)
            Constraint::Min(7),           // Bottom: bars + recent requests
        ])
        .split(area);

    // 1. Model state banner
    draw_model_state_bar(f, app, st, vertical[0]);

    // 2. Metric cards Row 1 (Decode, Prefill, GPU load, VRAM)
    let r1 = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(25),
            Constraint::Percentage(25),
            Constraint::Percentage(25),
            Constraint::Percentage(25),
        ])
        .split(vertical[1]);

    let dec_val = tm.map(|t| t.decode_speed_tps).unwrap_or(0.0);
    let dec_sub = tm
        .map(|t| t.decode_speed_state.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("idle")
        .to_string();
    let dec_hist: Vec<u64> = tm
        .map(|t| t.history.decode_tps.iter().map(|v| (*v * 10.0) as u64).collect())
        .unwrap_or_default();
    draw_metric_card(
        f,
        r1[0],
        "Decode",
        &format!("{dec_val:.1} tok/s"),
        &dec_sub,
        &dec_hist,
        None,
        th,
    );

    let pre_val = tm.map(|t| t.prefill_speed_tps).unwrap_or(0.0);
    let pre_sub = tm
        .map(|t| t.prefill_speed_state.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("idle")
        .to_string();
    let pre_hist: Vec<u64> = tm
        .map(|t| t.history.prefill_tps.iter().map(|v| (*v * 10.0) as u64).collect())
        .unwrap_or_default();
    draw_metric_card(
        f,
        r1[1],
        "Prefill",
        &format!("{pre_val:.1} tok/s"),
        &pre_sub,
        &pre_hist,
        None,
        th,
    );

    let gpu_pct = tm.and_then(|t| t.system.gpu_load_pct);
    let gpu_label = gpu_pct
        .map(|v| format!("{v:.0} %"))
        .unwrap_or_else(|| "-- %".to_string());
    let gpu_name = if gpus.len() > 1 {
        format!("avg of {} GPUs", gpus.len())
    } else {
        tm.map(|t| short_gpu_name(&t.system.gpu_name))
            .unwrap_or_else(|| st.hardware.recommended_backend.clone())
    };
    let gpu_hist: Vec<u64> = tm
        .map(|t| t.history.gpu_load_pct.iter().map(|v| *v as u64).collect())
        .unwrap_or_default();
    draw_metric_card(
        f,
        r1[2],
        "GPU load",
        &gpu_label,
        &gpu_name,
        &gpu_hist,
        Some(100),
        th,
    );

    let vram_used_mb = tm
        .and_then(|t| t.system.vram_used_mb)
        .unwrap_or(0);
    let vram_total_mb = tm
        .map(|t| t.system.vram_total_mb)
        .unwrap_or(st.hardware.usable_vram_mb)
        .max(1);
    let rss_gb = tm.map(|t| t.system.process_rss_mb as f64 / 1024.0).unwrap_or(0.0);
    let kv_hits = st.kv_cache.l1_vram_hits + st.kv_cache.l2_ram_hits + st.kv_cache.l3_disk_hits;
    let vram_hist: Vec<u64> = tm
        .map(|t| t.history.vram_used_mb.clone())
        .unwrap_or_default();
    draw_metric_card(
        f,
        r1[3],
        "VRAM",
        &format!("{:.1} / {:.0} GB", vram_used_mb as f64 / 1024.0, vram_total_mb as f64 / 1024.0),
        &format!("RSS {rss_gb:.1} GB · {kv_hits} KV hits"),
        &vram_hist,
        Some(vram_total_mb),
        th,
    );

    // 3. Metric cards Row 2 (GPU temp, Power, CPU, Disk read)
    let r2 = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(25),
            Constraint::Percentage(25),
            Constraint::Percentage(25),
            Constraint::Percentage(25),
        ])
        .split(vertical[2]);

    let temp_label = tm
        .and_then(|t| t.system.gpu_temp_c)
        .map(|t| format!("{t:.0} °C"))
        .unwrap_or_else(|| "-- °C".to_string());
    draw_metric_card(
        f,
        r2[0],
        "GPU temp",
        &temp_label,
        &format!("kv_quant: {} · {}", st.kv_cache_quant, st.backend.kind),
        &[],
        None,
        th,
    );

    let power_label = tm
        .and_then(|t| t.system.gpu_power_w)
        .map(|w| format!("{w:.0} W"))
        .unwrap_or_else(|| "-- W".to_string());
    let active_slots = st.scheduler.interactive_active + st.scheduler.batch_active;
    let total_slots = tm.map(|t| t.slots.len()).unwrap_or(st.scheduler.interactive_slots);
    draw_metric_card(
        f,
        r2[1],
        "Power",
        &power_label,
        &format!("slots {active_slots}/{total_slots} · done {}", st.scheduler.total_completed),
        &[],
        None,
        th,
    );

    let cpu_pct = tm.map(|t| t.system.cpu_load_pct).unwrap_or(0.0);
    let cpu_cores = tm.map(|t| t.system.cpu_cores).unwrap_or(st.hardware.cpu_cores);
    let cpu_hist: Vec<u64> = tm
        .map(|t| t.history.cpu_load_pct.iter().map(|v| *v as u64).collect())
        .unwrap_or_default();
    draw_metric_card(
        f,
        r2[2],
        "CPU",
        &format!("{cpu_pct:.0} %"),
        &format!("{cpu_cores} cores"),
        &cpu_hist,
        Some(100),
        th,
    );

    let disk_r = tm.map(|t| t.system.disk_read_mbps).unwrap_or(0.0);
    let disk_w = tm.map(|t| t.system.disk_write_mbps).unwrap_or(0.0);
    let disk_hist: Vec<u64> = tm
        .map(|t| {
            t.history
                .disk_read_mbps
                .iter()
                .map(|v| (*v * 10.0) as u64)
                .collect()
        })
        .unwrap_or_default();
    draw_metric_card(
        f,
        r2[3],
        "Disk read",
        &format!("{disk_r:.1} MB/s"),
        &format!("write {disk_w:.1} MB/s"),
        &disk_hist,
        None,
        th,
    );

    if gpu_rows > 0 {
        let hist: &[Vec<f32>] = tm.map(|t| t.history.gpu_load_per_gpu.as_slice()).unwrap_or(&[]);
        draw_gpu_breakdown(f, gpus, hist, vertical[3], th);
    }

    // 4. Bottom split: left gauges (Context fill, KV-Cache L2, System RAM) | right Recent requests
    let bottom = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(34), Constraint::Percentage(66)])
        .split(vertical[4]);

    draw_bottom_bars(f, st, bottom[0], th);
    draw_recent_requests_compact(f, st, bottom[1], th, &app.filter_query);
}

fn draw_model_state_bar(f: &mut Frame, app: &TuiApp, st: &StatusResponse, area: Rect) {
    let th = app.theme();
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Length(1), Constraint::Length(1)])
        .split(area);

    let state = st
        .telemetry
        .as_ref()
        .map(|t| t.model_state.as_str())
        .unwrap_or("idle");

    let states = [
        ("idle", "Idle"),
        ("reading", "Reading"),
        ("generating", "Generating"),
        ("queued", "Queued"),
        ("error", "Error"),
    ];
    let mut spans = vec![Span::styled(
        "Model state  ",
        Style::default().fg(th.accent).add_modifier(Modifier::BOLD),
    )];
    for (key, label) in states {
        if key == state {
            let col = match key {
                "reading" => th.progress,
                "generating" => th.accent,
                "queued" => th.warn,
                "error" => th.error,
                _ => th.accent,
            };
            spans.push(Span::styled(
                format!("[{label}]  "),
                Style::default().fg(col).add_modifier(Modifier::BOLD),
            ));
        } else {
            spans.push(Span::styled(format!("{label}  "), Style::default().fg(th.muted)));
        }
    }

    let (right_text, ratio, bar_color) = if let Some(ref tm) = st.telemetry {
        match tm.model_state.as_str() {
            "reading" => {
                let total = tm.active_prompt_total.max(1);
                let proc = tm.active_prompt_processed.min(total);
                let r = proc as f64 / total as f64;
                let ptps = if tm.prefill_speed_tps > 0.0 { tm.prefill_speed_tps } else { tm.active_speed_tps };
                (
                    format!(
                        "{} / {} tokens · {:.0}% · prefill {ptps:.1} tok/s",
                        fmt_commas(proc),
                        fmt_commas(total),
                        r * 100.0,
                    ),
                    r,
                    th.progress,
                )
            }
            "generating" => {
                let total = tm.context_total.max(1);
                let used = (tm.active_prompt_total + tm.active_output_tokens).min(total);
                let r = (used as f64 / total as f64).clamp(0.05, 1.0);
                let dtps = if tm.decode_speed_tps > 0.0 { tm.decode_speed_tps } else { tm.active_speed_tps };
                let pre = if tm.prefill_speed_tps > 0.0 {
                    format!(" · prefill {:.0} tok/s", tm.prefill_speed_tps)
                } else {
                    String::new()
                };
                (
                    format!(
                        "{} out tokens · decode {dtps:.1} tok/s{pre}",
                        fmt_commas(tm.active_output_tokens),
                    ),
                    r,
                    th.accent,
                )
            }
            _ => {
                let up = fmt_duration_secs(tm.uptime_secs);
                (
                    format!("uptime {up} · {} reqs done", st.scheduler.total_completed),
                    0.0,
                    th.border,
                )
            }
        }
    } else {
        ("waiting...".to_string(), 0.0, th.border)
    };

    let header_cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(30), Constraint::Length(36)])
        .split(rows[0]);
    f.render_widget(Paragraph::new(Line::from(spans)), header_cols[0]);
    f.render_widget(
        Paragraph::new(Span::styled(right_text, Style::default().fg(th.muted)))
            .alignment(ratatui::layout::Alignment::Right),
        header_cols[1],
    );

    let bar_w = area.width as usize;
    let filled = ((bar_w as f64) * ratio).round() as usize;
    let empty = bar_w.saturating_sub(filled);
    let bar_line = Line::from(vec![
        Span::styled("█".repeat(filled), Style::default().fg(bar_color)),
        Span::styled("░".repeat(empty), Style::default().fg(Color::Rgb(45, 50, 60))),
    ]);
    f.render_widget(Paragraph::new(bar_line), rows[1]);
}

#[allow(clippy::too_many_arguments)]
/// One row per GPU: name, load bar, load %, VRAM, temperature, power, and a load sparkline.
fn draw_gpu_breakdown(
    f: &mut Frame,
    gpus: &[crate::telemetry::GpuMetrics],
    hist: &[Vec<f32>],
    area: Rect,
    th: Theme,
) {
    let block = Block::default()
        .title(Span::styled(" GPUs ", Style::default().fg(th.muted)))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(th.border));
    let inner = block.inner(area);
    f.render_widget(block, area);
    const BAR: usize = 16;
    for (i, g) in gpus.iter().enumerate() {
        if i as u16 >= inner.height {
            break;
        }
        let row = Rect { x: inner.x, y: inner.y + i as u16, width: inner.width, height: 1 };
        let load = g.load_pct.unwrap_or(0.0).clamp(0.0, 100.0);
        let filled = ((load / 100.0) * BAR as f32).round() as usize;
        let bar_color = if load >= 90.0 { th.warn } else { th.accent };
        let name = short_gpu_name(&g.name.replace("NVIDIA ", "").replace("GeForce ", ""));
        let vram = match (g.vram_used_mb, g.vram_total_mb) {
            (Some(u), Some(t)) => format!("{:.1}/{:.0} GB", u as f64 / 1024.0, t as f64 / 1024.0),
            _ => "--".to_string(),
        };
        let temp = g.temp_c.map_or("--".to_string(), |t| format!("{t:.0}°C"));
        let power = g.power_w.map_or("--".to_string(), |w| format!("{w:.0} W"));
        let load_txt = g.load_pct.map_or(" --%".to_string(), |v| format!("{v:>3.0}%"));
        let spans = vec![
            Span::styled(format!(" GPU{} ", g.index), Style::default().fg(th.muted)),
            Span::styled(format!("{name:<12} "), Style::default().fg(th.text)),
            Span::styled("█".repeat(filled), Style::default().fg(bar_color)),
            Span::styled("░".repeat(BAR - filled), Style::default().fg(th.border)),
            Span::styled(format!(" {load_txt}"), Style::default().fg(th.text).add_modifier(Modifier::BOLD)),
            Span::styled(format!("  VRAM {vram:<12}"), Style::default().fg(th.text)),
            Span::styled(format!(" {temp:>5}  {power:>6} "), Style::default().fg(th.muted)),
        ];
        let text_w: u16 = spans.iter().map(|s| s.width() as u16).sum();
        f.render_widget(Paragraph::new(Line::from(spans)), row);
        // load history in whatever width is left
        if let Some(h) = hist.get(i) {
            if row.width > text_w + 4 && !h.is_empty() {
                let w = row.width - text_w - 2;
                let data: Vec<u64> = h.iter().rev().take(w as usize).rev().map(|v| *v as u64).collect();
                let spark_area = Rect { x: row.x + text_w + 1, y: row.y, width: w, height: 1 };
                f.render_widget(
                    Sparkline::default().data(&data).max(100).style(Style::default().fg(bar_color)),
                    spark_area,
                );
            }
        }
    }
}

fn draw_metric_card(
    f: &mut Frame,
    area: Rect,
    title: &str,
    value: &str,
    sub: &str,
    spark: &[u64],
    max_val: Option<u64>,
    th: Theme,
) {
    let block = Block::default()
        .title(Span::styled(format!(" {title} "), Style::default().fg(th.muted)))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(th.border));
    let inner = block.inner(area);
    f.render_widget(block, area);

    if inner.height < 2 {
        return;
    }
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(1),
        ])
        .split(inner);

    f.render_widget(
        Paragraph::new(Span::styled(
            format!(" {value}"),
            Style::default().fg(th.text).add_modifier(Modifier::BOLD),
        )),
        rows[0],
    );
    f.render_widget(
        Paragraph::new(Span::styled(format!(" {sub}"), Style::default().fg(th.muted))),
        rows[1],
    );

    if !spark.is_empty() && rows[2].width > 2 {
        let spark_area = Rect {
            x: rows[2].x + 1,
            y: rows[2].y,
            width: rows[2].width.saturating_sub(2),
            height: rows[2].height,
        };
        let mut s = Sparkline::default()
            .data(spark)
            .style(Style::default().fg(th.accent));
        if let Some(m) = max_val {
            s = s.max(m.max(1));
        }
        f.render_widget(s, spark_area);
    }
}

fn draw_bottom_bars(f: &mut Frame, st: &StatusResponse, area: Rect, th: Theme) {
    let inner = Rect {
        x: area.x,
        y: area.y,
        width: area.width.saturating_sub(2),
        height: area.height,
    };
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2),
            Constraint::Length(2),
            Constraint::Length(2),
            Constraint::Min(0),
        ])
        .split(inner);

    let tm = st.telemetry.as_ref();

    // 1. Context fill
    let ctx_used = tm.map(|t| t.context_used).unwrap_or(0);
    let ctx_total = st.max_model_len.max(1);
    let ctx_ratio = (ctx_used as f64 / ctx_total as f64).clamp(0.0, 1.0);
    draw_meter(
        f,
        rows[0],
        "Context fill",
        &format!(
            "{} / {}  {:.0}%",
            fmt_k(ctx_used),
            fmt_k(ctx_total),
            ctx_ratio * 100.0
        ),
        ctx_ratio,
        th.accent,
        th,
    );

    // 2. Experts in VRAM (when NVMe-MoE engine active) or KV-Cache L1/L2
    if let Some(ec) = tm.and_then(|t| t.expert_cache.as_ref()) {
        let cap = ec.capacity_experts.max(1) as f64;
        let ratio = (ec.cached_experts as f64 / cap).clamp(0.0, 1.0);
        draw_meter(
            f,
            rows[1],
            "Experts in VRAM",
            &format!(
                "{}/{} · {:.1} GB ({:.0}% hit)",
                ec.cached_experts,
                ec.capacity_experts,
                ec.vram_used_mb / 1024.0,
                ec.hit_rate_pct
            ),
            ratio,
            th.progress,
            th,
        );
    } else {
        let kv = &st.kv_cache;
        let total_hits = kv.l1_vram_hits + kv.l2_ram_hits + kv.l3_disk_hits;
        let total_lookups = total_hits + kv.misses;
        let hit_pct = (total_hits * 100).checked_div(total_lookups).unwrap_or(0);
        let l2_mb = kv.l2_ram_used_bytes as f64 / 1_048_576.0;
        let l2_budget = kv.l2_ram_budget_mb.max(1) as f64;
        let l2_ratio = (l2_mb / l2_budget).clamp(0.0, 1.0);
        draw_meter(
            f,
            rows[1],
            "KV-Cache L1/L2",
            &format!(
                "{hit_pct}% hit · L1:{} L2:{:.0}MB",
                kv.l1_vram_hits, l2_mb
            ),
            l2_ratio,
            th.progress,
            th,
        );
    }

    // 3. System RAM
    let ram_used = tm.map(|t| t.system.ram_used_mb).unwrap_or(0) as f64 / 1024.0;
    let ram_total = tm
        .map(|t| t.system.ram_total_mb)
        .unwrap_or(st.hardware.total_memory_mb)
        .max(1) as f64
        / 1024.0;
    let ram_ratio = (ram_used / ram_total).clamp(0.0, 1.0);
    let ram_color = if ram_ratio > 0.88 {
        th.warn
    } else {
        th.accent
    };
    draw_meter(
        f,
        rows[2],
        "System RAM",
        &format!("{ram_used:.1} / {ram_total:.0} GB"),
        ram_ratio,
        ram_color,
        th,
    );
}

fn draw_meter(
    f: &mut Frame,
    area: Rect,
    label: &str,
    right: &str,
    ratio: f64,
    bar_color: Color,
    th: Theme,
) {
    if area.height < 2 {
        return;
    }
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Length(1)])
        .split(area);

    let line = Line::from(vec![
        Span::styled(
            format!("{label}  "),
            Style::default().fg(th.accent).add_modifier(Modifier::BOLD),
        ),
        Span::styled(right, Style::default().fg(th.muted)),
    ]);
    f.render_widget(Paragraph::new(line), rows[0]);

    let w = area.width as usize;
    let filled = ((w as f64) * ratio).round() as usize;
    let empty = w.saturating_sub(filled);
    let bar = Line::from(vec![
        Span::styled("█".repeat(filled), Style::default().fg(bar_color)),
        Span::styled("░".repeat(empty), Style::default().fg(Color::Rgb(45, 50, 60))),
    ]);
    f.render_widget(Paragraph::new(bar), rows[1]);
}

fn draw_recent_requests_compact(
    f: &mut Frame,
    st: &StatusResponse,
    area: Rect,
    th: Theme,
    filter: &str,
) {
    let title = if filter.is_empty() {
        "Recent requests".to_string()
    } else {
        format!("Recent requests (filter: {filter})")
    };

    let rows_layout = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(3)])
        .split(area);

    f.render_widget(
        Paragraph::new(Span::styled(
            title,
            Style::default().fg(th.accent).add_modifier(Modifier::BOLD),
        )),
        rows_layout[0],
    );

    let header = Row::new(vec![
        Cell::from("TIME"),
        Cell::from("STATUS"),
        Cell::from("PROMPT"),
        Cell::from("REUSED"),
        Cell::from("OUTPUT"),
        Cell::from("READ/S"),
        Cell::from("TOK/S"),
        Cell::from("DURATION"),
    ])
    .style(Style::default().fg(th.muted));

    let flt = filter.to_ascii_lowercase();
    let max_rows = rows_layout[1].height.saturating_sub(1) as usize;
    let mut table_rows = Vec::new();
    if let Some(ref tm) = st.telemetry {
        for rec in tm
            .recent_requests
            .iter()
            .filter(|r| {
                flt.is_empty()
                    || r.model.to_ascii_lowercase().contains(&flt)
                    || r.status.to_ascii_lowercase().contains(&flt)
                    || r.time_label.contains(&flt)
            })
            .take(max_rows.max(1))
        {
            let status_col = match rec.status.as_str() {
                "done" => th.accent,
                "error" => th.error,
                _ => th.warn,
            };
            let status_lbl = match rec.status.as_str() {
                "done" => "Done",
                "error" => "Error",
                "cancelled" => "Cancel",
                other => other,
            };
            let tps_str = if rec.decode_tps > 0.0 {
                format!("{:>5.1}", rec.decode_tps)
            } else {
                "   --".to_string()
            };
            let read_str = if rec.prefill_tps > 0.0 {
                format!("{:>6.1}", rec.prefill_tps)
            } else {
                "    --".to_string()
            };
            table_rows.push(Row::new(vec![
                Cell::from(rec.time_label.clone()).style(Style::default().fg(th.text)),
                Cell::from(status_lbl).style(Style::default().fg(status_col)),
                Cell::from(format!("{:>7}", fmt_commas(rec.prompt_tokens)))
                    .style(Style::default().fg(th.text)),
                Cell::from(format!("{:>6}", fmt_commas(rec.reused_tokens)))
                    .style(Style::default().fg(if rec.reused_tokens > 0 { th.accent } else { th.muted })),
                Cell::from(format!("{:>6}", fmt_commas(rec.output_tokens)))
                    .style(Style::default().fg(th.text)),
                Cell::from(read_str).style(Style::default().fg(th.text)),
                Cell::from(tps_str).style(Style::default().fg(th.text)),
                Cell::from(format!("{:>6.1} s", rec.duration_ms as f64 / 1000.0))
                    .style(Style::default().fg(th.muted)),
            ]));
        }
    }

    if table_rows.is_empty() {
        table_rows.push(Row::new(vec![
            Cell::from("--:--:--").style(Style::default().fg(th.muted)),
            Cell::from("Waiting").style(Style::default().fg(th.muted)),
            Cell::from("-"),
            Cell::from("-"),
            Cell::from("-"),
            Cell::from("-"),
            Cell::from("-"),
            Cell::from("-"),
        ]));
    }

    let widths = [
        Constraint::Length(9),
        Constraint::Length(7),
        Constraint::Length(8),
        Constraint::Length(7),
        Constraint::Length(7),
        Constraint::Length(7),
        Constraint::Length(7),
        Constraint::Length(9),
    ];
    let table = Table::new(table_rows, widths).header(header).column_spacing(1);
    f.render_widget(table, rows_layout[1]);
}

fn draw_serving(f: &mut Frame, app: &TuiApp, area: Rect) {
    let th = app.theme();
    let Some(ref st) = app.status else {
        draw_overview(f, app, area);
        return;
    };
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(8), Constraint::Length(8)])
        .split(area);

    let header = Row::new(vec![
        "SLOT", "STATE", "LANE", "MODEL", "PROMPT", "OUTPUT", "CTX USED", "PREFILL", "DECODE", "PREFIX",
    ])
    .style(Style::default().fg(th.accent).add_modifier(Modifier::BOLD));

    let mut slot_rows = Vec::new();
    if let Some(ref tm) = st.telemetry {
        for s in &tm.slots {
            let st_col = match s.state.as_str() {
                "reading" => th.progress,
                "generating" => th.accent,
                "error" => th.error,
                _ => th.muted,
            };
            let ctx_pct = (s.context_used * 100)
                .checked_div(st.max_model_len)
                .unwrap_or(0);
            slot_rows.push(Row::new(vec![
                Cell::from(format!("#{}", s.slot)),
                Cell::from(s.state.clone()).style(Style::default().fg(st_col)),
                Cell::from(s.lane.clone().unwrap_or_else(|| "-".to_string())),
                Cell::from(s.model.clone().unwrap_or_else(|| st.backend.model.clone())),
                Cell::from(format!("{}/{}", s.prompt_processed, s.prompt_tokens)),
                Cell::from(s.output_tokens.to_string()),
                Cell::from(format!("{} ({ctx_pct}%)", fmt_k(s.context_used))),
                Cell::from(if s.prefill_tps > 0.0 {
                    format!("{:.0} t/s", s.prefill_tps)
                } else {
                    "--".to_string()
                })
                .style(Style::default().fg(if s.prefill_tps > 0.0 { th.progress } else { th.muted })),
                Cell::from(if s.decode_tps > 0.0 {
                    format!("{:.1} t/s", s.decode_tps)
                } else {
                    "--".to_string()
                })
                .style(Style::default().fg(if s.decode_tps > 0.0 { th.accent } else { th.muted })),
                Cell::from(s.last_prefix.clone().unwrap_or_else(|| "-".to_string()))
                    .style(Style::default().fg(th.muted)),
            ]));
        }
    }

    let slot_table = Table::new(
        slot_rows,
        [
            Constraint::Length(5),
            Constraint::Length(11),
            Constraint::Length(11),
            Constraint::Min(12),
            Constraint::Length(12),
            Constraint::Length(7),
            Constraint::Length(12),
            Constraint::Length(11),
            Constraint::Length(10),
            Constraint::Length(10),
        ],
    )
    .header(header)
    .block(
        Block::default()
            .title(" VRAM Context Pool Slots ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(th.border)),
    );
    f.render_widget(slot_table, rows[0]);

    let sc = &st.scheduler;
    let kv = &st.kv_cache;
    let info_lines = vec![
        Line::from(vec![
            Span::styled("Scheduler   : ", Style::default().fg(th.accent)),
            Span::raw(format!(
                "interactive {}/{} (queue {})  |  batch {}/{} (queue {})  |  completed {}  |  rejected {}  |  prefixes {}",
                sc.interactive_active,
                sc.interactive_slots,
                sc.interactive_queued,
                sc.batch_active,
                sc.batch_slots,
                sc.batch_queued,
                sc.total_completed,
                sc.total_rejected,
                sc.tracked_prefixes
            )),
        ]),
        Line::from(vec![
            Span::styled("L1 VRAM     : ", Style::default().fg(th.accent)),
            Span::raw(format!("{} hits (zero-copy hot slot)", kv.l1_vram_hits)),
        ]),
        Line::from(vec![
            Span::styled("L2 Host RAM : ", Style::default().fg(th.accent)),
            Span::raw(format!(
                "{:.1} / {} MB  |  {} entries  |  {} hits  |  {} evictions",
                kv.l2_ram_used_bytes as f64 / 1_048_576.0,
                kv.l2_ram_budget_mb,
                kv.l2_entries,
                kv.l2_ram_hits,
                kv.ram_evictions
            )),
        ]),
        Line::from(vec![
            Span::styled("L3 NVMe Disk: ", Style::default().fg(th.accent)),
            Span::raw(format!(
                "{} files (budget {} MB)  |  {} hits  |  {} evictions  |  dir: {}",
                kv.l3_disk_files,
                kv.l3_disk_budget_mb,
                kv.l3_disk_hits,
                kv.disk_evictions,
                kv.l3_disk_dir.as_deref().unwrap_or("disabled")
            )),
        ]),
        Line::from(vec![
            Span::styled("Cache Misses: ", Style::default().fg(th.muted)),
            Span::raw(format!("{}", kv.misses)),
        ]),
    ];
    let p = Paragraph::new(info_lines).block(
        Block::default()
            .title(" Priority Scheduler & 3-Tier KV-Cache ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(th.border)),
    );
    f.render_widget(p, rows[1]);
}

fn draw_requests(f: &mut Frame, app: &TuiApp, area: Rect) {
    let th = app.theme();
    let Some(ref st) = app.status else {
        draw_overview(f, app, area);
        return;
    };
    let flt = app.filter_query.to_ascii_lowercase();
    let header = Row::new(vec![
        "TIME", "STATUS", "SLOT", "LANE", "MODEL", "PROMPT", "REUSED", "OUTPUT", "TTFT",
        "READ/S", "TOK/S", "DURATION", "STOP",
    ])
    .style(Style::default().fg(th.accent).add_modifier(Modifier::BOLD));

    let mut rows = Vec::new();
    if let Some(ref tm) = st.telemetry {
        for r in tm
            .recent_requests
            .iter()
            .filter(|r| {
                flt.is_empty()
                    || r.model.to_ascii_lowercase().contains(&flt)
                    || r.status.to_ascii_lowercase().contains(&flt)
                    || r.lane.to_ascii_lowercase().contains(&flt)
            })
            .skip(app.scroll_offset)
        {
            let col = match r.status.as_str() {
                "done" => th.accent,
                "error" => th.error,
                _ => th.warn,
            };
            rows.push(Row::new(vec![
                Cell::from(r.time_label.clone()),
                Cell::from(r.status.clone()).style(Style::default().fg(col)),
                Cell::from(format!("#{}", r.slot)),
                Cell::from(r.lane.clone()),
                Cell::from(r.model.clone()),
                Cell::from(fmt_commas(r.prompt_tokens)),
                Cell::from(fmt_commas(r.reused_tokens)),
                Cell::from(fmt_commas(r.output_tokens)),
                Cell::from(format!("{} ms", r.prefill_ms)),
                Cell::from(if r.prefill_tps > 0.0 {
                    format!("{:.1}", r.prefill_tps)
                } else {
                    "-".to_string()
                }),
                Cell::from(if r.decode_tps > 0.0 {
                    format!("{:.1}", r.decode_tps)
                } else {
                    "--".to_string()
                }),
                Cell::from(format!("{:.2} s", r.duration_ms as f64 / 1000.0)),
                Cell::from(r.stop_reason.clone()).style(Style::default().fg(th.muted)),
            ]));
        }
    }

    let title = if app.filter_query.is_empty() {
        " Recent Requests (↑/↓ scroll, / filter) ".to_string()
    } else {
        format!(" Recent Requests [filter: {}] ", app.filter_query)
    };
    let table = Table::new(
        rows,
        [
            Constraint::Length(9),
            Constraint::Length(9),
            Constraint::Length(5),
            Constraint::Length(11),
            Constraint::Min(14),
            Constraint::Length(8),
            Constraint::Length(8),
            Constraint::Length(7),
            Constraint::Length(9),
            Constraint::Length(7),
            Constraint::Length(7),
            Constraint::Length(9),
            Constraint::Length(10),
        ],
    )
    .header(header)
    .block(
        Block::default()
            .title(title)
            .borders(Borders::ALL)
            .border_style(Style::default().fg(th.border)),
    );
    f.render_widget(table, area);
}

fn draw_engine(f: &mut Frame, app: &TuiApp, area: Rect) {
    let th = app.theme();
    let Some(ref st) = app.status else {
        draw_overview(f, app, area);
        return;
    };
    let uptime = st
        .telemetry
        .as_ref()
        .map(|t| fmt_duration_secs(t.uptime_secs))
        .unwrap_or_else(|| "--".to_string());

    let mut lines = vec![
        Line::from(vec![
            Span::styled("Service       : ", Style::default().fg(th.accent)),
            Span::raw(format!("{} v{}", st.service, st.version)),
        ]),
        Line::from(vec![
            Span::styled("Backend       : ", Style::default().fg(th.accent)),
            Span::raw(format!("{} (ready={})", st.backend.kind, st.backend.ready)),
        ]),
        Line::from(vec![
            Span::styled("Active Model  : ", Style::default().fg(th.accent)),
            Span::styled(
                st.backend.model.clone(),
                Style::default().fg(th.text).add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(vec![
            Span::styled("Source / Path : ", Style::default().fg(th.accent)),
            Span::raw(st.backend.upstream_url.clone()),
        ]),
        Line::from(vec![
            Span::styled("Context Window: ", Style::default().fg(th.accent)),
            Span::raw(format!("{} tokens", fmt_commas(st.max_model_len))),
        ]),
        Line::from(vec![
            Span::styled("KV-Cache Quant: ", Style::default().fg(th.accent)),
            Span::raw(st.kv_cache_quant.clone()),
        ]),
        Line::from(vec![
            Span::styled("Uptime        : ", Style::default().fg(th.accent)),
            Span::raw(uptime),
        ]),
        Line::from(""),
        Line::from(Span::styled(
            "Engine Flags:",
            Style::default().fg(th.accent).add_modifier(Modifier::BOLD),
        )),
    ];

    if let Some(ref detail) = st.backend.detail {
        for part in detail.split(',') {
            lines.push(Line::from(format!("  • {}", part.trim())));
        }
    }

    let p = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .title(" Engine Configuration ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(th.border)),
        );
    f.render_widget(p, area);
}

fn draw_hardware(f: &mut Frame, app: &TuiApp, area: Rect) {
    let th = app.theme();
    let Some(ref st) = app.status else {
        draw_overview(f, app, area);
        return;
    };
    let hw = &st.hardware;
    let sys = st.telemetry.as_ref().map(|t| &t.system);

    let mut lines = vec![
        Line::from(vec![
            Span::styled("CPU           : ", Style::default().fg(th.accent)),
            Span::raw(format!(
                "{} ({} cores) · load {:.1}%",
                hw.cpu_brand,
                hw.cpu_cores,
                sys.map(|s| s.cpu_load_pct).unwrap_or(0.0)
            )),
        ]),
        Line::from(vec![
            Span::styled("System RAM    : ", Style::default().fg(th.accent)),
            Span::raw(format!(
                "{:.1} / {:.1} GB  (cmod-inference RSS: {:.1} GB)",
                sys.map(|s| s.ram_used_mb).unwrap_or(0) as f64 / 1024.0,
                hw.total_memory_mb as f64 / 1024.0,
                sys.map(|s| s.process_rss_mb).unwrap_or(0) as f64 / 1024.0,
            )),
        ]),
        Line::from(vec![
            Span::styled("Usable VRAM   : ", Style::default().fg(th.accent)),
            Span::raw(format!(
                "{:.1} GB ({} MB)",
                hw.usable_vram_mb as f64 / 1024.0,
                hw.usable_vram_mb
            )),
        ]),
        Line::from(vec![
            Span::styled("Accelerators  : ", Style::default().fg(th.accent)),
            Span::raw(hw.accelerators.join(", ")),
        ]),
        Line::from(vec![
            Span::styled("Recommended   : ", Style::default().fg(th.accent)),
            Span::raw(hw.recommended_backend.clone()),
        ]),
        Line::from(vec![
            Span::styled("Process Disk  : ", Style::default().fg(th.accent)),
            Span::raw(format!(
                "read {:.2} MB/s · write {:.2} MB/s",
                sys.map(|s| s.disk_read_mbps).unwrap_or(0.0),
                sys.map(|s| s.disk_write_mbps).unwrap_or(0.0),
            )),
        ]),
        Line::from(""),
        Line::from(Span::styled(
            "Detected GPU Devices:",
            Style::default().fg(th.accent).add_modifier(Modifier::BOLD),
        )),
    ];

    if hw.gpus.is_empty() {
        lines.push(Line::from("  • (CPU only)"));
    } else {
        for g in &hw.gpus {
            let vram = g
                .vram_mb
                .map(|m| format!("{:.1} GB", m as f64 / 1024.0))
                .unwrap_or_else(|| "shared/unknown".to_string());
            lines.push(Line::from(format!(
                "  • [{}] {} — VRAM: {} ({}, driver: {})",
                g.vendor,
                g.name,
                vram,
                g.backend_hint,
                g.driver.as_deref().unwrap_or("-")
            )));
        }
    }

    let p = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .title(" Hardware & Accelerators ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(th.border)),
        );
    f.render_widget(p, area);
}

fn draw_logs(f: &mut Frame, app: &TuiApp, area: Rect) {
    let th = app.theme();
    let Some(ref st) = app.status else {
        draw_overview(f, app, area);
        return;
    };
    let flt = app.filter_query.to_ascii_lowercase();
    let mut lines = Vec::new();
    if let Some(ref tm) = st.telemetry {
        for entry in tm
            .logs
            .iter()
            .rev()
            .filter(|e| flt.is_empty() || e.message.to_ascii_lowercase().contains(&flt))
            .skip(app.scroll_offset)
        {
            let col = match entry.level.as_str() {
                "error" => th.error,
                "warn" => th.warn,
                _ => th.accent,
            };
            lines.push(Line::from(vec![
                Span::styled(format!("{} ", entry.time_label), Style::default().fg(th.muted)),
                Span::styled(format!("[{:5}] ", entry.level), Style::default().fg(col)),
                Span::styled(entry.message.clone(), Style::default().fg(th.text)),
            ]));
        }
    }
    if lines.is_empty() {
        lines.push(Line::from(Span::styled(
            "Belum ada log event.",
            Style::default().fg(th.muted),
        )));
    }
    let p = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .title(" Live Event Logs (newest first, ↑/↓ scroll, / filter) ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(th.border)),
        );
    f.render_widget(p, area);
}

fn draw_connect(f: &mut Frame, app: &TuiApp, area: Rect) {
    let th = app.theme();
    let model = app
        .status
        .as_ref()
        .map(|s| s.backend.model.as_str())
        .unwrap_or("qwen3-8b");
    let base = &app.base_url;

    let lines = vec![
        Line::from(Span::styled(
            "Endpoints Aktif:",
            Style::default().fg(th.accent).add_modifier(Modifier::BOLD),
        )),
        Line::from(format!("  Web UI / Monitor : {base}/")),
        Line::from(format!("  OpenAI Base URL  : {base}/v1")),
        Line::from(format!("  Anthropic Base   : {base}")),
        Line::from(format!("  Status JSON      : {base}/cmod/v1/status")),
        Line::from(format!("  Prometheus       : {base}/metrics")),
        Line::from(""),
        Line::from(Span::styled(
            "Contoh curl (OpenAI):",
            Style::default().fg(th.accent).add_modifier(Modifier::BOLD),
        )),
        Line::from(format!(
            "  curl {base}/v1/chat/completions -H 'Content-Type: application/json' \\"
        )),
        Line::from(format!(
            "    -d '{{\"model\":\"{model}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Halo!\"}}]}}'"
        )),
        Line::from(""),
        Line::from(Span::styled(
            "Claude Code (Anthropic Messages API):",
            Style::default().fg(th.accent).add_modifier(Modifier::BOLD),
        )),
        Line::from(format!("  ANTHROPIC_BASE_URL={base} ANTHROPIC_API_KEY=local claude")),
        Line::from(""),
        Line::from(Span::styled(
            "Tekan 'b' untuk membuka Web GUI Live Monitor di browser.",
            Style::default().fg(th.url),
        )),
    ];
    let p = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .title(" Connect Clients & SDKs ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(th.border)),
        );
    f.render_widget(p, area);
}

fn draw_footer(f: &mut Frame, app: &TuiApp, area: Rect) {
    let th = app.theme();
    let notice = app.notice.as_ref().filter(|(_, until)| Instant::now() < *until);
    let line = if app.restart_confirm {
        Line::from(vec![
            Span::styled(
                format!("Restart server ({}.service)? ", restart_unit()),
                Style::default().fg(th.warn).add_modifier(Modifier::BOLD),
            ),
            Span::styled("y = ya, tombol lain = batal", Style::default().fg(th.muted)),
        ])
    } else if let Some((msg, _)) = notice {
        Line::from(Span::styled(msg.as_str(), Style::default().fg(th.accent).add_modifier(Modifier::BOLD)))
    } else if app.filtering {
        Line::from(vec![
            Span::styled("Filter: ", Style::default().fg(th.accent).add_modifier(Modifier::BOLD)),
            Span::styled(&app.filter_query, Style::default().fg(th.text)),
            Span::styled("█  (Enter/Esc selesai)", Style::default().fg(th.muted)),
        ])
    } else {
        Line::from(Span::styled(
            format!(
                "1-7 views   / filter   Space freeze   r refresh   R restart   t theme ({})   b open in browser   ? help   q quit",
                app.theme().name
            ),
            Style::default().fg(th.muted),
        ))
    };
    f.render_widget(Paragraph::new(line), area);
}

fn draw_help_modal(f: &mut Frame, app: &TuiApp, area: Rect) {
    let th = app.theme();
    let w = area.width.min(58);
    let h = 14.min(area.height);
    let modal = Rect {
        x: (area.width.saturating_sub(w)) / 2,
        y: (area.height.saturating_sub(h)) / 2,
        width: w,
        height: h,
    };
    f.render_widget(Clear, modal);
    let lines = vec![
        Line::from("  1..7 / Tab / ←→   Pindah tab view"),
        Line::from("  Space             Freeze / resume live polling"),
        Line::from("  r                 Refresh segera"),
        Line::from("  R                 Restart server (systemd, saat idle)"),
        Line::from("  /                 Filter Requests / Logs"),
        Line::from("  ↑↓ / j k          Scroll Requests / Logs"),
        Line::from("  t                 Ganti warna tema"),
        Line::from("  b                 Buka Web Monitor di browser"),
        Line::from("  ? / Esc           Tutup bantuan ini"),
        Line::from("  q / Ctrl+C        Keluar"),
    ];
    let p = Paragraph::new(lines).block(
        Block::default()
            .title(Span::styled(" Shortcuts ", Style::default().fg(th.accent)))
            .borders(Borders::ALL)
            .border_style(Style::default().fg(th.accent)),
    );
    f.render_widget(p, modal);
}

fn fmt_commas(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

fn fmt_k(n: u64) -> String {
    if n >= 1000 {
        format!("{:.1}K", n as f64 / 1000.0)
    } else {
        n.to_string()
    }
}

fn fmt_duration_secs(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{h}h{m:02}m")
    } else if m > 0 {
        format!("{m}m{s:02}s")
    } else {
        format!("{s}s")
    }
}

fn short_gpu_name(name: &str) -> String {
    let cleaned = name
        .replace("Apple Silicon GPU (", "")
        .replace(')', "");
    let trimmed = cleaned.trim();
    if trimmed.len() > 22 {
        trimmed.chars().take(22).collect()
    } else {
        trimmed.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::GpuMetrics;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    #[test]
    fn gpu_breakdown_renders_one_row_per_gpu() {
        let gpus = vec![
            GpuMetrics { index: 0, name: "NVIDIA GeForce RTX 5080".into(), load_pct: Some(12.0), vram_used_mb: Some(14900),
                         vram_total_mb: Some(16303), temp_c: Some(45.0), power_w: Some(60.2) },
            GpuMetrics { index: 1, name: "NVIDIA GeForce RTX 3090".into(), load_pct: Some(93.0), vram_used_mb: Some(23300),
                         vram_total_mb: Some(24576), temp_c: Some(66.0), power_w: Some(312.0) },
        ];
        let hist = vec![vec![5.0, 10.0, 12.0], vec![40.0, 90.0, 93.0]];
        let mut term = Terminal::new(TestBackend::new(110, 4)).unwrap();
        term.draw(|f| draw_gpu_breakdown(f, &gpus, &hist, f.area(), THEMES[0])).unwrap();
        let buf = term.backend().buffer().clone();
        let lines: Vec<String> = (0..4)
            .map(|y| (0..110).map(|x| buf[(x, y)].symbol().to_string()).collect::<String>())
            .collect();
        for l in &lines {
            println!("{l}");
        }
        assert!(lines[1].contains("GPU0 RTX 5080") && lines[1].contains("12%") && lines[1].contains("14.6/16 GB"));
        assert!(lines[2].contains("GPU1 RTX 3090") && lines[2].contains("93%") && lines[2].contains("312 W"));
    }
}
