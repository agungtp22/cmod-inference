//! `cmod-studio`: run the web UI and chat history as a separate process in front of an engine.
//!
//!     cmod-studio --engine http://gpu-box:8790 --engine-key "$KEY"
//!
//! The engine can be `cmod-inference serve` or any OpenAI-compatible server (llama.cpp, vLLM…);
//! the cmod-specific panels (monitor, model manager) then simply show as unavailable.

use std::net::SocketAddr;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::Parser;
use cmod_studio::{proxy, StudioConfig};

#[derive(Parser, Debug)]
#[command(name = "cmod-studio", version, about = "cmod Studio: web UI + SQLite chat history for an inference engine")]
struct Args {
    /// Address to listen on
    #[arg(long, env = "CMOD_STUDIO_LISTEN", default_value = "127.0.0.1:8791")]
    listen: SocketAddr,

    /// Engine base URL (OpenAI-compatible; cmod-inference adds /cmod/v1 panels)
    #[arg(long, env = "CMOD_STUDIO_ENGINE", default_value = "http://127.0.0.1:8790")]
    engine: String,

    /// API key the engine expects (prefer the env var: arguments are visible in `ps`)
    #[arg(long, env = "CMOD_STUDIO_ENGINE_KEY", hide_env_values = true)]
    engine_key: Option<String>,

    /// Keys browsers must present to studio, comma-separated. Required when listening beyond localhost.
    #[arg(long = "api-key", env = "CMOD_STUDIO_API_KEYS", value_delimiter = ',', hide_env_values = true)]
    api_keys: Vec<String>,

    /// Directory for studio.db (default: ~/.cmod/studio)
    #[arg(long, env = "CMOD_STUDIO_DATA_DIR")]
    data_dir: Option<PathBuf>,

    /// Keep no chat history on the server; the UI stores chats in the browser instead
    #[arg(long)]
    no_db: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info,tower_http=warn".into()),
        )
        .init();
    let args = Args::parse();
    let api_keys: Vec<String> = args.api_keys.into_iter().map(|k| k.trim().to_string()).filter(|k| !k.is_empty()).collect();

    // Without studio keys, anyone who can reach the port could use the engine key through the proxy.
    if !args.listen.ip().is_loopback() && api_keys.is_empty() {
        bail!(
            "listening on {} (beyond localhost) requires --api-key or CMOD_STUDIO_API_KEYS",
            args.listen
        );
    }
    if !args.engine.starts_with("http://") && !args.engine.starts_with("https://") {
        bail!("--engine must start with http:// or https://");
    }

    let data_dir = (!args.no_db).then(|| args.data_dir.unwrap_or_else(cmod_studio::default_data_dir));
    let app = cmod_studio::router(StudioConfig { data_dir, api_keys: api_keys.clone(), ldap: None, local_admin: None }).merge(proxy::router(
        proxy::ProxyConfig { engine: args.engine.clone(), engine_key: args.engine_key, client_keys: api_keys },
    )?);

    let listener = tokio::net::TcpListener::bind(args.listen)
        .await
        .with_context(|| format!("binding {}", args.listen))?;
    tracing::info!("cmod-studio on http://{} → engine {}", args.listen, args.engine);
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
