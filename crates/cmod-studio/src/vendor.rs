//! Offline libraries for artifact previews, embedded in the binary and served at
//! `/studio/vendor/*`. Refresh them with `vendor/fetch.py`.
//!
//! Previews run in a sandboxed iframe whose origin is `null`, so module scripts loaded from here
//! are cross-origin CORS requests: every response carries `Access-Control-Allow-Origin: *`.

use axum::extract::Path;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};

pub const THREE_VERSION: &str = "0.170.0";
pub const D3_VERSION: &str = "7.9.2";
pub const CHARTJS_VERSION: &str = "4.6.2";

macro_rules! vendored {
    ($($path:literal),* $(,)?) => {
        &[$(($path, include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/vendor/", $path)) as &[u8])),*]
    };
}

/// Must match the files `vendor/fetch.py` writes.
static FILES: &[(&str, &[u8])] = vendored![
    "three/three.module.min.js",
    "three/LICENSE",
    "three/addons/controls/OrbitControls.js",
    "three/addons/controls/PointerLockControls.js",
    "three/addons/controls/TrackballControls.js",
    "three/addons/environments/RoomEnvironment.js",
    "three/addons/geometries/TextGeometry.js",
    "three/addons/libs/lil-gui.module.min.js",
    "three/addons/libs/stats.module.js",
    "three/addons/loaders/FontLoader.js",
    "three/addons/loaders/GLTFLoader.js",
    "three/addons/math/ImprovedNoise.js",
    "three/addons/math/SimplexNoise.js",
    "three/addons/postprocessing/EffectComposer.js",
    "three/addons/postprocessing/MaskPass.js",
    "three/addons/postprocessing/OutputPass.js",
    "three/addons/postprocessing/Pass.js",
    "three/addons/postprocessing/RenderPass.js",
    "three/addons/postprocessing/ShaderPass.js",
    "three/addons/postprocessing/UnrealBloomPass.js",
    "three/addons/shaders/CopyShader.js",
    "three/addons/shaders/LuminosityHighPassShader.js",
    "three/addons/shaders/OutputShader.js",
    "three/addons/utils/BufferGeometryUtils.js",
    "d3/d3.min.js",
    "d3/LICENSE",
    "chartjs/chart.umd.min.js",
    "chartjs/LICENSE.md",
];

/// What `/studio/v1/info` advertises; the UI builds its import map and model hint from this.
/// Paths are relative to `/studio/vendor/`.
pub fn manifest() -> Value {
    json!({
        "three": { "version": THREE_VERSION, "module": "three/three.module.min.js", "addons": "three/addons/" },
        "d3": { "version": D3_VERSION, "global": "d3", "script": "d3/d3.min.js" },
        "chartjs": { "version": CHARTJS_VERSION, "global": "Chart", "script": "chartjs/chart.umd.min.js" },
    })
}

pub fn lookup(path: &str) -> Option<&'static [u8]> {
    FILES.iter().find(|(p, _)| *p == path).map(|(_, b)| *b)
}

pub async fn serve(Path(path): Path<String>) -> Response {
    if let Some(bytes) = lookup(&path) {
        let ctype = if path.ends_with(".js") { "text/javascript; charset=utf-8" } else { "text/plain; charset=utf-8" };
        return (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, HeaderValue::from_static(ctype)),
                (header::ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*")),
                (header::CACHE_CONTROL, HeaderValue::from_static("public, max-age=86400")),
                (header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff")),
            ],
            bytes,
        )
            .into_response();
    }
    // Addons we don't embed fall back to the CDN, so a less common import still works online.
    if let Some(rest) = path.strip_prefix("three/addons/") {
        if safe_rel_path(rest) {
            let url = format!("https://cdn.jsdelivr.net/npm/three@{THREE_VERSION}/examples/jsm/{rest}");
            if let Ok(loc) = HeaderValue::from_str(&url) {
                return (
                    StatusCode::FOUND,
                    [
                        (header::LOCATION, loc),
                        (header::ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*")),
                    ],
                )
                    .into_response();
            }
        }
    }
    (StatusCode::NOT_FOUND, [(header::ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))], "not found")
        .into_response()
}

fn safe_rel_path(p: &str) -> bool {
    !p.is_empty()
        && p.len() <= 200
        && p.ends_with(".js")
        && p.split('/').all(|seg| !seg.is_empty() && seg != "." && seg != "..")
        && p.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'/'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_manifest_path_is_embedded() {
        let m = manifest();
        for p in [&m["three"]["module"], &m["d3"]["script"], &m["chartjs"]["script"]] {
            assert!(lookup(p.as_str().unwrap()).is_some_and(|b| b.len() > 1000), "{p}");
        }
        assert!(lookup("three/addons/controls/OrbitControls.js").is_some());
        assert!(lookup("../Cargo.toml").is_none());
    }

    #[test]
    fn redirect_paths_are_sanitised() {
        assert!(safe_rel_path("loaders/OBJLoader.js"));
        assert!(!safe_rel_path("../../evil.js"));
        assert!(!safe_rel_path("a//b.js"));
        assert!(!safe_rel_path("x.js?y=1"));
        assert!(!safe_rel_path("loaders/OBJLoader.html"));
    }
}
