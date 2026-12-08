use std::process::Command;

use serde::{Deserialize, Serialize};
use sysinfo::System;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuDevice {
    pub vendor: String,
    pub name: String,
    pub vram_mb: Option<u64>,
    pub driver: Option<String>,
    pub backend_hint: String,
    #[serde(default)]
    pub is_integrated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelSizingHint {
    pub tier: String,
    pub dense_max_params_b: u32,
    pub moe_max_total_params_b: u32,
    pub recommended_quant: String,
    pub kv_cache_quant: String,
    pub recommended_context_len: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareReport {
    pub os: String,
    pub arch: String,
    pub cpu_brand: String,
    pub cpu_cores: usize,
    pub total_memory_mb: u64,
    pub available_memory_mb: u64,
    pub gpus: Vec<GpuDevice>,
    pub available_accelerators: Vec<String>,
    pub recommended_backend: String,
    pub recommended_runtime: String,
    pub total_usable_vram_mb: u64,
    pub sizing: ModelSizingHint,
}

fn run_cmd(bin: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(bin).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

/// Estimates safe usable unified/GTT VRAM for an integrated GPU (e.g. AMD Vega 7 on Ryzen 5 5600G)
/// leaving headroom for the OS and host runtime.
pub fn estimate_igpu_unified_vram_mb(total_memory_mb: u64) -> u64 {
    if total_memory_mb == 0 {
        return 0;
    }
    let sixty_pct = (total_memory_mb * 60) / 100;
    let keep_os = total_memory_mb.saturating_sub(4096);
    sixty_pct.min(keep_os.max(total_memory_mb / 2))
}

/// Computes usable Vulkan memory for an AMD Linux DRM device from sysfs `mem_info_vram_total`
/// (BIOS UMA) + `mem_info_gtt_total` (dynamic system RAM pool), capped at 75% of host RAM for iGPUs.
pub fn compute_amd_drm_usable_mb(
    vram_bytes: u64,
    gtt_bytes: u64,
    is_integrated: bool,
    total_memory_mb: u64,
) -> Option<u64> {
    let vram_mb = vram_bytes / (1024 * 1024);
    let gtt_mb = gtt_bytes / (1024 * 1024);
    if is_integrated {
        let combined = vram_mb.saturating_add(gtt_mb);
        if combined == 0 {
            return Some(estimate_igpu_unified_vram_mb(total_memory_mb));
        }
        let safe_cap = if total_memory_mb > 0 {
            (total_memory_mb * 75) / 100
        } else {
            combined
        };
        Some(combined.min(safe_cap).max(vram_mb))
    } else if vram_mb > 0 {
        Some(vram_mb)
    } else {
        None
    }
}

/// Maps well-known AMD APU PCI device IDs (hex string like `"0x1638"`) to a clear model name.
pub fn amd_apu_label_from_pci_id(device_hex: &str) -> Option<&'static str> {
    let norm = device_hex
        .trim()
        .trim_start_matches("0x")
        .trim_start_matches("0X")
        .to_ascii_lowercase();
    match norm.as_str() {
        "1638" => Some("AMD Radeon Vega 7/8 iGPU (Cezanne / Ryzen 5000G)"),
        "1636" => Some("AMD Radeon Vega iGPU (Renoir / Ryzen 4000G)"),
        "15e7" => Some("AMD Radeon Vega iGPU (Barcelo / Ryzen 5000U)"),
        "164c" => Some("AMD Radeon Vega iGPU (Lucienne / Ryzen 5000U)"),
        "15d8" => Some("AMD Radeon Vega iGPU (Picasso / Ryzen 3000G)"),
        "15dd" => Some("AMD Radeon Vega iGPU (Raven / Ryzen 2000G)"),
        "1681" => Some("AMD Radeon 680M/660M iGPU (Rembrandt / RDNA2)"),
        "15bf" => Some("AMD Radeon 780M/760M iGPU (Phoenix / RDNA3)"),
        "15c8" => Some("AMD Radeon 740M iGPU (Phoenix2 / RDNA3)"),
        "150e" => Some("AMD Radeon 890M/880M iGPU (Strix Point / RDNA3.5)"),
        _ => None,
    }
}

/// Returns true if the Vulkan device is a CPU software rasterizer (e.g. Mesa `llvmpipe`)
/// that must NOT be counted as a hardware GPU accelerator.
pub fn is_software_vulkan_device(name: &str, device_type: Option<&str>) -> bool {
    if let Some(dt) = device_type {
        if dt.to_ascii_uppercase().contains("TYPE_CPU") {
            return true;
        }
    }
    let lower = name.to_ascii_lowercase();
    lower.contains("llvmpipe")
        || lower.contains("lavapipe")
        || lower.contains("swiftshader")
        || lower.contains("softpipe")
        || lower.contains("microsoft basic render")
}

/// Returns true if a GPU name or CPU brand indicates an integrated GPU (APU / shared RAM).
pub fn is_integrated_gpu_name(name: &str, cpu_brand: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let cpu_lower = cpu_brand.to_ascii_lowercase();
    let name_hints = lower.contains("renoir")
        || lower.contains("cezanne")
        || lower.contains("barcelo")
        || lower.contains("lucienne")
        || lower.contains("picasso")
        || lower.contains("raven")
        || lower.contains("rembrandt")
        || lower.contains("phoenix")
        || lower.contains("strix")
        || lower.contains("vega 7")
        || lower.contains("vega 8")
        || lower.contains("vega 6")
        || lower.contains("gfx90c")
        || lower.contains("igpu")
        || lower.contains("integrated")
        || lower.contains("680m")
        || lower.contains("780m")
        || lower.contains("760m")
        || lower.contains("890m")
        || lower.contains("uhd graphics")
        || lower.contains("iris xe")
        || lower.contains("apple silicon");
    if name_hints {
        return true;
    }
    // Generic "AMD Radeon Graphics" / "Radeon(TM) Graphics" on Ryzen G/U/H APUs
    let generic_radeon_igpu = (lower.contains("radeon graphics")
        || lower.contains("radeon(tm) graphics"))
        && !lower.contains(" rx ")
        && !lower.contains(" pro ")
        && !lower.contains("instinct");
    generic_radeon_igpu || (lower.contains("amd") && is_amd_apu_cpu_brand(&cpu_lower))
}

fn is_amd_apu_cpu_brand(cpu_lower: &str) -> bool {
    cpu_lower.contains("radeon graphics")
        || cpu_lower.contains("5600g")
        || cpu_lower.contains("5700g")
        || cpu_lower.contains("5500gt")
        || cpu_lower.contains("5600gt")
        || cpu_lower.contains("5300g")
        || cpu_lower.contains("4600g")
        || cpu_lower.contains("4650g")
        || cpu_lower.contains("4700g")
        || cpu_lower.contains("4750g")
        || cpu_lower.contains("3400g")
        || cpu_lower.contains("3200g")
        || cpu_lower.contains("8600g")
        || cpu_lower.contains("8700g")
        || cpu_lower.contains("8500g")
}

/// AMD Vega iGPUs (`gfx90c` / Cezanne / Renoir / Barcelo / Ryzen 5600G/5700G) are NOT officially
/// supported by ROCm and crash or fall back to CPU under ROCm; they should always prefer Vulkan.
pub fn is_rocm_unsupported_amd_igpu(name: &str, cpu_brand: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let cpu_lower = cpu_brand.to_ascii_lowercase();
    if lower.contains("rx ") || lower.contains("instinct") || lower.contains("radeon pro") {
        return false;
    }
    let vega_igpu = lower.contains("gfx90c")
        || lower.contains("cezanne")
        || lower.contains("renoir")
        || lower.contains("barcelo")
        || lower.contains("lucienne")
        || lower.contains("picasso")
        || lower.contains("raven")
        || lower.contains("vega 7")
        || lower.contains("vega 8")
        || lower.contains("vega 6")
        || lower.contains("radeon graphics")
        || lower.contains("radeon(tm) graphics");
    vega_igpu || is_amd_apu_cpu_brand(&cpu_lower)
}

/// Parses `vulkaninfo --summary` output into hardware `GpuDevice`s, filtering software devices
/// (`llvmpipe` / `PHYSICAL_DEVICE_TYPE_CPU`) and estimating unified VRAM for integrated GPUs.
pub fn parse_vulkaninfo_devices(
    output: &str,
    total_memory_mb: u64,
    cpu_brand: &str,
) -> Vec<GpuDevice> {
    let mut devices = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_type: Option<String> = None;
    let mut cur_driver: Option<String> = None;

    let flush = |devices: &mut Vec<GpuDevice>,
                 cur_name: &mut Option<String>,
                 cur_type: &mut Option<String>,
                 cur_driver: &mut Option<String>| {
        if let Some(name) = cur_name.take() {
            let dtype = cur_type.take();
            let drv = cur_driver.take();
            if is_software_vulkan_device(&name, dtype.as_deref()) {
                return;
            }
            let is_integrated = dtype
                .as_deref()
                .map(|d| d.to_ascii_uppercase().contains("INTEGRATED"))
                .unwrap_or(false)
                || is_integrated_gpu_name(&name, cpu_brand);
            let vram_mb = if is_integrated {
                Some(estimate_igpu_unified_vram_mb(total_memory_mb))
            } else {
                None
            };
            let driver = match drv {
                Some(d) if !d.is_empty() => Some(format!("vulkan ({d})")),
                _ => Some("vulkan".to_string()),
            };
            devices.push(GpuDevice {
                vendor: infer_vendor(&name),
                name,
                vram_mb,
                driver,
                backend_hint: "vulkan".to_string(),
                is_integrated,
            });
        } else {
            cur_type.take();
            cur_driver.take();
        }
    };

    for line in output.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("GPU") && trimmed.ends_with(':') {
            flush(&mut devices, &mut cur_name, &mut cur_type, &mut cur_driver);
            continue;
        }
        if let Some((_, val)) = trimmed.split_once("deviceType") {
            let clean = val.trim_start_matches([' ', '=', ':']).trim();
            if !clean.is_empty() {
                cur_type = Some(clean.to_string());
            }
        } else if let Some((_, val)) = trimmed.split_once("deviceName") {
            let clean = val.trim_start_matches([' ', '=', ':']).trim();
            if !clean.is_empty() {
                if cur_name.is_some() {
                    flush(&mut devices, &mut cur_name, &mut cur_type, &mut cur_driver);
                }
                cur_name = Some(clean.to_string());
            }
        } else if let Some((_, val)) = trimmed.split_once("driverName") {
            let clean = val.trim_start_matches([' ', '=', ':']).trim();
            if !clean.is_empty() {
                cur_driver = Some(clean.to_string());
            }
        }
    }
    flush(&mut devices, &mut cur_name, &mut cur_type, &mut cur_driver);
    devices
}

/// Zero-dependency Linux sysfs probe for AMD DRM GPUs (including Ryzen 5 5600G Vega 7 iGPU)
/// that works even when `vulkaninfo` (`vulkan-tools`) is not installed.
#[cfg(target_os = "linux")]
fn probe_linux_amd_drm(total_memory_mb: u64, cpu_brand: &str) -> Vec<GpuDevice> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return out;
    };
    for entry in entries.flatten() {
        let fname = entry.file_name();
        let fname_str = fname.to_string_lossy();
        if !fname_str.starts_with("card") || fname_str.contains('-') {
            continue;
        }
        let dev_dir = entry.path().join("device");
        let Ok(vendor) = std::fs::read_to_string(dev_dir.join("vendor")) else {
            continue;
        };
        if !vendor.trim().eq_ignore_ascii_case("0x1002") {
            continue;
        }
        let dev_id = std::fs::read_to_string(dev_dir.join("device"))
            .unwrap_or_default()
            .trim()
            .to_string();
        let vram_bytes = std::fs::read_to_string(dev_dir.join("mem_info_vram_total"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let gtt_bytes = std::fs::read_to_string(dev_dir.join("mem_info_gtt_total"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);

        let apu_label = amd_apu_label_from_pci_id(&dev_id);
        let is_integrated = apu_label.is_some()
            || (vram_bytes > 0 && vram_bytes <= 4 * 1024 * 1024 * 1024 && gtt_bytes >= vram_bytes)
            || is_amd_apu_cpu_brand(&cpu_brand.to_ascii_lowercase());
        let name = apu_label
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("AMD Radeon GPU (PCI {dev_id})"));
        let vram_mb = compute_amd_drm_usable_mb(vram_bytes, gtt_bytes, is_integrated, total_memory_mb);
        let backend_hint = if is_integrated && is_rocm_unsupported_amd_igpu(&name, cpu_brand) {
            "vulkan".to_string()
        } else {
            "vulkan".to_string()
        };
        out.push(GpuDevice {
            vendor: "amd".to_string(),
            name,
            vram_mb,
            driver: Some("vulkan (amdgpu/RADV)".to_string()),
            backend_hint,
            is_integrated,
        });
    }
    out
}

#[cfg(not(target_os = "linux"))]
fn probe_linux_amd_drm(_total_memory_mb: u64, _cpu_brand: &str) -> Vec<GpuDevice> {
    Vec::new()
}

pub fn detect_hardware() -> HardwareReport {
    let sys = System::new_all();
    let total_memory_mb = sys.total_memory() / 1024 / 1024;
    let available_memory_mb = sys.available_memory() / 1024 / 1024;
    let cpu_cores = sys.cpus().len().max(1);
    let cpu_brand = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .filter(|b| !b.is_empty())
        .unwrap_or_else(|| "Unknown CPU".to_string());

    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();

    let mut gpus = Vec::new();
    let mut accelerators = Vec::new();

    // 1. NVIDIA CUDA
    if let Some(out) = run_cmd(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
    ) {
        for line in out.lines() {
            let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
            if let Some(name) = parts.first().filter(|s| !s.is_empty()) {
                let vram_mb = parts.get(1).and_then(|v| v.parse::<u64>().ok());
                let driver = parts.get(2).map(|s| s.to_string());
                gpus.push(GpuDevice {
                    vendor: "nvidia".to_string(),
                    name: (*name).to_string(),
                    vram_mb,
                    driver,
                    backend_hint: "cuda".to_string(),
                    is_integrated: false,
                });
            }
        }
        if !gpus.is_empty() {
            accelerators.push("cuda".to_string());
        }
    }

    // 2. AMD ROCm (skip recommending ROCm for unsupported Vega/gfx90c iGPUs like Ryzen 5 5600G)
    if let Some(out) = run_cmd("rocm-smi", &["--showproductname"]) {
        let mut found_supported_rocm = false;
        for line in out.lines() {
            if line.contains("Card series") || line.contains("Card model") {
                if let Some((_, val)) = line.split_once(':') {
                    let name = val.trim();
                    if !name.is_empty() {
                        let is_igpu = is_integrated_gpu_name(name, &cpu_brand);
                        if is_rocm_unsupported_amd_igpu(name, &cpu_brand) {
                            gpus.push(GpuDevice {
                                vendor: "amd".to_string(),
                                name: name.to_string(),
                                vram_mb: Some(estimate_igpu_unified_vram_mb(total_memory_mb)),
                                driver: Some("vulkan (AMD iGPU)".to_string()),
                                backend_hint: "vulkan".to_string(),
                                is_integrated: true,
                            });
                            if !accelerators.contains(&"vulkan".to_string()) {
                                accelerators.push("vulkan".to_string());
                            }
                        } else {
                            found_supported_rocm = true;
                            gpus.push(GpuDevice {
                                vendor: "amd".to_string(),
                                name: name.to_string(),
                                vram_mb: None,
                                driver: Some("rocm".to_string()),
                                backend_hint: "rocm".to_string(),
                                is_integrated: is_igpu,
                            });
                        }
                    }
                }
            }
        }
        if found_supported_rocm {
            accelerators.push("rocm".to_string());
        }
    }

    // 3. Apple Silicon Metal (Unified Memory)
    if os == "macos" && arch == "aarch64" {
        let usable_unified = (total_memory_mb * 70) / 100;
        gpus.push(GpuDevice {
            vendor: "apple".to_string(),
            name: format!("Apple Silicon GPU ({cpu_brand})"),
            vram_mb: Some(usable_unified),
            driver: Some("metal".to_string()),
            backend_hint: "metal".to_string(),
            is_integrated: true,
        });
        accelerators.push("metal".to_string());
    }

    // 4. Linux AMD DRM sysfs probe (works without vulkan-tools; reads exact UMA + GTT pool)
    let amd_drm_gpus = probe_linux_amd_drm(total_memory_mb, &cpu_brand);
    if !amd_drm_gpus.is_empty() {
        if !accelerators.contains(&"vulkan".to_string()) {
            accelerators.push("vulkan".to_string());
        }
        if gpus.is_empty() {
            gpus.extend(amd_drm_gpus);
        } else {
            // Enrich existing AMD iGPU entries that lack exact VRAM+GTT sizing
            for g in &mut gpus {
                if g.vendor == "amd" && g.vram_mb.is_none() {
                    if let Some(drm) = amd_drm_gpus.first() {
                        g.vram_mb = drm.vram_mb;
                        g.is_integrated = g.is_integrated || drm.is_integrated;
                    }
                }
            }
        }
    }

    // 5. Vulkan probe (Intel Arc / AMD / Vega iGPU / Mixed GPU; filters out llvmpipe/CPU)
    if let Some(out) = run_cmd("vulkaninfo", &["--summary"]) {
        let vk_gpus = parse_vulkaninfo_devices(&out, total_memory_mb, &cpu_brand);
        if !vk_gpus.is_empty() {
            if !accelerators.contains(&"vulkan".to_string()) {
                accelerators.push("vulkan".to_string());
            }
            if gpus.is_empty() {
                gpus.extend(vk_gpus);
            }
        }
    }

    accelerators.push("cpu".to_string());

    let has_amd_igpu_vulkan = gpus
        .iter()
        .any(|g| g.vendor == "amd" && g.is_integrated && g.backend_hint == "vulkan");

    let (recommended_backend, recommended_runtime) = if accelerators.contains(&"cuda".to_string()) {
        if os == "linux" {
            ("vllm-cuda".to_string(), "vLLM (NVIDIA CUDA)".to_string())
        } else {
            ("llama-cuda".to_string(), "llama-server (NVIDIA CUDA)".to_string())
        }
    } else if accelerators.contains(&"rocm".to_string()) {
        ("vllm-rocm".to_string(), "vLLM (AMD ROCm)".to_string())
    } else if accelerators.contains(&"metal".to_string()) {
        ("llama-metal".to_string(), "llama-server (Apple Metal)".to_string())
    } else if accelerators.contains(&"vulkan".to_string()) {
        let rt = if has_amd_igpu_vulkan {
            "cmod-inference Native (Vulkan AMD iGPU)".to_string()
        } else {
            "llama-server (Vulkan Multi-GPU)".to_string()
        };
        ("llama-vulkan".to_string(), rt)
    } else {
        ("llama-cpu".to_string(), "llama-server (CPU Fallback)".to_string())
    };

    let vram_sum: u64 = gpus.iter().filter_map(|g| g.vram_mb).sum();
    let total_usable_vram_mb: u64 = if vram_sum > 0 {
        vram_sum
    } else {
        (available_memory_mb * 60) / 100
    };

    let sizing = estimate_sizing(total_usable_vram_mb, &recommended_backend);

    HardwareReport {
        os,
        arch,
        cpu_brand,
        cpu_cores,
        total_memory_mb,
        available_memory_mb,
        gpus,
        available_accelerators: accelerators,
        recommended_backend,
        recommended_runtime,
        total_usable_vram_mb,
        sizing,
    }
}

fn infer_vendor(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    if lower.contains("nvidia") || lower.contains("geforce") || lower.contains("rtx") {
        "nvidia".to_string()
    } else if lower.contains("amd") || lower.contains("radeon") || lower.contains("instinct") {
        "amd".to_string()
    } else if lower.contains("intel") || lower.contains("arc") {
        "intel".to_string()
    } else if lower.contains("apple") {
        "apple".to_string()
    } else {
        "other".to_string()
    }
}

pub fn estimate_sizing(usable_vram_mb: u64, backend: &str) -> ModelSizingHint {
    let is_vllm = backend.starts_with("vllm");
    let kv = if is_vllm { "fp8" } else { "q8_0" }.to_string();

    if usable_vram_mb >= 80_000 {
        ModelSizingHint {
            tier: "high".to_string(),
            dense_max_params_b: 72,
            moe_max_total_params_b: 120,
            recommended_quant: if is_vllm { "FP8 / AWQ" } else { "Q5_K_M / Q8_0" }.to_string(),
            kv_cache_quant: kv,
            recommended_context_len: 65_536,
        }
    } else if usable_vram_mb >= 40_000 {
        ModelSizingHint {
            tier: "middle".to_string(),
            dense_max_params_b: 32,
            moe_max_total_params_b: 70,
            recommended_quant: if is_vllm { "AWQ / FP8" } else { "Q4_K_M / Q5_K_M" }.to_string(),
            kv_cache_quant: kv,
            recommended_context_len: 32_768,
        }
    } else if usable_vram_mb >= 14_000 {
        ModelSizingHint {
            tier: "low".to_string(),
            dense_max_params_b: 14,
            moe_max_total_params_b: 30,
            recommended_quant: if is_vllm { "AWQ INT4" } else { "Q4_K_M" }.to_string(),
            kv_cache_quant: kv,
            recommended_context_len: 32_768,
        }
    } else {
        ModelSizingHint {
            tier: "compact".to_string(),
            dense_max_params_b: 7,
            moe_max_total_params_b: 14,
            recommended_quant: "Q4_K_M".to_string(),
            kv_cache_quant: "q8_0".to_string(),
            recommended_context_len: 16_384,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ryzen_5600g_vega7_vulkaninfo_and_filters_llvmpipe() {
        let sample = r#"
Devices:
========
GPU0:
        apiVersion         = 1.3.296
        driverVersion      = 24.2.8
        vendorID           = 0x1002
        deviceID           = 0x1638
        deviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
        deviceName         = AMD Radeon Graphics (RADV RENOIR)
        driverName         = radv
GPU1:
        apiVersion         = 1.3.296
        deviceType         = PHYSICAL_DEVICE_TYPE_CPU
        deviceName         = llvmpipe (LLVM 19.1.1, 256 bits)
        driverName         = llvmpipe
"#;
        let devs = parse_vulkaninfo_devices(
            sample,
            16_384,
            "AMD Ryzen 5 5600G with Radeon Graphics",
        );
        assert_eq!(devs.len(), 1, "llvmpipe must be filtered out");
        assert_eq!(devs[0].vendor, "amd");
        assert!(devs[0].is_integrated);
        assert_eq!(devs[0].backend_hint, "vulkan");
        assert_eq!(devs[0].vram_mb, Some(9_830)); // 60% of 16384 MB
        assert!(is_rocm_unsupported_amd_igpu(
            &devs[0].name,
            "AMD Ryzen 5 5600G with Radeon Graphics"
        ));
    }

    #[test]
    fn maps_amd_cezanne_pci_id_and_computes_uma_plus_gtt() {
        assert_eq!(
            amd_apu_label_from_pci_id("0x1638"),
            Some("AMD Radeon Vega 7/8 iGPU (Cezanne / Ryzen 5000G)")
        );
        // 512 MB BIOS UMA + 8192 MB Linux GTT on 16 GB host => 8704 MB (<= 75% cap 12288 MB)
        let usable = compute_amd_drm_usable_mb(
            512 * 1024 * 1024,
            8192 * 1024 * 1024,
            true,
            16_384,
        );
        assert_eq!(usable, Some(8_704));
        // Discrete RX 7900 XTX must NOT be flagged as unsupported ROCm iGPU
        assert!(!is_rocm_unsupported_amd_igpu(
            "AMD Radeon RX 7900 XTX",
            "AMD Ryzen 9 7950X"
        ));
    }
}
