#[cfg(not(target_os = "macos"))]
use anyhow::Result;
#[cfg(not(target_os = "macos"))]
use crate::backend::nvme_moe::cache::SlotTensorOffsets;
#[cfg(not(target_os = "macos"))]
use crate::backend::nvme_moe::gguf::GgmlType;

#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::c_void;

    use anyhow::{anyhow, bail, Result};
    use metal::{
        Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device, MTLResourceOptions,
        MTLSize,
    };

    use crate::backend::nvme_moe::cache::SlotTensorOffsets;
    use crate::backend::nvme_moe::gguf::GgmlType;
    use crate::backend::nvme_moe::quant::IQ3S_GRID;

    const MSL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

struct MatvecParams {
    uint rows;
    uint cols;
    uint weight_byte_offset;
};

struct GegluParams {
    uint half_len;
};

struct AccumParams {
    uint len;
    float weight;
};

// 1 SIMDgroup (32 threads) per output row
kernel void matvec_f32(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MatvecParams& p  [[buffer(3)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    device const float* w = (device const float*)(w_raw + p.weight_byte_offset) + (ulong)row * p.cols;
    float sum = 0.0f;
    for (uint c = lane; c < p.cols; c += 32) {
        sum += w[c] * x[c];
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        y[row] = sum;
    }
}

kernel void matvec_q8_0(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MatvecParams& p  [[buffer(3)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint nb = p.cols / 32;
    ulong row_bytes = (ulong)nb * 34;
    device const uchar* row_ptr = w_raw + p.weight_byte_offset + (ulong)row * row_bytes;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        device const uchar* blk = row_ptr + (ulong)b * 34;
        ushort d_bits = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = (float)as_type<half>(d_bits);
        device const int8_t* qs = (device const int8_t*)(blk + 2);
        device const float* xb = x + b * 32;
        float s = 0.0f;
        for (uint j = 0; j < 32; j++) {
            s += (float)qs[j] * xb[j];
        }
        acc += d * s;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

kernel void matvec_iq4_nl(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MatvecParams& p  [[buffer(3)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint nb = p.cols / 32;
    ulong row_bytes = (ulong)nb * 18;
    device const uchar* row_ptr = w_raw + p.weight_byte_offset + (ulong)row * row_bytes;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        device const uchar* blk = row_ptr + (ulong)b * 18;
        ushort d_bits = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = (float)as_type<half>(d_bits);
        device const uchar* qs = blk + 2;
        device const float* xb = x + b * 32;
        float s = 0.0f;
        for (uint j = 0; j < 16; j++) {
            uchar q = qs[j];
            float lo = (float)KVALUES_IQ4NL[q & 0x0f];
            float hi = (float)KVALUES_IQ4NL[q >> 4];
            s += lo * xb[j] + hi * xb[j + 16];
        }
        acc += d * s;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

kernel void matvec_iq3_s(
    device const uchar* w_raw    [[buffer(0)]],
    device const float* x        [[buffer(1)]],
    device float* y              [[buffer(2)]],
    constant MatvecParams& p     [[buffer(3)]],
    device const uint* iq3s_grid [[buffer(4)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint nb = p.cols / 256;
    ulong row_bytes = (ulong)nb * 110;
    device const uchar* row_ptr = w_raw + p.weight_byte_offset + (ulong)row * row_bytes;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        device const uchar* blk = row_ptr + (ulong)b * 110;
        ushort d_bits = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = (float)as_type<half>(d_bits);
        device const uchar* qs_all = blk + 2;
        device const uchar* qh_all = blk + 66;
        device const uchar* signs_all = blk + 74;
        device const uchar* scales = blk + 106;

        uint y_off = b * 256;
        uint qs_off = 0;
        uint qh_off = 0;
        uint signs_off = 0;

        for (uint ib32 = 0; ib32 < 8; ib32 += 2) {
            uchar sc = scales[ib32 >> 1];
            float db1 = d * (float)(1 + 2 * (int)(sc & 0x0f));
            float db2 = d * (float)(1 + 2 * (int)(sc >> 4));

            uint qh0 = (uint)qh_all[qh_off];
            for (uint l = 0; l < 4; l++) {
                uint idx1 = (uint)qs_all[qs_off + 2 * l] | ((qh0 << (8 - 2 * l)) & 256u);
                uint idx2 = (uint)qs_all[qs_off + 2 * l + 1] | ((qh0 << (7 - 2 * l)) & 256u);
                uint g1 = iq3s_grid[idx1];
                uint g2 = iq3s_grid[idx2];
                uchar s = signs_all[signs_off + l];
                float sub = 0.0f;
                for (uint j = 0; j < 4; j++) {
                    float v1 = (float)((g1 >> (j * 8)) & 0xffu) * ((s & (1u << j)) ? -1.0f : 1.0f);
                    float v2 = (float)((g2 >> (j * 8)) & 0xffu) * ((s & (1u << (j + 4))) ? -1.0f : 1.0f);
                    sub += v1 * x[y_off + j] + v2 * x[y_off + j + 4];
                }
                acc += db1 * sub;
                y_off += 8;
            }
            qs_off += 8;
            signs_off += 4;

            uint qh1 = (uint)qh_all[qh_off + 1];
            for (uint l = 0; l < 4; l++) {
                uint idx1 = (uint)qs_all[qs_off + 2 * l] | ((qh1 << (8 - 2 * l)) & 256u);
                uint idx2 = (uint)qs_all[qs_off + 2 * l + 1] | ((qh1 << (7 - 2 * l)) & 256u);
                uint g1 = iq3s_grid[idx1];
                uint g2 = iq3s_grid[idx2];
                uchar s = signs_all[signs_off + l];
                float sub = 0.0f;
                for (uint j = 0; j < 4; j++) {
                    float v1 = (float)((g1 >> (j * 8)) & 0xffu) * ((s & (1u << j)) ? -1.0f : 1.0f);
                    float v2 = (float)((g2 >> (j * 8)) & 0xffu) * ((s & (1u << (j + 4))) ? -1.0f : 1.0f);
                    sub += v1 * x[y_off + j] + v2 * x[y_off + j + 4];
                }
                acc += db2 * sub;
                y_off += 8;
            }
            qh_off += 2;
            qs_off += 8;
            signs_off += 4;
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

kernel void geglu_fused(
    device const float* gate_up [[buffer(0)]],
    device float* out           [[buffer(1)]],
    constant GegluParams& p     [[buffer(2)]],
    uint i                      [[thread_position_in_grid]]
) {
    if (i >= p.half_len) return;
    float g = gate_up[i];
    float u = gate_up[p.half_len + i];
    float gelu = 0.5f * g * (1.0f + tanh(0.79788456f * (g + 0.044715f * g * g * g)));
    out[i] = gelu * u;
}

kernel void weighted_accum(
    device float* acc          [[buffer(0)]],
    device const float* delta  [[buffer(1)]],
    constant AccumParams& p    [[buffer(2)]],
    uint i                     [[thread_position_in_grid]]
) {
    if (i >= p.len) return;
    acc[i] += p.weight * delta[i];
}
"#;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MatvecParams {
        rows: u32,
        cols: u32,
        weight_byte_offset: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GegluParams {
        half_len: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AccumParams {
        len: u32,
        weight: f32,
    }

    pub struct MetalMoeDevice {
        device_name: String,
        queue: CommandQueue,
        pipe_f32: ComputePipelineState,
        pipe_q8_0: ComputePipelineState,
        pipe_iq4_nl: ComputePipelineState,
        pipe_iq3_s: ComputePipelineState,
        pipe_geglu: ComputePipelineState,
        pipe_accum: ComputePipelineState,
        iq3s_grid_buf: Buffer,
        slot_buffers: Vec<Buffer>,
        x_buf: Buffer,
        gate_up_buf: Buffer,
        hidden_buf: Buffer,
        expert_out_buf: Buffer,
        layer_out_buf: Buffer,
        max_embd: usize,
        max_ff: usize,
    }

    impl MetalMoeDevice {
        pub fn new_with_zero_copy_slots(
            slot_regions: &[(*mut u8, usize)],
            max_embd: usize,
            max_ff: usize,
        ) -> Result<Self> {
            let device = Device::system_default()
                .ok_or_else(|| anyhow!("Tidak menemukan perangkat Apple Metal GPU"))?;
            let device_name = device.name().to_string();
            let queue = device.new_command_queue();

            let opts = CompileOptions::new();
            let library = device
                .new_library_with_source(MSL_SOURCE, &opts)
                .map_err(|e| anyhow!("Gagal kompilasi Metal MSL shader: {e}"))?;

            let make_pipe = |name: &str| -> Result<ComputePipelineState> {
                let func = library
                    .get_function(name, None)
                    .map_err(|e| anyhow!("Metal function '{name}' tidak ditemukan: {e}"))?;
                device
                    .new_compute_pipeline_state_with_function(&func)
                    .map_err(|e| anyhow!("Gagal membuat Metal pipeline '{name}': {e}"))
            };

            let pipe_f32 = make_pipe("matvec_f32")?;
            let pipe_q8_0 = make_pipe("matvec_q8_0")?;
            let pipe_iq4_nl = make_pipe("matvec_iq4_nl")?;
            let pipe_iq3_s = make_pipe("matvec_iq3_s")?;
            let pipe_geglu = make_pipe("geglu_fused")?;
            let pipe_accum = make_pipe("weighted_accum")?;

            let iq3s_grid_buf = device.new_buffer_with_data(
                IQ3S_GRID.as_ptr() as *const c_void,
                (IQ3S_GRID.len() * std::mem::size_of::<u32>()) as u64,
                MTLResourceOptions::StorageModeShared,
            );

            // TRUE ZERO-COPY: wrap every 16KB page-aligned NVMe cache slot directly into
            // a shared Metal buffer pointing at the exact same physical Unified Memory pages!
            let mut slot_buffers = Vec::with_capacity(slot_regions.len());
            for &(ptr, len) in slot_regions {
                let buf = device.new_buffer_with_bytes_no_copy(
                    ptr as *mut c_void,
                    len as u64,
                    MTLResourceOptions::StorageModeShared,
                    None,
                );
                slot_buffers.push(buf);
            }

            let make_f32_buf = |count: usize| -> Buffer {
                device.new_buffer(
                    (count.max(64) * std::mem::size_of::<f32>()) as u64,
                    MTLResourceOptions::StorageModeShared,
                )
            };

            let x_buf = make_f32_buf(max_embd);
            let gate_up_buf = make_f32_buf(max_ff * 2);
            let hidden_buf = make_f32_buf(max_ff);
            let expert_out_buf = make_f32_buf(max_embd);
            let layer_out_buf = make_f32_buf(max_embd);

            Ok(Self {
                device_name,
                queue,
                pipe_f32,
                pipe_q8_0,
                pipe_iq4_nl,
                pipe_iq3_s,
                pipe_geglu,
                pipe_accum,
                iq3s_grid_buf,
                slot_buffers,
                x_buf,
                gate_up_buf,
                hidden_buf,
                expert_out_buf,
                layer_out_buf,
                max_embd,
                max_ff,
            })
        }

        pub fn device_name(&self) -> &str {
            &self.device_name
        }

        pub fn zero_copy_slot_count(&self) -> usize {
            self.slot_buffers.len()
        }

        fn pipeline_for_type(&self, t: GgmlType) -> Result<&ComputePipelineState> {
            Ok(match t {
                GgmlType::F32 => &self.pipe_f32,
                GgmlType::Q8_0 => &self.pipe_q8_0,
                GgmlType::IQ4NL => &self.pipe_iq4_nl,
                GgmlType::IQ3S => &self.pipe_iq3_s,
                other => bail!("Metal kernel belum mendukung tipe quant {other:?}"),
            })
        }

        /// Runs a single quantized `matvec` directly from a zero-copy NVMe cache slot buffer.
        pub fn matvec_from_slot(
            &self,
            slot_idx: usize,
            weight_byte_offset: usize,
            ggml_type: GgmlType,
            rows: usize,
            cols: usize,
            x: &[f32],
            out: &mut [f32],
        ) -> Result<()> {
            if x.len() != cols || out.len() != rows {
                bail!("Metal matvec dim mismatch");
            }
            let slot_buf = self
                .slot_buffers
                .get(slot_idx)
                .ok_or_else(|| anyhow!("Metal slot buffer {slot_idx} out of range"))?;
            let pipe = self.pipeline_for_type(ggml_type)?;

            // Copy input x into shared Metal buffer (or reuse x_buf / gate_up_buf)
            let (in_buf, out_buf) = if cols <= self.max_embd && rows <= self.max_ff * 2 {
                (&self.x_buf, &self.gate_up_buf)
            } else if cols <= self.max_ff && rows <= self.max_embd {
                (&self.hidden_buf, &self.expert_out_buf)
            } else {
                bail!("Metal scratch buffer terlalu kecil (rows={rows}, cols={cols})");
            };

            unsafe {
                std::ptr::copy_nonoverlapping(
                    x.as_ptr(),
                    in_buf.contents() as *mut f32,
                    cols,
                );
            }

            let cmd = self.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(pipe);
            enc.set_buffer(0, Some(slot_buf), 0);
            enc.set_buffer(1, Some(in_buf), 0);
            enc.set_buffer(2, Some(out_buf), 0);
            let params = MatvecParams {
                rows: rows as u32,
                cols: cols as u32,
                weight_byte_offset: weight_byte_offset as u32,
            };
            enc.set_bytes(
                3,
                std::mem::size_of::<MatvecParams>() as u64,
                &params as *const MatvecParams as *const c_void,
            );
            if matches!(ggml_type, GgmlType::IQ3S) {
                enc.set_buffer(4, Some(&self.iq3s_grid_buf), 0);
            }
            enc.dispatch_thread_groups(
                MTLSize::new(rows as u64, 1, 1),
                MTLSize::new(32, 1, 1),
            );
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();

            unsafe {
                std::ptr::copy_nonoverlapping(
                    out_buf.contents() as *const f32,
                    out.as_mut_ptr(),
                    rows,
                );
            }
            Ok(())
        }

        /// Executes ALL `top-K` experts for a MoE layer in ONE batched Metal CommandBuffer:
        /// For each `(slot_idx, offsets, router_weight)`:
        ///   `gate_up = W_gate_up * x` -> `hidden = GeGLU(gate_up)` -> `delta = W_down * hidden` -> `acc += w * delta`
        pub fn exec_moe_layer_fused(
            &self,
            x: &[f32],
            experts: &[(usize, SlotTensorOffsets, f32)],
            out: &mut [f32],
        ) -> Result<()> {
            let embd = x.len();
            if out.len() != embd || embd > self.max_embd {
                bail!("exec_moe_layer_fused dim mismatch: embd={embd} max={}", self.max_embd);
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    x.as_ptr(),
                    self.x_buf.contents() as *mut f32,
                    embd,
                );
                std::ptr::write_bytes(self.layer_out_buf.contents() as *mut f32, 0, embd);
            }

            let cmd = self.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();

            for &(slot_idx, offsets, router_weight) in experts {
                let slot_buf = self
                    .slot_buffers
                    .get(slot_idx)
                    .ok_or_else(|| anyhow!("Metal slot buffer {slot_idx} out of range"))?;

                match offsets {
                    SlotTensorOffsets::FusedGateUp {
                        gate_up_offset,
                        gate_up,
                        down_offset,
                        down,
                    } => {
                        let gu_pipe = self.pipeline_for_type(gate_up.ggml_type)?;
                        let dn_pipe = self.pipeline_for_type(down.ggml_type)?;
                        let half_ff = (gate_up.rows / 2) as usize;

                        // 1. gate_up = W_gate_up * x
                        enc.set_compute_pipeline_state(gu_pipe);
                        enc.set_buffer(0, Some(slot_buf), 0);
                        enc.set_buffer(1, Some(&self.x_buf), 0);
                        enc.set_buffer(2, Some(&self.gate_up_buf), 0);
                        let p1 = MatvecParams {
                            rows: gate_up.rows,
                            cols: gate_up.cols,
                            weight_byte_offset: gate_up_offset as u32,
                        };
                        enc.set_bytes(
                            3,
                            std::mem::size_of::<MatvecParams>() as u64,
                            &p1 as *const MatvecParams as *const c_void,
                        );
                        if matches!(gate_up.ggml_type, GgmlType::IQ3S) {
                            enc.set_buffer(4, Some(&self.iq3s_grid_buf), 0);
                        }
                        enc.dispatch_thread_groups(
                            MTLSize::new(gate_up.rows as u64, 1, 1),
                            MTLSize::new(32, 1, 1),
                        );

                        // 2. hidden = GeGLU(gate_up)
                        enc.set_compute_pipeline_state(&self.pipe_geglu);
                        enc.set_buffer(0, Some(&self.gate_up_buf), 0);
                        enc.set_buffer(1, Some(&self.hidden_buf), 0);
                        let p2 = GegluParams {
                            half_len: half_ff as u32,
                        };
                        enc.set_bytes(
                            2,
                            std::mem::size_of::<GegluParams>() as u64,
                            &p2 as *const GegluParams as *const c_void,
                        );
                        let tg_geglu = (half_ff as u64).div_ceil(64);
                        enc.dispatch_thread_groups(
                            MTLSize::new(tg_geglu, 1, 1),
                            MTLSize::new(64, 1, 1),
                        );

                        // 3. expert_out = W_down * hidden
                        enc.set_compute_pipeline_state(dn_pipe);
                        enc.set_buffer(0, Some(slot_buf), 0);
                        enc.set_buffer(1, Some(&self.hidden_buf), 0);
                        enc.set_buffer(2, Some(&self.expert_out_buf), 0);
                        let p3 = MatvecParams {
                            rows: down.rows,
                            cols: down.cols,
                            weight_byte_offset: down_offset as u32,
                        };
                        enc.set_bytes(
                            3,
                            std::mem::size_of::<MatvecParams>() as u64,
                            &p3 as *const MatvecParams as *const c_void,
                        );
                        if matches!(down.ggml_type, GgmlType::IQ3S) {
                            enc.set_buffer(4, Some(&self.iq3s_grid_buf), 0);
                        }
                        enc.dispatch_thread_groups(
                            MTLSize::new(down.rows as u64, 1, 1),
                            MTLSize::new(32, 1, 1),
                        );

                        // 4. layer_out += router_weight * expert_out
                        enc.set_compute_pipeline_state(&self.pipe_accum);
                        enc.set_buffer(0, Some(&self.layer_out_buf), 0);
                        enc.set_buffer(1, Some(&self.expert_out_buf), 0);
                        let p4 = AccumParams {
                            len: embd as u32,
                            weight: router_weight,
                        };
                        enc.set_bytes(
                            2,
                            std::mem::size_of::<AccumParams>() as u64,
                            &p4 as *const AccumParams as *const c_void,
                        );
                        let tg_acc = (embd as u64).div_ceil(64);
                        enc.dispatch_thread_groups(
                            MTLSize::new(tg_acc, 1, 1),
                            MTLSize::new(64, 1, 1),
                        );
                    }
                    SlotTensorOffsets::SplitGateUp { .. } => {
                        bail!("SplitGateUp Metal dispatch belum diaktifkan pada MVP Gemma-4");
                    }
                }
            }

            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();

            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.layer_out_buf.contents() as *const f32,
                    out.as_mut_ptr(),
                    embd,
                );
            }
            Ok(())
        }
    }
}

#[cfg(target_os = "macos")]
pub use imp::MetalMoeDevice;

#[cfg(not(target_os = "macos"))]
pub struct MetalMoeDevice;

#[cfg(not(target_os = "macos"))]
impl MetalMoeDevice {
    pub fn new_with_zero_copy_slots(
        _slot_regions: &[(*mut u8, usize)],
        _max_embd: usize,
        _max_ff: usize,
    ) -> Result<Self> {
        anyhow::bail!("MetalMoeDevice hanya tersedia di macOS Apple Silicon")
    }
    pub fn device_name(&self) -> &str {
        "unavailable"
    }
    pub fn zero_copy_slot_count(&self) -> usize {
        0
    }
    pub fn matvec_from_slot(
        &self,
        _slot_idx: usize,
        _weight_byte_offset: usize,
        _ggml_type: GgmlType,
        _rows: usize,
        _cols: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> Result<()> {
        anyhow::bail!("MetalMoeDevice hanya tersedia di macOS Apple Silicon")
    }
    pub fn exec_moe_layer_fused(
        &self,
        _x: &[f32],
        _experts: &[(usize, SlotTensorOffsets, f32)],
        _out: &mut [f32],
    ) -> Result<()> {
        anyhow::bail!("MetalMoeDevice hanya tersedia di macOS Apple Silicon")
    }
}
