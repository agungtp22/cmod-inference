//! GPU-vs-CPU checks for the engine kernels. Skipped when no CUDA device is present.
//! CPU references are written from the semantics of the Metal kernels in `metal.rs`.

use cudarc::driver::CudaSlice;
use half::f16;

use super::cuda::{at, CudaMoeDevice, DevAddr, KvPages, RopePos};

fn dev() -> Option<CudaMoeDevice> {
    let ord = std::env::var("CMOD_CUDA_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    match CudaMoeDevice::new(ord, 8, 1 << 16, 512, 512) {
        Ok(d) => Some(d),
        // A kernel that fails to compile or load must fail the tests, not skip them (a corrupted
        // driver JIT cache once turned the whole suite into silent skips).
        Err(e) if format!("{e}").contains("NVRTC") => panic!("kernel CUDA gagal di-compile: {e}"),
        Err(e) if format!("{e}").contains("gagal memuat modul") => panic!("{e}"),
        Err(e) => {
            eprintln!("skip: tidak ada CUDA device ({e})");
            None
        }
    }
}

fn rnd(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e3779b97f4a7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
        })
        .collect()
}

fn up(d: &CudaMoeDevice, v: &[f32]) -> CudaSlice<f32> {
    let b = d.alloc_f32(v.len()).unwrap();
    d.htod_f32(v, &b).unwrap();
    b
}

fn down(d: &CudaMoeDevice, b: &CudaSlice<f32>, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    d.dtoh_f32(b, &mut out).unwrap();
    out
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn close(name: &str, a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len(), "{name}: length");
    let mut worst = 0.0f32;
    let mut at = 0usize;
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let e = (x - y).abs() / (1.0 + y.abs());
        if e > worst || e.is_nan() {
            worst = e;
            at = i;
        }
    }
    assert!(worst <= tol, "{name}: rel err {worst:.3e} at {at} (gpu={} cpu={})", a[at], b[at]);
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-40.0, 40.0)).exp())
}

fn rope_neox_cpu(h: &mut [f32], pos: u32, n_rot: usize, base: f32) {
    let rot = if n_rot > 0 && n_rot <= h.len() { n_rot } else { h.len() };
    let half = rot / 2;
    for i in 0..half {
        let inv = base.powf(-2.0 * i as f32 / rot as f32);
        let th = pos as f32 * inv;
        let (s, c) = th.sin_cos();
        let (x0, x1) = (h[i], h[i + half]);
        h[i] = x0 * c - x1 * s;
        h[i + half] = x0 * s + x1 * c;
    }
}

#[test]
fn all_kernels_compile_and_load() {
    let Some(_d) = dev() else { return };
}

#[test]
fn rmsnorm_grouped_matches_cpu() {
    let Some(d) = dev() else { return };
    for (groups, len) in [(4usize, 300usize), (4, 2048), (16, 128), (2, 31)] {
        let eps = 1e-6f32;
        let x = rnd(groups * len, 1);
        let w = rnd(groups * len, 2);
        let wb = d.upload_u8(&bytes(&w)).unwrap();
        let (gx, gy) = (up(&d, &x), d.alloc_f32(groups * len).unwrap());
        d.rmsnorm_grouped(&gx, &wb, 0, &gy, groups as u32, len as u32, eps).unwrap();
        let mut cpu = vec![0.0; groups * len];
        for g in 0..groups {
            let s = &x[g * len..(g + 1) * len];
            let inv = 1.0 / (s.iter().map(|v| v * v).sum::<f32>() / len as f32 + eps).sqrt();
            for i in 0..len {
                cpu[g * len + i] = s[i] * inv * w[g * len + i];
            }
        }
        close("rmsnorm_grouped", &down(&d, &gy, groups * len), &cpu, 1e-5);
    }
}

fn conv_case(d: &CudaMoeDevice, channels: usize, kern: usize, dil: usize, silu: bool) {
    let hist = (kern - 1) * dil;
    let w = rnd(channels * kern, 3);
    let wb = d.upload_u8(&bytes(&w)).unwrap();
    let state = up(d, &vec![0.0; channels * hist]);
    let out = d.alloc_f32(channels).unwrap();
    let mut cpu_state = vec![0.0f32; channels * hist];
    for step in 0..6u64 {
        let x = rnd(channels, 10 + step);
        let gx = up(d, &x);
        d.depthwise_conv1d_step(&gx, &state, &state, &wb, 0, &out, channels as u32, kern as u32, dil as u32, hist as u32, silu)
            .unwrap();
        let mut cpu = vec![0.0f32; channels];
        for c in 0..channels {
            let st = &mut cpu_state[c * hist..(c + 1) * hist];
            let mut sum = 0.0;
            for k in 0..kern {
                let back = (kern - 1 - k) * dil;
                let v = if back == 0 { x[c] } else { st[hist - back] };
                sum += w[c * kern + k] * v;
            }
            st.rotate_left(1);
            st[hist - 1] = x[c];
            cpu[c] = if silu { sum * sigmoid(sum) } else { sum };
        }
        close("conv1d out", &down(d, &out, channels), &cpu, 1e-5);
    }
    close("conv1d state", &down(d, &state, channels * hist), &cpu_state, 1e-6);
}

#[test]
fn depthwise_conv1d_matches_cpu() {
    let Some(d) = dev() else { return };
    conv_case(&d, 70, 4, 1, true); // GDN style
    conv_case(&d, 130, 4, 3, true); // PLE style (dilation = n-gram size)
}

/// gdn_recurrent_multi over T tokens = T gdn_recurrent_step launches (outputs and the final state;
/// bit for bit with CMOD_GDN_ROWS=0), with strided token rows; the input state is left untouched.
#[test]
fn gdn_recurrent_multi_matches_steps() {
    let Some(d) = dev() else { return };
    for (nk, nv, hd, ntok) in [(16usize, 32usize, 128usize, 13usize), (16, 32, 128, 200), (2, 4, 256, 13), (2, 4, 256, 200)] {
        let qkv_len = nk * hd * 2 + nv * hd;
        let (qs, abs, os) = (qkv_len + 8, nv + 3, nv * hd + 4);
        // q and k L2-normalised per head, as the model feeds them (gdn_l2_norm)
        let mut qkv_h = rnd(ntok * qs, 41);
        for t in 0..ntok {
            for h in 0..2 * nk {
                let v = &mut qkv_h[t * qs + h * hd..t * qs + (h + 1) * hd];
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.iter_mut().for_each(|x| *x /= n);
            }
        }
        let qkv = up(&d, &qkv_h);
        let beta = up(&d, &rnd(ntok * abs, 42).iter().map(|v| (v + 1.0) / 2.0).collect::<Vec<_>>());
        let gate = up(&d, &rnd(ntok * abs, 43).iter().map(|v| -0.5 * (v + 1.0)).collect::<Vec<_>>());
        let s0 = rnd(nv * hd * hd, 44);
        let (sa, sfin) = (up(&d, &s0), d.alloc_f32(nv * hd * hd).unwrap());
        let sb = up(&d, &s0);
        let (oa, ob) = (d.alloc_f32(ntok * os).unwrap(), d.alloc_f32(ntok * os).unwrap());
        assert!(d.gdn_recurrent_multi(&qkv, qs as u32, &beta, &gate, abs as u32, &sa, &sfin, &oa, os as u32,
            nk as u32, nv as u32, hd as u32, ntok as u32).unwrap());
        for t in 0..ntok {
            d.gdn_recurrent_step(&at(&qkv, t * qs), &at(&beta, t * abs), &at(&gate, t * abs), &sb, &sb,
                &at(&ob, t * os), nk as u32, nv as u32, hd as u32).unwrap();
        }
        let (ga, gb) = (down(&d, &oa, ntok * os), down(&d, &ob, ntok * os));
        // CMOD_GDN_ROWS (default): reassociated sums, f32 rounding only
        for t in 0..ntok {
            close_rms(&format!("gdn multi hd={hd} out t={t}"), &ga[t * os..t * os + nv * hd], &gb[t * os..t * os + nv * hd], 1e-4);
        }
        close_rms(&format!("gdn multi hd={hd} state"), &down(&d, &sfin, nv * hd * hd), &down(&d, &sb, nv * hd * hd), 1e-4);
        assert_bits(&format!("gdn multi hd={hd} input state"), &down(&d, &sa, nv * hd * hd), &s0);
    }
}

#[test]
fn gdn_recurrent_step_matches_cpu() {
    let Some(d) = dev() else { return };
    let (nk, nv, hd) = (2usize, 4usize, 48usize);
    let qkv_len = nk * hd * 2 + nv * hd;
    let mut beta: Vec<f32> = rnd(nv, 5).iter().map(|v| (v + 1.0) / 2.0).collect();
    let gate: Vec<f32> = rnd(nv, 6).iter().map(|v| -0.5 * (v + 1.0)).collect();
    let mut state = rnd(nv * hd * hd, 7);
    let gs = up(&d, &state);
    let gbeta = up(&d, &beta);
    let ggate = up(&d, &gate);
    let gout = d.alloc_f32(nv * hd).unwrap();
    for step in 0..3u64 {
        let qkv = rnd(qkv_len, 20 + step);
        let gqkv = up(&d, &qkv);
        d.gdn_recurrent_step(&gqkv, &gbeta, &ggate, &gs, &gs, &gout, nk as u32, nv as u32, hd as u32).unwrap();
        let mut cpu = vec![0.0f32; nv * hd];
        for vh in 0..nv {
            let kh = vh % nk;
            let q = &qkv[kh * hd..(kh + 1) * hd];
            let k = &qkv[nk * hd + kh * hd..nk * hd + (kh + 1) * hd];
            for vc in 0..hd {
                let v = qkv[2 * nk * hd + vh * hd + vc];
                let row = &mut state[(vh * hd + vc) * hd..(vh * hd + vc + 1) * hd];
                let decay = gate[vh].exp();
                for r in row.iter_mut() {
                    *r *= decay;
                }
                let sk: f32 = row.iter().zip(k).map(|(a, b)| a * b).sum();
                let dlt = (v - sk) * beta[vh];
                for (r, kk) in row.iter_mut().zip(k) {
                    *r += kk * dlt;
                }
                let y: f32 = row.iter().zip(q).map(|(a, b)| a * b).sum();
                cpu[vh * hd + vc] = y / (hd as f32).sqrt();
            }
        }
        close("gdn out", &down(&d, &gout, nv * hd), &cpu, 1e-4);
        close("gdn state", &down(&d, &gs, nv * hd * hd), &state, 1e-4);
    }
    beta.clear();
}

#[test]
fn gdn_l2_and_beta_prep_match_cpu() {
    let Some(d) = dev() else { return };
    let (groups, len, eps) = (3usize, 128usize, 1e-6f32);
    let v = rnd(groups * len + 64, 8);
    let gv = up(&d, &v);
    d.gdn_l2_norm(&gv, 64, groups as u32, len as u32, eps).unwrap();
    let mut cpu = v.clone();
    for g in 0..groups {
        let s = &mut cpu[64 + g * len..64 + (g + 1) * len];
        let inv = 1.0 / (s.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
        s.iter_mut().for_each(|x| *x *= inv);
    }
    close("l2", &down(&d, &gv, v.len()), &cpu, 1e-5);

    let n = 48usize;
    let (beta, alpha) = (rnd(n, 9), rnd(n, 10));
    let (dt, a) = (rnd(n, 11), rnd(n, 12));
    let mut wbuf = bytes(&dt);
    wbuf.resize(1024, 0);
    wbuf.extend(bytes(&a));
    let wb = d.upload_u8(&wbuf).unwrap();
    let (gb, ga) = (up(&d, &beta), up(&d, &alpha));
    d.gdn_beta_gate_prep(&gb, &ga, &wb, 0, 1024, n as u32).unwrap();
    let sp = |x: f32| if x > 20.0 { x } else if x < -20.0 { x.exp() } else { (1.0 + x.exp()).ln() };
    let cb: Vec<f32> = beta.iter().map(|&x| sigmoid(x)).collect();
    let ca: Vec<f32> = (0..n).map(|i| sp(alpha[i] + dt[i]) * a[i]).collect();
    close("beta", &down(&d, &gb, n), &cb, 1e-5);
    close("alpha", &down(&d, &ga, n), &ca, 1e-5);
}

#[test]
fn kv_store_and_gqa_attention_match_cpu() {
    let Some(d) = dev() else { return };
    // The long case spans many split-sequence blocks (and a ragged last split). Each case runs on
    // a contiguous cache and on a paged one (16-cell pages, pool pages in scrambled order).
    for paged in [false, true] {
        // (256, 16|8 heads per kv head): the grouped GQA kernel
        for &(hd, max_seq, steps, nh, nkv) in &[(64usize, 16usize, 6usize, 4usize, 2usize), (320, 16, 6, 4, 2), (128, 1024, 701, 4, 2),
                                                (256, 16, 6, 16, 2), (256, 1024, 701, 16, 2)] {
            const SH: u32 = 4;
            let n_lp = max_seq.div_ceil(1 << SH);
            let n_pool = n_lp + 3;
            let table: Vec<u32> = (0..n_lp as u32).map(|i| (i * 7 + 2) % n_pool as u32).collect();
            let gpt = d.alloc_u32(n_lp).unwrap();
            d.htod_u32(&table, &gpt).unwrap();
            let pages = paged.then(|| KvPages { table: gpt.addr(), shift: SH });
            let cells = if paged { n_pool << SH } else { max_seq };
            let mut kc = d.alloc_u16(nkv * cells * hd).unwrap();
            let mut vc = d.alloc_u16(nkv * cells * hd).unwrap();
            d.zero_u16(&mut kc).unwrap();
            d.zero_u16(&mut vc).unwrap();
            let mut ks: Vec<Vec<f32>> = Vec::new();
            let mut vs: Vec<Vec<f32>> = Vec::new();
            for t in 0..steps {
                let k = rnd(nkv * hd, 30 + t as u64);
                let v = rnd(nkv * hd, 60 + t as u64);
                let (gk, gv) = (up(&d, &k), up(&d, &v));
                d.kv_store_f16(&gk, &gv, &kc, &vc, nkv as u32, hd as u32, max_seq as u32, t as u32, pages).unwrap();
                ks.push(k.iter().map(|x| f16::from_f32(*x).to_f32()).collect());
                vs.push(v.iter().map(|x| f16::from_f32(*x).to_f32()).collect());
            }
            let q = rnd(nh * hd, 99);
            let gq = up(&d, &q);
            let gout = d.alloc_f32(nh * hd).unwrap();
            let scale = 1.0 / (hd as f32).sqrt();
            d.gqa_attention_f16(&gq, &kc, &vc, &gout, nh as u32, nkv as u32, hd as u32, max_seq as u32, 0, steps as u32, scale, pages)
                .unwrap();
            let mut cpu = vec![0.0f32; nh * hd];
            for h in 0..nh {
                let kvh = h / (nh / nkv);
                let qh = &q[h * hd..(h + 1) * hd];
                let sc: Vec<f32> = (0..steps)
                    .map(|t| qh.iter().zip(&ks[t][kvh * hd..(kvh + 1) * hd]).map(|(a, b)| a * b).sum::<f32>() * scale)
                    .collect();
                let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
                let z: f32 = e.iter().sum();
                for i in 0..hd {
                    cpu[h * hd + i] = (0..steps).map(|t| e[t] * vs[t][kvh * hd + i]).sum::<f32>() / z;
                }
            }
            close(&format!("gqa hd={hd} paged={paged}"), &down(&d, &gout, nh * hd), &cpu, 2e-4);

            // Selected cells only (lightning-indexer pick): must equal dense attention over that subset.
            let pick: Vec<u32> = if steps > 6 { (0..steps as u32).step_by(3).collect() } else { vec![0, 2, 5] };
            let gsel = d.alloc_u32(pick.len() + 8).unwrap();
            d.htod_u32(&pick, &gsel).unwrap();
            d.gqa_attention_f16_sel(&gq, &kc, &vc, &gout, nh as u32, nkv as u32, hd as u32, max_seq as u32, &gsel,
                                    pick.len() as u32, scale, pages)
                .unwrap();
            let mut cpu_sel = vec![0.0f32; nh * hd];
            for h in 0..nh {
                let kvh = h / (nh / nkv);
                let qh = &q[h * hd..(h + 1) * hd];
                let sc: Vec<f32> = pick
                    .iter()
                    .map(|&t| qh.iter().zip(&ks[t as usize][kvh * hd..(kvh + 1) * hd]).map(|(a, b)| a * b).sum::<f32>() * scale)
                    .collect();
                let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
                let z: f32 = e.iter().sum();
                for i in 0..hd {
                    cpu_sel[h * hd + i] =
                        pick.iter().zip(&e).map(|(&t, w)| w * vs[t as usize][kvh * hd + i]).sum::<f32>() / z;
                }
            }
            close(&format!("gqa_sel hd={hd} paged={paged}"), &down(&d, &gout, nh * hd), &cpu_sel, 2e-4);
        }
    }
}

/// Interleaved M-RoPE as ggml's `rope_mrope_pos_idx` (IMROPE) writes it, sections (t, h, w).
fn imrope_cpu(h: &mut [f32], pos: [u32; 3], sect: [usize; 3], n_rot: usize, base: f32) {
    let half = n_rot / 2;
    let sect_dims = sect[0] + sect[1] + sect[2];
    for i in 0..half {
        let sector = i % sect_dims;
        let p = if sector % 3 == 1 && sector < 3 * sect[1] {
            pos[1]
        } else if sector % 3 == 2 && sector < 3 * sect[2] {
            pos[2]
        } else {
            pos[0]
        };
        let th = p as f32 * base.powf(-2.0 * i as f32 / n_rot as f32);
        let (s, c) = th.sin_cos();
        let (x0, x1) = (h[i], h[i + half]);
        h[i] = x0 * c - x1 * s;
        h[i + half] = x0 * s + x1 * c;
    }
}

#[test]
fn head_norm_rope_mrope_matches_ggml_imrope() {
    let Some(d) = dev() else { return };
    let (nh, hd, n_rot, base, eps) = (2usize, 256usize, 64usize, 10_000_000.0f32, 1e-6f32);
    let sect = [11usize, 11, 10];
    let packed = (sect[0] | (sect[1] << 8) | (sect[2] << 16)) as u32;
    let w = rnd(hd, 50);
    let wb = d.upload_u8(&bytes(&w)).unwrap();
    // an image token (distinct t/h/w) and a text token (t = h = w: same as plain RoPE)
    for (k, pos) in [[37u32, 41, 52], [90, 90, 90]].into_iter().enumerate() {
        let v = rnd(nh * hd, 51 + k as u64);
        let gv = up(&d, &v);
        let rp = RopePos { t: pos[0], h: pos[1], w: pos[2], sect: packed };
        d.head_norm_rope(&gv, &wb, Some(0), nh as u32, hd as u32, rp, base, eps, true, n_rot as u32).unwrap();
        let mut cpu = v.clone();
        for h in 0..nh {
            let s = &mut cpu[h * hd..(h + 1) * hd];
            let inv = 1.0 / (s.iter().map(|x| x * x).sum::<f32>() / hd as f32 + eps).sqrt();
            for i in 0..hd {
                s[i] = s[i] * inv * w[i];
            }
            imrope_cpu(s, pos, sect, n_rot, base);
        }
        close(&format!("mrope {pos:?}"), &down(&d, &gv, nh * hd), &cpu, 1e-4);
        if pos[0] == pos[1] && pos[1] == pos[2] {
            let gp = up(&d, &v);
            d.head_norm_rope(&gp, &wb, Some(0), nh as u32, hd as u32, RopePos::plain(pos[0]), base, eps, true, n_rot as u32)
                .unwrap();
            assert_eq!(down(&d, &gp, nh * hd), down(&d, &gv, nh * hd), "text token: M-RoPE must equal plain RoPE exactly");
        }
    }
}

#[test]
fn head_norm_rope_and_qsa_split_match_cpu() {
    let Some(d) = dev() else { return };
    let (nh, hd, n_rot, pos, base, eps) = (3usize, 128usize, 64usize, 7u32, 10000.0f32, 1e-6f32);
    let w = rnd(hd, 40);
    let wb = d.upload_u8(&bytes(&w)).unwrap();

    let v = rnd(nh * hd, 41);
    let gv = up(&d, &v);
    d.head_norm_rope(&gv, &wb, Some(0), nh as u32, hd as u32, RopePos::plain(pos), base, eps, true, n_rot as u32).unwrap();
    let mut cpu = v.clone();
    for h in 0..nh {
        let s = &mut cpu[h * hd..(h + 1) * hd];
        let inv = 1.0 / (s.iter().map(|x| x * x).sum::<f32>() / hd as f32 + eps).sqrt();
        for i in 0..hd {
            s[i] = s[i] * inv * w[i];
        }
        rope_neox_cpu(s, pos, n_rot, base);
    }
    close("head_norm_rope", &down(&d, &gv, nh * hd), &cpu, 1e-4);

    let qf = rnd(nh * hd * 2, 42);
    let (gqf, gq, gg) = (up(&d, &qf), d.alloc_f32(nh * hd).unwrap(), d.alloc_f32(nh * hd).unwrap());
    d.qsa_split_q_gate_norm_rope(&gqf, &wb, 0, &gq, &gg, nh as u32, hd as u32, RopePos::plain(pos), n_rot as u32, base, eps).unwrap();
    let (mut cq, mut cg) = (vec![0.0f32; nh * hd], vec![0.0f32; nh * hd]);
    for h in 0..nh {
        let sq = &qf[h * hd * 2..h * hd * 2 + hd];
        cg[h * hd..(h + 1) * hd].copy_from_slice(&qf[h * hd * 2 + hd..(h + 1) * hd * 2]);
        let inv = 1.0 / (sq.iter().map(|x| x * x).sum::<f32>() / hd as f32 + eps).sqrt();
        let dq = &mut cq[h * hd..(h + 1) * hd];
        for i in 0..hd {
            dq[i] = sq[i] * inv * w[i];
        }
        rope_neox_cpu(dq, pos, n_rot, base);
    }
    close("qsa q", &down(&d, &gq, nh * hd), &cq, 1e-4);
    close("qsa gate", &down(&d, &gg, nh * hd), &cg, 1e-6);
}

#[test]
fn hc_ple_and_elementwise_match_cpu() {
    let Some(d) = dev() else { return };
    let (embd, hc) = (300usize, 4usize);

    let src = rnd(embd, 50);
    let gd = d.alloc_f32(embd * hc).unwrap();
    d.hc_init(&up(&d, &src), &gd, embd as u32, hc as u32).unwrap();
    let cpu: Vec<f32> = (0..embd * hc).map(|i| src[i % embd]).collect();
    close("hc_init", &down(&d, &gd, embd * hc), &cpu, 0.0);

    let (xn, gate) = (rnd(embd * hc, 51), rnd(embd * hc, 52));
    let go = d.alloc_f32(embd).unwrap();
    d.hc_mix(&up(&d, &xn), &up(&d, &gate), &go, embd as u32, hc as u32).unwrap();
    let cpu: Vec<f32> = (0..embd)
        .map(|i| (0..hc).map(|c| xn[c * embd + i] * sigmoid(gate[c * embd + i])).sum::<f32>() / hc as f32)
        .collect();
    close("hc_mix", &down(&d, &go, embd), &cpu, 1e-5);

    let (res, blk, inj) = (rnd(embd * hc, 53), rnd(embd, 54), rnd(hc, 55));
    let gr = up(&d, &res);
    d.hc_combine(&gr, &up(&d, &blk), &up(&d, &inj), embd as u32, hc as u32).unwrap();
    let cpu: Vec<f32> = (0..embd * hc)
        .map(|i| res[i] + blk[i % embd] * 2.0 * sigmoid(inj[i / embd] / hc as f32))
        .collect();
    close("hc_combine", &down(&d, &gr, embd * hc), &cpu, 1e-5);

    let (kn, qn, val) = (rnd(embd * hc, 56), rnd(embd * hc, 57), rnd(embd, 58));
    let gg = d.alloc_f32(embd * hc).unwrap();
    d.ple_gated(&up(&d, &kn), &up(&d, &qn), &up(&d, &val), &gg, embd as u32, hc as u32).unwrap();
    let mut cpu = vec![0.0f32; embd * hc];
    for c in 0..hc {
        let s: f32 = (0..embd).map(|i| kn[c * embd + i] * qn[c * embd + i]).sum::<f32>() / (embd as f32).sqrt();
        let g = sigmoid(s.signum() * if s == 0.0 { 0.0 } else { s.abs().max(1e-6).sqrt() });
        for i in 0..embd {
            cpu[c * embd + i] = val[i] * g;
        }
    }
    close("ple_gated", &down(&d, &gg, embd * hc), &cpu, 1e-4);

    let (a, b, c) = (rnd(embd, 59), rnd(embd, 60), rnd(embd, 61));
    let gdst = up(&d, &a);
    d.add_three_inplace(&gdst, &up(&d, &b), &up(&d, &c), embd as u32).unwrap();
    let cpu: Vec<f32> = (0..embd).map(|i| a[i] + b[i] + c[i]).collect();
    close("add_three", &down(&d, &gdst, embd), &cpu, 1e-6);

    let (x, g) = (rnd(embd, 62), rnd(embd, 63));
    let gx = up(&d, &x);
    d.mul_sigmoid_gate(&gx, &up(&d, &g), embd as u32).unwrap();
    let cpu: Vec<f32> = (0..embd).map(|i| x[i] * sigmoid(g[i])).collect();
    close("mul_sigmoid", &down(&d, &gx, embd), &cpu, 1e-5);

    let sc = [0.3f32, 0.0, 0.0, 0.0];
    let (acc, y) = (rnd(embd, 64), rnd(embd, 65));
    let gacc = up(&d, &acc);
    d.add_sigmoid_scalar_mul(&gacc, &up(&d, &y), &up(&d, &sc), embd as u32).unwrap();
    let cpu: Vec<f32> = (0..embd).map(|i| acc[i] + y[i] * sigmoid(0.3)).collect();
    close("add_sigmoid_scalar", &down(&d, &gacc, embd), &cpu, 1e-5);

    let buf = rnd(64, 66);
    let gbuf = up(&d, &buf);
    d.silu_scale_inplace(&gbuf, 64, 0.25).unwrap();
    let cpu: Vec<f32> = buf.iter().map(|v| { let t = v * 0.25; t * sigmoid(t) }).collect();
    close("silu_scale", &down(&d, &gbuf, 64), &cpu, 1e-5);
}

#[test]
fn embed_q8_0_matches_cpu() {
    let Some(d) = dev() else { return };
    let (cols, toks) = (96usize, 3usize);
    let nb = cols / 32;
    let mut raw = Vec::new();
    let mut cpu = vec![vec![0.0f32; cols]; toks];
    for (t, row) in cpu.iter_mut().enumerate() {
        for b in 0..nb {
            let dd = f16::from_f32(0.01 * (1 + t + b) as f32);
            raw.extend_from_slice(&dd.to_le_bytes());
            for j in 0..32 {
                let q = (((t * 7 + b * 13 + j * 5) % 255) as i32 - 127) as i8;
                raw.push(q as u8);
                row[b * 32 + j] = dd.to_f32() * q as f32 * 2.0;
            }
        }
    }
    let gb = d.upload_u8(&raw).unwrap();
    let go = d.alloc_f32(cols).unwrap();
    for (t, want) in cpu.iter().enumerate() {
        d.embed_q8_0(&gb, &go, t as u32, cols as u32, 2.0).unwrap();
        close("embed", &down(&d, &go, cols), want, 1e-6);
    }
}

#[test]
fn embed_q6_k_matches_cpu() {
    use crate::backend::nvme_moe::gguf::GgmlType;
    use crate::backend::nvme_moe::quant::matvec_cpu_ref;
    let Some(d) = dev() else { return };
    let (cols, toks) = (512usize, 3usize);
    let row_bytes = cols / 256 * 210;
    // Arbitrary bytes are valid Q6_K except the f16 scale; keep it small and finite.
    let mut raw: Vec<u8> = (0..toks * row_bytes).map(|i| ((i * 2654435761usize) >> 7) as u8).collect();
    for t in 0..toks {
        for b in 0..cols / 256 {
            let o = t * row_bytes + b * 210 + 208;
            raw[o..o + 2].copy_from_slice(&f16::from_f32(0.003 * (1 + t + b) as f32).to_le_bytes());
        }
    }
    // CPU reference: column c of W via a one-hot matvec, so cpu[t][c] = W[t, c].
    let mut cpu = vec![vec![0.0f32; cols]; toks];
    let mut x = vec![0.0f32; cols];
    let mut col = vec![0.0f32; toks];
    for c in 0..cols {
        x[c] = 1.0;
        matvec_cpu_ref(&raw, GgmlType::Q6K, toks, cols, &x, &mut col).unwrap();
        x[c] = 0.0;
        for t in 0..toks {
            cpu[t][c] = col[t] * 0.5;
        }
    }
    let gb = d.upload_u8(&raw).unwrap();
    let go = d.alloc_f32(cols).unwrap();
    for (t, want) in cpu.iter().enumerate() {
        d.embed_row(GgmlType::Q6K, &gb, &go, t as u32, cols as u32, 0.5).unwrap();
        close("embed_q6_k", &down(&d, &go, cols), want, 1e-6);
    }
}

/// Random weights of `ty` with sane f16 scales, so GPU and CPU see the same finite values.
fn rand_weights(ty: crate::backend::nvme_moe::gguf::GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let floats = |n: usize| rnd(n, seed);
    match ty {
        T::F32 => bytes(&floats(rows * cols)),
        T::F16 => floats(rows * cols).iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect(),
        T::BF16 => floats(rows * cols).iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect(),
        _ => {
            // (block elems, block bytes, f16 scale byte offsets)
            let (be, bb, scales): (usize, usize, &[usize]) = match ty {
                T::Q4_0 => (32, 18, &[0]),
                T::Q8_0 => (32, 34, &[0]),
                T::Q5_1 => (32, 24, &[0, 2]),
                T::IQ4NL => (32, 18, &[0]),
                T::IQ4XS => (256, 136, &[0]),
                T::Q4K => (256, 144, &[0, 2]),
                T::Q5K => (256, 176, &[0, 2]),
                T::Q6K => (256, 210, &[208]),
                T::IQ3S => (256, 110, &[0]),
                other => panic!("rand_weights: {other:?}"),
            };
            let n = rows * cols / be * bb;
            let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut out: Vec<u8> = (0..n)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s >> 24) as u8
                })
                .collect();
            for (bi, blk) in out.chunks_exact_mut(bb).enumerate() {
                for (k, &o) in scales.iter().enumerate() {
                    let v = 0.002 + 0.001 * ((bi + k) % 7) as f32;
                    blk[o..o + 2].copy_from_slice(&f16::from_f32(v).to_le_bytes());
                }
            }
            out
        }
    }
}

#[test]
fn matvec_all_types_match_cpu() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    use crate::backend::nvme_moe::quant::matvec_cpu_ref;
    let Some(d) = dev() else { return };
    for ty in [T::F32, T::F16, T::BF16, T::Q8_0, T::Q5_1, T::IQ4NL, T::Q4K, T::Q5K, T::Q6K, T::IQ3S] {
        for &(rows, cols) in &[(37usize, 512usize), (5, 2048), (64, 4096), (301, 256), (3, 8192), (9, 768)] {
            let w = rand_weights(ty, rows, cols, rows as u64 * 31 + cols as u64);
            let x = rnd(cols, 7);
            let mut cpu = vec![0.0f32; rows];
            if ty == T::F16 {
                // matvec_cpu_ref has no F16 path: widen to F32 and use that.
                let wf: Vec<f32> = w.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect();
                matvec_cpu_ref(&bytes(&wf), T::F32, rows, cols, &x, &mut cpu).unwrap();
            } else {
                matvec_cpu_ref(&w, ty, rows, cols, &x, &mut cpu).unwrap();
            }
            // Pad in front so a non-zero offset is exercised too.
            let mut buf = vec![0u8; 256];
            buf.extend_from_slice(&w);
            let gw = d.upload_u8(&buf).unwrap();
            let gx = up(&d, &x);
            let gy = d.alloc_f32(rows).unwrap();
            d.launch_matvec(&gw, 256, ty, rows as u32, cols as u32, &gx, &gy).unwrap();
            let got = down(&d, &gy, rows);
            let scale = cpu.iter().map(|v| v.abs()).fold(1e-3f32, f32::max);
            for (i, (g, c)) in got.iter().zip(&cpu).enumerate() {
                assert!(
                    (g - c).abs() <= 1e-4 * scale + 1e-5,
                    "{ty:?} {rows}x{cols} row {i}: gpu {g} cpu {c}"
                );
            }
        }
    }
}

/// `cargo test --features "nvme-cuda native" --lib bench_matvec -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_matvec() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    let shapes: &[(T, usize, usize, &str)] = &[
        (T::Q6K, 12288, 2048, "attn_qkv_gate"),
        (T::Q6K, 2048, 4096, "ssm_out"),
        (T::Q6K, 512, 2048, "expert gate/up"),
        (T::Q6K, 2048, 512, "expert down"),
        (T::Q6K, 248320, 2048, "output head"),
        (T::BF16, 260, 8192, "hc down_inject"),
        (T::BF16, 8192, 256, "hc up"),
        (T::F32, 256, 2048, "router"),
    ];
    for &(ty, rows, cols, name) in shapes {
        let w = rand_weights(ty, rows, cols, 1);
        let gw = d.upload_u8(&w).unwrap();
        let gx = up(&d, &rnd(cols, 2));
        let gy = d.alloc_f32(rows).unwrap();
        for _ in 0..3 {
            d.launch_matvec(&gw, 0, ty, rows as u32, cols as u32, &gx, &gy).unwrap();
        }
        d.synchronize().unwrap();
        let iters = 50;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            d.launch_matvec(&gw, 0, ty, rows as u32, cols as u32, &gx, &gy).unwrap();
        }
        d.synchronize().unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("{name:16} {ty:?} {rows}x{cols}: {us:8.1} us  {:7.1} GB/s", w.len() as f64 / us / 1e3);
    }
}

/// Two-token Q6_K matvecs (MTP verify) at Qwen4 sizes. On the 5080 the larger matrices stay in
/// its 64 MB L2 across iterations, so only the 3090 numbers reflect DRAM bandwidth.
#[test]
#[ignore]
fn bench_matvec_b2() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    for (rows, cols, name) in [(8192usize, 2048usize, "gdn qkv"), (4096, 2048, "gdn z"), (2048, 4096, "ssm_out"),
                               (512, 2048, "attn k"), (2048, 512, "shexp down")] {
        let w = rand_weights(T::Q6K, rows, cols, 1);
        let gw = d.upload_u8(&w).unwrap();
        let gx = up(&d, &rnd(2 * cols, 2));
        let gy = d.alloc_f32(2 * rows).unwrap();
        let run = || d.launch_matvec_rows(&gw, 0, T::Q6K, rows as u32, cols as u32, &gx, cols, &gy, rows, 2).unwrap();
        for _ in 0..20 {
            run();
        }
        d.synchronize().unwrap();
        let iters = 500;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            run();
        }
        d.synchronize().unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("b2 {name:10} {rows}x{cols}: {us:7.1} us {:6.0} GB/s", w.len() as f64 / us / 1e3);
    }
}

/// Host reference of the router (same as qwen4exp_cuda::select_topk_softmax).
fn topk_softmax_ref(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, (v - mx).exp())).collect();
    let s: f32 = p.iter().map(|x| x.1).sum::<f32>().max(1e-12);
    p.iter_mut().for_each(|x| x.1 /= s);
    p.sort_by(|a, b| b.1.total_cmp(&a.1));
    p.truncate(k);
    let st: f32 = p.iter().map(|x| x.1).sum::<f32>().max(6.103_515_6e-5);
    p.iter_mut().for_each(|x| x.1 /= st);
    p
}

#[test]
fn gpu_routed_experts_match_host_dispatch() {
    use crate::backend::nvme_moe::cache::SlotTensorOffsets;
    use crate::backend::nvme_moe::gguf::{GgmlType as T, TensorSliceRef};
    if dev().is_none() {
        return;
    }
    let ord = std::env::var("CMOD_CUDA_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let d = CudaMoeDevice::new(ord, 8, 1 << 18, 512, 512).unwrap();
    let (embd, n_expert, k, layer) = (256usize, 8usize, 3usize, 1usize);
    for (ty, ff, fused) in [
        (T::Q8_0, 64usize, false),
        (T::Q8_0, 64, true),
        (T::Q6K, 256, false),
        (T::Q6K, 256, true),
        // generic kernels (mvq_*_multi, mmgq_*_tc)
        (T::Q4K, 256, false),
        (T::Q4K, 256, true),
        (T::IQ2XXS, 256, true),
        (T::IQ4XS, 256, false),
        (T::Q4_0, 128, true),
    ] {
        let (qk, bs) = ty.block_geometry().unwrap();
        let bytes_of = |rows: usize, cols: usize| rows * cols / qk as usize * bs as usize;
        let tref = |rows: usize, cols: usize| TensorSliceRef {
            shard_idx: 0,
            abs_offset: 0,
            byte_len: bytes_of(rows, cols) as u64,
            cols: cols as u32,
            rows: rows as u32,
            ggml_type: ty,
        };
        let mat = bytes_of(ff, embd);
        let offsets = if fused {
            SlotTensorOffsets::FusedGateUp { gate_up_offset: 0, gate_up: tref(2 * ff, embd), down_offset: 2 * mat, down: tref(embd, ff) }
        } else {
            SlotTensorOffsets::SplitGateUp {
                gate_offset: 0,
                gate: tref(ff, embd),
                up_offset: mat,
                up: tref(ff, embd),
                down_offset: 2 * mat,
                down: tref(embd, ff),
            }
        };
        let mut entries = Vec::new();
        for e in 0..n_expert {
            let mut data = rand_blocks(ty, 2 * ff, embd, 100 + e as u64);
            data.extend(rand_blocks(ty, embd, ff, 200 + e as u64));
            d.write_slot_for_test(e, &data, layer as u16, e as u16).unwrap();
            entries.push((layer, e, e, offsets));
        }
        // 2 and 4 rows (the deduped Q6_K multi kernels): row 1 repeats row 0's experts exactly
        // and row 3 shares part of them, so blocks must merge picks.
        for n_rows in [1usize, 2, 3, 4, 40] {
            let r = d.build_routed(2, n_expert, k, n_rows, &entries).unwrap();
            let x = rnd(embd * n_rows, 5);
            let gx = up(&d, &x);
            // Row 0 includes a tie (0.7 twice): the lower index must win, as on the host.
            let mut logits = vec![0.1f32, 0.7, -0.3, 0.7, 1.2, -1.0, 0.05, 0.4];
            let row0 = logits.clone();
            logits.extend(row0.iter().map(|v| v * 0.5));
            logits.extend(rnd(n_expert, 77));
            logits.extend([1.1f32, -0.2, 0.0, 0.9, -0.5, 0.3, 1.5, -0.8]);
            while logits.len() < n_expert * n_rows {
                logits.extend(rnd(n_expert, 300 + logits.len() as u64));
            }
            logits.truncate(n_expert * n_rows);
            let glog = up(&d, &logits);

            d.router_topk(&r, &glog, n_rows as u32).unwrap();
            let (idx, w) = d.routed_selection(&r).unwrap();
            let wants: Vec<_> = (0..n_rows).map(|t| topk_softmax_ref(&logits[t * n_expert..(t + 1) * n_expert], k)).collect();
            for (t, want) in wants.iter().enumerate() {
                for (j, &(e, p)) in want.iter().enumerate() {
                    assert_eq!(idx[t * k + j] as usize, e, "fused={fused} row {t} pick {j}");
                    assert!((w[t * k + j] - p).abs() < 1e-6, "fused={fused} row {t} weight {j}: {} vs {p}", w[t * k + j]);
                }
            }

            let gpu_out = d.alloc_f32(embd * n_rows).unwrap();
            d.moe_experts_routed(&r, layer, &gx, &gpu_out, embd as u32, true, 0.0, n_rows as u32).unwrap();
            let host_out = d.alloc_f32(embd * n_rows).unwrap();
            for (t, want) in wants.iter().enumerate() {
                let list: Vec<_> = want.iter().map(|&(e, p)| (e, offsets, p)).collect();
                d.moe_experts(&at(&gx, t * embd), &list, &at(&host_out, t * embd), embd as u32, true, 0.0).unwrap();
            }
            // 16+ rows: grouped tensor-core GEMM (f16 inputs; Q6_K from 32 rows: int8 inputs, whose
            // rounding of the heavy-tailed swiglu output feeding `down` sets its tolerance)
            let name = format!("routed {ty:?} fused={fused} rows={n_rows}");
            let (g, h) = (down(&d, &gpu_out, embd * n_rows), down(&d, &host_out, embd * n_rows));
            if n_rows >= 16 {
                let tol = if matches!(ty, T::Q6K | T::Q8_0 | T::Q4K | T::Q5K) && n_rows >= 32 { 8e-2 } else { 1e-2 };
                for t in 0..n_rows {
                    close_rms(&format!("{name} row {t}"), &g[t * embd..(t + 1) * embd], &h[t * embd..(t + 1) * embd], tol);
                }
            } else {
                close(&name, &g, &h, 1e-4);
            }
        }
    }
}

/// Max |a-b| relative to the RMS of `b` (f16-input GEMMs: error scales with the row, not each value).
fn close_rms(name: &str, a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len(), "{name}: length");
    let rms = (b.iter().map(|v| v * v).sum::<f32>() / b.len().max(1) as f32).sqrt().max(1e-6);
    let (mut worst, mut at) = (0.0f32, 0usize);
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let e = (x - y).abs() / rms;
        if e > worst || e.is_nan() {
            worst = e;
            at = i;
        }
    }
    assert!(worst <= tol, "{name}: err/rms {worst:.3e} at {at} (gpu={} cpu={} rms={rms})", a[at], b[at]);
}

/// Wide Q6_K batches (tensor-core GEMM: int8 activations per 32, or f16 with `CMOD_MMQ8=0`) stay
/// close to one matvec per row. The int8 rounding of x sets the tolerance (measured: rms error
/// 0.37% of the output rms, worst value ~3%; f16: 0.03%), see `mma_q6k_noise_stats`;
/// `mmq8_q6k_exact_on_q8_inputs` checks the arithmetic itself.
#[test]
fn matvec_rows_mma_close_to_per_row() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    for (rows, cols) in [(300usize, 512usize), (64, 2048), (2048, 256)] {
        let w = d.upload_u8(&rand_weights(T::Q6K, rows, cols, 9)).unwrap();
        for n in [32usize, 45, 100] {
            let (xs, ys) = (cols + 4, rows + 1);
            let x = up(&d, &rnd(n * xs, 31 + n as u64));
            let yb = d.alloc_f32(n * ys).unwrap();
            let yr = d.alloc_f32(n * ys).unwrap();
            d.launch_matvec_rows(&w, 0, T::Q6K, rows as u32, cols as u32, &x, xs, &yb, ys, n).unwrap();
            for t in 0..n {
                d.launch_matvec(&w, 0, T::Q6K, rows as u32, cols as u32, &at(&x, t * xs), &at(&yr, t * ys)).unwrap();
            }
            let (gb, gr) = (down(&d, &yb, n * ys), down(&d, &yr, n * ys));
            for t in 0..n {
                close_rms(&format!("mma {rows}x{cols} n={n} row {t}"), &gb[t * ys..t * ys + rows], &gr[t * ys..t * ys + rows], 5e-2);
            }
        }
    }
}

/// x that int8 represents exactly (per block of 32: integers up to ±127 with one at 127, times a
/// power of two): the int8 Q6_K GEMM then equals the f32 matvec up to f32 rounding, which checks
/// the weight unpacking, scales and fragment layout exactly.
#[test]
fn mmq8_q6k_exact_on_q8_inputs() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    for (rows, cols) in [(300usize, 512usize), (64, 2048), (130, 4096)] {
        let w = d.upload_u8(&rand_weights(T::Q6K, rows, cols, 21)).unwrap();
        for n in [32usize, 45, 100] {
            let (xs, ys) = (cols + 4, rows + 1);
            let r = rnd(n * xs, 7 + n as u64);
            let mut x = vec![0.0f32; n * xs];
            for t in 0..n {
                for b in 0..cols / 32 {
                    let scale = (2.0f32).powi(-(((t + b) % 9) as i32));
                    for i in 0..32 {
                        let q = if i == (b % 32) { 127.0 } else { (r[t * xs + b * 32 + i] * 127.0).round() };
                        x[t * xs + b * 32 + i] = q * scale;
                    }
                }
            }
            let gx = up(&d, &x);
            let yb = d.alloc_f32(n * ys).unwrap();
            let yr = d.alloc_f32(n * ys).unwrap();
            d.launch_matvec_rows(&w, 0, T::Q6K, rows as u32, cols as u32, &gx, xs, &yb, ys, n).unwrap();
            for t in 0..n {
                d.launch_matvec(&w, 0, T::Q6K, rows as u32, cols as u32, &at(&gx, t * xs), &at(&yr, t * ys)).unwrap();
            }
            let (gb, gr) = (down(&d, &yb, n * ys), down(&d, &yr, n * ys));
            for t in 0..n {
                close_rms(&format!("mmq8 {rows}x{cols} n={n} row {t}"), &gb[t * ys..t * ys + rows], &gr[t * ys..t * ys + rows], 1e-4);
            }
        }
    }
}

/// Small BF16 matrices with long rows (split-K tensor-core GEMM) stay close to one matvec per row.
#[test]
fn matvec_rows_bf16_splitk_close_to_per_row() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    for (rows, cols) in [(256usize, 8192usize), (4, 8192), (32, 2048), (100, 1152), (300, 4096)] {
        let w = d.upload_u8(&rand_weights(T::BF16, rows, cols, 9)).unwrap();
        for n in [32usize, 45, 300] {
            let (xs, ys) = (cols + 4, rows + 1);
            let x = up(&d, &rnd(n * xs, 31 + n as u64));
            let yb = d.alloc_f32(n * ys).unwrap();
            let yr = d.alloc_f32(n * ys).unwrap();
            d.launch_matvec_rows(&w, 0, T::BF16, rows as u32, cols as u32, &x, xs, &yb, ys, n).unwrap();
            for t in 0..n {
                d.launch_matvec(&w, 0, T::BF16, rows as u32, cols as u32, &at(&x, t * xs), &at(&yr, t * ys)).unwrap();
            }
            let (gb, gr) = (down(&d, &yb, n * ys), down(&d, &yr, n * ys));
            for t in 0..n {
                close_rms(&format!("bf16 {rows}x{cols} n={n} row {t}"), &gb[t * ys..t * ys + rows], &gr[t * ys..t * ys + rows], 2e-2);
            }
        }
    }
}

/// F32 prompt batches (tiled FP32 GEMM: router, shared-expert gate) stay close to one matvec per row.
#[test]
fn matvec_rows_f32_gemm_close_to_per_row() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    for (rows, cols) in [(256usize, 2048usize), (1, 2048), (37, 260), (100, 4096)] {
        let w = d.upload_u8(&rand_weights(T::F32, rows, cols, 9)).unwrap();
        for n in [32usize, 45, 300] {
            let (xs, ys) = (cols + 4, rows + 1);
            let x = up(&d, &rnd(n * xs, 31 + n as u64));
            let yb = d.alloc_f32(n * ys).unwrap();
            let yr = d.alloc_f32(n * ys).unwrap();
            d.launch_matvec_rows(&w, 0, T::F32, rows as u32, cols as u32, &x, xs, &yb, ys, n).unwrap();
            for t in 0..n {
                d.launch_matvec(&w, 0, T::F32, rows as u32, cols as u32, &at(&x, t * xs), &at(&yr, t * ys)).unwrap();
            }
            let (gb, gr) = (down(&d, &yb, n * ys), down(&d, &yr, n * ys));
            for t in 0..n {
                close_rms(&format!("f32 {rows}x{cols} n={n} row {t}"), &gb[t * ys..t * ys + rows], &gr[t * ys..t * ys + rows], 1e-4);
            }
        }
    }
}

/// Batched matvec (`launch_matvec_rows`, weights read once per group of rows) equals one
/// `launch_matvec` per row, for strided rows, including counts above `MAX_MV_BATCH`.
#[test]
fn matvec_rows_matches_per_row() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    for (ty, rows, cols) in [(T::Q6K, 300usize, 512usize), (T::Q6K, 1100, 2048), (T::Q4K, 300, 512), (T::Q4K, 1100, 2048), (T::Q4K, 8192, 256), (T::Q4K, 4, 8192), (T::Q4K, 260, 8192), (T::F32, 37, 256), (T::F16, 5, 2048), (T::BF16, 1, 512), (T::Q8_0, 40, 256)] {
        let w = d.upload_u8(&rand_weights(ty, rows, cols, 9)).unwrap();
        for n in [1usize, 2, 3, 8, 11] {
            let (xs, ys) = (cols + 4, rows + 1);
            let x = up(&d, &rnd(n * xs, 31 + n as u64));
            let yb = d.alloc_f32(n * ys).unwrap();
            let yr = d.alloc_f32(n * ys).unwrap();
            d.launch_matvec_rows(&w, 0, ty, rows as u32, cols as u32, &x, xs, &yb, ys, n).unwrap();
            for t in 0..n {
                d.launch_matvec(&w, 0, ty, rows as u32, cols as u32, &at(&x, t * xs), &at(&yr, t * ys)).unwrap();
            }
            let (gb, gr) = (down(&d, &yb, n * ys), down(&d, &yr, n * ys));
            for t in 0..n {
                let (b, r) = (&gb[t * ys..t * ys + rows], &gr[t * ys..t * ys + rows]);
                if ty == T::Q6K || ty == T::Q4K {
                    // v3 batch: same arithmetic per token as the single-token kernel
                    assert_bits(&format!("{ty:?} n={n} row {t}"), b, r);
                } else {
                    close(&format!("{ty:?} n={n} row {t}"), b, r, 1e-4);
                }
            }
        }
    }
}

/// A segmented launch over matrices stored back to back gives exactly the results of one launch
/// per matrix (Q6_K and the dense wide/tall kernels), also when it falls back (gap between them).
#[test]
fn matvec_segs_match_separate() {
    use super::cuda::DevAddr;
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    let cases: [(T, usize, &[usize], usize); 8] = [
        (T::Q6K, 2048, &[300, 17, 64], 0),
        (T::Q4K, 2048, &[1100, 1200], 0),
        (T::Q4K, 8192, &[256, 4], 0),
        (T::Q6K, 512, &[8, 2048], 0),
        (T::BF16, 8192, &[256, 4], 0),
        (T::BF16, 2048, &[32, 32], 0),
        (T::F32, 256, &[5, 7, 9, 11], 0),
        (T::Q6K, 1024, &[40, 24], 3), // 3-row gap: not contiguous, falls back
    ];
    for (ty, cols, rows, gap) in cases {
        let (e, bb) = ty.block_geometry().unwrap();
        let rb = cols / e as usize * bb as usize;
        let total: usize = rows.iter().sum::<usize>() + gap;
        let w = d.upload_u8(&rand_weights(ty, total, cols, 5)).unwrap();
        let x = up(&d, &rnd(cols, 77));
        let ys: Vec<_> = rows.iter().map(|&r| d.alloc_f32(r).unwrap()).collect();
        let mut segs = Vec::new();
        let mut row0 = 0usize;
        for (i, &r) in rows.iter().enumerate() {
            segs.push((row0 * rb, r as u32, ys[i].addr()));
            row0 += r + if i == 0 { gap } else { 0 };
        }
        d.launch_matvec_segs(&w, ty, cols as u32, &segs, &x).unwrap();
        for (i, &(off, r, _)) in segs.iter().enumerate() {
            let yr = d.alloc_f32(r as usize).unwrap();
            d.launch_matvec(&w, off, ty, r, cols as u32, &x, &yr).unwrap();
            let (a, b) = (down(&d, &ys[i], r as usize), down(&d, &yr, r as usize));
            if ty == T::Q6K && r <= 1024 && cols >= 1024 {
                // separate launch used the split kernel (other summation order)
                close(&format!("{ty:?} seg {i}"), &a, &b, 1e-4);
            } else {
                assert_eq!(a, b, "{ty:?} cols {cols} seg {i}");
            }
        }
    }
}

/// The segmented launch for 2-4 token rows gives exactly `launch_matvec_rows` per matrix (Q6_K,
/// dense wide and tall), with each segment's own y row stride; a gap between the matrices
/// declines (false) instead.
#[test]
fn matvec_segs_rows_match_separate() {
    use super::cuda::DevAddr;
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    let cases: [(T, usize, &[usize], usize, bool); 7] = [
        (T::Q6K, 2048, &[8192, 4096], 0, true),
        (T::Q6K, 1024, &[40, 24, 8], 0, true),
        (T::BF16, 8192, &[256, 4], 0, true),
        (T::BF16, 2048, &[32, 32], 0, true),
        (T::BF16, 256, &[512, 64], 0, true), // tall
        (T::F32, 2048, &[256, 1], 0, true),
        (T::Q6K, 1024, &[40, 24], 3, false),
    ];
    for (ty, cols, rows, gap, fused) in cases {
        let (e, bb) = ty.block_geometry().unwrap();
        let rb = cols / e as usize * bb as usize;
        let total: usize = rows.iter().sum::<usize>() + gap;
        let w = d.upload_u8(&rand_weights(ty, total, cols, 9)).unwrap();
        for n in 2..=4usize {
            let xs = cols + 8;
            let x = up(&d, &rnd(n * xs, 31 + n as u64));
            let strides: Vec<usize> = rows.iter().enumerate().map(|(i, &r)| r + 4 * i).collect();
            let ys: Vec<_> = rows.iter().zip(&strides).map(|(_, &st)| d.alloc_f32(n * st).unwrap()).collect();
            let mut segs = Vec::new();
            let mut row0 = 0usize;
            for (i, &r) in rows.iter().enumerate() {
                segs.push((row0 * rb, r as u32, ys[i].addr(), strides[i]));
                row0 += r + if i == 0 { gap } else { 0 };
            }
            let did = d.launch_matvec_segs_rows(&w, ty, cols as u32, &segs, &x, xs, n).unwrap();
            assert_eq!(did, fused, "{ty:?} cols {cols} n {n}");
            if !did {
                continue;
            }
            for (i, &(off, r, _, st)) in segs.iter().enumerate() {
                let yr = d.alloc_f32(n * st).unwrap();
                d.launch_matvec_rows(&w, off, ty, r, cols as u32, &x, xs, &yr, st, n).unwrap();
                let (a, b) = (down(&d, &ys[i], n * st), down(&d, &yr, n * st));
                for t in 0..n {
                    assert_eq!(&a[t * st..t * st + r as usize], &b[t * st..t * st + r as usize], "{ty:?} cols {cols} n {n} seg {i} t {t}");
                }
            }
        }
    }
}

#[test]
fn logits_topk_matches_host_sort() {
    use crate::backend::nvme_moe::cuda::{logits_topk_cand_len, LOGITS_TOPK};
    let Some(d) = dev() else { return };
    for n in [7usize, 1000, 4096, 5000, 248_320] {
        let mut v = rnd(n, n as u64);
        // Non-finite values never win; equal values go to the lower index.
        v[n / 2] = f32::NAN;
        v[n / 3] = f32::INFINITY;
        if n > 100 {
            v[10] = 50.0;
            v[n - 1] = 50.0;
            v[n / 4] = f32::NEG_INFINITY;
        }
        let gv = up(&d, &v);
        let cl = logits_topk_cand_len(n as u32);
        let (cv, ci) = (d.alloc_f32(cl).unwrap(), d.alloc_u32(cl).unwrap());
        let (ov, oi) = (d.alloc_f32(LOGITS_TOPK).unwrap(), d.alloc_u32(LOGITS_TOPK).unwrap());
        d.logits_topk(&gv, n as u32, &cv, &ci, &ov, &oi).unwrap();
        let (mut hv, mut hi) = (vec![0f32; LOGITS_TOPK], vec![0u32; LOGITS_TOPK]);
        d.dtoh_f32(&ov, &mut hv).unwrap();
        d.dtoh_u32(&oi, &mut hi).unwrap();
        let mut want: Vec<(u32, f32)> =
            v.iter().enumerate().filter(|(_, x)| x.is_finite()).map(|(i, &x)| (i as u32, x)).collect();
        want.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let k = LOGITS_TOPK.min(want.len());
        for j in 0..k {
            assert_eq!((hi[j], hv[j]), want[j], "n={n} rank {j}");
        }
        for (j, v) in hv.iter().enumerate().skip(k) {
            assert!(!v.is_finite(), "n={n} rank {j} should be empty");
        }
    }
    // Adversarial multi-row batch: row 0 = all zeros (>512 ties overflow path), row 1 = all NaN,
    // row 2 = 248_320 random with top-5 ties.
    {
        let n = 8192usize;
        let mut v = vec![0.0f32; 3 * n];
        for x in &mut v[n..2 * n] { *x = f32::NAN; }
        let r2 = rnd(n, 777);
        v[2 * n..3 * n].copy_from_slice(&r2);
        v[2 * n + 3] = 99.0;
        v[2 * n + 4099] = 99.0;
        let gv = up(&d, &v);
        let cl = logits_topk_cand_len(n as u32);
        let (cv, ci) = (d.alloc_f32(3 * cl).unwrap(), d.alloc_u32(3 * cl).unwrap());
        let (ov, oi) = (d.alloc_f32(3 * LOGITS_TOPK).unwrap(), d.alloc_u32(3 * LOGITS_TOPK).unwrap());
        d.logits_topk_rows(&gv, n as u32, n as u64, &cv, &ci, cl as u64, &ov, &oi, LOGITS_TOPK as u64, 3).unwrap();
        let (mut hv, mut hi) = (vec![0f32; 3 * LOGITS_TOPK], vec![0u32; 3 * LOGITS_TOPK]);
        d.dtoh_f32(&ov, &mut hv).unwrap();
        d.dtoh_u32(&oi, &mut hi).unwrap();
        for j in 0..LOGITS_TOPK {
            assert_eq!((hi[j], hv[j]), (j as u32, 0.0), "all-zero tie rank {j}");
            assert!(!hv[LOGITS_TOPK + j].is_finite(), "all-NaN rank {j}");
        }
        assert_eq!((hi[2 * LOGITS_TOPK], hv[2 * LOGITS_TOPK]), (3, 99.0));
        assert_eq!((hi[2 * LOGITS_TOPK + 1], hv[2 * LOGITS_TOPK + 1]), (4099, 99.0));
    }
}

/// Cross-GPU ordering: B waits on an event recorded on A after a long queue; once B's own
/// event completes, A's work must be complete too. Needs two GPUs (`--ignored`).
#[test]
#[ignore]
fn cross_gpu_event_wait_orders_work() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let (Ok(a), Ok(b)) = (CudaMoeDevice::new(0, 1, 1 << 16, 512, 512), CudaMoeDevice::new(1, 1, 1 << 16, 512, 512)) else {
        return;
    };
    let (rows, cols) = (4096usize, 4096usize);
    let w = a.upload_u8(&rand_weights(T::F32, rows, cols, 3)).unwrap();
    let x = up(&a, &rnd(cols, 4));
    let y = a.alloc_f32(rows).unwrap();
    let pin = a.alloc_pinned::<f32>(rows).unwrap();
    for _ in 0..20 {
        for _ in 0..200 {
            a.launch_matvec(&w, 0, T::F32, rows as u32, cols as u32, &x, &y).unwrap();
        }
        a.dtoh_pinned_async(&y, &pin, 0, rows).unwrap();
        let ea = a.record_event().unwrap();
        b.wait_event(&ea).unwrap();
        // The engine drops the hop event right after queueing the wait.
        drop(ea);
        let eb = b.record_event().unwrap();
        eb.synchronize().unwrap();
        let probe = a.record_event().unwrap();
        let done = probe.is_complete();
        println!("A done when B's event fired: {done}");
        assert!(done, "B's event fired before A's work it waited for");
        a.synchronize().unwrap();
    }
}

/// The routed MoE path must be bit-for-bit deterministic for identical inputs.
#[test]
fn gpu_routed_experts_deterministic() {
    use crate::backend::nvme_moe::cache::SlotTensorOffsets;
    use crate::backend::nvme_moe::gguf::{GgmlType as T, TensorSliceRef};
    if dev().is_none() {
        return;
    }
    let ord = std::env::var("CMOD_CUDA_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let (embd, ff, n_expert, k, rows) = (2048usize, 512usize, 16usize, 8usize, 29usize);
    let mat = ff * embd / 256 * 210;
    let d = CudaMoeDevice::new(ord, n_expert, 3 * mat, embd, ff).unwrap();
    let tref = |r: usize, c: usize| TensorSliceRef {
        shard_idx: 0,
        abs_offset: 0,
        byte_len: (r * c / 256 * 210) as u64,
        cols: c as u32,
        rows: r as u32,
        ggml_type: T::Q6K,
    };
    let offsets = SlotTensorOffsets::SplitGateUp {
        gate_offset: 0,
        gate: tref(ff, embd),
        up_offset: mat,
        up: tref(ff, embd),
        down_offset: 2 * mat,
        down: tref(embd, ff),
    };
    let mut entries = Vec::new();
    for e in 0..n_expert {
        let mut data = rand_weights(T::Q6K, 2 * ff, embd, 100 + e as u64);
        data.extend(rand_weights(T::Q6K, embd, ff, 200 + e as u64));
        d.write_slot_for_test(e, &data, 0, e as u16).unwrap();
        entries.push((0, e, e, offsets));
    }
    let r = d.build_routed(1, n_expert, k, 32, &entries).unwrap();
    let gx = up(&d, &rnd(embd * rows, 5));
    let glog = up(&d, &rnd(n_expert * rows, 6));
    let out = d.alloc_f32(embd * rows).unwrap();
    let mut first: Option<(Vec<u32>, Vec<f32>, Vec<f32>)> = None;
    for it in 0..200 {
        d.router_topk(&r, &glog, rows as u32).unwrap();
        d.moe_experts_routed(&r, 0, &gx, &out, embd as u32, true, 0.0, rows as u32).unwrap();
        let (idx, w) = d.routed_selection(&r).unwrap();
        let o = down(&d, &out, embd * rows);
        match &first {
            None => first = Some((idx, w, o)),
            Some((i0, w0, o0)) => {
                assert_eq!(&idx, i0, "iter {it}: selection differs");
                let wb = w.iter().zip(w0).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(wb, 0, "iter {it}: weights differ");
                let ob: Vec<usize> = o.iter().zip(o0).enumerate().filter(|(_, (a, b))| a.to_bits() != b.to_bits()).map(|(i, _)| i).collect();
                assert!(ob.is_empty(), "iter {it}: {} outputs differ, first at {:?}", ob.len(), &ob[..ob.len().min(5)]);
            }
        }
    }
}

/// GPU lightning indexer (push/pool, score, top-k) against the host `IndexerState`.
#[test]
fn gpu_indexer_matches_host() {
    use super::qwen4exp_common::{IndexerParams, IndexerState};
    let Some(d) = dev() else { return };
    let ip = IndexerParams { n_head: 4, head_dim: 128, top_k: 64, kpool: 4, n_rot: 64, rope_base: 1e7, eps: 1e-6 };
    let (hd, kp) = (ip.head_dim, ip.kpool);
    let n_tok = 5000usize;
    let w: Vec<f32> = rnd(hd, 77).iter().map(|v| 1.0 + 0.5 * v).collect();
    let wb = d.upload_u8(&bytes(&w)).unwrap();
    let ring = d.alloc_u16(kp * hd).unwrap();
    let pooled = d.alloc_u16(ip.max_blocks(n_tok as u32) * hd).unwrap();
    let scores = d.alloc_f32(ip.max_blocks(n_tok as u32)).unwrap();
    let sel = d.alloc_u32(ip.max_selected()).unwrap();
    let kbuf = d.alloc_f32(hd).unwrap();
    let qbuf = d.alloc_f32(ip.n_head * hd).unwrap();
    let mut host = IndexerState::default();
    let (mut checked, mut mismatched) = (0usize, 0usize);
    let mut want = Vec::new();
    for pos in 0..n_tok as u32 {
        let k = rnd(hd, 1000 + pos as u64);
        d.htod_f32(&k, &kbuf).unwrap();
        d.idx_push(&kbuf, &ring, &pooled, &wb, 0, pos, RopePos::plain((pos + 1).saturating_sub(kp as u32)), kp as u32, hd as u32, ip.n_rot, ip.rope_base, ip.eps).unwrap();
        host.push(&ip, &w, pos, &k).unwrap();
        // Check every 13th selecting position (and the last), across the 1024-block chunk edge.
        if !IndexerState::needs_selection(&ip, pos) || (pos % 13 != 0 && pos + 1 != n_tok as u32) {
            continue;
        }
        let q = rnd(ip.n_head * hd, 50_000 + pos as u64);
        d.htod_f32(&q, &qbuf).unwrap();
        let n_vis = (pos + 1) / kp as u32;
        let n_top = ip.n_top_pools() as u32;
        d.idx_score(&qbuf, &pooled, &scores, n_vis, ip.n_head as u32, hd as u32, 1.0 / (hd as f32).sqrt()).unwrap();
        d.idx_topk(&scores, &sel, n_vis, n_top, kp as u32, pos).unwrap();
        let n_sel = n_top as usize * kp + (pos as usize + 1) % kp;
        let mut got = vec![0u32; n_sel];
        d.dtoh_u32(&at(&sel, 0), &mut got).unwrap();
        host.select(&ip, &q, pos, &mut want).unwrap();
        checked += 1;
        if got != want {
            // Near-equal scores may swap one block across the cut (f32 summation order).
            let diff = got.iter().filter(|c| want.binary_search(c).is_err()).count();
            assert!(diff <= kp, "pos {pos}: {diff} sel berbeda dari host");
            assert!(got.windows(2).all(|w| w[0] < w[1]), "pos {pos}: sel tidak naik");
            mismatched += 1;
        }
    }
    assert!(checked > 300, "hanya {checked} posisi dicek");
    assert!(mismatched * 50 <= checked, "{mismatched}/{checked} posisi berbeda dari host");
    eprintln!("indexer GPU vs host: {checked} posisi, {mismatched} beda tipis");
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn assert_bits(name: &str, a: &[f32], b: &[f32]) {
    let bad: Vec<usize> = a.iter().zip(b).enumerate().filter(|(_, (x, y))| x.to_bits() != y.to_bits()).map(|(i, _)| i).collect();
    assert!(bad.is_empty(), "{name}: {} of {} values differ, first at {:?}", bad.len(), a.len(), &bad[..bad.len().min(5)]);
}

/// hc_combine_rmsnorm_rows = hc_combine_rows then rmsnorm_rows, bit for bit.
#[test]
fn hc_combine_rmsnorm_matches_separate() {
    let Some(d) = dev() else { return };
    let (embd, hc) = (2048usize, 4usize);
    let w = d.upload_u8(&f32_bytes(&rnd(hc * embd, 3))).unwrap();
    for rows in [1usize, 3] {
        let res0 = rnd(rows * hc * embd, 10 + rows as u64);
        let (blk, inj) = (up(&d, &rnd(rows * embd, 11)), up(&d, &rnd(rows * hc, 12)));
        let (ra, rb) = (up(&d, &res0), up(&d, &res0));
        let (ya, yb) = (d.alloc_f32(rows * hc * embd).unwrap(), d.alloc_f32(rows * hc * embd).unwrap());
        d.hc_combine_rmsnorm_rows(&ra, &blk, &inj, embd as u32, hc as u32, &w, 0, &ya, 1e-6, rows as u32).unwrap();
        d.hc_combine_rows(&rb, &blk, &inj, embd as u32, hc as u32, rows as u32).unwrap();
        d.rmsnorm_rows(&rb, &w, 0, &yb, hc as u32, embd as u32, 1e-6, rows as u32).unwrap();
        let n = rows * hc * embd;
        assert_bits(&format!("res rows={rows}"), &down(&d, &ra, n), &down(&d, &rb, n));
        assert_bits(&format!("normed rows={rows}"), &down(&d, &ya, n), &down(&d, &yb, n));
    }
}

/// hc_up_mix_rows = silu_scale_inplace + up matvec + hc_mix_rows, bit for bit.
#[test]
fn hc_up_mix_matches_separate() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    let (embd, hc, lr) = (2048usize, 4usize, 256usize);
    for ty in [T::BF16, T::F16, T::F32] {
        let w = d.upload_u8(&rand_weights(ty, hc * embd, lr, 21)).unwrap();
        for rows in [1usize, 2, 3, 4, 5] {
            let lo0 = rnd(rows * lr, 30 + rows as u64);
            let xn = up(&d, &rnd(rows * hc * embd, 31));
            let (la, lb) = (up(&d, &lo0), up(&d, &lo0));
            let (oa, ob) = (d.alloc_f32(rows * embd).unwrap(), d.alloc_f32(rows * embd).unwrap());
            let gate = d.alloc_f32(rows * hc * embd).unwrap();
            let scale = 1.0 / hc as f32;
            assert!(d.hc_up_mix_rows(&w, 0, ty, lr as u32, &la, scale, &xn, &oa, embd as u32, hc as u32, rows as u32).unwrap());
            d.silu_scale_inplace(&lb, (rows * lr) as u32, scale).unwrap();
            d.launch_matvec_rows(&w, 0, ty, (hc * embd) as u32, lr as u32, &lb, lr, &gate, hc * embd, rows).unwrap();
            d.hc_mix_rows(&xn, &gate, &ob, embd as u32, hc as u32, rows as u32).unwrap();
            assert_bits(&format!("{ty:?} rows={rows}"), &down(&d, &oa, rows * embd), &down(&d, &ob, rows * embd));
            assert_bits(&format!("{ty:?} lo untouched"), &down(&d, &la, rows * lr), &lo0);
        }
    }
}

/// Wide batches: the tensor-core hc_up_mix (BF16 / F16, hc 4) and dense GEMMs stay close to the
/// exact separate kernels.
#[test]
fn hc_up_mix_mma_close() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    let (embd, hc, lr) = (2048usize, 4usize, 256usize);
    for ty in [T::BF16, T::F16] {
        let w = d.upload_u8(&rand_weights(ty, hc * embd, lr, 21)).unwrap();
        for rows in [32usize, 45] {
            let lo0: Vec<f32> = rnd(rows * lr, 30 + rows as u64).iter().map(|v| v * 4.0).collect();
            let xn = up(&d, &rnd(rows * hc * embd, 31));
            let (la, lb) = (up(&d, &lo0), up(&d, &lo0));
            let (oa, ob) = (d.alloc_f32(rows * embd).unwrap(), d.alloc_f32(rows * embd).unwrap());
            let gate = d.alloc_f32(rows * hc * embd).unwrap();
            let scale = 1.0 / hc as f32;
            assert!(d.hc_up_mix_rows(&w, 0, ty, lr as u32, &la, scale, &xn, &oa, embd as u32, hc as u32, rows as u32).unwrap());
            d.silu_scale_inplace(&lb, (rows * lr) as u32, scale).unwrap();
            for t in 0..rows {
                d.launch_matvec_rows(&w, 0, ty, (hc * embd) as u32, lr as u32, &at(&lb, t * lr), lr, &at(&gate, t * hc * embd), hc * embd, 1).unwrap();
            }
            d.hc_mix_rows(&xn, &gate, &ob, embd as u32, hc as u32, rows as u32).unwrap();
            let (ga, gb) = (down(&d, &oa, rows * embd), down(&d, &ob, rows * embd));
            for t in 0..rows {
                close_rms(&format!("hc_up_mix mma {ty:?} rows={rows} t={t}"), &ga[t * embd..(t + 1) * embd], &gb[t * embd..(t + 1) * embd], 1e-2);
            }
        }
    }
    // dense BF16 / F16 GEMM vs one matvec per row
    for (ty, rows, cols) in [(T::BF16, 4096usize, 2048usize), (T::BF16, 600, 256), (T::F16, 4096, 2048), (T::F16, 600, 4096)] {
        let w = d.upload_u8(&rand_weights(ty, rows, cols, 5)).unwrap();
        let n = 40usize;
        let x = up(&d, &rnd(n * cols, 8));
        let (yb, yr) = (d.alloc_f32(n * rows).unwrap(), d.alloc_f32(n * rows).unwrap());
        d.launch_matvec_rows(&w, 0, ty, rows as u32, cols as u32, &x, cols, &yb, rows, n).unwrap();
        for t in 0..n {
            d.launch_matvec(&w, 0, ty, rows as u32, cols as u32, &at(&x, t * cols), &at(&yr, t * rows)).unwrap();
        }
        let (gb, gr) = (down(&d, &yb, n * rows), down(&d, &yr, n * rows));
        for t in 0..n {
            close_rms(&format!("{ty:?} mma {rows}x{cols} t={t}"), &gb[t * rows..(t + 1) * rows], &gr[t * rows..(t + 1) * rows], 1e-2);
        }
    }
}

/// moe_experts_routed_tail = moe_experts_routed + add_sigmoid_scalar_mul_rows + hc_combine_rows.
#[test]
fn routed_tail_matches_separate() {
    use crate::backend::nvme_moe::cache::SlotTensorOffsets;
    use crate::backend::nvme_moe::gguf::{GgmlType as T, TensorSliceRef};
    use super::cuda::DevAddr;
    if dev().is_none() {
        return;
    }
    let ord = std::env::var("CMOD_CUDA_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let (embd, ff, n_expert, k, hc) = (2048usize, 512usize, 16usize, 8usize, 4usize);
    let mat = ff * embd / 256 * 210;
    let d = CudaMoeDevice::new(ord, n_expert, 3 * mat, embd, ff).unwrap();
    let tref = |r: usize, c: usize| TensorSliceRef {
        shard_idx: 0,
        abs_offset: 0,
        byte_len: (r * c / 256 * 210) as u64,
        cols: c as u32,
        rows: r as u32,
        ggml_type: T::Q6K,
    };
    let offsets = SlotTensorOffsets::SplitGateUp {
        gate_offset: 0,
        gate: tref(ff, embd),
        up_offset: mat,
        up: tref(ff, embd),
        down_offset: 2 * mat,
        down: tref(embd, ff),
    };
    let mut entries = Vec::new();
    for e in 0..n_expert {
        let mut data = rand_weights(T::Q6K, 2 * ff, embd, 300 + e as u64);
        data.extend(rand_weights(T::Q6K, embd, ff, 400 + e as u64));
        d.write_slot_for_test(e, &data, 0, e as u16).unwrap();
        entries.push((0, e, e, offsets));
    }
    let r = d.build_routed(1, n_expert, k, 32, &entries).unwrap();
    for (rows, with_shared) in [(1usize, true), (3, true), (2, false)] {
        let gx = up(&d, &rnd(embd * rows, 50 + rows as u64));
        let glog = up(&d, &rnd(n_expert * rows, 51));
        let (sh_down, sh_sc) = (up(&d, &rnd(embd * rows, 52)), up(&d, &rnd(rows, 53)));
        let inj = up(&d, &rnd(rows * hc, 54));
        let res0 = rnd(rows * hc * embd, 55);
        let (ra, rb) = (up(&d, &res0), up(&d, &res0));
        let (oa, ob) = (d.alloc_f32(rows * embd).unwrap(), d.alloc_f32(rows * embd).unwrap());
        d.router_topk(&r, &glog, rows as u32).unwrap();
        let shared: Option<(&dyn DevAddr, &dyn DevAddr)> = with_shared.then_some((&sh_down, &sh_sc));
        d.moe_experts_routed_tail(&r, 0, &gx, embd as u32, rows as u32, shared, None, &oa, &ra, &inj, hc as u32).unwrap();
        d.moe_experts_routed(&r, 0, &gx, &ob, embd as u32, true, 0.0, rows as u32).unwrap();
        if with_shared {
            d.add_sigmoid_scalar_mul_rows(&ob, &sh_down, &sh_sc, embd as u32, rows as u32).unwrap();
        }
        d.hc_combine_rows(&rb, &ob, &inj, embd as u32, hc as u32, rows as u32).unwrap();
        assert_bits(&format!("moe_out rows={rows}"), &down(&d, &oa, rows * embd), &down(&d, &ob, rows * embd));
        assert_bits(&format!("res_hc rows={rows}"), &down(&d, &ra, rows * hc * embd), &down(&d, &rb, rows * hc * embd));
    }
}

/// Few-row Q6_K experts with the shared expert in the same launches (ShexpFused) = routed tail
/// plus the shared expert's own matvecs and swiglu, bit for bit (2, 3 and 4 rows).
#[test]
fn routed_tail_shexp_fused_matches_separate() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    shexp_fused_case(T::Q6K, T::Q6K, &[2, 3, 4]);
}

/// The same for Q4_K experts (1..4 rows), also with Q6_K down projections (Q4_K_M layers).
#[test]
fn routed_tail_shexp_fused_q4k_matches_separate() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    shexp_fused_case(T::Q4K, T::Q4K, &[1, 2, 3, 4]);
    shexp_fused_case(T::Q4K, T::Q6K, &[1, 2, 4]);
}

fn shexp_fused_case(gt: crate::backend::nvme_moe::gguf::GgmlType, dt: crate::backend::nvme_moe::gguf::GgmlType, rows_list: &[usize]) {
    use crate::backend::nvme_moe::cache::SlotTensorOffsets;
    use crate::backend::nvme_moe::cuda::{DevAddr, ShexpFused};
    use crate::backend::nvme_moe::gguf::TensorSliceRef;
    if dev().is_none() {
        return;
    }
    let bb = |t: crate::backend::nvme_moe::gguf::GgmlType| t.block_geometry().unwrap().1 as usize;
    // Q6_K: the separate matvecs use the same kernels' arithmetic. Q4_K: they may take the split
    // (block per row) kernels, another summation order.
    let exact = gt == crate::backend::nvme_moe::gguf::GgmlType::Q6K;
    let chk = |name: &str, a: &[f32], b: &[f32]| if exact { assert_bits(name, a, b) } else { close_rms(name, a, b, 1e-5) };
    let ord = std::env::var("CMOD_CUDA_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let (embd, ff, n_expert, k, hc) = (2048usize, 512usize, 16usize, 8usize, 4usize);
    let mat = ff * embd / 256 * bb(gt);
    let dmat = ff * embd / 256 * bb(dt);
    let d = CudaMoeDevice::new(ord, n_expert, 2 * mat + dmat, embd, ff).unwrap();
    let tref = |r: usize, c: usize, t: crate::backend::nvme_moe::gguf::GgmlType| TensorSliceRef {
        shard_idx: 0,
        abs_offset: 0,
        byte_len: (r * c / 256 * bb(t)) as u64,
        cols: c as u32,
        rows: r as u32,
        ggml_type: t,
    };
    let offsets = SlotTensorOffsets::SplitGateUp {
        gate_offset: 0,
        gate: tref(ff, embd, gt),
        up_offset: mat,
        up: tref(ff, embd, gt),
        down_offset: 2 * mat,
        down: tref(embd, ff, dt),
    };
    let mut entries = Vec::new();
    for e in 0..n_expert {
        let mut data = rand_weights(gt, 2 * ff, embd, 600 + e as u64);
        data.extend(rand_weights(dt, embd, ff, 700 + e as u64));
        d.write_slot_for_test(e, &data, 0, e as u16).unwrap();
        entries.push((0, e, e, offsets));
    }
    // Shared expert at odd-block offsets of a resident buffer (gate, up, down).
    let pad = bb(gt) * 3;
    let mut sw = vec![0u8; pad];
    sw.extend(rand_weights(gt, ff, embd, 801));
    sw.extend(rand_weights(gt, ff, embd, 802));
    sw.extend(rand_weights(dt, embd, ff, 803));
    let w = d.upload_u8(&sw).unwrap();
    let (go, uo, dof) = (pad, pad + mat, pad + 2 * mat);
    let r = d.build_routed(1, n_expert, k, 32, &entries).unwrap();
    for &rows in rows_list {
        let gx = up(&d, &rnd(embd * rows, 90 + rows as u64));
        let glog = up(&d, &rnd(n_expert * rows, 91 + rows as u64));
        let sh_sc = up(&d, &rnd(rows, 93));
        let inj = up(&d, &rnd(rows * hc, 94));
        let res0 = rnd(rows * hc * embd, 95);
        let (ra, rb) = (up(&d, &res0), up(&d, &res0));
        let (oa, ob) = (d.alloc_f32(rows * embd).unwrap(), d.alloc_f32(rows * embd).unwrap());
        let (mid_a, down_a) = (d.alloc_f32(rows * ff).unwrap(), d.alloc_f32(rows * embd).unwrap());
        let (g_b, u_b, mid_b, down_b) = (
            d.alloc_f32(rows * ff).unwrap(),
            d.alloc_f32(rows * ff).unwrap(),
            d.alloc_f32(rows * ff).unwrap(),
            d.alloc_f32(rows * embd).unwrap(),
        );
        d.router_topk(&r, &glog, rows as u32).unwrap();
        let q = |t, off: usize, r_: usize, c: usize| (t, r_ as u32, c as u32, off);
        assert!(d.routed_can_fuse_shexp(&r, 0, &gx, embd as u32, rows as u32, [q(gt, go, ff, embd), q(gt, uo, ff, embd), q(dt, dof, embd, ff)]));
        let sh = ShexpFused {
            w: w.addr(),
            gate_off: go as u64,
            up_off: uo as u64,
            down_off: dof as u64,
            mid: mid_a.addr(),
            down_out: down_a.addr(),
        };
        let sa: Option<(&dyn DevAddr, &dyn DevAddr)> = Some((&down_a, &sh_sc));
        d.moe_experts_routed_tail(&r, 0, &gx, embd as u32, rows as u32, sa, Some(&sh), &oa, &ra, &inj, hc as u32).unwrap();
        d.launch_matvec_rows(&w, go, gt, ff as u32, embd as u32, &gx, embd, &g_b, ff, rows).unwrap();
        d.launch_matvec_rows(&w, uo, gt, ff as u32, embd as u32, &gx, embd, &u_b, ff, rows).unwrap();
        d.swiglu_separate(&g_b, &u_b, &mid_b, (rows * ff) as u32, 0.0).unwrap();
        d.launch_matvec_rows(&w, dof, dt, embd as u32, ff as u32, &mid_b, ff, &down_b, embd, rows).unwrap();
        let sb: Option<(&dyn DevAddr, &dyn DevAddr)> = Some((&down_b, &sh_sc));
        d.moe_experts_routed_tail(&r, 0, &gx, embd as u32, rows as u32, sb, None, &ob, &rb, &inj, hc as u32).unwrap();
        chk(&format!("{gt:?}/{dt:?} sh mid rows={rows}"), &down(&d, &mid_a, rows * ff), &down(&d, &mid_b, rows * ff));
        chk(&format!("{gt:?}/{dt:?} sh down rows={rows}"), &down(&d, &down_a, rows * embd), &down(&d, &down_b, rows * embd));
        chk(&format!("moe_out rows={rows}"), &down(&d, &oa, rows * embd), &down(&d, &ob, rows * embd));
        chk(&format!("res_hc rows={rows}"), &down(&d, &ra, rows * hc * embd), &down(&d, &rb, rows * hc * embd));
    }
}

/// The fused few-row expert path gives the same results when captured into a CUDA graph and
/// replayed (graph exec updated with new inputs) as when launched directly.
#[test]
fn routed_tail_shexp_fused_graph_matches_direct() {
    use crate::backend::nvme_moe::cache::SlotTensorOffsets;
    use crate::backend::nvme_moe::cuda::{DevAddr, ShexpFused};
    use crate::backend::nvme_moe::gguf::{GgmlType as T, TensorSliceRef};
    if dev().is_none() {
        return;
    }
    let ord = std::env::var("CMOD_CUDA_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let (embd, ff, n_expert, k, hc, rows) = (2048usize, 512usize, 16usize, 8usize, 4usize, 2usize);
    let mat = ff * embd / 256 * 210;
    let d = CudaMoeDevice::new(ord, n_expert, 3 * mat, embd, ff).unwrap();
    let tref = |r: usize, c: usize| TensorSliceRef {
        shard_idx: 0,
        abs_offset: 0,
        byte_len: (r * c / 256 * 210) as u64,
        cols: c as u32,
        rows: r as u32,
        ggml_type: T::Q6K,
    };
    let offsets = SlotTensorOffsets::SplitGateUp {
        gate_offset: 0,
        gate: tref(ff, embd),
        up_offset: mat,
        up: tref(ff, embd),
        down_offset: 2 * mat,
        down: tref(embd, ff),
    };
    let mut entries = Vec::new();
    for e in 0..n_expert {
        let mut data = rand_weights(T::Q6K, 2 * ff, embd, 600 + e as u64);
        data.extend(rand_weights(T::Q6K, embd, ff, 700 + e as u64));
        d.write_slot_for_test(e, &data, 0, e as u16).unwrap();
        entries.push((0, e, e, offsets));
    }
    let mut sw = rand_weights(T::Q6K, 2 * ff, embd, 801);
    sw.extend(rand_weights(T::Q6K, embd, ff, 803));
    let w = d.upload_u8(&sw).unwrap();
    let r = d.build_routed(1, n_expert, k, 32, &entries).unwrap();
    let gx = d.alloc_f32(embd * rows).unwrap();
    let glog = d.alloc_f32(n_expert * rows).unwrap();
    let sh_sc = up(&d, &rnd(rows, 93));
    let inj = up(&d, &rnd(rows * hc, 94));
    let res = d.alloc_f32(rows * hc * embd).unwrap();
    let out = d.alloc_f32(rows * embd).unwrap();
    let (mid, sdown) = (d.alloc_f32(rows * ff).unwrap(), d.alloc_f32(rows * embd).unwrap());
    let sh = ShexpFused { w: w.addr(), gate_off: 0, up_off: mat as u64, down_off: 2 * mat as u64, mid: mid.addr(), down_out: sdown.addr() };
    let step = |graph: bool| {
        if graph {
            d.capture_begin().unwrap();
        }
        d.router_topk(&r, &glog, rows as u32).unwrap();
        let sa: Option<(&dyn DevAddr, &dyn DevAddr)> = Some((&sdown, &sh_sc));
        d.moe_experts_routed_tail(&r, 0, &gx, embd as u32, rows as u32, sa, Some(&sh), &out, &res, &inj, hc as u32).unwrap();
        if graph {
            d.capture_end_launch(0xD0D0).unwrap();
        }
    };
    for it in 0..4u64 {
        let (x, lg, r0) = (rnd(embd * rows, 900 + it), rnd(n_expert * rows, 950 + it), rnd(rows * hc * embd, 990 + it));
        let mut got = Vec::new();
        for graph in [false, true] {
            d.htod_f32(&x, &gx).unwrap();
            d.htod_f32(&lg, &glog).unwrap();
            d.htod_f32(&r0, &res).unwrap();
            step(graph);
            got.push((down(&d, &out, rows * embd), down(&d, &res, rows * hc * embd), down(&d, &mid, rows * ff)));
        }
        assert_bits(&format!("mid it {it}"), &got[1].2, &got[0].2);
        assert_bits(&format!("moe_out it {it}"), &got[1].0, &got[0].0);
        assert_bits(&format!("res_hc it {it}"), &got[1].1, &got[0].1);
    }
}

/// gdn_prep_conv_l2 = gdn_beta_gate_prep + depthwise_conv1d_step(SiLU) + Q/K gdn_l2_norm, bit for bit,
/// including the conv state update, over several steps.
#[test]
fn gdn_prep_conv_l2_matches_separate() {
    let Some(d) = dev() else { return };
    let (n_group, hd, n_v, kern, dt) = (16usize, 128usize, 32usize, 4usize, 32usize);
    let qkv_ch = 2 * n_group * hd + n_v * hd;
    let hist = kern - 1;
    let mut wbytes = f32_bytes(&rnd(qkv_ch * kern, 61));
    let dt_off = wbytes.len() as u64;
    wbytes.extend(f32_bytes(&rnd(dt, 62)));
    let a_off = wbytes.len() as u64;
    wbytes.extend(f32_bytes(&rnd(dt, 63)));
    let w = d.upload_u8(&wbytes).unwrap();
    let st0 = rnd(qkv_ch * hist, 64);
    let (sa, sb) = (up(&d, &st0), up(&d, &st0));
    let (oa, ob) = (d.alloc_f32(qkv_ch).unwrap(), d.alloc_f32(qkv_ch).unwrap());
    for step in 0..3u64 {
        let x = up(&d, &rnd(qkv_ch, 70 + step));
        let (b0, a0) = (rnd(dt, 80 + step), rnd(dt, 90 + step));
        let (ba, aa, bb, ab) = (up(&d, &b0), up(&d, &a0), up(&d, &b0), up(&d, &a0));
        let ok = d.gdn_prep_conv_l2(&x, &sa, &sa, &w, 0, &oa, qkv_ch as u32, kern as u32, hist as u32, n_group as u32,
            hd as u32, 1e-6, &ba, &aa, dt_off, a_off, dt as u32).unwrap();
        assert!(ok);
        d.gdn_beta_gate_prep(&bb, &ab, &w, dt_off, a_off, dt as u32).unwrap();
        d.depthwise_conv1d_step(&x, &sb, &sb, &w, 0, &ob, qkv_ch as u32, kern as u32, 1, hist as u32, true).unwrap();
        d.gdn_l2_norm(&ob, 0, n_group as u32, hd as u32, 1e-6).unwrap();
        d.gdn_l2_norm(&ob, (n_group * hd) as u32, n_group as u32, hd as u32, 1e-6).unwrap();
        assert_bits(&format!("out step {step}"), &down(&d, &oa, qkv_ch), &down(&d, &ob, qkv_ch));
        assert_bits(&format!("state step {step}"), &down(&d, &sa, qkv_ch * hist), &down(&d, &sb, qkv_ch * hist));
        assert_bits(&format!("beta step {step}"), &down(&d, &ba, dt), &down(&d, &bb, dt));
        assert_bits(&format!("alpha step {step}"), &down(&d, &aa, dt), &down(&d, &ab, dt));
    }
}

/// router_topk (register path for n <= 256, shared-memory path above) picks what the host
/// reference picks, lower index first on ties.
#[test]
fn router_topk_matches_reference_all_sizes() {
    if dev().is_none() {
        return;
    }
    let ord = std::env::var("CMOD_CUDA_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    for (n_expert, k, rows) in [(256usize, 8usize, 3usize), (100, 8, 2), (7, 4, 1), (300, 8, 2), (256, 32, 1)] {
        let d = CudaMoeDevice::new(ord, 8, 1 << 16, 512, 512).unwrap();
        let r = d.build_routed(1, n_expert, k, rows, &[]).unwrap();
        let mut logits = rnd(n_expert * rows, n_expert as u64);
        logits[3] = 2.5;
        logits[n_expert - 2] = 2.5; // tie: the lower index wins
        let gl = up(&d, &logits);
        d.router_topk(&r, &gl, rows as u32).unwrap();
        let (idx, w) = d.routed_selection(&r).unwrap();
        for t in 0..rows {
            let want = topk_softmax_ref(&logits[t * n_expert..(t + 1) * n_expert], k);
            for (j, &(e, p)) in want.iter().enumerate() {
                assert_eq!(idx[t * k + j] as usize, e, "n={n_expert} row {t} pick {j}");
                assert!((w[t * k + j] - p).abs() < 1e-6, "n={n_expert} row {t} weight {j}");
            }
        }
    }
}

/// A captured sequence replays like direct launches, also after its parameters change (the
/// stored graph is updated) and when the set of kernels changes (re-instantiated).
#[test]
fn graph_capture_replays_like_direct_launches() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    let (rows, cols) = (300usize, 512usize);
    let w = d.upload_u8(&rand_weights(T::Q6K, rows, cols, 7)).unwrap();
    for (it, extra) in [(0u64, false), (1, false), (2, true), (3, false)] {
        let x = up(&d, &rnd(cols, 100 + it));
        let (ya, yb) = (d.alloc_f32(rows).unwrap(), d.alloc_f32(rows).unwrap());
        let queue = |y: &CudaSlice<f32>| {
            d.launch_matvec(&w, 0, T::Q6K, rows as u32, cols as u32, &x, y).unwrap();
            d.silu_scale_inplace(y, rows as u32, 0.5).unwrap();
            if extra {
                d.silu_scale_inplace(y, rows as u32, 2.0).unwrap();
            }
        };
        d.capture_begin().unwrap();
        queue(&ya);
        d.capture_end_launch(42).unwrap();
        queue(&yb);
        assert_bits(&format!("iteration {it}"), &down(&d, &ya, rows), &down(&d, &yb, rows));
    }
}

/// MTP verification keeps every intermediate recurrent state: a row reads state copy i and writes
/// copy i+1. That must give exactly the in-place results and leave the copy it read untouched.
#[test]
fn recurrent_state_copies_match_in_place() {
    let Some(d) = dev() else { return };
    let nc = 3usize;
    // GDN recurrent step
    let (nk, nv, hd) = (2usize, 4usize, 64usize);
    let qkv_len = nk * hd * 2 + nv * hd;
    let se = nv * hd * hd;
    let s0 = rnd(se, 101);
    let inplace = up(&d, &s0);
    let mut copies0 = s0.clone();
    copies0.resize(se * nc, 0.0);
    let copies = up(&d, &copies0);
    let beta = up(&d, &rnd(nv, 102).iter().map(|v| (v + 1.0) / 2.0).collect::<Vec<_>>());
    let gate = up(&d, &rnd(nv, 103).iter().map(|v| -0.5 * (v + 1.0)).collect::<Vec<_>>());
    let (oa, ob) = (d.alloc_f32(nv * hd).unwrap(), d.alloc_f32(nv * hd).unwrap());
    for step in 0..5usize {
        let qkv = up(&d, &rnd(qkv_len, 110 + step as u64));
        let before = down(&d, &copies, se * nc);
        let (i, o) = (step % nc, (step + 1) % nc);
        d.gdn_recurrent_step(&qkv, &beta, &gate, &inplace, &inplace, &oa, nk as u32, nv as u32, hd as u32).unwrap();
        d.gdn_recurrent_step(&qkv, &beta, &gate, &at(&copies, i * se), &at(&copies, o * se), &ob, nk as u32, nv as u32,
            hd as u32).unwrap();
        let after = down(&d, &copies, se * nc);
        assert_bits(&format!("gdn out {step}"), &down(&d, &oa, nv * hd), &down(&d, &ob, nv * hd));
        assert_bits(&format!("gdn state {step}"), &down(&d, &inplace, se), &after[o * se..(o + 1) * se]);
        assert_bits(&format!("gdn read copy kept {step}"), &before[i * se..(i + 1) * se], &after[i * se..(i + 1) * se]);
    }
    // depthwise conv (PLE style, dilation 3) and the fused GDN prep conv
    let (channels, kern, dil) = (130usize, 4usize, 3usize);
    let hist = (kern - 1) * dil;
    let w = d.upload_u8(&bytes(&rnd(channels * kern, 120))).unwrap();
    let cs = channels * hist;
    let inplace = up(&d, &rnd(cs, 121));
    let mut c0 = down(&d, &inplace, cs);
    c0.resize(cs * nc, 0.0);
    let copies = up(&d, &c0);
    for step in 0..5usize {
        let x = up(&d, &rnd(channels, 130 + step as u64));
        let (i, o) = (step % nc, (step + 1) % nc);
        d.depthwise_conv1d_step(&x, &inplace, &inplace, &w, 0, &oa, channels as u32, kern as u32, dil as u32, hist as u32,
            true).unwrap();
        d.depthwise_conv1d_step(&x, &at(&copies, i * cs), &at(&copies, o * cs), &w, 0, &ob, channels as u32, kern as u32,
            dil as u32, hist as u32, true).unwrap();
        assert_bits(&format!("conv out {step}"), &down(&d, &oa, channels), &down(&d, &ob, channels));
        let after = down(&d, &copies, cs * nc);
        assert_bits(&format!("conv state {step}"), &down(&d, &inplace, cs), &after[o * cs..(o + 1) * cs]);
    }
    let (n_group, hd, n_v, kern, dt) = (4usize, 64usize, 8usize, 4usize, 8usize);
    let qkv_ch = 2 * n_group * hd + n_v * hd;
    let hist = kern - 1;
    let mut wbytes = f32_bytes(&rnd(qkv_ch * kern, 140));
    let dt_off = wbytes.len() as u64;
    wbytes.extend(f32_bytes(&rnd(dt, 141)));
    let a_off = wbytes.len() as u64;
    wbytes.extend(f32_bytes(&rnd(dt, 142)));
    let w = d.upload_u8(&wbytes).unwrap();
    let cs = qkv_ch * hist;
    let inplace = up(&d, &rnd(cs, 143));
    let mut c0 = down(&d, &inplace, cs);
    c0.resize(cs * nc, 0.0);
    let copies = up(&d, &c0);
    let (oa, ob) = (d.alloc_f32(qkv_ch).unwrap(), d.alloc_f32(qkv_ch).unwrap());
    for step in 0..5usize {
        let x = up(&d, &rnd(qkv_ch, 150 + step as u64));
        let (b0, a0) = (rnd(dt, 160 + step as u64), rnd(dt, 170 + step as u64));
        let (ba, aa, bb, ab) = (up(&d, &b0), up(&d, &a0), up(&d, &b0), up(&d, &a0));
        let (i, o) = (step % nc, (step + 1) % nc);
        assert!(d.gdn_prep_conv_l2(&x, &inplace, &inplace, &w, 0, &oa, qkv_ch as u32, kern as u32, hist as u32,
            n_group as u32, hd as u32, 1e-6, &ba, &aa, dt_off, a_off, dt as u32).unwrap());
        assert!(d.gdn_prep_conv_l2(&x, &at(&copies, i * cs), &at(&copies, o * cs), &w, 0, &ob, qkv_ch as u32, kern as u32,
            hist as u32, n_group as u32, hd as u32, 1e-6, &bb, &ab, dt_off, a_off, dt as u32).unwrap());
        assert_bits(&format!("prep out {step}"), &down(&d, &oa, qkv_ch), &down(&d, &ob, qkv_ch));
        let after = down(&d, &copies, cs * nc);
        assert_bits(&format!("prep state {step}"), &down(&d, &inplace, cs), &after[o * cs..(o + 1) * cs]);
    }
}

/// mtp_concat_rows: out[t][s] = [e[t] ; h[t][s]].
#[test]
fn mtp_concat_rows_layout() {
    let Some(d) = dev() else { return };
    let (embd, hc, rows) = (96usize, 4usize, 3usize);
    let e = rnd(rows * embd, 180);
    let h = rnd(rows * hc * embd, 181);
    let out = d.alloc_f32(rows * hc * 2 * embd).unwrap();
    d.mtp_concat_rows(&up(&d, &e), &up(&d, &h), &out, embd as u32, hc as u32, rows as u32).unwrap();
    let mut cpu = Vec::new();
    for t in 0..rows {
        for s in 0..hc {
            cpu.extend_from_slice(&e[t * embd..(t + 1) * embd]);
            cpu.extend_from_slice(&h[(t * hc + s) * embd..(t * hc + s + 1) * embd]);
        }
    }
    assert_bits("concat", &down(&d, &out, rows * hc * 2 * embd), &cpu);
}

/// Timing of the routed Q6_K experts at Qwen4 sizes for a 2-row MTP verify step whose rows share
/// half their experts (deduped Q6_K multi kernel).
#[test]
#[ignore]
fn bench_routed_q6k_shared_rows() {
    use crate::backend::nvme_moe::cache::SlotTensorOffsets;
    use crate::backend::nvme_moe::gguf::{GgmlType as T, TensorSliceRef};
    if dev().is_none() {
        return;
    }
    let ord = std::env::var("CMOD_CUDA_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let (embd, ff, n_expert, k, n_rows) = (2048usize, 512usize, 16usize, 8usize, 2usize);
    let mat = ff * embd / 256 * 210;
    let d = CudaMoeDevice::new(ord, n_expert, 3 * mat, 512, 512).unwrap();
    let tref = |rows: usize, cols: usize| TensorSliceRef {
        shard_idx: 0,
        abs_offset: 0,
        byte_len: (rows * cols / 256 * 210) as u64,
        cols: cols as u32,
        rows: rows as u32,
        ggml_type: T::Q6K,
    };
    let offsets = SlotTensorOffsets::FusedGateUp { gate_up_offset: 0, gate_up: tref(2 * ff, embd), down_offset: 2 * mat, down: tref(embd, ff) };
    let mut entries = Vec::new();
    for e in 0..n_expert {
        let mut data = rand_weights(T::Q6K, 2 * ff, embd, 100 + e as u64);
        data.extend(rand_weights(T::Q6K, embd, ff, 200 + e as u64));
        d.write_slot_for_test(e, &data, 1, e as u16).unwrap();
        entries.push((1usize, e, e, offsets));
    }
    let r = d.build_routed(2, n_expert, k, n_rows, &entries).unwrap();
    let gx = up(&d, &rnd(embd * n_rows, 5));
    // Row 0 picks experts 0..8, row 1 picks 4..12: 4 of 8 shared.
    let mut logits = vec![-5.0f32; n_expert * n_rows];
    (0..8).for_each(|e| logits[e] = 1.0 + e as f32 * 0.01);
    (4..12).for_each(|e| logits[n_expert + e] = 1.0 + e as f32 * 0.01);
    let glog = up(&d, &logits);
    d.router_topk(&r, &glog, n_rows as u32).unwrap();
    let out = d.alloc_f32(embd * n_rows).unwrap();
    let run = || d.moe_experts_routed(&r, 1, &gx, &out, embd as u32, true, 0.0, n_rows as u32).unwrap();
    for _ in 0..20 {
        run();
    }
    d.synchronize().unwrap();
    let iters = 500;
    let t = std::time::Instant::now();
    for _ in 0..iters {
        run();
    }
    d.synchronize().unwrap();
    let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!("routed q6k 2 rows (4 shared): {us:.1} us");
}

/// Few-row fused expert path at Qwen4 sizes (split Q6_K gate/up/down, 2 rows with 12 distinct
/// experts, shared expert along): the time of one moe_experts_routed_tail. On the 5080 the
/// expert weights stay in its 64 MB L2 across iterations: compare kernels on the 3090.
#[test]
#[ignore]
fn bench_routed_dd_split() {
    use crate::backend::nvme_moe::cache::SlotTensorOffsets;
    use crate::backend::nvme_moe::cuda::{DevAddr, ShexpFused};
    use crate::backend::nvme_moe::gguf::{GgmlType as T, TensorSliceRef};
    if dev().is_none() {
        return;
    }
    let ord = std::env::var("CMOD_CUDA_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let (embd, ff, n_expert, k, n_rows, hc) = (2048usize, 512usize, 16usize, 8usize, 2usize, 4usize);
    let mat = ff * embd / 256 * 210;
    let d = CudaMoeDevice::new(ord, n_expert, 3 * mat, embd, ff).unwrap();
    let tref = |r: usize, c: usize| TensorSliceRef {
        shard_idx: 0,
        abs_offset: 0,
        byte_len: (r * c / 256 * 210) as u64,
        cols: c as u32,
        rows: r as u32,
        ggml_type: T::Q6K,
    };
    let offsets = SlotTensorOffsets::SplitGateUp {
        gate_offset: 0,
        gate: tref(ff, embd),
        up_offset: mat,
        up: tref(ff, embd),
        down_offset: 2 * mat,
        down: tref(embd, ff),
    };
    let mut entries = Vec::new();
    for e in 0..n_expert {
        let mut data = rand_weights(T::Q6K, 2 * ff, embd, 100 + e as u64);
        data.extend(rand_weights(T::Q6K, embd, ff, 200 + e as u64));
        d.write_slot_for_test(e, &data, 0, e as u16).unwrap();
        entries.push((0usize, e, e, offsets));
    }
    let mut sw = rand_weights(T::Q6K, 2 * ff, embd, 801);
    sw.extend(rand_weights(T::Q6K, embd, ff, 803));
    let w = d.upload_u8(&sw).unwrap();
    let r = d.build_routed(1, n_expert, k, n_rows, &entries).unwrap();
    let gx = up(&d, &rnd(embd * n_rows, 5));
    let mut logits = vec![-5.0f32; n_expert * n_rows];
    (0..8).for_each(|e| logits[e] = 1.0 + e as f32 * 0.01);
    (4..12).for_each(|e| logits[n_expert + e] = 1.0 + e as f32 * 0.01);
    let glog = up(&d, &logits);
    d.router_topk(&r, &glog, n_rows as u32).unwrap();
    let (mid, sdown, ssc) = (d.alloc_f32(n_rows * ff).unwrap(), d.alloc_f32(n_rows * embd).unwrap(), up(&d, &rnd(n_rows, 7)));
    let (out, res, inj) = (d.alloc_f32(n_rows * embd).unwrap(), up(&d, &rnd(n_rows * hc * embd, 8)), up(&d, &rnd(n_rows * hc, 9)));
    let sh = ShexpFused { w: w.addr(), gate_off: 0, up_off: mat as u64, down_off: 2 * mat as u64, mid: mid.addr(), down_out: sdown.addr() };
    let run = || {
        let sa: Option<(&dyn DevAddr, &dyn DevAddr)> = Some((&sdown, &ssc));
        d.moe_experts_routed_tail(&r, 0, &gx, embd as u32, n_rows as u32, sa, Some(&sh), &out, &res, &inj, hc as u32).unwrap()
    };
    for _ in 0..50 {
        run();
    }
    d.synchronize().unwrap();
    let iters = 2000;
    let t = std::time::Instant::now();
    for _ in 0..iters {
        run();
    }
    d.synchronize().unwrap();
    let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let mb = 13.0 * 3.0 * mat as f64 / 1e6;
    println!("dd split 2 rows (12 experts + shared): {us:.1} us, {:.0} GB/s weights", mb * 1e3 / us);
}

// ---------------------------------------------------------------------------
// Generic GGML types (cuda_quant.cuh): every type the Qwen4 GGUF variants use
// ---------------------------------------------------------------------------

/// Types with generic kernels (`GEN_QUANT` in cuda.rs).
fn gen_types() -> Vec<crate::backend::nvme_moe::gguf::GgmlType> {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    vec![
        T::Q4_0, T::Q4_1, T::Q5_0, T::Q5_1, T::Q8_0, T::MXFP4, T::Q2K, T::Q3K, T::Q4K, T::Q5K, T::Q6K,
        T::IQ2XXS, T::IQ2XS, T::IQ2S, T::IQ3XXS, T::IQ3S, T::IQ1S, T::IQ1M, T::IQ4NL, T::IQ4XS,
    ]
}

/// Random blocks of any quantised type, with sane scales (finite f16, small e8m0 exponents) so the
/// values stay in the f16 range.
fn rand_blocks(ty: crate::backend::nvme_moe::gguf::GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let (qk, bs) = ty.block_geometry().unwrap();
    let (qk, bs) = (qk as usize, bs as usize);
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out: Vec<u8> = (0..rows * cols / qk * bs)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 24) as u8
        })
        .collect();
    let f16_fields: &[usize] = match ty {
        T::Q4_1 | T::Q5_1 | T::Q4K | T::Q5K => &[0, 2],
        T::Q2K => &[80, 82],
        T::Q3K => &[108],
        T::Q6K => &[208],
        T::MXFP4 | T::IQ1M => &[],
        _ => &[0],
    };
    for (bi, blk) in out.chunks_exact_mut(bs).enumerate() {
        for (k, &o) in f16_fields.iter().enumerate() {
            let v = 0.002 + 0.001 * ((bi + k) % 7) as f32;
            blk[o..o + 2].copy_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        match ty {
            T::MXFP4 => blk[0] = 118 + (bi % 8) as u8,
            T::IQ1M => {
                // the f16 super-block scale is the top nibble of the 4 u16 scale words
                let su = f16::from_f32(0.003 + 0.001 * (bi % 5) as f32).to_bits();
                for w in 0..4 {
                    let o = 48 + 2 * w;
                    let cur = u16::from_le_bytes([blk[o], blk[o + 1]]);
                    let v = (cur & 0x0fff) | (((su >> (4 * w)) & 0xf) << 12);
                    blk[o..o + 2].copy_from_slice(&v.to_le_bytes());
                }
            }
            _ => {}
        }
    }
    out
}

fn host_dequant(ty: crate::backend::nvme_moe::gguf::GgmlType, w: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    crate::backend::nvme_moe::quant::ggml_dequant(ty, w, &mut out).unwrap();
    out
}

/// deq8<QT> on the GPU gives ggml's own to_float values (up to fma contraction).
#[test]
fn generic_dequant_matches_ggml() {
    let Some(d) = dev() else { return };
    for ty in gen_types() {
        for &(rows, cols) in &[(3usize, 512usize), (2, 768)] {
            let w = rand_blocks(ty, rows, cols, 17 + cols as u64);
            let want = host_dequant(ty, &w, rows * cols);
            assert!(want.iter().all(|v| v.is_finite()), "{ty:?}: reference not finite");
            let mut buf = vec![0u8; 3]; // odd offset: every type must cope with unaligned rows
            buf.extend_from_slice(&w);
            let gw = d.upload_u8(&buf).unwrap();
            let out = d.alloc_f32(rows * cols).unwrap();
            d.dequant_rows(ty, &gw, 3, cols as u32, rows as u32, &out).unwrap();
            close(&format!("deq {ty:?} {rows}x{cols}"), &down(&d, &out, rows * cols), &want, 1e-6);
        }
    }
}

/// Generic matvec and embedding rows against ggml dequant + an f64 dot product.
#[test]
fn generic_matvec_and_embed_match_ggml() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    for ty in gen_types() {
        for &(rows, cols) in &[(37usize, 512usize), (5, 2048), (64, 1024), (9, 768), (19, 256), (6, 8192)] {
            let w = rand_blocks(ty, rows, cols, rows as u64 * 31 + cols as u64);
            let wf = host_dequant(ty, &w, rows * cols);
            let x = rnd(cols, 7);
            let cpu: Vec<f32> = (0..rows)
                .map(|r| wf[r * cols..(r + 1) * cols].iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32)
                .collect();
            let mut buf = vec![0u8; 256];
            buf.extend_from_slice(&w);
            let gw = d.upload_u8(&buf).unwrap();
            let gx = up(&d, &x);
            let gy = d.alloc_f32(rows).unwrap();
            d.launch_matvec(&gw, 256, ty, rows as u32, cols as u32, &gx, &gy).unwrap();
            let got = down(&d, &gy, rows);
            let scale = cpu.iter().map(|v| v.abs()).fold(1e-3f32, f32::max);
            for (i, (g, c)) in got.iter().zip(&cpu).enumerate() {
                assert!((g - c).abs() <= 1e-4 * scale + 1e-6, "{ty:?} {rows}x{cols} row {i}: gpu {g} cpu {c}");
            }
            // embedding row 1 (scaled), from a buffer that starts at the matrix
            if ty != T::Q8_0 && ty != T::Q6K || cols % 256 == 0 {
                let ge = d.upload_u8(&w).unwrap();
                let out = d.alloc_f32(cols).unwrap();
                d.embed_row(ty, &ge, &out, 1, cols as u32, 0.5).unwrap();
                let want: Vec<f32> = wf[cols..2 * cols].iter().map(|v| v * 0.5).collect();
                close(&format!("embed {ty:?} {cols}"), &down(&d, &out, cols), &want, 1e-6);
            }
        }
    }
}

/// Tensor-core GEMM of every generic type (prefill batches) stays close to one matvec per row.
#[test]
fn generic_mma_close_to_per_row() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    for ty in gen_types().into_iter().filter(|t| *t != T::Q6K) {
        for (rows, cols) in [(300usize, 512usize), (70, 1024)] {
            let w = d.upload_u8(&rand_blocks(ty, rows, cols, 9)).unwrap();
            for n in [32usize, 45] {
                let (xs, ys) = (cols + 4, rows + 1);
                let x = up(&d, &rnd(n * xs, 31 + n as u64));
                let yb = d.alloc_f32(n * ys).unwrap();
                let yr = d.alloc_f32(n * ys).unwrap();
                d.launch_matvec_rows(&w, 0, ty, rows as u32, cols as u32, &x, xs, &yb, ys, n).unwrap();
                for t in 0..n {
                    d.launch_matvec(&w, 0, ty, rows as u32, cols as u32, &at(&x, t * xs), &at(&yr, t * ys)).unwrap();
                }
                let (gb, gr) = (down(&d, &yb, n * ys), down(&d, &yr, n * ys));
                for t in 0..n {
                    close_rms(&format!("mma {ty:?} {rows}x{cols} n={n} row {t}"), &gb[t * ys..t * ys + rows], &gr[t * ys..t * ys + rows], 1e-2);
                }
            }
        }
    }
}

/// Generic vs tuned matvec at the Qwen4 decode shapes (run twice, with CMOD_GENERIC_QUANT=0/1):
/// `cargo test --release --features "cuda nvme-cuda multimodal" --lib bench_generic_matvec -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_generic_matvec() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    let shapes: &[(usize, usize, &str)] = &[(1024, 2048, "expert gate_up"), (2048, 512, "expert down"), (12288, 2048, "attn qkv"), (248320, 2048, "output")];
    for ty in [T::Q6K, T::Q4K, T::Q5K, T::Q8_0, T::IQ4NL, T::IQ4XS, T::Q4_0, T::Q3K, T::IQ2XXS, T::IQ2S, T::IQ3XXS, T::IQ3S, T::IQ1M] {
        for &(rows, cols, name) in shapes {
            if name == "output" && !matches!(ty, T::Q4K | T::Q6K) {
                continue;
            }
            // 4 copies, rotated, so the 5080's L2 does not hold the whole matrix
            let w = rand_blocks(ty, rows, cols, 1);
            let copies: Vec<_> = (0..4).map(|_| d.upload_u8(&w).unwrap()).collect();
            let gx = up(&d, &rnd(cols, 2));
            let gy = d.alloc_f32(rows).unwrap();
            for c in &copies {
                d.launch_matvec(c, 0, ty, rows as u32, cols as u32, &gx, &gy).unwrap();
            }
            d.synchronize().unwrap();
            let iters = 200;
            let t = std::time::Instant::now();
            for i in 0..iters {
                d.launch_matvec(&copies[i % 4], 0, ty, rows as u32, cols as u32, &gx, &gy).unwrap();
            }
            d.synchronize().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("{ty:7?} {name:15} {rows:6}x{cols:<5} {us:8.1} us {:7.1} GB/s", w.len() as f64 / us / 1e3);
        }
    }
}

/// gdn_recurrent_keep (decode / MTP verify rows in one launch) = one gdn_recurrent_step per token,
/// bit for bit, including every token's state copy.
#[test]
fn gdn_recurrent_keep_matches_steps() {
    let Some(d) = dev() else { return };
    for (nk, nv, hd) in [(16usize, 32usize, 128usize), (2, 4, 256)] {
        for ntok in 1usize..=4 {
            let qkv_len = nk * hd * 2 + nv * hd;
            let (qs, abs, os) = (qkv_len + 8, nv + 3, nv * hd + 4);
            let qkv = up(&d, &rnd(ntok * qs, 41));
            let beta = up(&d, &rnd(ntok * abs, 42).iter().map(|v| (v + 1.0) / 2.0).collect::<Vec<_>>());
            let gate = up(&d, &rnd(ntok * abs, 43).iter().map(|v| -0.5 * (v + 1.0)).collect::<Vec<_>>());
            let se = nv * hd * hd;
            let s0 = rnd(se, 44);
            // copies 0..=ntok: copy 0 is the input, copy t+1 token t's state (as the engine's ring)
            let ka = up(&d, &[s0.clone(), vec![0.0; ntok * se]].concat());
            let kb = up(&d, &[s0.clone(), vec![0.0; ntok * se]].concat());
            let (oa, ob) = (d.alloc_f32(ntok * os).unwrap(), d.alloc_f32(ntok * os).unwrap());
            let outs: Vec<u64> = (0..ntok).map(|t| at(&ka, (t + 1) * se).addr()).collect();
            assert!(d.gdn_recurrent_keep(&qkv, qs as u32, &beta, &gate, abs as u32, &at(&ka, 0), &outs, &oa, os as u32,
                nk as u32, nv as u32, hd as u32).unwrap());
            for t in 0..ntok {
                d.gdn_recurrent_step(&at(&qkv, t * qs), &at(&beta, t * abs), &at(&gate, t * abs), &at(&kb, t * se),
                    &at(&kb, (t + 1) * se), &at(&ob, t * os), nk as u32, nv as u32, hd as u32).unwrap();
            }
            let (ga, gb) = (down(&d, &oa, ntok * os), down(&d, &ob, ntok * os));
            for t in 0..ntok {
                assert_bits(&format!("keep hd={hd} n={ntok} out t={t}"), &ga[t * os..t * os + nv * hd], &gb[t * os..t * os + nv * hd]);
            }
            assert_bits(&format!("keep hd={hd} n={ntok} states"), &down(&d, &ka, (ntok + 1) * se), &down(&d, &kb, (ntok + 1) * se));
        }
    }
}

fn down_u16_as_u32(d: &CudaMoeDevice, b: &CudaSlice<u16>, n16: usize) -> Vec<u32> {
    let mut out = vec![0u32; n16 / 2];
    d.dtoh_u32(&super::cuda::At(b.addr()), &mut out).unwrap();
    out
}

/// Batched prompt-row indexer (push + q norm/rope + score + top-k) gives exactly the per-row
/// results: same pooled keys, ring, roped queries and selections.
#[test]
fn indexer_rows_match_per_row() {
    let Some(d) = dev() else { return };
    let (kp, hd, nh, n_top) = (4u32, 128u32, 4u32, 8u32);
    // the second case spans several 64-block score tiles
    for (pos0, run, max_blocks) in [(50u32, 70u32, 64usize), (700, 260, 256)] {
        let (n_rot, base, eps) = (64u32, 10000.0f32, 1e-6f32);
        let mut wv = rnd(hd as usize, 1).iter().map(|v| 1.0 + 0.3 * v).collect::<Vec<f32>>();
        wv.extend(rnd(hd as usize, 2).iter().map(|v| 1.0 + 0.3 * v));
        let w = d.upload_u8(&bytes(&wv)).unwrap();
        let (kn, qn) = (0u64, hd as u64 * 4);
        let zeros = vec![0u32; (max_blocks + kp as usize) * hd as usize];
        let mk = || {
            let ring = d.alloc_u16((kp * hd) as usize).unwrap();
            let pooled = d.alloc_u16(max_blocks * hd as usize).unwrap();
            d.htod_u32(&zeros[..(kp * hd / 2) as usize], &super::cuda::At(ring.addr())).unwrap();
            d.htod_u32(&zeros[..max_blocks * hd as usize / 2], &super::cuda::At(pooled.addr())).unwrap();
            (ring, pooled)
        };
        let ((ring_a, pool_a), (ring_b, pool_b)) = (mk(), mk());
        let pre = up(&d, &rnd((pos0 * hd) as usize, 3));
        for p in 0..pos0 {
            for (ring, pool) in [(&ring_a, &pool_a), (&ring_b, &pool_b)] {
                d.idx_push(&at(&pre, (p * hd) as usize), ring, pool, &w, kn, p, RopePos::plain((p + 1).saturating_sub(kp)), kp, hd,
                           n_rot, base, eps).unwrap();
            }
        }
        let kraw = up(&d, &rnd((run * hd) as usize, 4));
        let qsrc = rnd((run * nh * hd) as usize, 5);
        let (qa, qb) = (up(&d, &qsrc), up(&d, &qsrc));
        let max_sel = (n_top * kp + kp) as usize;
        let sel_a = d.alloc_u32(run as usize * max_sel).unwrap();
        let sel_b = d.alloc_u32(run as usize * max_sel).unwrap();
        let scores = d.alloc_f32(max_blocks).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        let needs = |p: u32| (p + 1) / kp > n_top;
        for t in 0..run {
            let p = pos0 + t;
            d.idx_push(&at(&kraw, (t * hd) as usize), &ring_a, &pool_a, &w, kn, p, RopePos::plain((p + 1).saturating_sub(kp)), kp, hd,
                       n_rot, base, eps).unwrap();
            if needs(p) {
                let q = at(&qa, (t * nh * hd) as usize);
                d.head_norm_rope(&q, &w, Some(qn), nh, hd, RopePos::plain(p), base, eps, true, n_rot).unwrap();
                d.idx_score(&q, &pool_a, &scores, (p + 1) / kp, nh, hd, scale).unwrap();
                d.idx_topk(&scores, &at(&sel_a, t as usize * max_sel), (p + 1) / kp, n_top, kp, p).unwrap();
            }
        }
        d.idx_push_rows(&kraw, hd as u64, &ring_b, &pool_b, &w, kn, pos0, run, kp, hd, n_rot, base, eps).unwrap();
        d.head_norm_rope_rows(&qb, (nh * hd) as u64, &w, Some(qn), nh, hd, pos0, base, eps, true, n_rot, run).unwrap();
        d.idx_select_rows(&qb, (nh * hd) as u64, &pool_b, &sel_b, max_sel as u64, pos0, run, kp, n_top, nh, hd, scale).unwrap();
        let nblk = ((pos0 + run) / kp) as usize;
        assert_eq!(down_u16_as_u32(&d, &pool_a, nblk * hd as usize), down_u16_as_u32(&d, &pool_b, nblk * hd as usize), "pooled");
        assert_eq!(down_u16_as_u32(&d, &ring_a, (kp * hd) as usize), down_u16_as_u32(&d, &ring_b, (kp * hd) as usize), "ring");
        let (ga, gb) = (down(&d, &qa, qsrc.len()), down(&d, &qb, qsrc.len()));
        let mut sa = vec![0u32; run as usize * max_sel];
        let mut sb = sa.clone();
        d.dtoh_u32(&sel_a, &mut sa).unwrap();
        d.dtoh_u32(&sel_b, &mut sb).unwrap();
        for t in 0..run as usize {
            let p = pos0 + t as u32;
            if !needs(p) {
                continue;
            }
            let row = (t * (nh * hd) as usize)..((t + 1) * (nh * hd) as usize);
            assert_bits(&format!("q row {t}"), &ga[row.clone()], &gb[row]);
            let k = (n_top * kp + (p + 1) % kp) as usize;
            assert_eq!(&sa[t * max_sel..t * max_sel + k], &sb[t * max_sel..t * max_sel + k], "sel row {t}");
        }
    }
}

/// Batched prompt-row attention block (q split/norm/rope, k norm/rope, KV store, attention with
/// dense and indexer-selected rows) against one launch per row, on a paged cache.
#[test]
fn qsa_attention_rows_match_per_row() {
    let Some(d) = dev() else { return };
    let (nh, nkv, hd) = (16u32, 2u32, 256u32);
    let (pos0, run) = (40u32, 90u32);
    let (q_dim, kv_dim) = ((nh * hd) as usize, (nkv * hd) as usize);
    let (n_rot, base, eps) = (64u32, 1e7f32, 1e-6f32);
    let shift = 4u32; // 16-cell pages
    let n_pages = 16usize;
    let max_seq = 1u32 << 12;
    // shuffled page table
    let table: Vec<u32> = (0..n_pages as u32).map(|i| (i * 7 + 3) % n_pages as u32).collect();
    let pt = d.alloc_u32(n_pages).unwrap();
    d.htod_u32(&table, &pt).unwrap();
    let pages = Some(KvPages { table: pt.addr(), shift });
    let cache_len = n_pages * (nkv as usize) * (1 << shift) * hd as usize;
    let mk = || (d.alloc_u16(cache_len).unwrap(), d.alloc_u16(cache_len).unwrap());
    let ((ka, va), (kb, vb)) = (mk(), mk());
    let mut wv = rnd(hd as usize, 11).iter().map(|v| 1.0 + 0.2 * v).collect::<Vec<f32>>();
    wv.extend(rnd(hd as usize, 12).iter().map(|v| 1.0 + 0.2 * v));
    let w = d.upload_u8(&bytes(&wv)).unwrap();
    let (qn, kn) = (0u64, hd as u64 * 4);
    // earlier cells, identical in both caches
    let pre_k = up(&d, &rnd(pos0 as usize * kv_dim, 13));
    let pre_v = up(&d, &rnd(pos0 as usize * kv_dim, 14));
    for (k, v) in [(&ka, &va), (&kb, &vb)] {
        d.kv_store_f16_rows(&pre_k, &pre_v, kv_dim as u64, k, v, nkv, hd, max_seq, 0, pages, pos0).unwrap();
    }
    let qf = rnd(run as usize * 2 * q_dim, 15);
    let kk = rnd(run as usize * kv_dim, 16);
    let vv = up(&d, &rnd(run as usize * kv_dim, 17));
    let (qfa, qfb) = (up(&d, &qf), up(&d, &qf));
    let (kka, kkb) = (up(&d, &kk), up(&d, &kk));
    let alloc = |n: usize| d.alloc_f32(n).unwrap();
    let (qa, qb, ga, gb) = (alloc(run as usize * q_dim), alloc(run as usize * q_dim), alloc(run as usize * q_dim), alloc(run as usize * q_dim));
    let (oa, ob) = (alloc(run as usize * q_dim), alloc(run as usize * q_dim));
    // selection for rows past a small budget: every 3rd cell before the row, ascending, + tail
    let (kp, n_top) = (4u32, 10u32);
    let max_sel = (n_top * kp + kp) as usize;
    let mut selv = vec![0u32; run as usize * max_sel];
    let needs = |p: u32| (p + 1) / kp > n_top;
    for t in 0..run {
        let p = pos0 + t;
        if needs(p) {
            let blocks: Vec<u32> = (0..n_top).map(|i| i * ((p + 1) / kp - 1) / n_top.max(1)).collect();
            let mut cells: Vec<u32> = blocks.iter().flat_map(|b| (0..kp).map(move |i| b * kp + i)).collect();
            let n_tail = (p + 1) % kp;
            cells.extend((0..n_tail).map(|i| p + 1 - n_tail + i));
            selv[t as usize * max_sel..t as usize * max_sel + cells.len()].copy_from_slice(&cells);
        }
    }
    let sel = d.alloc_u32(selv.len()).unwrap();
    d.htod_u32(&selv, &sel).unwrap();
    let scale = 1.0 / (hd as f32).sqrt();
    for t in 0..run as usize {
        let p = pos0 + t as u32;
        let q = at(&qa, t * q_dim);
        d.qsa_split_q_gate_norm_rope(&at(&qfa, t * 2 * q_dim), &w, qn, &q, &at(&ga, t * q_dim), nh, hd, RopePos::plain(p), n_rot, base, eps).unwrap();
        let k = at(&kka, t * kv_dim);
        d.head_norm_rope(&k, &w, Some(kn), nkv, hd, RopePos::plain(p), base, eps, true, n_rot).unwrap();
        d.kv_store_f16(&k, &at(&vv, t * kv_dim), &ka, &va, nkv, hd, max_seq, p, pages).unwrap();
        if needs(p) {
            let n = n_top * kp + (p + 1) % kp;
            d.gqa_attention_f16_sel(&q, &ka, &va, &at(&oa, t * q_dim), nh, nkv, hd, max_seq, &at(&sel, t * max_sel), n, scale, pages).unwrap();
        } else {
            d.gqa_attention_f16(&q, &ka, &va, &at(&oa, t * q_dim), nh, nkv, hd, max_seq, 0, p + 1, scale, pages).unwrap();
        }
    }
    d.qsa_split_rows(&qfb, 2 * q_dim as u64, &w, qn, &qb, q_dim as u64, &gb, q_dim as u64, nh, hd, pos0, n_rot, base, eps, run).unwrap();
    d.head_norm_rope_rows(&kkb, kv_dim as u64, &w, Some(kn), nkv, hd, pos0, base, eps, true, n_rot, run).unwrap();
    d.kv_store_f16_rows(&kkb, &vv, kv_dim as u64, &kb, &vb, nkv, hd, max_seq, pos0, pages, run).unwrap();
    assert!(d.gqa_attention_rows(&qb, q_dim as u64, &kb, &vb, &ob, q_dim as u64, nh, nkv, hd, max_seq,
        Some((sel.addr(), max_sel as u64, kp, n_top)), pos0, run, scale, pages).unwrap());
    let n = run as usize * q_dim;
    assert_bits("q", &down(&d, &qa, n), &down(&d, &qb, n));
    assert_bits("gate", &down(&d, &ga, n), &down(&d, &gb, n));
    assert_eq!(down_u16_as_u32(&d, &ka, cache_len), down_u16_as_u32(&d, &kb, cache_len), "k cache");
    assert_eq!(down_u16_as_u32(&d, &va, cache_len), down_u16_as_u32(&d, &vb, cache_len), "v cache");
    // tensor-core attention (CMOD_ATTN_TC, default): q and p rounded to f16
    close_rms("attention", &down(&d, &ob, n), &down(&d, &oa, n), 1e-2);
}

/// Prompt attention rows (tensor cores by default) vs the per-row f32 kernels at realistic sizes:
/// ~1.5K cells over several splits, indexer selections of 1200+ cells, peaky and flat softmax.
#[test]
fn gqa_attention_rows_long_match_per_row() {
    let Some(d) = dev() else { return };
    let (nh, nkv, hd) = (16u32, 2u32, 256u32);
    let (q_dim, kv_dim) = ((nh * hd) as usize, (nkv * hd) as usize);
    let max_seq = 2048u32;
    let (pos0, run) = (1480u32, 40u32);
    let total = (pos0 + run) as usize;
    let cache_len = nkv as usize * max_seq as usize;
    let (kc, vc) = (d.alloc_u16(cache_len * hd as usize).unwrap(), d.alloc_u16(cache_len * hd as usize).unwrap());
    let kf = up(&d, &rnd(total * kv_dim, 41));
    let vf = up(&d, &rnd(total * kv_dim, 42));
    d.kv_store_f16_rows(&kf, &vf, kv_dim as u64, &kc, &vc, nkv, hd, max_seq, 0, None, total as u32).unwrap();
    let scale = 1.0 / (hd as f32).sqrt();
    let (kp, n_top) = (4u32, 300u32);
    let max_sel = (n_top * kp + kp) as usize;
    let needs = |p: u32| (p + 1) / kp > n_top;
    let mut selv = vec![0u32; run as usize * max_sel];
    for t in 0..run {
        let p = pos0 + t;
        if needs(p) {
            // blocks spread over the history (not sorted by position: indexer order), + tail
            let nb = (p + 1) / kp;
            let mut cells: Vec<u32> = (0..n_top).map(|i| (i * 7919 + t * 13) % nb).flat_map(|b| (0..kp).map(move |i| b * kp + i)).collect();
            let n_tail = (p + 1) % kp;
            cells.extend((0..n_tail).map(|i| p + 1 - n_tail + i));
            selv[t as usize * max_sel..t as usize * max_sel + cells.len()].copy_from_slice(&cells);
        }
    }
    let sel = d.alloc_u32(selv.len()).unwrap();
    d.htod_u32(&selv, &sel).unwrap();
    for (amp, use_sel) in [(1.0f32, false), (6.0, false), (1.0, true), (6.0, true)] {
        let q = up(&d, &rnd(run as usize * q_dim, 43).iter().map(|v| v * amp).collect::<Vec<_>>());
        let (oa, ob) = (d.alloc_f32(run as usize * q_dim).unwrap(), d.alloc_f32(run as usize * q_dim).unwrap());
        for t in 0..run as usize {
            let p = pos0 + t as u32;
            let (qt, ot) = (at(&q, t * q_dim), at(&oa, t * q_dim));
            if use_sel && needs(p) {
                let n = n_top * kp + (p + 1) % kp;
                d.gqa_attention_f16_sel(&qt, &kc, &vc, &ot, nh, nkv, hd, max_seq, &at(&sel, t * max_sel), n, scale, None).unwrap();
            } else {
                d.gqa_attention_f16(&qt, &kc, &vc, &ot, nh, nkv, hd, max_seq, 0, p + 1, scale, None).unwrap();
            }
        }
        let s = use_sel.then(|| (sel.addr(), max_sel as u64, kp, n_top));
        assert!(d.gqa_attention_rows(&q, q_dim as u64, &kc, &vc, &ob, q_dim as u64, nh, nkv, hd, max_seq, s, pos0, run, scale, None).unwrap());
        let n = run as usize * q_dim;
        let (gb, ga) = (down(&d, &ob, n), down(&d, &oa, n));
        for t in 0..run as usize {
            for h in 0..nh as usize {
                let r = t * q_dim + h * hd as usize;
                close_rms(&format!("amp={amp} sel={use_sel} row {t} head {h}"), &gb[r..r + hd as usize], &ga[r..r + hd as usize], 1e-2);
            }
        }
    }
}

/// Batched GDN conv prep of prompt rows = one gdn_prep_conv_l2 per row: outputs, beta/alpha and
/// the final conv state bit for bit (also with the state read and written in place).
#[test]
fn gdn_prep_conv_rows_match_per_row() {
    let Some(d) = dev() else { return };
    let (hd, n_qk, n_heads, kern, dt) = (128u32, 2u32, 6u32, 4u32, 32u32);
    let ch = (hd * n_heads) as usize;
    let hist = (kern - 1) as usize;
    let rows = 37usize;
    let mut wv = rnd(ch * kern as usize, 21);
    let conv_off = 0u64;
    let dt_off = (wv.len() * 4) as u64;
    wv.extend(rnd(dt as usize, 22));
    let a_off = (wv.len() * 4) as u64;
    wv.extend(rnd(dt as usize, 23).iter().map(|v| -v.abs()));
    let w = d.upload_u8(&bytes(&wv)).unwrap();
    let x = up(&d, &rnd(rows * ch, 24));
    let st0 = rnd(ch * hist, 25);
    let ab = rnd(rows * dt as usize, 26);
    let al = rnd(rows * dt as usize, 27);
    let (ba, bb, aa, alb) = (up(&d, &ab), up(&d, &ab), up(&d, &al), up(&d, &al));
    let (oa, ob) = (d.alloc_f32(rows * ch).unwrap(), d.alloc_f32(rows * ch).unwrap());
    // per row: state t -> state t+1
    let states: Vec<_> = (0..=rows).map(|_| d.alloc_f32(ch * hist).unwrap()).collect();
    d.htod_f32(&st0, &states[0]).unwrap();
    for t in 0..rows {
        assert!(d.gdn_prep_conv_l2(&at(&x, t * ch), &states[t], &states[t + 1], &w, conv_off, &at(&oa, t * ch), ch as u32,
            kern, hist as u32, n_qk, hd, 1e-6, &at(&ba, t * dt as usize), &at(&aa, t * dt as usize), dt_off, a_off, dt).unwrap());
    }
    let sb = up(&d, &st0); // in place
    assert!(d.gdn_prep_conv_l2_rows(&x, ch as u64, &sb, &sb, &w, conv_off, &ob, ch as u64, ch as u32, kern, hist as u32,
        n_qk, hd, 1e-6, &bb, &alb, dt as u64, dt_off, a_off, dt, rows as u32).unwrap());
    assert_bits("out", &down(&d, &oa, rows * ch), &down(&d, &ob, rows * ch));
    assert_bits("beta", &down(&d, &ba, ab.len()), &down(&d, &bb, ab.len()));
    assert_bits("alpha", &down(&d, &aa, al.len()), &down(&d, &alb, al.len()));
    assert_bits("state", &down(&d, &states[rows], ch * hist), &down(&d, &sb, ch * hist));
}

/// GDN conv prep of 2-4 decode rows in one launch = one gdn_prep_conv_l2 per row with the state
/// chained: outputs, beta/alpha and every row's state copy bit for bit.
#[test]
fn gdn_prep_conv_keep_matches_per_row() {
    use super::cuda::DevAddr;
    let Some(d) = dev() else { return };
    let (hd, n_qk, n_heads, kern, dt) = (128u32, 2u32, 6u32, 4u32, 32u32);
    let ch = (hd * n_heads) as usize;
    let hist = (kern - 1) as usize;
    let mut wv = rnd(ch * kern as usize, 31);
    let conv_off = 0u64;
    let dt_off = (wv.len() * 4) as u64;
    wv.extend(rnd(dt as usize, 32));
    let a_off = (wv.len() * 4) as u64;
    wv.extend(rnd(dt as usize, 33).iter().map(|v| -v.abs()));
    let w = d.upload_u8(&bytes(&wv)).unwrap();
    for rows in 2..=4usize {
        let x = up(&d, &rnd(rows * ch, 34 + rows as u64));
        let st0 = rnd(ch * hist, 35);
        let ab = rnd(rows * dt as usize, 36);
        let al = rnd(rows * dt as usize, 37);
        let (ba, bb, aa, alb) = (up(&d, &ab), up(&d, &ab), up(&d, &al), up(&d, &al));
        let (oa, ob) = (d.alloc_f32(rows * ch).unwrap(), d.alloc_f32(rows * ch).unwrap());
        let states: Vec<_> = (0..=rows).map(|_| d.alloc_f32(ch * hist).unwrap()).collect();
        d.htod_f32(&st0, &states[0]).unwrap();
        for t in 0..rows {
            assert!(d.gdn_prep_conv_l2(&at(&x, t * ch), &states[t], &states[t + 1], &w, conv_off, &at(&oa, t * ch), ch as u32,
                kern, hist as u32, n_qk, hd, 1e-6, &at(&ba, t * dt as usize), &at(&aa, t * dt as usize), dt_off, a_off, dt).unwrap());
        }
        let sb = up(&d, &st0);
        let kept: Vec<_> = (0..rows).map(|_| d.alloc_f32(ch * hist).unwrap()).collect();
        let outs: Vec<u64> = kept.iter().map(|k| k.addr()).collect();
        assert!(d.gdn_prep_conv_l2_keep(&x, ch as u64, &sb, &outs, &w, conv_off, &ob, ch as u64, ch as u32, kern,
            hist as u32, n_qk, hd, 1e-6, &bb, &alb, dt as u64, dt_off, a_off, dt).unwrap());
        assert_bits("out", &down(&d, &oa, rows * ch), &down(&d, &ob, rows * ch));
        assert_bits("beta", &down(&d, &ba, ab.len()), &down(&d, &bb, ab.len()));
        assert_bits("alpha", &down(&d, &aa, al.len()), &down(&d, &alb, al.len()));
        for t in 0..rows {
            assert_bits(&format!("state {t}"), &down(&d, &states[t + 1], ch * hist), &down(&d, &kept[t], ch * hist));
        }
        // a copy that aliases the input state declines
        let alias = [outs[0], sb.addr()];
        assert!(!d.gdn_prep_conv_l2_keep(&x, ch as u64, &sb, &alias, &w, conv_off, &ob, ch as u64, ch as u32, kern,
            hist as u32, n_qk, hd, 1e-6, &bb, &alb, dt as u64, dt_off, a_off, dt).unwrap());
    }
}

/// Two Q6_K rows per warp = one row per warp, bit for bit (odd row counts included).
#[test]
fn matvec_q6k_r2_matches_r1() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    for (rows, cols) in [(2048usize, 4096usize), (37, 512), (1, 256), (300, 2048)] {
        let w = d.upload_u8(&rand_weights(T::Q6K, rows, cols, 13)).unwrap();
        for nb in 2..=4usize {
            let (xs, ys) = (cols + 4, rows + 3);
            let x = up(&d, &rnd(nb * xs, 17 + nb as u64));
            let (ya, yb) = (d.alloc_f32(nb * ys).unwrap(), d.alloc_f32(nb * ys).unwrap());
            d.test_matvec_q6k_batch(&w, 0, rows as u32, cols as u32, &x, xs as u64, &ya, ys as u64, nb, false).unwrap();
            d.test_matvec_q6k_batch(&w, 0, rows as u32, cols as u32, &x, xs as u64, &yb, ys as u64, nb, true).unwrap();
            let (a, b) = (down(&d, &ya, nb * ys), down(&d, &yb, nb * ys));
            for t in 0..nb {
                assert_bits(&format!("{rows}x{cols} nb {nb} t {t}"), &a[t * ys..t * ys + rows], &b[t * ys..t * ys + rows]);
            }
        }
    }
}

/// Decode matvec speed per shape (Q6_K, 1-3 token rows), weights rotated over 16 copies so they
/// come from DRAM, not L2.
#[test]
#[ignore]
fn matvec_rows_bench() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    for (rows, cols) in [(2048usize, 4096usize), (4096, 2048), (8192, 2048), (12288, 2048), (2048, 512)] {
        let copies = 16usize;
        let one = rand_weights(T::Q6K, rows, cols, 3);
        let mut all = Vec::with_capacity(one.len() * copies);
        for _ in 0..copies {
            all.extend_from_slice(&one);
        }
        let w = d.upload_u8(&all).unwrap();
        for n in 1..=3usize {
            let x = up(&d, &rnd(n * cols, 5));
            let y = d.alloc_f32(n * rows).unwrap();
            let iters = 400usize;
            for i in 0..32 {
                d.launch_matvec_rows(&w, (i % copies) * one.len(), T::Q6K, rows as u32, cols as u32, &x, cols, &y, rows, n).unwrap();
            }
            d.synchronize().unwrap();
            let t = std::time::Instant::now();
            for i in 0..iters {
                d.launch_matvec_rows(&w, (i % copies) * one.len(), T::Q6K, rows as u32, cols as u32, &x, cols, &y, rows, n).unwrap();
            }
            d.synchronize().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!("bench q6k {rows}x{cols} n={n}: {us:.1} us, {:.0} GB/s", one.len() as f64 / us / 1e3);
        }
    }
}

/// Error statistics of the Q6_K prefill GEMM vs the f32 matvec (run with CMOD_MMQ8=0 and =1).
#[test]
#[ignore]
fn mma_q6k_noise_stats() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    for (rows, cols) in [(2048usize, 256usize), (300, 512), (512, 2048)] {
        let w = d.upload_u8(&rand_weights(T::Q6K, rows, cols, 9)).unwrap();
        let n = 45usize;
        let (xs, ys) = (cols + 4, rows + 1);
        let x = up(&d, &rnd(n * xs, 31 + n as u64));
        let yb = d.alloc_f32(n * ys).unwrap();
        let yr = d.alloc_f32(n * ys).unwrap();
        d.launch_matvec_rows(&w, 0, T::Q6K, rows as u32, cols as u32, &x, xs, &yb, ys, n).unwrap();
        for t in 0..n {
            d.launch_matvec(&w, 0, T::Q6K, rows as u32, cols as u32, &at(&x, t * xs), &at(&yr, t * ys)).unwrap();
        }
        let (gb, gr) = (down(&d, &yb, n * ys), down(&d, &yr, n * ys));
        let (mut se, mut sr, mut mx) = (0f64, 0f64, 0f64);
        for t in 0..n {
            let (b, r) = (&gb[t * ys..t * ys + rows], &gr[t * ys..t * ys + rows]);
            let rms = (r.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / rows as f64).sqrt();
            for i in 0..rows {
                let e = (b[i] - r[i]) as f64;
                se += e * e;
                sr += (r[i] as f64).powi(2);
                mx = mx.max(e.abs() / rms);
            }
        }
        eprintln!("{rows}x{cols}: rms err/rms {:.3e}, max err/rms {:.3e}", (se / sr).sqrt(), mx);
    }
}

/// Timing of the prompt GDN recurrence at Qwen4 sizes (16 k heads, 32 v heads, head_dim 128,
/// 512 tokens). `cargo test ... gdn_recurrent_bench -- --ignored --nocapture`
#[test]
#[ignore]
fn gdn_recurrent_bench() {
    let Some(d) = dev() else { return };
    let (nk, nv, hd, ntok) = (16usize, 32usize, 128usize, 512usize);
    let qs = nk * hd * 2 + nv * hd;
    let qkv = up(&d, &rnd(ntok * qs, 51));
    let beta = up(&d, &rnd(ntok * nv, 52).iter().map(|v| (v + 1.0) / 2.0).collect::<Vec<_>>());
    let gate = up(&d, &rnd(ntok * nv, 53).iter().map(|v| -0.5 * (v + 1.0)).collect::<Vec<_>>());
    let (sa, sb) = (up(&d, &rnd(nv * hd * hd, 54)), d.alloc_f32(nv * hd * hd).unwrap());
    let out = d.alloc_f32(ntok * nv * hd).unwrap();
    let run = || d.gdn_recurrent_multi(&qkv, qs as u32, &beta, &gate, nv as u32, &sa, &sb, &out, (nv * hd) as u32,
        nk as u32, nv as u32, hd as u32, ntok as u32).unwrap();
    run();
    d.synchronize().unwrap();
    let iters = 20;
    let t = std::time::Instant::now();
    for _ in 0..iters {
        run();
    }
    d.synchronize().unwrap();
    let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
    eprintln!("gdn_recurrent_multi {ntok} tok: {us:.0} us ({:.2} us/tok)", us / ntok as f64);
    // same row for every token (cache-resident inputs): the memory-latency share of the above
    let t = std::time::Instant::now();
    for _ in 0..iters {
        d.gdn_recurrent_multi(&qkv, 0, &beta, &gate, 0, &sa, &sb, &out, 0, nk as u32, nv as u32, hd as u32, ntok as u32).unwrap();
    }
    d.synchronize().unwrap();
    let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
    eprintln!("  one cached row: {us:.0} us ({:.2} us/tok)", us / ntok as f64);
}

/// Q8_0 KV cache (kv_store_q8 / kv_store_q8_rows + attn_gqa8_q8_partial + attn_gqa8_tc_q8_rows_partial)
/// stays close to the FP16 KV cache on both decode and batched tensor-core prompt attention.
#[test]
fn kv_q8_attention_close_to_f16() {
    let Some(d) = dev() else { return };
    let (nh, nkv, hd, max_seq, rows) = (16usize, 2usize, 256usize, 512usize, 80usize);
    let qd = nh * hd;
    let kvd = nkv * hd;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let q = up(&d, &rnd(rows * qd, 601));
    let k = up(&d, &rnd(rows * kvd, 602));
    let v = up(&d, &rnd(rows * kvd, 603));
    let kf16 = d.alloc_u16(nkv * max_seq * hd).unwrap();
    let vf16 = d.alloc_u16(nkv * max_seq * hd).unwrap();
    let kq8 = d.alloc_u8(nkv * max_seq * hd).unwrap();
    let kqs = d.alloc_u16(nkv * max_seq * (hd / 32)).unwrap();
    let vq8 = d.alloc_u8(nkv * max_seq * hd).unwrap();
    let vqs = d.alloc_u16(nkv * max_seq * (hd / 32)).unwrap();

    d.kv_store_f16_rows(&k, &v, kvd as u64, &kf16, &vf16, nkv as u32, hd as u32, max_seq as u32, 0, None, rows as u32).unwrap();
    d.kv_store_q8_rows(&k, &v, kvd as u64, &kq8, &kqs, &vq8, &vqs, nkv as u32, hd as u32, max_seq as u32, 0, None, rows as u32).unwrap();

    // 1. Batched prompt attention (tensor cores)
    let out_f16 = d.alloc_f32(rows * qd).unwrap();
    let out_q8 = d.alloc_f32(rows * qd).unwrap();
    assert!(d.gqa_attention_rows(&q, qd as u64, &kf16, &vf16, &out_f16, qd as u64, nh as u32, nkv as u32, hd as u32, max_seq as u32, None, 0, rows as u32, scale, None).unwrap());
    assert!(d.gqa_attention_q8_rows(&q, qd as u64, &kq8, &kqs, &vq8, &vqs, &out_q8, qd as u64, nh as u32, nkv as u32, hd as u32, max_seq as u32, None, 0, rows as u32, scale, None).unwrap());
    let (a, b) = (down(&d, &out_f16, rows * qd), down(&d, &out_q8, rows * qd));
    close_rms("kv_q8_rows_tc", &b, &a, 4e-2);

    // 2. Single-row decode attention (append one more token via kv_store_q8)
    let q1 = up(&d, &rnd(qd, 604));
    let k1 = up(&d, &rnd(kvd, 605));
    let v1 = up(&d, &rnd(kvd, 606));
    d.kv_store_f16(&k1, &v1, &kf16, &vf16, nkv as u32, hd as u32, max_seq as u32, rows as u32, None).unwrap();
    d.kv_store_q8(&k1, &v1, &kq8, &kqs, &vq8, &vqs, nkv as u32, hd as u32, max_seq as u32, rows as u32, None).unwrap();
    let d_f16 = d.alloc_f32(qd).unwrap();
    let d_q8 = d.alloc_f32(qd).unwrap();
    d.gqa_attention_f16(&q1, &kf16, &vf16, &d_f16, nh as u32, nkv as u32, hd as u32, max_seq as u32, 0, (rows + 1) as u32, scale, None).unwrap();
    d.gqa_attention_q8(&q1, &kq8, &kqs, &vq8, &vqs, &d_q8, nh as u32, nkv as u32, hd as u32, max_seq as u32, 0, (rows + 1) as u32, scale, None).unwrap();
    let (da, db) = (down(&d, &d_f16, qd), down(&d, &d_q8, qd));
    close_rms("kv_q8_decode", &db, &da, 4e-2);

    // 3. Last prompt row from TC q8 must match single-row decode q8 closely (same quantized KV)
    let d_q8_last = d.alloc_f32(qd).unwrap();
    d.gqa_attention_q8(&at(&q, (rows - 1) * qd), &kq8, &kqs, &vq8, &vqs, &d_q8_last, nh as u32, nkv as u32, hd as u32, max_seq as u32, 0, rows as u32, scale, None).unwrap();
    let dl = down(&d, &d_q8_last, qd);
    close_rms("kv_q8_tc_vs_decode", &b[(rows - 1) * qd..rows * qd], &dl, 2e-3);

    // 4. Packed 2-row TC attention (rows=2 MTP verify & rows=3 odd) matches single-row reference on EVERY row
    for verify_rows in [2usize, 3usize] {
        let pos0 = rows - verify_rows;
        let out_f16_v = d.alloc_f32(verify_rows * qd).unwrap();
        let out_q8_v = d.alloc_f32(verify_rows * qd).unwrap();
        assert!(d.gqa_attention_rows(&at(&q, pos0 * qd), qd as u64, &kf16, &vf16, &out_f16_v, qd as u64, nh as u32, nkv as u32, hd as u32, max_seq as u32, None, pos0 as u32, verify_rows as u32, scale, None).unwrap());
        assert!(d.gqa_attention_q8_rows(&at(&q, pos0 * qd), qd as u64, &kq8, &kqs, &vq8, &vqs, &out_q8_v, qd as u64, nh as u32, nkv as u32, hd as u32, max_seq as u32, None, pos0 as u32, verify_rows as u32, scale, None).unwrap());
        let (vf, vq) = (down(&d, &out_f16_v, verify_rows * qd), down(&d, &out_q8_v, verify_rows * qd));
        let ref_f = d.alloc_f32(qd).unwrap();
        let ref_q = d.alloc_f32(qd).unwrap();
        for r in 0..verify_rows {
            let p = pos0 + r;
            d.gqa_attention_f16(&at(&q, p * qd), &kf16, &vf16, &ref_f, nh as u32, nkv as u32, hd as u32, max_seq as u32, 0, (p + 1) as u32, scale, None).unwrap();
            d.gqa_attention_q8(&at(&q, p * qd), &kq8, &kqs, &vq8, &vqs, &ref_q, nh as u32, nkv as u32, hd as u32, max_seq as u32, 0, (p + 1) as u32, scale, None).unwrap();
            let (rf, rq) = (down(&d, &ref_f, qd), down(&d, &ref_q, qd));
            close_rms(&format!("rows2 f16 n={verify_rows} r={r}"), &vf[r * qd..(r + 1) * qd], &rf, 2e-3);
            close_rms(&format!("rows2 q8  n={verify_rows} r={r}"), &vq[r * qd..(r + 1) * qd], &rq, 2e-3);
        }
    }
}

/// Int8 MMQ for Q8_0, Q4_K, and Q5_K (128x64 dense & 128x32 dynamic-warp narrow/wide) matches
/// f32 matvec on q8-representable inputs, and shared quant_q8_32 across segments matches separate.
#[test]
fn mmq8_multi_quant_exact_on_q8_inputs() {
    use super::cuda::DevAddr;
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    for ty in [T::Q8_0, T::Q4K, T::Q5K, T::Q6K] {
        for (rows, cols) in [(300usize, 512usize), (130, 1024)] {
            let w = d.upload_u8(&rand_weights(ty, rows, cols, 41)).unwrap();
            for n in [16usize, 45, 96] {
                let (xs, ys) = (cols + 4, rows + 1);
                let r = rnd(n * xs, 17 + n as u64);
                let mut x = vec![0.0f32; n * xs];
                for t in 0..n {
                    for b in 0..cols / 32 {
                        let scale = (2.0f32).powi(-(((t + b) % 7) as i32));
                        for i in 0..32 {
                            let q = if i == (b % 32) { 127.0 } else { (r[t * xs + b * 32 + i] * 127.0).round() };
                            x[t * xs + b * 32 + i] = q * scale;
                        }
                    }
                }
                let gx = up(&d, &x);
                let yb = d.alloc_f32(n * ys).unwrap();
                let yr = d.alloc_f32(n * ys).unwrap();
                d.launch_matvec_rows(&w, 0, ty, rows as u32, cols as u32, &gx, xs, &yb, ys, n).unwrap();
                for t in 0..n {
                    d.launch_matvec(&w, 0, ty, rows as u32, cols as u32, &at(&gx, t * xs), &at(&yr, t * ys)).unwrap();
                }
                let (gb, gr) = (down(&d, &yb, n * ys), down(&d, &yr, n * ys));
                for t in 0..n {
                    close_rms(&format!("mmq8 {ty:?} {rows}x{cols} n={n} row {t}"), &gb[t * ys..t * ys + rows], &gr[t * ys..t * ys + rows], 2e-4);
                }
            }
        }
        // Segmented prefill path (shared quant_q8_32 across two non-contiguous matrices)
        let cols = 512usize;
        let (r0, r1) = (160usize, 140usize);
        let (e, bb) = ty.block_geometry().unwrap();
        let rb = cols / e as usize * bb as usize;
        let w = d.upload_u8(&rand_weights(ty, r0 + r1 + 5, cols, 55)).unwrap();
        let n = 64usize;
        let gx = up(&d, &rnd(n * cols, 56));
        let y0 = d.alloc_f32(n * r0).unwrap();
        let y1 = d.alloc_f32(n * r1).unwrap();
        let segs = [(0usize, r0 as u32, y0.addr(), r0), ((r0 + 5) * rb, r1 as u32, y1.addr(), r1)];
        assert!(d.launch_matvec_segs_rows(&w, ty, cols as u32, &segs, &gx, cols, n).unwrap());
        let yr0 = d.alloc_f32(n * r0).unwrap();
        let yr1 = d.alloc_f32(n * r1).unwrap();
        d.launch_matvec_rows(&w, 0, ty, r0 as u32, cols as u32, &gx, cols, &yr0, r0, n).unwrap();
        d.launch_matvec_rows(&w, (r0 + 5) * rb, ty, r1 as u32, cols as u32, &gx, cols, &yr1, r1, n).unwrap();
        assert_bits(&format!("seg_mmq8 {ty:?} 0"), &down(&d, &y0, n * r0), &down(&d, &yr0, n * r0));
        assert_bits(&format!("seg_mmq8 {ty:?} 1"), &down(&d, &y1, n * r1), &down(&d, &yr1, n * r1));
    }
}

/// Batched `depthwise_conv1d_rows` and `depthwise_conv1d_keep` match sequential `depthwise_conv1d_step`.
#[test]
fn depthwise_conv1d_rows_and_keep_match_step() {
    use super::cuda::DevAddr;
    let Some(d) = dev() else { return };
    let (ch, kern, dil) = (512usize, 4u32, 3u32);
    let hist = ((kern - 1) * dil) as usize;
    let w_f32 = rnd(ch * kern as usize, 701);
    let w_bytes: Vec<u8> = w_f32.iter().flat_map(|f| f.to_le_bytes()).collect();
    let gw = d.upload_u8(&w_bytes).unwrap();
    let init_st = rnd(ch * hist, 702);

    // 1. Prompt run (n = 40)
    let n = 40usize;
    let x = up(&d, &rnd(n * ch, 703));
    let st_ref0 = up(&d, &init_st);
    let st_ref1 = d.alloc_f32(ch * hist).unwrap();
    let out_ref = d.alloc_f32(n * ch).unwrap();
    for t in 0..n {
        let (si, so) = if t % 2 == 0 { (&st_ref0, &st_ref1) } else { (&st_ref1, &st_ref0) };
        d.depthwise_conv1d_step(&at(&x, t * ch), si, so, &gw, 0, &at(&out_ref, t * ch), ch as u32, kern, dil, hist as u32, true).unwrap();
    }
    let st_ref_final = if n % 2 == 0 { &st_ref0 } else { &st_ref1 };
    let st_bat_in = up(&d, &init_st);
    let st_bat_out = d.alloc_f32(ch * hist).unwrap();
    let out_bat = d.alloc_f32(n * ch).unwrap();
    d.depthwise_conv1d_rows(&x, ch as u64, &st_bat_in, &st_bat_out, &gw, 0, &out_bat, ch as u64, ch as u32, kern, dil, hist as u32, true, n as u32).unwrap();
    close("conv1d_rows out", &down(&d, &out_bat, n * ch), &down(&d, &out_ref, n * ch), 1e-5);
    assert_bits("conv1d_rows state", &down(&d, &st_bat_out, ch * hist), &down(&d, st_ref_final, ch * hist));

    // 2. Keep run (n = 2, 3, 4)
    for nk in 2..=4usize {
        let xk = up(&d, &rnd(nk * ch, 710 + nk as u64));
        let st_in = up(&d, &init_st);
        let st_outs: Vec<_> = (0..nk).map(|_| d.alloc_f32(ch * hist).unwrap()).collect();
        let out_k = d.alloc_f32(nk * ch).unwrap();
        let addrs: Vec<u64> = st_outs.iter().map(|s| s.addr()).collect();
        assert!(d.depthwise_conv1d_keep(&xk, ch as u64, &st_in, &addrs, &gw, 0, &out_k, ch as u64, ch as u32, kern, dil, hist as u32, true).unwrap());
        let st_r0 = up(&d, &init_st);
        let st_r: Vec<_> = (0..nk).map(|_| d.alloc_f32(ch * hist).unwrap()).collect();
        let out_r = d.alloc_f32(nk * ch).unwrap();
        for t in 0..nk {
            let si = if t == 0 { &st_r0 } else { &st_r[t - 1] };
            d.depthwise_conv1d_step(&at(&xk, t * ch), si, &st_r[t], &gw, 0, &at(&out_r, t * ch), ch as u32, kern, dil, hist as u32, true).unwrap();
        }
        close(&format!("conv1d_keep n={nk} out"), &down(&d, &out_k, nk * ch), &down(&d, &out_r, nk * ch), 1e-5);
        for t in 0..nk {
            assert_bits(&format!("conv1d_keep n={nk} st[{t}]"), &down(&d, &st_outs[t], ch * hist), &down(&d, &st_r[t], ch * hist));
        }
    }
}

/// Pipelined BF16 hc_up_mix (hc=4, cols=256) and Q8_0 hc_up_mix match separate ops; tuned Q5_K/Q8_0
/// and generic IQ4_XS/MXFP4 batched matvec & batched embed_rows match single-row reference.
#[test]
fn multi_quant_decode_and_hc_match_ref() {
    use super::cuda::DevAddr;
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    // 1. hc_up_mix BF16 (pipelined hc=4, cols=256) & Q8_0
    let (embd, hc, cols) = (512usize, 4usize, 256usize);
    for ty in [T::BF16, T::Q8_0] {
        let w = d.upload_u8(&rand_weights(ty, hc * embd, cols, 801)).unwrap();
        for nr in [1usize, 2, 3, 4] {
            let lo_h = rnd(nr * cols, 802 + nr as u64);
            let xn_h = rnd(nr * hc * embd, 810 + nr as u64);
            let lo = up(&d, &lo_h);
            let xn = up(&d, &xn_h);
            let out_f = d.alloc_f32(nr * embd).unwrap();
            assert!(d.hc_up_mix_rows(&w, 0, ty, cols as u32, &lo, 0.25, &xn, &out_f, embd as u32, hc as u32, nr as u32).unwrap());
            let lo_r = up(&d, &lo_h);
            d.silu_scale_inplace(&lo_r, (nr * cols) as u32, 0.25).unwrap();
            let gate = d.alloc_f32(nr * hc * embd).unwrap();
            for t in 0..nr {
                d.launch_matvec(&w, 0, ty, (hc * embd) as u32, cols as u32, &at(&lo_r, t * cols), &at(&gate, t * hc * embd)).unwrap();
            }
            let out_r = d.alloc_f32(nr * embd).unwrap();
            d.hc_mix_rows(&xn, &gate, &out_r, embd as u32, hc as u32, nr as u32).unwrap();
            close(&format!("hc_up_mix {ty:?} nr={nr}"), &down(&d, &out_f, nr * embd), &down(&d, &out_r, nr * embd), 1e-4);
        }
    }
    // 2. Q5_K, Q8_0, IQ4_XS, IQ4_NL batched decode matvec + Q5_K/Q8_0 seg_b2 + Q5_K/Q4_K embed_rows
    for (ty, rows, cols) in [(T::Q5K, 260usize, 512usize), (T::Q8_0, 260, 512), (T::IQ4XS, 128, 256), (T::IQ4NL, 128, 256)] {
        let w = d.upload_u8(&rand_weights(ty, rows, cols, 820)).unwrap();
        let x = up(&d, &rnd(3 * cols, 821));
        for n in [2usize, 3] {
            let yb = d.alloc_f32(n * rows).unwrap();
            let yr = d.alloc_f32(n * rows).unwrap();
            d.launch_matvec_rows(&w, 0, ty, rows as u32, cols as u32, &x, cols, &yb, rows, n).unwrap();
            for t in 0..n {
                d.launch_matvec(&w, 0, ty, rows as u32, cols as u32, &at(&x, t * cols), &at(&yr, t * rows)).unwrap();
            }
            close(&format!("decode {ty:?} n={n}"), &down(&d, &yb, n * rows), &down(&d, &yr, n * rows), 1e-4);
        }
    }
    for ty in [T::Q4K, T::Q5K, T::Q8_0] {
        let cols = 512usize;
        let (r0, r1) = (64usize, 48usize);
        let (e, bb) = ty.block_geometry().unwrap();
        let rb = cols / e as usize * bb as usize;
        let w = d.upload_u8(&rand_weights(ty, r0 + r1, cols, 830)).unwrap();
        let x = up(&d, &rnd(2 * cols, 831));
        let y0 = d.alloc_f32(2 * r0).unwrap();
        let y1 = d.alloc_f32(2 * r1).unwrap();
        let segs = [(0usize, r0 as u32, y0.addr(), r0), (r0 * rb, r1 as u32, y1.addr(), r1)];
        assert!(d.launch_matvec_segs_rows(&w, ty, cols as u32, &segs, &x, cols, 2).unwrap());
        let yr0 = d.alloc_f32(2 * r0).unwrap();
        let yr1 = d.alloc_f32(2 * r1).unwrap();
        d.launch_matvec_rows(&w, 0, ty, r0 as u32, cols as u32, &x, cols, &yr0, r0, 2).unwrap();
        d.launch_matvec_rows(&w, r0 * rb, ty, r1 as u32, cols as u32, &x, cols, &yr1, r1, 2).unwrap();
        close(&format!("seg_b2 {ty:?} 0"), &down(&d, &y0, 2 * r0), &down(&d, &yr0, 2 * r0), 1e-4);
        close(&format!("seg_b2 {ty:?} 1"), &down(&d, &y1, 2 * r1), &down(&d, &yr1, 2 * r1), 1e-4);
    }
    // 3. Multi-quant batched embed_rows (Q4_K & Q5_K)
    for ty in [T::Q4K, T::Q5K] {
        let (vocab, cols, n) = (32usize, 512usize, 8usize);
        let w = d.upload_u8(&rand_weights(ty, vocab, cols, 840)).unwrap();
        let ids: Vec<u32> = (0..n as u32).map(|i| (i * 5) % vocab as u32).collect();
        let id_bytes: Vec<u8> = ids.iter().flat_map(|x| x.to_le_bytes()).collect();
        let gids = d.upload_u8(&id_bytes).unwrap();
        let ob = d.alloc_f32(n * cols).unwrap();
        let or = d.alloc_f32(n * cols).unwrap();
        assert!(d.embed_rows(ty, &w, &ob, &gids, cols as u32, 1.0, n as u32).unwrap());
        for (t, &id) in ids.iter().enumerate() {
            d.embed_row(ty, &w, &at(&or, t * cols), id, cols as u32, 1.0).unwrap();
        }
        assert_bits(&format!("embed_rows {ty:?}"), &down(&d, &ob, n * cols), &down(&d, &or, n * cols));
    }
    // 4. Wide Q8_0 decode (n=1,2,3,4), wide Q8_0 segmented (256+4 x 8192), and small-M mmq8_q8_0_64x32 (260x2048, n=64)
    {
        let (r0, r1, cols) = (256usize, 4usize, 2048usize);
        let rows = r0 + r1;
        let rb = (cols / 32) * 34;
        let w = d.upload_u8(&rand_weights(T::Q8_0, rows, cols, 850)).unwrap();
        let x = up(&d, &rnd(64 * cols, 851));
        for n in [1usize, 2, 3, 4] {
            let yw = d.alloc_f32(n * rows).unwrap();
            let y0 = d.alloc_f32(n * r0).unwrap();
            let y1 = d.alloc_f32(n * r1).unwrap();
            d.launch_matvec_rows(&w, 0, T::Q8_0, rows as u32, cols as u32, &x, cols, &yw, rows, n).unwrap();
            if n == 1 {
                let segs = [(0usize, r0 as u32, y0.addr()), (r0 * rb, r1 as u32, y1.addr())];
                d.launch_matvec_segs(&w, T::Q8_0, cols as u32, &segs, &x).unwrap();
            } else {
                let segs = [(0usize, r0 as u32, y0.addr(), r0), (r0 * rb, r1 as u32, y1.addr(), r1)];
                assert!(d.launch_matvec_segs_rows(&w, T::Q8_0, cols as u32, &segs, &x, cols, n).unwrap());
            }
            let hw = down(&d, &yw, n * rows);
            let h0 = down(&d, &y0, n * r0);
            let h1 = down(&d, &y1, n * r1);
            for t in 0..n {
                close(&format!("q8_0_wide seg0 n={n} t={t}"), &h0[t * r0..(t + 1) * r0], &hw[t * rows..t * rows + r0], 1e-4);
                close(&format!("q8_0_wide seg1 n={n} t={t}"), &h1[t * r1..(t + 1) * r1], &hw[t * rows + r0..(t + 1) * rows], 1e-4);
            }
        }
        // Small-M mmq8_q8_0_64x32 (n=64) vs matvec reference
        let y_gemm = d.alloc_f32(64 * rows).unwrap();
        let y_ref = d.alloc_f32(64 * rows).unwrap();
        d.launch_matvec_rows(&w, 0, T::Q8_0, rows as u32, cols as u32, &x, cols, &y_gemm, rows, 64).unwrap();
        for t in 0..64 {
            d.launch_matvec(&w, 0, T::Q8_0, rows as u32, cols as u32, &at(&x, t * cols), &at(&y_ref, t * rows)).unwrap();
        }
        close_rms("mmq8_q8_0_64x32", &down(&d, &y_gemm, 64 * rows), &down(&d, &y_ref, 64 * rows), 3e-2);
    }
}

/// DP4A decode matvec (`rows >= 1024`, `n = 1..=4`) across Q6_K, Q4_K, Q5_K, Q8_0 matches FP32 matvec.
#[test]
fn dp4a_decode_all_quants_close_to_fp32() {
    use crate::backend::nvme_moe::gguf::GgmlType as T;
    let Some(d) = dev() else { return };
    for ty in [T::Q6K, T::Q4K, T::Q5K, T::Q8_0] {
        let (rows, cols) = (1024usize, 512usize);
        let w = d.upload_u8(&rand_weights(ty, rows, cols, 901)).unwrap();
        for n in [1usize, 2, 3, 4] {
            // 1. Exact check on q8-representable inputs (zero quantization noise → proves bit-exact formula)
            let r = rnd(n * cols, 910 + n as u64);
            let mut xq = vec![0.0f32; n * cols];
            for t in 0..n {
                for b in 0..cols / 32 {
                    let scale = (2.0f32).powi(-(((t + b) % 7) as i32));
                    for i in 0..32 {
                        let q = if i == (b % 32) { 127.0 } else { (r[t * cols + b * 32 + i] * 127.0).round() };
                        xq[t * cols + b * 32 + i] = q * scale;
                    }
                }
            }
            let gx = up(&d, &xq);
            let yb = d.alloc_f32(n * rows).unwrap();
            let yr = d.alloc_f32(n * rows).unwrap();
            d.launch_matvec_rows(&w, 0, ty, rows as u32, cols as u32, &gx, cols, &yb, rows, n).unwrap();
            for t in 0..n {
                d.launch_matvec(&w, 0, ty, rows as u32, cols as u32, &at(&gx, t * cols), &at(&yr, t * rows)).unwrap();
            }
            close_rms(&format!("dp4a exact {ty:?} n={n}"), &down(&d, &yb, n * rows), &down(&d, &yr, n * rows), 2e-4);

            // 2. Arbitrary float inputs (q8 quantization noise bound)
            let xf = up(&d, &r);
            d.launch_matvec_rows(&w, 0, ty, rows as u32, cols as u32, &xf, cols, &yb, rows, n).unwrap();
            for t in 0..n {
                d.launch_matvec(&w, 0, ty, rows as u32, cols as u32, &at(&xf, t * cols), &at(&yr, t * rows)).unwrap();
            }
            close_rms(&format!("dp4a float {ty:?} n={n}"), &down(&d, &yb, n * rows), &down(&d, &yr, n * rows), 3.5e-2);
        }
    }
}

/// Comprehensive multi-quant benchmark: dense decode (n=1,2), MoE dd2 (12 experts+shared),
/// and prefill GEMM (n=256,512) across Q4_K, Q5_K, Q6_K, Q8_0.
#[test]
#[ignore]
fn bench_multi_quant_all() {
    use crate::backend::nvme_moe::cache::SlotTensorOffsets;
    use crate::backend::nvme_moe::cuda::{DevAddr, ShexpFused};
    use crate::backend::nvme_moe::gguf::{GgmlType as T, TensorSliceRef};
    let Some(d) = dev() else { return };
    let ord = std::env::var("CMOD_CUDA_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    for ty in [T::Q4K, T::Q5K, T::Q6K, T::Q8_0] {
        let (be, bb) = ty.block_geometry().unwrap();
        let mat_bytes = |r: usize, c: usize| r * (c / be as usize) * bb as usize;
        // 1. Dense decode b=1, b=2 (rotated across 16 copies to defeat L2)
        for (rows, cols) in [(8192usize, 2048usize), (4096, 2048), (2048, 4096)] {
            let one = rand_weights(ty, rows, cols, 3);
            let copies = 16usize;
            let mut all = Vec::with_capacity(one.len() * copies);
            for _ in 0..copies {
                all.extend_from_slice(&one);
            }
            let w = d.upload_u8(&all).unwrap();
            for n in [1usize, 2] {
                let x = up(&d, &rnd(n * cols, 5));
                let y = d.alloc_f32(n * rows).unwrap();
                for i in 0..20 {
                    d.launch_matvec_rows(&w, (i % copies) * one.len(), ty, rows as u32, cols as u32, &x, cols, &y, rows, n).unwrap();
                }
                d.synchronize().unwrap();
                let iters = 300;
                let t = std::time::Instant::now();
                for i in 0..iters {
                    d.launch_matvec_rows(&w, (i % copies) * one.len(), ty, rows as u32, cols as u32, &x, cols, &y, rows, n).unwrap();
                }
                d.synchronize().unwrap();
                let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
                println!("DENSE {ty:?} {rows}x{cols} n={n}: {us:.1} us ({:.0} GB/s)", one.len() as f64 / us / 1e3);
            }
        }
        // 2. MoE dd2 (12 active experts + shared, 2 rows)
        {
            let (embd, ff, n_expert, k, n_rows, hc) = (2048usize, 512usize, 16usize, 8usize, 2usize, 4usize);
            let mat = mat_bytes(ff, embd);
            let md = CudaMoeDevice::new(ord, n_expert, 3 * mat, embd, ff).unwrap();
            let tref = |r: usize, c: usize| TensorSliceRef {
                shard_idx: 0,
                abs_offset: 0,
                byte_len: mat_bytes(r, c) as u64,
                cols: c as u32,
                rows: r as u32,
                ggml_type: ty,
            };
            let offsets = SlotTensorOffsets::SplitGateUp {
                gate_offset: 0,
                gate: tref(ff, embd),
                up_offset: mat,
                up: tref(ff, embd),
                down_offset: 2 * mat,
                down: tref(embd, ff),
            };
            let mut entries = Vec::new();
            for e in 0..n_expert {
                let mut data = rand_weights(ty, 2 * ff, embd, 100 + e as u64);
                data.extend(rand_weights(ty, embd, ff, 200 + e as u64));
                md.write_slot_for_test(e, &data, 0, e as u16).unwrap();
                entries.push((0usize, e, e, offsets));
            }
            let mut sw = rand_weights(ty, 2 * ff, embd, 801);
            sw.extend(rand_weights(ty, embd, ff, 803));
            let w = md.upload_u8(&sw).unwrap();
            let r = md.build_routed(1, n_expert, k, n_rows, &entries).unwrap();
            let gx = up(&md, &rnd(embd * n_rows, 5));
            let mut logits = vec![-5.0f32; n_expert * n_rows];
            (0..8).for_each(|e| logits[e] = 1.0 + e as f32 * 0.01);
            (4..12).for_each(|e| logits[n_expert + e] = 1.0 + e as f32 * 0.01);
            let glog = up(&md, &logits);
            md.router_topk(&r, &glog, n_rows as u32).unwrap();
            let (mid, sdown, ssc) = (md.alloc_f32(n_rows * ff).unwrap(), md.alloc_f32(n_rows * embd).unwrap(), up(&md, &rnd(n_rows, 7)));
            let (out, res, inj) = (md.alloc_f32(n_rows * embd).unwrap(), up(&md, &rnd(n_rows * hc * embd, 8)), up(&md, &rnd(n_rows * hc, 9)));
            let sh = ShexpFused { w: w.addr(), gate_off: 0, up_off: mat as u64, down_off: 2 * mat as u64, mid: mid.addr(), down_out: sdown.addr() };
            let run = || {
                let sa: Option<(&dyn DevAddr, &dyn DevAddr)> = Some((&sdown, &ssc));
                md.moe_experts_routed_tail(&r, 0, &gx, embd as u32, n_rows as u32, sa, Some(&sh), &out, &res, &inj, hc as u32).unwrap()
            };
            for _ in 0..30 { run(); }
            md.synchronize().unwrap();
            let iters = 1000;
            let t = std::time::Instant::now();
            for _ in 0..iters { run(); }
            md.synchronize().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let mb = 13.0 * 3.0 * mat as f64 / 1e6;
            println!("MOE_DD2 {ty:?} (12+1 exp, b=2): {us:.1} us ({:.0} GB/s)", mb * 1e3 / us);
        }
        // 3. Prefill GEMM n=256, 512 (8192x2048)
        {
            let (rows, cols) = (8192usize, 2048usize);
            let w = d.upload_u8(&rand_weights(ty, rows, cols, 9)).unwrap();
            for n in [256usize, 512] {
                let x = up(&d, &rnd(n * cols, 11));
                let y = d.alloc_f32(n * rows).unwrap();
                for _ in 0..10 {
                    d.launch_matvec_rows(&w, 0, ty, rows as u32, cols as u32, &x, cols, &y, rows, n).unwrap();
                }
                d.synchronize().unwrap();
                let iters = 100;
                let t = std::time::Instant::now();
                for _ in 0..iters {
                    d.launch_matvec_rows(&w, 0, ty, rows as u32, cols as u32, &x, cols, &y, rows, n).unwrap();
                }
                d.synchronize().unwrap();
                let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
                let tflops = 2.0 * rows as f64 * cols as f64 * n as f64 / (us * 1e6);
                println!("PREFILL {ty:?} {rows}x{cols} n={n}: {us:.1} us ({tflops:.1} TFLOPS)");
            }
        }
    }
}

/// Exact microsecond breakdown of every Qwen4-35B-A3B-Q6_K decode (n=2) & prefill (n=512) component
/// on the selected GPU (set `CMOD_CUDA_DEVICE=1` for RTX 3090, `0` for RTX 5080).
#[test]
#[ignore]
fn bench_qwen4_layer_parts() {
    use crate::backend::nvme_moe::cache::SlotTensorOffsets;
    use crate::backend::nvme_moe::cuda::{logits_topk_cand_len, DevAddr, ShexpFused};
    use crate::backend::nvme_moe::gguf::{GgmlType as T, TensorSliceRef};
    let Some(d) = dev() else { return };
    let ord = std::env::var("CMOD_CUDA_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    fn time_us<F: FnMut(usize)>(d: &CudaMoeDevice, iters: usize, mut f: F) -> f64 {
        for i in 0..20 { f(i); }
        d.synchronize().unwrap();
        let t = std::time::Instant::now();
        for i in 0..iters { f(i); }
        d.synchronize().unwrap();
        t.elapsed().as_secs_f64() * 1e6 / iters as f64
    }
    let bench_mv = |label: &str, ty: T, rows: usize, cols: usize, n: usize, copies: usize| {
        let one = rand_weights(ty, rows, cols, 17);
        let mut all = Vec::with_capacity(one.len() * copies);
        for _ in 0..copies { all.extend_from_slice(&one); }
        let w = d.upload_u8(&all).unwrap();
        let x = up(&d, &rnd(n * cols, 19));
        let y = d.alloc_f32(n * rows).unwrap();
        let us = time_us(&d, 300, |i| {
            d.launch_matvec_rows(&w, (i % copies) * one.len(), ty, rows as u32, cols as u32, &x, cols, &y, rows, n).unwrap();
        });
        let gbs = one.len() as f64 / us / 1e3;
        println!("PART {label:<28} ({ty:?} {rows}x{cols} n={n}): {us:6.1} us ({gbs:5.0} GB/s, {:.2} MB)", one.len() as f64 / 1e6);
    };
    // 1. HC down_inject (260x8192): BF16 vs Q8_0
    bench_mv("hc_down_inject BF16", T::BF16, 260, 8192, 2, 32);
    bench_mv("hc_down_inject Q8_0", T::Q8_0, 260, 8192, 2, 32);
    // 2. HC up_mix (8192x256): BF16 vs Q8_0
    for (label, ty) in [("hc_up_mix BF16", T::BF16), ("hc_up_mix Q8_0", T::Q8_0)] {
        let copies = 32usize;
        let one = rand_weights(ty, 8192, 256, 23);
        let mut all = Vec::with_capacity(one.len() * copies);
        for _ in 0..copies { all.extend_from_slice(&one); }
        let w = d.upload_u8(&all).unwrap();
        let lo = up(&d, &rnd(2 * 256, 24));
        let xn = up(&d, &rnd(2 * 8192, 25));
        let out = d.alloc_f32(2 * 2048).unwrap();
        let us = time_us(&d, 300, |i| {
            assert!(d.hc_up_mix_rows(&w, ((i % copies) * one.len()) as u64, ty, 256, &lo, 0.25, &xn, &out, 2048, 4, 2).unwrap());
        });
        println!("PART {label:<28} ({ty:?} 8192x256 n=2): {us:6.1} us ({:5.0} GB/s, {:.2} MB)", one.len() as f64 / us / 1e3, one.len() as f64 / 1e6);
    }
    // 3. Router (256x2048): F32 vs BF16 vs Q8_0
    bench_mv("ffn_gate_inp F32", T::F32, 256, 2048, 2, 32);
    bench_mv("ffn_gate_inp BF16", T::BF16, 256, 2048, 2, 32);
    bench_mv("ffn_gate_inp Q8_0", T::Q8_0, 256, 2048, 2, 32);
    // 4. Main dense Q6_K projections
    bench_mv("gdn_qkv_gate Q6_K", T::Q6K, 12288, 2048, 2, 8);
    bench_mv("gdn_ssm_out Q6_K", T::Q6K, 2048, 4096, 2, 16);
    bench_mv("qsa_attn_q Q6_K", T::Q6K, 8192, 2048, 2, 16);
    bench_mv("qsa_attn_out Q6_K", T::Q6K, 2048, 4096, 2, 16);
    // 5. GDN recurrent keep4 (ntok=2) + norm_gated_sigmoid
    {
        let (nk, nv, hd, ntok) = (16usize, 32usize, 128usize, 2usize);
        let qkv_stride = (2 * nk + nv) * hd;
        let qkv = up(&d, &rnd(ntok * qkv_stride, 31));
        let beta = up(&d, &vec![0.3f32; ntok * nv]);
        let gate = up(&d, &vec![-0.2f32; ntok * nv]);
        let copies = 16usize;
        let st_len = nv * hd * hd;
        let s_in = d.alloc_f32(copies * st_len).unwrap();
        let s_out0 = d.alloc_f32(copies * st_len).unwrap();
        let s_out1 = d.alloc_f32(copies * st_len).unwrap();
        let out = d.alloc_f32(ntok * nv * hd).unwrap();
        let us = time_us(&d, 300, |i| {
            let c = i % copies;
            let o0 = at(&s_out0, c * st_len).addr();
            let o1 = at(&s_out1, c * st_len).addr();
            assert!(d.gdn_recurrent_keep(&qkv, qkv_stride as u32, &beta, &gate, nv as u32, &at(&s_in, c * st_len), &[o0, o1], &out, (nv * hd) as u32, nk as u32, nv as u32, hd as u32).unwrap());
        });
        println!("PART {:<28} (32x128x128 n=2):    {us:6.1} us ({:5.0} GB/s)", "gdn_recurrent_keep4", (3.0 * st_len as f64 * 4.0) / us / 1e3);
        let z = up(&d, &rnd(ntok * nv * hd, 32));
        let nw = d.upload_u8(&f32_bytes(&rnd(hd, 33))).unwrap();
        let ng_y = d.alloc_f32(ntok * nv * hd).unwrap();
        let us_ng = time_us(&d, 500, |_| {
            d.gdn_norm_gated_sigmoid(&out, &nw, 0, &z, &ng_y, (ntok * nv) as u32, hd as u32, 1e-6).unwrap();
        });
        println!("PART {:<28} (64x128):            {us_ng:6.1} us", "gdn_norm_gated_sigmoid");
    }
    // 6. lm_head (248320x2048 Q6_K, n=2) & logits_topk (248320, 2 rows)
    {
        let (nv, embd) = (248320usize, 2048usize);
        let w = d.upload_u8(&rand_weights(T::Q6K, nv, embd, 41)).unwrap();
        let x = up(&d, &rnd(2 * embd, 42));
        let logits = d.alloc_f32(2 * nv).unwrap();
        let us_lm = time_us(&d, 100, |_| {
            d.launch_matvec_rows(&w, 0, T::Q6K, nv as u32, embd as u32, &x, embd, &logits, nv, 2).unwrap();
        });
        let mb = (nv * (embd / 256) * 210) as f64 / 1e6;
        println!("PART {:<28} (Q6_K 248320x2048 n=2): {us_lm:6.1} us ({:5.0} GB/s, {mb:.1} MB)", "lm_head", mb * 1e3 / us_lm);
        let cand = logits_topk_cand_len(nv as u32);
        let cv = d.alloc_f32(2 * cand).unwrap();
        let ci = d.alloc_u32(2 * cand).unwrap();
        let ov = d.alloc_f32(2 * 64).unwrap();
        let oi = d.alloc_u32(2 * 64).unwrap();
        let us_tk = time_us(&d, 300, |_| {
            d.logits_topk_rows(&logits, nv as u32, nv as u64, &cv, &ci, cand as u64, &ov, &oi, 20, 2).unwrap();
        });
        println!("PART {:<28} (248320 x 2 rows):   {us_tk:6.1} us", "logits_topk_rows_x2");
    }
    // 7. Prefill HC (n=512): BF16 vs Q8_0 for both 260x8192 and 8192x256
    for (label, ty, r, c) in [
        ("prefill hc_down BF16", T::BF16, 260usize, 8192usize),
        ("prefill hc_down Q8_0", T::Q8_0, 260, 8192),
        ("prefill hc_up BF16", T::BF16, 8192, 256),
        ("prefill hc_up Q8_0", T::Q8_0, 8192, 256),
    ] {
        let w = d.upload_u8(&rand_weights(ty, r, c, 51)).unwrap();
        let x = up(&d, &rnd(512 * c, 52));
        let y = d.alloc_f32(512 * r).unwrap();
        let us = time_us(&d, 100, |_| {
            d.launch_matvec_rows(&w, 0, ty, r as u32, c as u32, &x, c, &y, r, 512).unwrap();
        });
        let tflops = 2.0 * r as f64 * c as f64 * 512.0 / (us * 1e6);
        println!("PART {label:<28} ({ty:?} {r}x{c} n=512): {us:6.1} us ({tflops:5.1} TFLOPS)");
    }
    // 8. Prefill MoE grouped (n=512, 256 experts, top-k=8, Q6_K)
    {
        let (embd, ff, n_expert, k, n_rows) = (2048usize, 512usize, 256usize, 8usize, 512usize);
        let mat = ff * embd / 256 * 210;
        let md = CudaMoeDevice::new(ord, n_expert, 3 * mat, embd, ff).unwrap();
        let tref = |r: usize, c: usize| TensorSliceRef {
            shard_idx: 0, abs_offset: 0, byte_len: (r * c / 256 * 210) as u64,
            cols: c as u32, rows: r as u32, ggml_type: T::Q6K,
        };
        let offsets = SlotTensorOffsets::SplitGateUp {
            gate_offset: 0, gate: tref(ff, embd),
            up_offset: mat, up: tref(ff, embd),
            down_offset: 2 * mat, down: tref(embd, ff),
        };
        let one_exp = {
            let mut v = rand_weights(T::Q6K, 2 * ff, embd, 71);
            v.extend(rand_weights(T::Q6K, embd, ff, 72));
            v
        };
        let mut entries = Vec::with_capacity(n_expert);
        for e in 0..n_expert {
            md.write_slot_for_test(e, &one_exp, 0, e as u16).unwrap();
            entries.push((0usize, e, e, offsets));
        }
        let r = md.build_routed(1, n_expert, k, n_rows, &entries).unwrap();
        let gx = up(&md, &rnd(embd * n_rows, 73));
        let glog = up(&md, &rnd(n_expert * n_rows, 74));
        md.router_topk(&r, &glog, n_rows as u32).unwrap();
        let out = md.alloc_f32(embd * n_rows).unwrap();
        for _ in 0..5 { md.moe_experts_routed(&r, 0, &gx, &out, embd as u32, true, 0.0, n_rows as u32).unwrap(); }
        md.synchronize().unwrap();
        let iters = 30;
        let t = std::time::Instant::now();
        for _ in 0..iters { md.moe_experts_routed(&r, 0, &gx, &out, embd as u32, true, 0.0, n_rows as u32).unwrap(); }
        md.synchronize().unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("PART {:<28} (Q6_K 256exp k=8 n=512): {us:6.1} us ({:.2} ms)", "prefill_moe_grouped", us / 1e3);
    }
    let _ = ShexpFused { w: 0, gate_off: 0, up_off: 0, down_off: 0, mid: 0, down_out: 0 };
}

/// Device-side `d_pos` cached CUDA graph replay of QSA decode ops (`qsa_split_rows`,
/// `head_norm_rope_rows`, `kv_store_q8_rows`, `gqa_attention_q8_rows`) matches direct launches
/// bit-for-bit across advancing positions.
#[test]
fn dpos_qsa_graph_matches_direct() {
    let Some(d) = dev() else { return };
    let (nh, nkv, hd, max_seq, rows) = (16usize, 2usize, 256usize, 512usize, 2usize);
    let qd = nh * hd;
    let kvd = nkv * hd;
    let qnorm = f32_bytes(&rnd(hd, 301));
    let knorm = f32_bytes(&rnd(hd, 302));
    let mut wb = qnorm;
    let knoff = wb.len() as u64;
    wb.extend_from_slice(&knorm);
    let w = d.upload_u8(&wb).unwrap();
    let k_a = d.alloc_u8(nkv * max_seq * hd).unwrap();
    let ks_a = d.alloc_u16(nkv * max_seq * (hd / 32)).unwrap();
    let v_a = d.alloc_u8(nkv * max_seq * hd).unwrap();
    let vs_a = d.alloc_u16(nkv * max_seq * (hd / 32)).unwrap();
    let k_b = d.alloc_u8(nkv * max_seq * hd).unwrap();
    let ks_b = d.alloc_u16(nkv * max_seq * (hd / 32)).unwrap();
    let v_b = d.alloc_u8(nkv * max_seq * hd).unwrap();
    let vs_b = d.alloc_u16(nkv * max_seq * (hd / 32)).unwrap();
    let q_full = d.alloc_f32(rows * 2 * qd).unwrap();
    let q_a = d.alloc_f32(rows * qd).unwrap();
    let g_a = d.alloc_f32(rows * qd).unwrap();
    let kk_a = d.alloc_f32(rows * kvd).unwrap();
    let vv_a = d.alloc_f32(rows * kvd).unwrap();
    let out_a = d.alloc_f32(rows * qd).unwrap();
    let q_b = d.alloc_f32(rows * qd).unwrap();
    let g_b = d.alloc_f32(rows * qd).unwrap();
    let kk_b = d.alloc_f32(rows * kvd).unwrap();
    let vv_b = d.alloc_f32(rows * kvd).unwrap();
    let out_b = d.alloc_f32(rows * qd).unwrap();
    let scale = 1.0 / (hd as f32).sqrt();
    let key = 0x5A5A_0001u64;
    d.reserve_attn_partial(nh as u32, hd as u32).unwrap();
    for step in 0..5u32 {
        let pos0 = step * rows as u32;
        let qf = rnd(rows * 2 * qd, 400 + step as u64);
        let kh = rnd(rows * kvd, 500 + step as u64);
        let vh = rnd(rows * kvd, 600 + step as u64);
        d.htod_f32(&qf, &q_full).unwrap();
        d.htod_f32(&kh, &kk_a).unwrap();
        d.htod_f32(&vh, &vv_a).unwrap();
        d.htod_f32(&kh, &kk_b).unwrap();
        d.htod_f32(&vh, &vv_b).unwrap();
        // A: cached graph with device-side d_pos (captured once at step 0, replayed for steps 1..4)
        d.write_dpos(pos0).unwrap();
        if !d.launch_cached_graph(key).unwrap() {
            d.set_dpos_mode(true, 4, 0);
            d.capture_begin().unwrap();
            d.qsa_split_rows(&q_full, (2 * qd) as u64, &w, 0, &q_a, qd as u64, &g_a, qd as u64, nh as u32, hd as u32, pos0, 64, 1e6, 1e-6, rows as u32).unwrap();
            d.head_norm_rope_rows(&kk_a, kvd as u64, &w, Some(knoff), nkv as u32, hd as u32, pos0, 1e6, 1e-6, true, 64, rows as u32).unwrap();
            d.kv_store_q8_rows(&kk_a, &vv_a, kvd as u64, &k_a, &ks_a, &v_a, &vs_a, nkv as u32, hd as u32, max_seq as u32, pos0, None, rows as u32).unwrap();
            assert!(d.gqa_attention_q8_rows(&q_a, qd as u64, &k_a, &ks_a, &v_a, &vs_a, &out_a, qd as u64, nh as u32, nkv as u32, hd as u32, max_seq as u32, None, pos0, rows as u32, scale, None).unwrap());
            d.set_dpos_mode(false, 0, 0);
            d.capture_end_launch(key).unwrap();
        }
        // B: direct non-graph launch with same n_split=4
        d.set_dpos_mode(true, 4, 0);
        d.write_dpos(pos0).unwrap();
        d.qsa_split_rows(&q_full, (2 * qd) as u64, &w, 0, &q_b, qd as u64, &g_b, qd as u64, nh as u32, hd as u32, pos0, 64, 1e6, 1e-6, rows as u32).unwrap();
        d.head_norm_rope_rows(&kk_b, kvd as u64, &w, Some(knoff), nkv as u32, hd as u32, pos0, 1e6, 1e-6, true, 64, rows as u32).unwrap();
        d.kv_store_q8_rows(&kk_b, &vv_b, kvd as u64, &k_b, &ks_b, &v_b, &vs_b, nkv as u32, hd as u32, max_seq as u32, pos0, None, rows as u32).unwrap();
        assert!(d.gqa_attention_q8_rows(&q_b, qd as u64, &k_b, &ks_b, &v_b, &vs_b, &out_b, qd as u64, nh as u32, nkv as u32, hd as u32, max_seq as u32, None, pos0, rows as u32, scale, None).unwrap());
        d.set_dpos_mode(false, 0, 0);
        assert_bits(&format!("dpos qsa out step {step}"), &down(&d, &out_a, rows * qd), &down(&d, &out_b, rows * qd));
    }
}
