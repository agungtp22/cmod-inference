# Roadmap cmod-inference — backend nvme-moe

Fokus: Qwen4-35B-A3B di RTX 5080 (sm_120, 16 GB) + RTX 3090 (sm_86, 24 GB), layer dibagi 16/24.
Isinya ada dua bagian: format kuantisasi (INT8, FP8, MXFP4/NVFP4 native, format di luar GGUF) dan
kecepatan (prefill, decode, context).

Angka bertanda *diukur* berasal dari benchmark di mesin dev. Angka bertanda *perkiraan* belum diukur.
Mesin dev punya RAM host yang rusak (bit flip, segfault acak). Satu hasil yang janggal harus diulang
dulu sebelum dipercaya (lihat G5).

## Posisi sekarang (2026-12-09)

| | Q6_K (yang di-serve) | UD-Q5_K_XL / UD-Q4_K_M | llama.cpp Q4_K_M (pembanding) |
|---|---|---|---|
| Decode, 1 user, MTP draft 1 | **~240–247 tok/s** | ~141–144 tok/s (tanpa MTP; ~240–255 dengan MTP) | 125–139 tok/s |
| Prefill, prompt 6.2K | **1.32–1.34 s (~4,669 tok/s)** | 1.53–1.56 s (~4,000–4,048 tok/s) | ~5240 tok/s |
| Prefill, prompt 13.7K | **2.84 s (~4,841 tok/s)** | 3.23–3.26 s (~4,211–4,253 tok/s) | — |
| Context | 128K, KV pool dibagi 4 slot (hybrid Q8_0/F16) | sama | 16K (yang diuji) |

Pembanding llama.cpp memuat seluruh model di VRAM dengan context 16K. cmod menyimpan semua expert di
VRAM dengan context 128K × 4 slot, jadi perbandingannya tidak sepenuhnya setara.

### Sudah selesai

- **Multi-User Serving Hardening, P7.6 PLE Fusion, & P7.1 Expert Parallel (`--parallel pp|ep`) (2026-12-15):**
  - **KV-Aware Admission Control + Per-User KV Cache Quota + Per-Tenant Observability (`/metrics`):** worker mengantrekan job yang belum muat di KV pool (`CMOD_QWEN4_KV_ADMISSION=1`, anti-preemption thrashing, anti-starvation aging, no head-of-line blocking), membatasi kuota per-tenant saat multi-user (`CMOD_QWEN4_USER_KV_QUOTA_PCT=70`, solo tetap boleh burst 100%), isolasi prefix cache per-tenant, serta metrik Prometheus `cmod_inference_kv_pool_*` dan `cmod_inference_tenant_*`.
  - **P7.6 Fused PLE Kernels (`CMOD_PLE_FUSED=0`: off):** `ple_norm_gate_norm` (4 launch PLE → 1 launch) dan `add_three_rmsnorm` (`add_three + pre-attention rmsnorm`), menurunkan startup self-check `293 → 223 ms` dan short prefill `114 → 83 ms`, decode stabil **264–272 tok/s** di `Q6_K` (`~4,500–4,800 tok/s` prefill 20K–100K token).
  - **P7.1 Asymmetric Expert Parallel (`--parallel ep`, `CMOD_PARALLEL=ep`, `CMOD_EP_SPLIT`):** mendukung CUDA P2P otomatis (`cuMemcpyPeerAsync` + cross-stream event untuk 2× GPU P2P seperti 2× RTX 5090) dan fallback pinned host staging. *Diukur* di 5080 + 3090 (`p2p=false`, PCIe Gen3 x4, split `88/168`, Q6_K): lulus semua self-check (`185 ms`), short prefill `55 ms`, decode `233 tok/s`, prefill 20K `2,205 tok/s` — default tetap `--parallel pp` yang lebih cepat di rig 5080+3090.
- **Prefill +28% (`3,644 → 4,669 tok/s` di 6.2K, `3,794 → 4,841 tok/s` di 13.7K) & Decode +14% (`212.6 → 242–247 tok/s`) + dukungan penuh multi-kuantisasi (`Q6_K`, `Q8_0`, `Q5_K`, `Q4_K` + 23 tipe GGUF):**
  - **Multi-quant Int8 MMQ (`Q6_K`, `Q8_0`, `Q4_K`, `Q5_K`) + Dynamic-Warp `128×32` + Shared `quant_q8_32`:** `quant_q8_32` kini menghasilkan exact FP32 sum (`Q8_1`) untuk `Q4_K`/`Q5_K` dengan zero-centering (`q - 8` / `q - 16`) sehingga galat kuantisasi SwiGLU turun ~2×; `mmgq8_*_128x32` memakai dynamic warp mapping saat `ntok <= 16` (0 warp terbuang); `mvr_segs` dan `routed_down` (`gate`+`up`) berbagi 1 `quant_q8_32` (memangkas >50% launch); mempercepat MTP `Q8_0` pada Q6_K (`60 → ~18 ms`) serta prefill `UD-Q5_K_XL` & `UD-Q4_K_M` ke **4,000–4,250 tok/s**.
  - **Batched `depthwise_conv1d_rows` / `keep` (PLE), `mm_f32_simt_64x64` + `thin`, & Multi-Quant `embed_rows`:** memangkas ~9,700 launch `depthwise_conv1d_step` saat prefill 13.7K menjadi ~19 launch; GEMM FP32 eksak tile `64×64` + jalur `rows <= 8` (`shexp_gate_inp`); `embed_rows` kini mendukung seluruh 23 tipe GGUF (`embq_*_rows`).
  - **Decode Multi-Quant & Pipeline Kernel:** pipelined `hc_up_mix_bf16` (4 stream paralel di `hc=4, cols=256`) + fused `hc_up_mix_q8_0_r{1..4}`; single-`x`-load pipelined `q6k_dd_gu_rows`; kernel tuned lengkap (`matvec`, `b2..32`, `seg_b2..4`, `multi_dd2/dd` + `_gu`/`_sh`) untuk **`Q5_K`** dan **`Q8_0`** (termasuk MTP `Q8_0`) serta `mvq_*_b2` generik untuk seluruh 23 tipe GGUF.
  - **Zero-Syscall `mmap` PLE + Background Page-Cache Warmup (`CMOD_PLE_WARM=0`: off) & `CMOD_MTP_GRAPH` (default on):** `ple_ms` decode turun ke **1.4–2.5 ms** saat warm; 1-layer `mtp_pass` di-capture sebagai 1 CUDA graph (`mtp_catchup_ms` decode `124 → 117 ms`).
  - **NVRTC per arsitektur GPU** (`compile_ptx_for_device`, `CMOD_NVRTC_ARCH`): compile native `compute_86` (RTX 3090) dan `compute_120` (RTX 5080) dengan fallback ke `compute_80`.
  - **Native BF16 Tensor Core MMA** (`mma.sync ... f32.bf16.bf16.f32`) untuk `mm_bf16_tc`, `mm_bf16_tc_splitk`, dan `mm_hc_up_mix_bf16` (menghapus konversi BF16→F16 dan dynamic scale `Xsc`).
  - **Tile MMQ8 Q6_K lebih besar** (`mmq8_q6_k_128x64` dense, `mmgq8_q6_k_128x32` routed experts; `CMOD_MMQ8_BIG=0` mematikan).
  - **Batched `embed_rows` + coalesced `dtod_f32` di `enqueue_step` & `mtp_pass`:** memangkas ~1,024 launch/copy per chunk prefill menjadi 3 launch sehingga stream pushbuffer tidak macet (`mtp_catchup_ms` saat prefill turun `2,202 → 33–44 ms`).
  - **KV Cache Q8_0 (P2.4) + Rebalance Layer Otomatis `24/16 → 21/19` (P7.7):** mode default `CMOD_KV_Q8=auto` memakai Q8_0 (termasuk prompt attention tensor core `attn_gqa8_tc_q8_rows_partial`) di GPU <=20 GB (5080) dan F16 di 3090/MTP agar acceptance MTP tetap ~84% sementara 5080 muat 19 layer (`CMOD_KV_Q8=all` untuk 100% Q8_0 / `1,498 MB` pool, `0` untuk F16). Speed balance (`CMOD_BALANCE_SPEED=0` mematikan, `CMOD_GPU_RESERVE_MB` default `160`).
  - **MTP draft vocab default 65,536** (`CMOD_QWEN4_MTP_VOCAB`, `0` = full vocab): memangkas baca bobot head MTP ~3.8× (`mtp_catchup_ms` decode `202 → 124 ms`) tanpa menurunkan acceptance rate.
  - **Stabilitas serving:** perbaiki bug `run_ahead` yang tidak menghentikan prefill saat klien disconnect (`!s.tx.is_closed()`) dan perbaiki pelaporan `reusedTokens` di telemetry/TUI.
- **Prefill Q6_K 8.41 → 2.52 s** untuk prompt 6.7K token. Prompt 12.3K: 6.41 → 4.84 s. Prompt 15.2K:
  8.03 → 6.05 s. Tiap langkah bisa dimatikan lewat env.
  - GEMM tensor-core untuk BF16 di semua jumlah baris dan untuk F16 (blok MTP).
  - QSA attention, lightning indexer, dan GDN conv prep dibatch per prompt (`CMOD_QWEN4_QSA_ROWS=0`).
  - Split-K untuk matriks BF16 dengan baris sedikit (`CMOD_SPLITK=0`).
  - GEMM FP32 bertile untuk router dan shared-expert gate, presisi FP32 penuh (`CMOD_F32_GEMM=0`).
  - **Run-ahead** (`CMOD_QWEN4_RUN_AHEAD=0`): chunk prompt berikutnya masuk ke grup step kedua
    selagi chunk sebelumnya masih jalan. 5080 mengerjakan chunk k+1 selagi 3090 di chunk k, dengan
    batch 512 penuh. Langkah ini sendiri memberi 3.29 → 2.52 s.
- **Filter huruf non-Latin di sampler** (`CMOD_SCRIPT_FILTER=0` mematikan). Token yang memuat huruf
  Han/kana/hangul, Kiril, Arab, Ibrani, Indic/Thai, dan sejenisnya (termasuk potongan byte UTF-8)
  dibuang dari kandidat. Pengecualian: huruf itu muncul di percakapan, atau bahasa/aksaranya disebut
  ("Mandarin", "hiragana", "Arab", "Rusia", …). Latin, Yunani, simbol, dan emoji tidak disentuh.
  Selipan kata Inggris tidak difilter.
- **Self-check saat startup**: 3 prompt greedy dengan jawaban pasti sebelum port dibuka. Kalau gagal,
  server keluar dan systemd memulai ulang; setelah 3 kali gagal, server tetap melayani dengan ERROR.
  Tujuannya menangkap bobot yang rusak di RAM saat disalin ke VRAM (`CMOD_SELFCHECK=0` mematikan).
- **Decode +6% (~214 → ~227 tok/s, rata-rata 3 prompt × 400 token):** matvec segmented untuk 2–4
  baris (`matvec_*_seg_b*`; `CMOD_SEG_ROWS=0`), sehingga hc down+inject, qkv+gate GDN, beta+alpha,
  dan router + gate shared expert (kini dipack bersebelahan) masing-masing satu launch. Prep conv GDN
  untuk semua baris decode dalam satu launch dengan state tiap baris (`gdn_prep_conv_l2_keep`;
  `CMOD_GDN_PREP_KEEP=0`). Matvec Q6_K dua baris per warp untuk 2–4 token (`matvec_q6_k_r2_b*`;
  `CMOD_Q6K_R2=0`): di 3090 matvec batch terikat L1 pada x (4 byte per 0.82 byte bobot), x kini
  dibaca sekali untuk dua baris. Semua bit-identik dengan jalur lama.
- **Prefill −8–11%:** skor indexer prompt per tile 8 baris × 64 blok (`idx_score_rows_t`;
  `CMOD_IDX_TILE=0`), 15.7K 4.85 → 4.56 s. Biaya ini kuadratik terhadap panjang prompt, jadi
  gain-nya makin besar untuk prompt panjang. GEMM F16 blok MTP lewat tata letak tensor core BF16
  (`mm_f16_tc`, `mm_hc_up_mix_f16`; `CMOD_F16_TC=0`), −4%. Total 9K 2.75 → 2.53 s, 15.7K 4.87 →
  4.37 s, 19K 6.05 → 5.37 s.
- **GDN recurrent prompt, beberapa baris state per thread** (`gdn_recurrent_rows128`;
  `CMOD_GDN_ROWS=0` kembali ke satu warp per baris). Kernel lama terikat bandwidth L1: setiap
  baris state memuat ulang k dan q (1 KB per baris per token, 4 MB per token). Kini satu thread
  memegang 4 baris × 8 kolom (16 lane per grup), sehingga k/q dimuat sekali per 4 baris; satu
  putaran reduksi per token (`y = decay·(s·q) + d·(k·q)`). *Diukur* (512 token): 3090 1.61 →
  0.64 µs/token, 5080 1.00 → 0.41. Prefill 6.7K 1.97 → 1.85 s, 12.3K 3.77 → 3.57 s, 15.2K
  4.72 → 4.47 s.
- **Attention prompt di tensor core** (`attn_gqa8_tc_rows_partial`; `CMOD_ATTN_TC=0` kembali ke
  kernel f32): 8 head query satu grup GQA menjadi baris M dari `mma m16n8k16`, sehingga seleksi
  indexer per baris tetap dipakai apa adanya. Di 3090 355 → 126 ms. Prefill 6.7K 2.18 → 1.97 s,
  12.3K 4.17 → 3.77 s, 15.2K 5.24 → 4.72 s. Kernel lama terikat instruksi (~250 per sel KV per
  warp), bukan bandwidth.
- **int8 MMQ untuk GEMM Q6_K prefill** (`mmq8_q6_k`, `mmgq8_q6_k`; `CMOD_MMQ8=0` kembali ke f16):
  prefill 6.7K 2.52 → 2.18 s, 12.3K 4.84 → 4.17 s, 15.2K 6.05 → 5.24 s. Di 3090 GEMM dense 535 →
  340 ms dan GEMM expert 559 → 387 ms. Galat x int8 per 32: rms 0.37% dari keluaran (f16: 0.03%),
  jauh di bawah galat bobot Q6_K sendiri. Needle dan A/B jawaban greedy tetap benar.
- **Kernel Q4_K khusus** (matvec, batch, segmented, routed expert dd/gu + shared expert, kernel
  bentuk hc_*): decode Q4_K_M 84 → 200 tok/s (`CMOD_Q4K_TUNED=0` untuk jalur generik).
- **Decode Q6_K ~198 tok/s:** fusi gate+up+swiglu dan shared expert ke launch expert, `hc rows`,
  GDN keep.
- **Server:** body request sampai 64 MB (`CMOD_MAX_BODY_MB`). Sebelumnya batas 2 MB membuat Zed
  menampilkan "context too large".

### Sudah dicoba dan ditolak

Ini dicatat supaya tidak diulang tanpa alasan baru.

| Ide | Hasil (diukur) |
|---|---|
| dp4a matvec Q6_K untuk decode (x int8 per 32) | Kernelnya sendiri 5–10% lebih cepat di 3090, tapi dengan launch kuantisasi x jadi 0.91–0.96×. Di 5080 tidak ada gain. Galat relatif ~1e-2. |
| MTP `--draft-max 2` | 160–162 tok/s vs ~180 dengan draft 1. Verify 3 baris mahal, draft kedua hanya ~58% diterima. |
| `--draft-max 3` | 5080 kekurangan 5 slot expert, sehingga routing di GPU hilang. |
| Rows-per-warp 2–4 untuk kernel expert dd/gu dan `matvec_q6_k_b2` | Di microbench 5080 tampak cepat karena bobot muat di L2 64 MB. Di produksi lebih lambat di kedua GPU. |
| Whole-stage CUDA Graph (`CMOD_STAGE_GRAPH=1`, 2 graph/step vs 40 per-layer) | `enqueue_ms` tetap ~215 ms karena `cuGraphExecUpdate_v2` tetap O(jumlah kernel ~800), dan justru sedikit memperlambat `wait_ms` karena GPU 1 menunggu capture 21 layer selesai sebelum mulai. Disimpan di balik flag `CMOD_STAGE_GRAPH=1` (default off). |
| Matikan micro-batch pipeline saja (`CMOD_QWEN4_NO_PIPELINE=1`) | Prefill 3351 vs 3285 ms, tidak ada untung. Run-ahead (di atas) yang menggabungkan keduanya. |

## Status tipe GGUF

Snapshot di commit 7f2c0f8, dihitung dari `gguf.rs` (parse), makro `QT_FOR_EACH` /
`QT_FOR_EACH_MMA` di `cuda_quant.cuh` (CUDA), dan `metal.rs`. Q6_K dan BF16 punya GEMM sendiri di
luar makro MMA. F32 punya GEMM FP32 untuk prefill, tapi tidak lewat tensor core.

| Tipe | ID | Kategori | Parse | CUDA matvec | CUDA MMA | Metal |
|---|---|---|---|---|---|---|
| F32 | 0 | float | ya | ya | -- | ya |
| F16 | 1 | float | ya | ya | ya | -- |
| BF16 | 30 | float | ya | ya | ya | ya |
| Q8_0 | 8 | int8 | ya | ya | ya | ya |
| I8 | 24 | int8 | ya | -- | -- | -- |
| Q4_0 | 2 | legacy | ya | ya | ya | -- |
| Q4_1 | 3 | legacy | ya | ya | ya | -- |
| Q5_0 | 6 | legacy | ya | ya | ya | -- |
| Q5_1 | 7 | legacy | ya | ya | ya | ya |
| Q2_K | 10 | k-quant | ya | ya | ya | -- |
| Q3_K | 11 | k-quant | ya | ya | ya | -- |
| Q4_K | 12 | k-quant | ya | ya | ya | ya |
| Q5_K | 13 | k-quant | ya | ya | ya | ya |
| Q6_K | 14 | k-quant | ya | ya | ya | ya |
| IQ1_S | 19 | i-quant | ya | ya | ya | -- |
| IQ1_M | 29 | i-quant | ya | ya | ya | -- |
| IQ2_XXS | 16 | i-quant | ya | ya | ya | -- |
| IQ2_XS | 17 | i-quant | ya | ya | ya | -- |
| IQ2_S | 22 | i-quant | ya | ya | ya | -- |
| IQ3_XXS | 18 | i-quant | ya | ya | ya | -- |
| IQ3_S | 21 | i-quant | ya | ya | ya | ya |
| IQ4_NL | 20 | i-quant | ya | ya | ya | ya |
| IQ4_XS | 23 | i-quant | ya | ya | ya | -- |
| TQ1_0 | 34 | ternary | ya | -- | -- | -- |
| TQ2_0 | 35 | ternary | ya | -- | -- | -- |
| Q1_0 | 41 | low-bit | -- | -- | -- | -- |
| Q2_0 | 42 | low-bit | ya | -- | -- | -- |
| MXFP4 | 39 | fp4 | ya | ya | ya | -- |
| NVFP4 | 40 | fp4 | -- | -- | -- | -- |
| MXFP8 / F8_E4M3 | 43 | fp8 | -- | -- | -- | -- |

Total: kernel CUDA 23/30 tipe, MMA 22/30, Metal 9/30. Hanya Qwen4 Q6_K dan Q4_K_M yang sudah diuji
end-to-end. Modul MMA di-compile NVRTC untuk `compute_80` saja (`cuda.rs`), dan semua tipe di-dequant
ke f16 (`mma.sync m16n8k16`). Belum ada jalur tensor-core INT8, FP8 atau FP4 native.

### Jalur native per GPU di mesin ini

| GPU | SM | INT8 MMA | FP8 MMA | FP4 MMA | Catatan |
|---|---|---|---|---|---|
| RTX 5080 | sm_120 | ya | ya | ya | FP4 blockscale butuh `sm_120a` |
| RTX 3090 | sm_86 | ya | -- | -- | FP8/FP4 hanya lewat dequant |

Karena GPU-nya campuran, kernel harus dipilih per GPU. Expert FP8/FP4 sebaiknya ditempatkan di GPU
yang punya tensor core-nya (P6.1).

## Fase

### P0 — Fondasi (prasyarat fase format)

- **P0.1** `GgmlType`: tambah NVFP4 (40) dan Q1_0 (41), termasuk `byte_size` keduanya.
- **P0.2** ID 43 ambigu: di ggml upstream artinya MXFP8 (E4M3 + skala E8M0), di
  `third_party/llama-cpp-sys-2` artinya F8_E4M3. Tentukan dari versi/metadata GGUF, dan tolak dengan
  pesan jelas kalau tidak bisa dipastikan.
- **P0.3** Compile NVRTC per arsitektur: `compute_80` (dasar), `compute_86`, `compute_89` (FP8),
  `sm_120a` (FP4 blockscale). Modul dipilih per device saat runtime, dengan fallback ke `compute_80`.
- **P0.4** Harness kebenaran per tipe: dequant cmod vs referensi (gguf-py / llama.cpp) bit-exact,
  matvec dan MMA vs dequant→f32 (toleransi relatif), dijalankan di tiap GPU.
- **P0.5** Harness kualitas: KLD + PPL vs BF16 di wikitext-2, plus tok/s prefill dan decode dengan
  llama-bench sebagai pembanding. Baseline per tipe disimpan di `tests/`. **Prioritas:** KLD Q4_K_M
  belum pernah diukur, padahal file yang diuji hasil requant dari Q6_K (dua kali kuantisasi).
- **P0.6** `cmod-inference scan` dan `--verify-model` melaporkan tipe yang belum didukung sebelum load.

### P1 — Lengkapi tipe GGUF yang sudah dikenali

- **P1.1** Kernel CUDA untuk TQ1_0, TQ2_0, Q2_0 (sudah di-parse, belum ada kernel) dan Q1_0.
- **P1.2** Paritas Metal: 14 tipe yang ada di CUDA tapi belum di Metal (F16, Q4_0/1, Q5_0, Q2_K,
  Q3_K, semua IQ1/IQ2, IQ3_XXS, IQ4_XS, MXFP4). Jalur Metal belum pernah diverifikasi di hardware.
- **P1.3** GEMM Q6_K dan BF16 masih di luar `QT_FOR_EACH_MMA`. Samakan antarmukanya.

### P2 — INT8 (Turing ke atas, termasuk RTX 3090)

- **P2.1 int8 MMQ untuk prefill — selesai untuk Q6_K** (lihat "Sudah selesai"). Sisa: tile lebih besar
  untuk GEMM dense (sekarang ~35 TOPS di 3090, jauh dari puncak int8); GEMM expert sudah ~63%
  bandwidth. Q4_K dan Q8_0 masih lewat jalur f16 generik. Catatan awal sebelum dikerjakan: Aktivasi dikuantisasi
  ke Q8_1 (per blok 32), lalu `mma.sync` s8 untuk Q6_K, Q4_K dan Q8_0 (pola MMQ llama.cpp). GEMM
  Q6_K memakan ~1.86 s waktu kernel dari prefill 6.7K (*diukur*: `mmg_q6_k_tc` 1053 ms +
  `mm_q6_k_tc` 812 ms). Yang dense (`mm_q6_k_tc`) terikat compute. Di GeForce, f16 dengan
  akumulasi f32 berjalan setengah kecepatan, sedangkan int8 tidak, dan di sinilah llama.cpp unggul.
  Grouped expert GEMM (`mmg`) lebih terikat bandwidth, jadi gain-nya lebih kecil di sana.
  *Perkiraan:* GEMM dense 1.5–2× lebih cepat, terutama di 3090.
- **P2.2** dp4a matvec untuk decode: **ditolak** (lihat tabel "sudah dicoba"). Buka lagi hanya kalau
  kuantisasi x bisa difusikan ke kernel sebelumnya.
- **P2.3** Tipe I8 (24) + skala per kanal sebagai format W8A8 murni.
- **P2.4 KV cache INT8 (q8_0) di nvme-moe.** Selain menghemat VRAM, ini jalan menuju context di atas
  128K. KV pool sekarang 2.8 GB untuk 131K token dan 5080 tidak punya ruang tersisa.

### P3 — FP8 (E4M3 / E5M2; Ada sm_89 ke atas: RTX 5080 ya, RTX 3090 fallback)

- **P3.1** Dequant + matvec untuk tipe ID 43 (setelah P0.2) dan bobot FP8 dengan skala per tensor
  atau per blok.
- **P3.2** `mma.sync kind::f8f6f4` / e4m3 untuk prefill. Fallback dequant→f16 di sm_80/86.
- **P3.3** KV cache FP8 (E4M3) sebagai opsi `--kv-cache-quant fp8` (alternatif P2.4 khusus 5080).
- **P3.4** Aktivasi FP8 dinamis (W8A8-FP8) untuk lapisan attention dan shared expert.

### P4 — FP4: MXFP4 & NVFP4 native (Blackwell sm_100/sm_120)

- **P4.1** NVFP4 (40): dequant, matvec, dan MMA lewat dequant→f16 di semua GPU (blok 16, skala E4M3
  + global FP32).
- **P4.2** MXFP4: sekarang lewat dequant→f16. Tambah jalur tensor-core native
  `mma.sync ...kind::mxf4nvf4.block_scale` di sm_120a.
- **P4.3** NVFP4 native di jalur yang sama (skala E4M3 block_scale).
- **P4.4** Aktivasi FP4/FP8 (W4A4 / W4A8) opsional di balik flag. Ukur KLD sebelum dijadikan default.
- **P4.5** Expert streaming NVMe: FP4 sekitar 3.5× lebih sedikit byte dibanding BF16. Ukur dampaknya
  ke hit-rate `--vram-cache-mb` dan `nvme-bench`.

### P5 — Format di luar GGUF

- **P5.1** Loader safetensors (header + mmap) untuk checkpoint HF yang sudah dikuantisasi.
- **P5.2** INT4 AWQ / GPTQ (W4A16, group 128): kernel gaya Marlin untuk Ampere ke atas.
- **P5.3** compressed-tensors / ModelOpt: FP8 per tensor dan NVFP4 dari checkpoint resmi NVIDIA.
- **P5.4** Alternatif lebih murah: konversi ke GGUF saat load (di-cache di `--models-dir`), sehingga
  kernelnya tetap satu.
- **P5.5** Selaraskan teks rekomendasi di `hardware.rs` / `presets.rs` dengan apa yang benar-benar
  didukung. Sekarang FP8/AWQ/INT4 hanya muncul sebagai rekomendasi untuk backend vllm.

### P6 — Multi-GPU campuran

- **P6.1** `placement.rs`: tempatkan tensor sesuai kemampuan GPU (FP4/FP8 → sm_120, INT8 → sm_86).
- **P6.2** Pemilihan kernel per (tipe × GPU) saat runtime, dicatat di log startup dan `cmod top`.
- **P6.3** Uji split 5080 + 3090 dengan model bertipe campuran (mis. UD-Q4_K_XL) di setiap kombinasi.

### P7 — Decode lebih cepat

Baseline (*diukur*, Q6_K, MTP draft 1): ~213–232 tok/s (2026-12-09 sore). Sebelum itu ~198–207 tok/s
dengan satu langkah decode ~8.6 ms untuk ~1.8 token. 3090 sibuk ~5.5 ms dan 5080 ~2.35 ms, bergantian. Batas bandwidth Q6_K ~2.6 ms per token.
Angka profil diambil dengan nsys `--cuda-graph-trace=node`, yang membesar-besarkan overhead kernel
kecil, jadi ukur ulang tanpa nsys untuk baseline akhir.

- **P7.1 Expert parallel antar GPU.** Expert tiap layer dibagi ke 5080 dan 3090 supaya keduanya
  bekerja serentak (waktu ≈ maksimum, bukan jumlah), lalu hidden state di-reduce per layer lewat
  PCIe. *Perkiraan:* 1.4–1.6×. Butuh P6.1. Ini item decode terbesar yang tersisa.
- **P7.2** Default 4-bit: kecil hasilnya. Q4_K_M dengan kernel khusus 200 tok/s vs Q6_K 188 tok/s
  (*diukur*, ~1.06×), karena decode tidak murni terikat bandwidth. Baru layak setelah KLD diukur (P0.5)
  dan kalau VRAM yang dibebaskan dipakai untuk P7.7.
- **P7.3** dp4a: ditolak (lihat P2.2).
- **P7.4** Sampling sudah di GPU: top-k dihitung di GPU dan hanya 20 kandidat yang disalin ke host
  (penalti diterapkan di host pada kandidat itu). Sisa transfer D2H per langkah kemungkinan berasal
  dari perpindahan antar GPU lewat pinned host memory. Ukur dulu sebelum dikerjakan.
- **P7.5** `--draft-max` 2–3: ditolak (lihat tabel). Opsi yang masih terbuka: draft adaptif per
  acceptance rate, hanya kalau verify 3 baris bisa dibuat jauh lebih murah.
- **P7.6** Fusion kernel (sebagian selesai: matvec segmented 2–4 baris, prep GDN keep): ~800 kernel per langkah (3090 ~510, 5080 ~314). Gabungkan rmsnorm→matvec,
  rantai GDN (prep/conv/l2/recurrent), dan moe_tail + combine. *Perkiraan:* 5–15%.
- **P7.7** Seimbangkan split layer. 3090 memegang 24/40 layer dan ~1.5× lebih lambat per layer
  (*diukur* saat prefill: sibuk 2.6 s vs 1.0 s di 5080). Pindahkan layer ke 5080 kalau VRAM-nya lepas
  (P2.4 atau P7.2). Ini membantu prefill dan decode sekaligus.
- **P7.8** JIT NVRTC dengan dimensi model sebagai konstanta dan arch yang tepat (sm_120a / sm_86),
  lihat P0.3.

Target gabungan: 300–400 tok/s untuk satu user.

### P8 — Prefill dan serving

Baseline (*diukur*): 1.85 s untuk 6.7K token (sebelum GDN baru: 3090 sibuk 1.79 s dari 2.02 s), jadi
semua gain harus datang dari 3090. Di 3090: GEMM expert int8 390 ms, GEMM dense int8 343 ms, GDN
recurrent ~90 ms (dulu 186),
attention prompt 126 ms, hc_up_mix BF16 88 ms, split-K BF16 83 ms, MTP F16 83 ms. Pembanding
llama.cpp ~5240 tok/s (model penuh di VRAM).

- **P8.1** int8 MMQ: selesai untuk Q6_K (P2.1).
- **P8.2** ~~Attention prompt dengan tensor core~~ **selesai** (lihat "Sudah selesai"). Sisa: K/V
  dimuat sinkron per warp; `cp.async` + double buffer bisa memberi sedikit lagi.
- **P8.3** GDN recurrent untuk prompt: tata letak baru sudah 2.5× (lihat "Sudah selesai"). Sisa:
  bentuk chunked (WY, matmul di tensor core per chunk 64 token) bisa memotong lagi ~60 ms di 3090,
  tapi pekerjaannya besar.
- **P8.4** ~~Fairness prefill~~ **selesai.** Prompt milik grup diurutkan berdasarkan sisa token
  terkecil. Prompt yang 10 s tidak mendapat baris (`PREFILL_AGE`) didahulukan lagi supaya tidak
  kelaparan. *Diukur:* request 40 token di belakang prompt 12.3K + 15.2K turun dari 8.8 s ke 0.65 s
  sebelum token pertama. Kedua prompt panjang hanya 2–4% lebih lambat.
- **P8.4b** Saat ada yang sedang decode, prefill dibatasi 8 baris per step
  (`CMOD_QWEN4_PREFILL_ROWS_MIXED`). Batas ini juga berlaku untuk grup yang tidak punya baris decode,
  sehingga prompt panjang merayap selama user lain sedang menerima jawaban. Cari titik tengah antara
  tok/s decode dan kecepatan prefill (ukur dulu).
- **P8.5** Context di atas 128K: butuh P2.4 / P3.3 (KV cache lebih kecil). Klien seperti Zed tetap
  harus diset sesuai batas server yang sebenarnya (`max_tokens: 131072`). Kalau tidak, auto-compaction
  di server diam-diam membuang pesan lama dan prefix cache tidak terpakai.
- **P8.6** Dorong lebih jauh pipeline run-ahead: GPU 3090 masih menjadi bottleneck. Ukur waktu
  menganggur per GPU setelah run-ahead dan cek apakah chunk 512 masih menyisakan celah.

### P9 — Perluasan Keluarga Model `nvme-moe` CUDA

Memanfaatkan fondasi kernel CUDA (`cuda_kernels.cu`, `cuda_mma.cu`), GPU routing (`RoutedExperts`),
paged KV pool Q8_0, continuous batching, KV admission/quota, dan `--parallel pp|ep` ke keluarga
model MoE populer lain di luar `qwen4exp` dan `deepseek41`.

- ~~**P9.1 — Gemma 4 MoE (`gemma4`, fokus `Gemma 4 26B-A4B-IT`) di CUDA (`gemma4_cuda.rs`):**~~ **Selesai (v0.4, 2026-12-15)** —
  implementasi native di [gemma4_cuda.rs](src/backend/nvme_moe/gemma4_cuda.rs) + kernel khusus di
  [cuda_kernels.cu](src/backend/nvme_moe/cuda_kernels.cu), [cuda_mma.cu](src/backend/nvme_moe/cuda_mma.cu), dan
  [cuda.rs](src/backend/nvme_moe/cuda.rs): hybrid SWA (`2×` ring buffer `2048` untuk multi-turn prefix cache) +
  Global Attention (`K=V`, `rope_freqs`), GQA-grouped `uint4`-vectorized 4-step tiled FlashDecoding (`DECODE_SPLITS=32`),
  per-stage CUDA Graphs, `Q8_0` Tensor Core GEMM `cols % 32 == 0` (`mmq8_q8_0`/`mmgq8_q8_0` untuk `down_exps` `cols=704`
  & `ffn_down` `cols=2112`), `PREFILL_CHUNK=512`, dan speed-balanced multi-GPU split (`17` layer RTX 5080 / `13` layer RTX 3090).
  Hasil live `gemma-4-26B-A4B-it-UD-Q6_K.gguf` (`--ctx 32768`, 3/3 self-check PASS): **decode `149.1 t/s`** (+13.7% vs
  `llama.cpp` CUDA `131.1 t/s`), **decode @ 10.5K ctx `132.6–137.6 t/s`** (+30–34% vs `llama.cpp` `102.5 t/s`),
  **prefill 10.5K cold `4,225 t/s` (`2.47 s`)**, **Turn-2 10.5K cached TTFT `133.9 ms`** (`10,567/10,696` token cache hit),
  total VRAM **`24.95 GB`** (2.85 GB lebih hemat dari `llama.cpp` `27.8 GB`).
  (Opsional lanjutan: multi-slot continuous batching & speculative decoding `Gemma 4 E2B`.)
- **P9.2 — Qwen3-MoE & Qwen3.5-MoE (`qwen3moe`, `qwen35moe`) di CUDA:**
  - Target utama: `Qwen3-Coder-30B-A3B`, `Qwen3-30B-A3B`, `Qwen3.5-35B-A3B`, hingga `Qwen3-235B-A22B`
    / `Qwen3.5-122B-A10B` (memanfaatkan hybrid pack + NVMe/RAM LRU offload).
  - Arsitektur lebih sederhana dari `qwen4exp` (tanpa PLE/Engram), langsung memakai ulang kernel
    tuned `Q6_K`/`Q5_K`/`Q4_K`/`Q8_0`, grouped `mmgq8` prefill, paged KV Q8_0, continuous batching,
    dan KV admission/quota.
- **P9.3 — Kandidat lanjutan (`glm4moe`, `gptoss`):**
  - **GLM-4.5 / GLM-4.7 MoE (`glm4moe`):** `GLM-4.7-Flash` (30B-A3B), `GLM-4.5-Air` (106B-A12B) —
    cocok dengan jalur shared expert + MTP.
  - **OpenAI `gpt-oss` (`gptoss`, 20B & 120B):** format MXFP4 bawaan, dipadukan dengan P4.2 (FP4
    tensor-core native `sm_120a` untuk RTX 5080 / PRO 5000 / 5090).

## Gerbang validasi

Wajib lulus sebelum satu tipe atau optimasi dianggap selesai.

- **G1** Dequant bit-exact vs referensi (P0.4).
- **G2** KLD vs BF16 tidak lebih buruk dari llama.cpp untuk file GGUF yang sama (P0.5).
- **G3** Tidak ada regresi tok/s untuk tipe yang sudah ada (Q4_K, Q6_K, Q8_0, MXFP4).
- **G4** Lulus di tiap arsitektur GPU yang tersedia, termasuk jalur fallback.
- **G5** Setiap uji dijalankan 2× dengan hasil identik. Mesin dev punya RAM host yang tidak stabil,
  jadi hasil dari mesin ini saja tidak cukup untuk G1–G4.
- **G6** Untuk perubahan scheduler atau engine: uji needle-in-haystack di 8K–15K token, request
  konkuren (prefill panjang + decode), dan prefix cache. Semua harus menjawab benar.

## Urutan yang disarankan

1. **P0.5** (KLD/PPL harness): murah, dan diperlukan sebelum keputusan apa pun soal 4-bit.
2. Tile GEMM int8 lebih besar (`mmq_q6_body` 128×64: dense ~0.7 s dan expert ~1.0 s per prompt
   15.7K di 3090; dense ~13% dari puncak int8, terikat issue karena IMAD skala per 16 dan unpack
   tile 64×32), lalu GDN chunked (sisa P8.3).
3. **P8.4b** batas prefill saat ada decode.
4. **P2.4** KV cache INT8: membebaskan VRAM untuk **P7.7** (seimbangkan layer) dan context lebih
   panjang (**P8.5**).
5. **P6.1 + P7.1** expert parallel: dasar EP=2 (`--parallel ep`) selesai; lanjut uji di 2× GPU P2P (mis. 2× 5090) & placement heterogen P6.1.
6. **P9.1 + P9.2** perluasan keluarga model CUDA: **Gemma 4 MoE (`26B-A4B`)** lalu **Qwen3-MoE / Qwen3.5-MoE**.
7. Fase format: P0.1–P0.4 → P1.1 → P4.1 (NVFP4 dequant) → P3 → P4.2–P4.5 → P5.
