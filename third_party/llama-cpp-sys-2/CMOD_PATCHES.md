# Local changes to llama-cpp-sys-2 0.1.161

Vendored from crates.io because the bundled llama.cpp predates Qwen4 and DeepSeek-V4.1
GGUFs. The crate's Rust/build files are unchanged; only `llama.cpp/` was replaced.

1. `llama.cpp/` = upstream ggml-org/llama.cpp tag **b12973** (2026-12-04), copied with
   the same file subset as the crate's `include` list (ggml, include, common, src, vendor,
   pocs, cmake, tools/mtmd sources, top-level CMake/LICENSE/convert script, READMEs).
   Needed for arch `deepseek41` (>= b11870).
2. The former Qwen4 pre-tokenizer backport (upstream 74e7f4465) is dropped: b12973 has
   it upstream (`llama-vocab.cpp`, `qwen4` -> QWEN35 regex + `ignore_merges`).

The old vendored tree is kept outside the repo at
/home/dev/deepseek-dev/ref/llama.cpp-vendored-old (for comparison only).
Build with `CMAKE_CUDA_ARCHITECTURES="86;120"` (forwarded to CMake by build.rs).
3. API compat for the crates.io `llama-cpp-2 0.1.161` Rust bindings (not vendored):
   - `wrapper_compat.{h,cpp}` re-export removed deprecated functions
     (`llama_load_model_from_file`, `llama_free_model`, `llama_new_context_with_model`,
     `llama_n_ctx_train`, `llama_n_embd`, `llama_*_state_*`, `llama_*_session_file`)
     as thin wrappers; included from `wrapper.h`, compiled with the `common` wrapper (default feature).
   - `llama.cpp/include/llama.h`: `float defrag_thold;` appended at the END of
     `llama_context_params` (ignored; upstream removed it). Appending keeps the positional
     initializer in `llama_context_default_params` valid (the field is zero-initialised).
   - `wrapper_common.cpp`: `common_fit_params` now takes a vector of model paths.

4. `llama.cpp/include/llama.h`: `llama_perf_context_data` drops the upstream fields
   `n_reallocs_same` / `n_reallocs_diff` (llama-cpp-2 0.1.161 initialises the struct literally).
   Their two uses (`llama_perf_context`, perf print in `llama-context.cpp` and `common/sampling.cpp`)
   were removed; the counters remain internal to `llama_context`.
