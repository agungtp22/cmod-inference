#pragma once
// [CMOD compat] Deprecated llama.cpp API removed upstream after llama-cpp-2 0.1.161.
// Re-exported as thin wrappers (wrapper_compat.cpp) so the crates.io llama-cpp-2
// bindings keep compiling against llama.cpp b12973.
#include "llama.cpp/include/llama.h"

#ifdef __cplusplus
extern "C" {
#endif

struct llama_model * llama_load_model_from_file(const char * path_model, struct llama_model_params params);
void llama_free_model(struct llama_model * model);
struct llama_context * llama_new_context_with_model(struct llama_model * model, struct llama_context_params params);
int32_t llama_n_ctx_train(const struct llama_model * model);
int32_t llama_n_embd(const struct llama_model * model);
size_t llama_get_state_size(struct llama_context * ctx);
size_t llama_copy_state_data(struct llama_context * ctx, uint8_t * dst);
size_t llama_set_state_data(struct llama_context * ctx, const uint8_t * src);
bool llama_load_session_file(struct llama_context * ctx, const char * path_session, llama_token * tokens_out,
                             size_t n_token_capacity, size_t * n_token_count_out);
bool llama_save_session_file(struct llama_context * ctx, const char * path_session, const llama_token * tokens,
                             size_t n_token_count);

#ifdef __cplusplus
}
#endif
