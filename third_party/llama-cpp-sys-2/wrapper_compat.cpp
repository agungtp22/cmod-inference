#include "wrapper_compat.h"

extern "C" {

struct llama_model * llama_load_model_from_file(const char * path_model, struct llama_model_params params) {
    return llama_model_load_from_file(path_model, params);
}
void llama_free_model(struct llama_model * model) { llama_model_free(model); }
struct llama_context * llama_new_context_with_model(struct llama_model * model, struct llama_context_params params) {
    return llama_init_from_model(model, params);
}
int32_t llama_n_ctx_train(const struct llama_model * model) { return llama_model_n_ctx_train(model); }
int32_t llama_n_embd(const struct llama_model * model) { return llama_model_n_embd(model); }
size_t llama_get_state_size(struct llama_context * ctx) { return llama_state_get_size(ctx); }
size_t llama_copy_state_data(struct llama_context * ctx, uint8_t * dst) { return llama_state_get_data(ctx, dst, (size_t) -1); }
size_t llama_set_state_data(struct llama_context * ctx, const uint8_t * src) { return llama_state_set_data(ctx, src, (size_t) -1); }
bool llama_load_session_file(struct llama_context * ctx, const char * path_session, llama_token * tokens_out,
                             size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_load_file(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
}
bool llama_save_session_file(struct llama_context * ctx, const char * path_session, const llama_token * tokens,
                             size_t n_token_count) {
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
}

}
