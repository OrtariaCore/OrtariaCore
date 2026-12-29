/* Work shared between several machines (ds4_distributed.c, ds4_tp.c) is not in the Windows version: its options are refused with a reason,
 * and since no such link is ever made, the rest is never called; it stops the program if it is.  Made from the two headers. */
#include "ds4_distributed.h"
#include "ds4_tp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define NOT_HERE "work shared between several machines is not in the Windows version"
static void away(void) { fprintf(stderr, "ds4: %s\n", NOT_HERE); abort(); }
static int refuse(const char *arg, const char *const *names, char *err, size_t errlen) {
    for (; *names; names++) if (!strcmp(arg, *names)) { if (errlen) snprintf(err, errlen, "%s: %s", arg, NOT_HERE); return -1; }
    return 0;
}
ds4_dist_cli_parse_result ds4_dist_parse_cli_arg(const char *arg, int *index, int argc, char **argv, ds4_dist_options *opt, char *err, size_t errlen) {
    static const char *const names[] = {"--role", "--layers", "--listen", "--coordinator", "--dist-prefill-chunk", "--dist-prefill-window", "--dist-activation-bits", "--dist-replay-check", NULL};
    (void)index; (void)argc; (void)argv;
    if (!strcmp(arg, "--debug")) { if (opt) opt->debug = true; return DS4_DIST_CLI_MATCHED; }
    return (ds4_dist_cli_parse_result)refuse(arg, names, err, errlen);
}
int ds4_tp_parse_cli_arg(const char *arg, int *index, int argc, char **argv, ds4_tp_options *opt, char *err, size_t errlen) {
    static const char *const names[] = {"--tensor-parallel", "--transport", "--rdma-device", "--rdma-gid-index", "--tensor-parallel-token-prefill", "--debug-hash", NULL};
    (void)index; (void)argc; (void)argv; (void)opt;
    return refuse(arg, names, err, errlen);
}

bool ds4_dist_enabled(const ds4_dist_options *opt) {
    (void)opt; return false;
}
ds4_dist_options *ds4_dist_options_create(void) {
    return calloc(1, sizeof(ds4_dist_options));
}
void ds4_dist_options_free(ds4_dist_options *opt) {
    free(opt);
}
void ds4_dist_usage(FILE *fp) {
    fprintf(fp, "  (work shared between several machines: not in the Windows version)\n");
}
int ds4_dist_prepare_engine_options(const ds4_dist_options *opt, ds4_engine_options *engine, char *err, size_t errlen) {
    if (opt && engine) engine->distributed = *opt;
    (void)err; (void)errlen;
    return 0;
}
int ds4_dist_session_create(ds4_dist_session **out, ds4_engine *engine, const ds4_dist_options *opt, ds4_session *owner, int ctx_size, char *err, size_t errlen) {
    (void)out; (void)engine; (void)opt; (void)owner; (void)ctx_size; if (errlen) snprintf(err, errlen, "%s", NOT_HERE); return 1;
}
void ds4_dist_session_free(ds4_dist_session *d) {
    (void)d;
}
int ds4_dist_session_route_ready(ds4_dist_session *d, char *err, size_t errlen) { (void)d; (void)err; (void)errlen; away(); return 0; }
int ds4_dist_session_sync(ds4_dist_session *d, ds4_session *owner, const ds4_tokens *checkpoint, const ds4_tokens *prompt, float *logits, char *err, size_t errlen) { (void)d; (void)owner; (void)checkpoint; (void)prompt; (void)logits; (void)err; (void)errlen; away(); return 0; }
int ds4_dist_session_eval(ds4_dist_session *d, ds4_session *owner, const ds4_tokens *checkpoint, int token, float *logits, char *err, size_t errlen) { (void)d; (void)owner; (void)checkpoint; (void)token; (void)logits; (void)err; (void)errlen; away(); return 0; }
int ds4_dist_session_save_payload(ds4_dist_session *d, ds4_session *owner, FILE *fp, char *err, size_t errlen) { (void)d; (void)owner; (void)fp; (void)err; (void)errlen; away(); return 0; }
int ds4_dist_session_load_payload(ds4_dist_session *d, ds4_session *owner, FILE *fp, uint64_t payload_bytes, char *err, size_t errlen) { (void)d; (void)owner; (void)fp; (void)payload_bytes; (void)err; (void)errlen; away(); return 0; }
int ds4_dist_run(ds4_engine *engine, const ds4_dist_options *opt, const ds4_dist_generation_options *gen) {
    (void)engine; (void)opt; (void)gen; away(); return 1;
}
bool ds4_tp_enabled(const ds4_tp_options *opt) {
    (void)opt; return false;
}
int ds4_tp_adopt_distributed_options(ds4_tp_options *tp, ds4_distributed_options *dist, char *err, size_t errlen) {
    (void)tp; (void)dist; (void)err; (void)errlen; return 1;
}
void ds4_tp_usage(FILE *fp) {
    (void)fp;
}
int ds4_tp_validate_engine_options(const ds4_engine_options *opt, char *err, size_t errlen) {
    (void)opt; (void)err; (void)errlen; return 1;
}
int ds4_tp_create(ds4_tp **out, const ds4_tp_options *opt, const ds4_tp_identity *id, char *err, size_t errlen) {
    (void)out; (void)opt; (void)id; if (errlen) snprintf(err, errlen, "%s", NOT_HERE); return 0;
}
void ds4_tp_free(ds4_tp *tp) {
    (void)tp;
}
int ds4_tp_rank(const ds4_tp *tp) { (void)tp; away(); return 0; }
bool ds4_tp_is_rdma(const ds4_tp *tp) { (void)tp; away(); return false; }
bool ds4_tp_command_mailbox_active(const ds4_tp *tp) { (void)tp; away(); return false; }
uint32_t ds4_tp_peer_ctx(const ds4_tp *tp) { (void)tp; away(); return 0; }
int ds4_tp_agree_execution_mode(ds4_tp *tp, uint32_t flags, bool *full_experts, char *err, size_t errlen) { (void)tp; (void)flags; (void)full_experts; (void)err; (void)errlen; away(); return 0; }
bool ds4_tp_failed(const ds4_tp *tp) { (void)tp; away(); return false; }
void ds4_tp_mark_failed(ds4_tp *tp) { (void)tp; away(); }
uint64_t ds4_tp_slab_bytes(uint32_t n_layer, uint32_t n_embd) { (void)n_layer; (void)n_embd; away(); return 0; }
uint64_t ds4_tp_slab_out_offset(const ds4_tp *tp, uint32_t layer, uint32_t gate) { (void)tp; (void)layer; (void)gate; away(); return 0; }
uint64_t ds4_tp_slab_in_offset(const ds4_tp *tp, uint32_t layer, uint32_t gate) { (void)tp; (void)layer; (void)gate; away(); return 0; }
uint64_t ds4_tp_slab_batch_out_offset(const ds4_tp *tp, uint32_t layer) { (void)tp; (void)layer; away(); return 0; }
uint64_t ds4_tp_slab_batch_in_offset(const ds4_tp *tp, uint32_t layer) { (void)tp; (void)layer; away(); return 0; }
uint64_t ds4_tp_slab_gpu_flags_offset(const ds4_tp *tp) { (void)tp; away(); return 0; }
int ds4_tp_attach_slab(ds4_tp *tp, void *base, char *err, size_t errlen) { (void)tp; (void)base; (void)err; (void)errlen; away(); return 0; }
void ds4_tp_detach_slab(ds4_tp *tp) { (void)tp; away(); }
int ds4_tp_gate_exchange(ds4_tp *tp, uint32_t layer, uint32_t gate, uint64_t seq) { (void)tp; (void)layer; (void)gate; (void)seq; away(); return 0; }
int ds4_tp_batch_gate_exchange(ds4_tp *tp, uint32_t layer, uint32_t rows, uint64_t seq) { (void)tp; (void)layer; (void)rows; (void)seq; away(); return 0; }
int ds4_tp_batch_block_begin(ds4_tp *tp, uint32_t rows, uint32_t n_layers) { (void)tp; (void)rows; (void)n_layers; away(); return 0; }
int ds4_tp_batch_block_begin_gates(ds4_tp *tp, uint32_t rows, uint32_t n_layers, uint32_t *gates_per_layer) { (void)tp; (void)rows; (void)n_layers; (void)gates_per_layer; away(); return 0; }
int ds4_tp_batch_block_end(ds4_tp *tp) { (void)tp; away(); return 0; }
int ds4_tp_big_gate_exchange(ds4_tp *tp, uint32_t layer, uint64_t seq, const void *out, void *in, uint64_t bytes) { (void)tp; (void)layer; (void)seq; (void)out; (void)in; (void)bytes; away(); return 0; }
int ds4_tp_send_session_create(ds4_tp *tp, uint64_t session_id, int ctx_size) { (void)tp; (void)session_id; (void)ctx_size; away(); return 0; }
int ds4_tp_send_session_destroy(ds4_tp *tp, uint64_t session_id) { (void)tp; (void)session_id; away(); return 0; }
int ds4_tp_send_sync(ds4_tp *tp, uint64_t session_id, const int *tokens, uint32_t n_tokens) { (void)tp; (void)session_id; (void)tokens; (void)n_tokens; away(); return 0; }
int ds4_tp_send_sync_multimodal(ds4_tp *tp, uint64_t session_id, const int *tokens, uint32_t n_tokens, const ds4_vision_span *images, uint32_t image_count) { (void)tp; (void)session_id; (void)tokens; (void)n_tokens; (void)images; (void)image_count; away(); return 0; }
int ds4_tp_send_eval(ds4_tp *tp, uint64_t session_id, uint64_t seq, int token) { (void)tp; (void)session_id; (void)seq; (void)token; away(); return 0; }
int ds4_tp_send_glm_mtp(ds4_tp *tp, uint64_t session_id, uint64_t seq, int token, int limit) { (void)tp; (void)session_id; (void)seq; (void)token; (void)limit; away(); return 0; }
int ds4_tp_send_rewind(ds4_tp *tp, uint64_t session_id, int pos) { (void)tp; (void)session_id; (void)pos; away(); return 0; }
int ds4_tp_send_spec_restore(ds4_tp *tp, uint64_t session_id, int pos) { (void)tp; (void)session_id; (void)pos; away(); return 0; }
int ds4_tp_send_invalidate(ds4_tp *tp, uint64_t session_id) { (void)tp; (void)session_id; away(); return 0; }
int ds4_tp_send_eval_batch(ds4_tp *tp, const ds4_tp_batch_item *items, uint32_t count) { (void)tp; (void)items; (void)count; away(); return 0; }
int ds4_tp_send_mixed_batch(ds4_tp *tp, uint64_t prefill_session_id, const int *prompt, uint32_t prompt_count, const ds4_tp_batch_item *items, uint32_t count) { (void)tp; (void)prefill_session_id; (void)prompt; (void)prompt_count; (void)items; (void)count; away(); return 0; }
int ds4_tp_send_command_ack(ds4_tp *tp, uint64_t session_id, int status) { (void)tp; (void)session_id; (void)status; away(); return 0; }
int ds4_tp_wait_command_ack(ds4_tp *tp, uint64_t session_id, const char *operation, char *err, size_t errlen) { (void)tp; (void)session_id; (void)operation; (void)err; (void)errlen; away(); return 0; }
int ds4_tp_wait_command_status(ds4_tp *tp, uint64_t session_id, int *status, const char *operation, char *err, size_t errlen) { (void)tp; (void)session_id; (void)status; (void)operation; (void)err; (void)errlen; away(); return 0; }
int ds4_tp_sync_checkpoint(ds4_tp *tp, uint32_t point, int current, int total, bool requested, bool *cancelled) { (void)tp; (void)point; (void)current; (void)total; (void)requested; (void)cancelled; away(); return 0; }
int ds4_tp_send_stop(ds4_tp *tp) { (void)tp; away(); return 0; }
int ds4_tp_recv_command(ds4_tp *tp, ds4_tp_command *command, char *err, size_t errlen) { (void)tp; (void)command; (void)err; (void)errlen; away(); return 0; }
void ds4_tp_command_free(ds4_tp_command *command) { (void)command; away(); }
int ds4_tp_hash_check(ds4_tp *tp, uint64_t seq, uint64_t hash, char *err, size_t errlen) { (void)tp; (void)seq; (void)hash; (void)err; (void)errlen; away(); return 0; }
int ds4_tp_send_logits_half(ds4_tp *tp, const float *half, uint32_t count) { (void)tp; (void)half; (void)count; away(); return 0; }
int ds4_tp_recv_logits_half(ds4_tp *tp, float *half, uint32_t count) { (void)tp; (void)half; (void)count; away(); return 0; }
int ds4_tp_send_verify(ds4_tp *tp, uint64_t session_id, const int *drafts, uint32_t n) { (void)tp; (void)session_id; (void)drafts; (void)n; away(); return 0; }
int ds4_tp_send_verify_flags(ds4_tp *tp, uint64_t session_id, const int *drafts, uint32_t n, uint32_t flags) { (void)tp; (void)session_id; (void)drafts; (void)n; (void)flags; away(); return 0; }
int ds4_tp_send_dspark_draft(ds4_tp *tp, uint64_t session_id, int token, int pos, uint32_t mode) { (void)tp; (void)session_id; (void)token; (void)pos; (void)mode; away(); return 0; }
int ds4_tp_agree_dspark_split(ds4_tp *tp, bool mine_on, const void *meta, bool *agreed, bool *peer_on, char *err, size_t errlen) { (void)tp; (void)mine_on; (void)meta; (void)agreed; (void)peer_on; (void)err; (void)errlen; away(); return 0; }
int ds4_tp_small_exchange(ds4_tp *tp, const void *mine, void *peer, uint32_t bytes) { (void)tp; (void)mine; (void)peer; (void)bytes; away(); return 0; }
float *ds4_tp_head_row_out(ds4_tp *tp) { (void)tp; away(); return NULL; }
int ds4_tp_head_row_send(ds4_tp *tp, uint32_t row, uint32_t floats) { (void)tp; (void)row; (void)floats; away(); return 0; }
int ds4_tp_head_row_recv(ds4_tp *tp, uint32_t row, float *dst, uint32_t floats) { (void)tp; (void)row; (void)dst; (void)floats; away(); return 0; }
int ds4_tp_send_verify_commit(ds4_tp *tp, int32_t mode, int32_t token_count) { (void)tp; (void)mode; (void)token_count; away(); return 0; }
int ds4_tp_recv_verify_commit(ds4_tp *tp, int32_t *mode, int32_t *token_count) { (void)tp; (void)mode; (void)token_count; away(); return 0; }
int ds4_tp_worker_run(ds4_engine *engine, const ds4_tp_options *opt) { (void)engine; (void)opt; away(); return 0; }
