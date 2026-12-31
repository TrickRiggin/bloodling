#pragma once
// Bloodling C ABI — minimal, stateless GPU kernel & memory primitives called from Blood.
// All GPU device pointers are passed as opaque uint64_t handles owned by Blood.

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Device lifecycle & memory ----
int32_t bl_init(int32_t device_id);
int32_t bl_gpu_info(int32_t *major, int32_t *minor, uint64_t *free_bytes, uint64_t *total_bytes);
int32_t bl_sync(void);
uint64_t bl_timer_ns(void);

uint64_t bl_alloc(uint64_t bytes);
int32_t  bl_free(uint64_t dptr);
int32_t  bl_zero(uint64_t dptr, uint64_t bytes);
int32_t  bl_fill_i64(uint64_t dptr, int64_t val, int64_t count);
int32_t  bl_copy_d2d(uint64_t dst, uint64_t src, uint64_t bytes);
int32_t  bl_upload_u8(uint64_t dptr, const uint8_t *src, uint64_t bytes);
int32_t  bl_upload_i32(uint64_t dptr, const int32_t *src, int64_t count);
int32_t  bl_upload_i64(uint64_t dptr, const int64_t *src, int64_t count);
int32_t  bl_upload_f32(uint64_t dptr, const float *src, int64_t count);
int32_t  bl_upload_u64(uint64_t dptr, const uint64_t *src, int64_t count);
int32_t  bl_download_f32(float *dst, uint64_t dptr, int64_t count);
int32_t  bl_download_i32(int32_t *dst, uint64_t dptr, int64_t count);
int32_t  bl_download_i64(int64_t *dst, uint64_t dptr, int64_t count);
int32_t  bl_download_u16(uint16_t *dst, uint64_t dptr, int64_t count);

// ---- Mmap file streaming (directed by Blood's safetensors parser) ----
uint64_t bl_mmap_open(const char *path, uint64_t *out_size);
int32_t  bl_mmap_close(uint64_t handle);
int32_t  bl_mmap_read_bytes(uint64_t handle, uint64_t offset, uint8_t *dst, uint64_t len);
int32_t  bl_mmap_upload_raw(uint64_t handle, uint64_t file_offset, uint64_t dst_dptr, uint64_t bytes);
int32_t  bl_mmap_upload_bf16_as_f32(uint64_t handle, uint64_t file_offset, uint64_t dst_f32_dptr, int64_t numel);

// ---- Weight prep transforms on GPU ----
// Convert [rows, cols] BF16 -> [rows, cols] FP8 E4M3 + [rows] FP32 per-row scales (max|r|/448)
int32_t bl_bf16_to_fp8_rows(uint64_t src_bf16, uint64_t dst_fp8, uint64_t dst_scale_f32,
                            int32_t rows, int32_t cols);
// Compute factor[e] = amax[e] / denom[denom_count == 1 ? 0 : e] on GPU
int32_t bl_compute_nvfp4_factor(uint64_t amax_f32, uint64_t denom_f32, int32_t denom_count,
                                uint64_t dst_factor_f32, int32_t num_experts);

// ---- CUDA Graph capture & replay (driven by Blood's 48-visit loop) ----
int32_t  bl_graph_begin(void);
// Conditional verification. End the capture even if a branch fails.
uint64_t bl_adaptive_begin(uint64_t width_i64);
int32_t  bl_adaptive_branch(uint64_t capture, int32_t width);
uint64_t bl_adaptive_end(uint64_t capture, int32_t success);
int32_t  bl_prefill_graph_begin(uint64_t cursor);
uint64_t bl_graph_end(void);
int32_t  bl_graph_launch(uint64_t graph_exec);
int32_t  bl_graph_destroy(uint64_t graph_exec);

// ---- Dense kernels (Inkling 2 Mini) ----
int32_t bl_embed_norm(uint64_t token_i64, int32_t M,
                      uint64_t embed_bf16, uint64_t norm_w_f32,
                      uint64_t out_f32);

// Attention residual block mix + optional RMSNorm + optional BF16 tap write
// blocks_dptr_arr: device array of uint64_t pointers to completed FP32 [M, 2304] blocks (may be 0 if nblocks==0)
// base_f32, write_f32, partial_out_f32, queries_f32, norm_w_f32, out_bf16, out_f32, tap_bf16: 0 means absent
int32_t bl_mix(uint64_t blocks_dptr_arr, int32_t nblocks,
               uint64_t base_f32, uint64_t write_f32,
               uint64_t partial_out_f32,
               uint64_t queries_f32, int32_t Q,
               uint64_t norm_w_f32,
               uint64_t out_bf16, uint64_t out_f32,
               uint64_t tap_bf16, int64_t tap_stride,
               int32_t M);

// Loop pass 2/3 cross-pass message gating
// h_shared != 0: h is [M, H] shared across G gates; else h is [G, M, H]
int32_t bl_message_gates(uint64_t h_f32, int32_t h_shared,
                         uint64_t msg_f32, int32_t G, int32_t M,
                         uint64_t w_down_bf16, uint64_t w_forget_f32, uint64_t w_gain_f32,
                         uint64_t norm_w_f32,
                         uint64_t out_bf16, uint64_t out_f32);

// Multi-segment projection GEMV: xin bf16 [3, M, H], w bf16 or fp8 (when w_scale != 0) [R, H]
// seg_info_i32: device int32 [num_segs * 3] triples (row_begin, row_end, xin_idx)
int32_t bl_proj(uint64_t xin_bf16, int32_t M,
                uint64_t w_data, uint64_t w_scale_f32, int32_t R,
                uint64_t seg_info_i32, int32_t num_segs,
                uint64_t out_f32);

// Attention output projection + 4-tap depthwise sconv
// x bf16 [M, 3072], w [2304, 3072] (bf16 or fp8 if w_scale != 0)
int32_t bl_proj_conv(uint64_t x_bf16, int32_t M,
                     uint64_t w_data, uint64_t w_scale_f32,
                     uint64_t conv_w_f32, uint64_t conv_state_f32,
                     uint64_t out_f32);

// MoE router: top-8 experts of 128 via sigmoid + bias, route_scale = 8.0
int32_t bl_router(uint64_t x_bf16, int32_t M,
                  uint64_t w_bf16, uint64_t bias_f32,
                  uint64_t out_idx_i32, uint64_t out_wts_f32);

// LM head: x bf16 [M, 2304] x unembed [vocab, 2304] (bf16 or fp8) -> softcap(30) FP32 logits
int32_t bl_head(uint64_t x_bf16, int32_t M,
                uint64_t w_data, uint64_t w_scale_f32, int32_t vocab,
                uint64_t out_logits_f32);

// Raw LM head (no softcap — required for DFlash2 selector_softcap_mode="after_correction")
int32_t bl_head_raw(uint64_t x_bf16, int32_t M,
                    uint64_t w_data, uint64_t w_scale_f32, int32_t vocab,
                    uint64_t out_logits_f32);

// ---- Speculative rollback helpers (1,024-token window in a 2,048-row ring) ----
int32_t bl_set_spec_record(int32_t enable);
int32_t bl_rollback_convs(uint64_t ck, uint64_t cv, uint64_t ca, uint64_t cm, int32_t keep);
int32_t bl_seed_step(uint64_t tokens, uint64_t position, int64_t anchor, int64_t pos);

// ---- Single-prompt prefix state (set positions=0 for DFlash KV) ----
uint64_t bl_prefix_bytes();
int32_t bl_prefix_fir(uint64_t cache, uint64_t ck, uint64_t cv, uint64_t ca, uint64_t cm,
                      int64_t end, int32_t kind, int32_t save);
int32_t bl_prefix_visit(uint64_t cache, int32_t visit, uint64_t cursor, int32_t m,
                        uint64_t proj, int32_t rows);
int32_t bl_prefix_kv(uint64_t cache, uint64_t keys, uint64_t values, uint64_t positions,
                     int64_t start, int32_t count, int32_t restore, int32_t pinned);
int32_t bl_prefill_input(uint64_t prompt, uint64_t tokens, uint64_t cursor,
                         int64_t pos, int64_t total, int32_t m);

// ---- DFlash2 parallel block-8 diffusion drafter kernels ----
int32_t bl_df_linear(uint64_t x_bf16, int32_t M, int32_t K,
                     uint64_t w_data, uint64_t w_scale_f32, int32_t N,
                     uint64_t out_bf16, uint64_t out_f32);
int32_t bl_df_swiglu_linear(uint64_t x_bf16, int32_t M, int32_t K,
                            uint64_t wg_data, uint64_t wg_scale_f32,
                            uint64_t wu_data, uint64_t wu_scale_f32,
                            int32_t N, uint64_t out_bf16);
int32_t bl_df_rmsnorm(uint64_t x_bf16, uint64_t w_bf16, int32_t M, int32_t H, uint64_t out_bf16);
int32_t bl_df_ctx_kv_write(uint64_t kv_raw_bf16, uint64_t k_norm_w_bf16,
                           int64_t pos0, int32_t n_toks,
                           uint64_t k_ring_bf16, uint64_t v_ring_bf16);
int32_t bl_df_embed_block(uint64_t embed_bf16, uint64_t embed_norm_f32, int32_t use_embed_norm,
                          uint64_t anchor_i64_dev, int64_t mask_tok,
                          uint64_t ln0_w_bf16, int32_t B,
                          uint64_t x_out_bf16, uint64_t norm0_out_bf16);
int32_t bl_df_conv_prepare(uint64_t x_bf16, uint64_t proj_bf16, uint64_t base_kernel_bf16,
                           int32_t B, uint64_t y_out_bf16);
int32_t bl_df_conv_finish_add_rmsnorm(uint64_t sub_bf16, uint64_t proj_bf16,
                                      uint64_t base_kernel_bf16, uint64_t res_inout_bf16,
                                      uint64_t norm_w_bf16, int32_t B, int32_t norm_start_row,
                                      uint64_t norm_out_bf16);
int32_t bl_df_qk_norm_rope(uint64_t qkv_bf16, uint64_t q_norm_w_bf16, uint64_t k_norm_w_bf16,
                           uint64_t frontier_i64_dev, int32_t B,
                           uint64_t q_out_bf16, uint64_t k_out_bf16, uint64_t v_out_bf16);
int32_t bl_df_swa_attn(uint64_t q_bf16, uint64_t k_blk_bf16, uint64_t v_blk_bf16,
                       uint64_t k_ring_bf16, uint64_t v_ring_bf16,
                       uint64_t frontier_i64_dev, int32_t B, int32_t is_causal,
                       uint64_t out_bf16);
int32_t bl_df_topk16(uint64_t logits_f32, int32_t rows, int32_t vocab,
                     uint64_t out_vals_f32, uint64_t out_ids_i32);
int32_t bl_df_select_path(uint64_t topk_vals_f32, uint64_t topk_ids_i32,
                          uint64_t g_proj_f32, uint64_t pred_cb_bf16, uint64_t succ_cb_bf16,
                          uint64_t anchor_i64_dev, int32_t slots, float softcap,
                          uint64_t out_drafts_i64);

// Argmax over [M, vocab] FP32 logits -> [M] int64 token IDs on device
int32_t bl_argmax(uint64_t logits_f32, int32_t M, int32_t vocab, uint64_t out_tokens_i64);

// Exact target-distribution GPU sampling & speculative block verifier (M=1..8):
// - temperature <= 0: exact greedy argmax verify against drafts[0..M-2]
// - temperature > 0: exact top-p nucleus + Leviathan/Chen rejection sampling via Gumbel-Max!
// Writes out_accepted_i32[0] in [0..M-1] and out_bonus_i64[0] (sampled/greedy token at slot `accepted`).
int32_t bl_spec_sample_block(uint64_t logits_f32, int32_t M, int32_t vocab,
                             uint64_t drafts_i64,
                             float temperature, float top_p,
                             uint64_t rng_seed,
                             uint64_t out_accepted_i32,
                             uint64_t out_bonus_i64);
// When all verified proposals match but a row is missing, return bonus
// -2 so the caller can replay the original full round with the same seed.
int32_t bl_sample_round(uint64_t logits_f32, int32_t M, int32_t vocab, uint64_t drafts_i64,
                        float temperature, float top_p, uint64_t rng_seed, uint64_t out_accepted_i32,
                        uint64_t out_bonus_i64, uint64_t width_i64);
float   bl_debug_sum_f32(uint64_t dptr, int64_t count);
float   bl_debug_sum_bf16(uint64_t dptr, int64_t count);

// ---- Attention kernel (causal sliding and full attention, M = 1..1024) ----
// is_full: 0 = sliding window (1024 window, 2048 ring, static sconv, no tau), 1 = full (max_ctx, dynamic sconv, tau log scaling)
int32_t bl_attn_decode(uint64_t proj_f32, int32_t M, int32_t proj_rows, int32_t is_full,
                       uint64_t q_scale_f32, uint64_t r_scale_f32, uint64_t rel_proj_f32,
                       uint64_t k_conv_f32, uint64_t v_conv_f32,
                       uint64_t conv_k_state_f32, uint64_t conv_v_state_f32,
                       uint64_t k_cache_bf16, uint64_t v_cache_bf16,
                       uint64_t kpos_i64, int32_t cache_rows,
                       uint64_t pos_i64,
                       uint64_t workspace, uint64_t workspace_bytes,
                       uint64_t out_bf16);

// ---- MoE routed expert kernels (NVFP4 layers 0-19, MXFP8 layers 20-23, M = 1..1024) ----
// fmt: 0 = NVFP4, 1 = MXFP8
int32_t bl_moe(uint64_t x_bf16, int32_t M, uint64_t idx_i32, uint64_t wts_f32,
               uint64_t w13_data, uint64_t w13_scale, uint64_t w13_factor_f32,
               uint64_t w2_data, uint64_t w2_scale, uint64_t w2_factor_f32, int32_t fmt,
               uint64_t conv_w_f32, uint64_t conv_state_f32, uint64_t act_bf16, uint64_t out_f32);

int32_t bl_moe_up(uint64_t x_bf16, int32_t M,
                  uint64_t idx_i32,
                  uint64_t w13_data, uint64_t w13_scale, uint64_t w13_factor_f32,
                  int32_t fmt,
                  uint64_t out_act_bf16);

int32_t bl_moe_down(uint64_t act_bf16, int32_t M,
                    uint64_t idx_i32, uint64_t wts_f32,
                    uint64_t w2_data, uint64_t w2_scale, uint64_t w2_factor_f32,
                    int32_t fmt,
                    uint64_t conv_w_f32, uint64_t conv_state_f32,
                    uint64_t out_f32);

#ifdef __cplusplus
}
#endif
