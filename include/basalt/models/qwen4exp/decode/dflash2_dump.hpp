// include/basalt/models/qwen4exp/decode/dflash2_dump.hpp - opt-in prefill tap + top-K teacher logit shard dumper
// (--exp tap_dump=DIR) and per-step DFlash2 parity tensor dumper (--exp df2_parity_dump=DIR).
//
// Host-only, zero CUDA dependency, and zero runtime cost when unset.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

class NativeHead;

/// String --exp values owned by qwen4exp (mirrors basalt::core::diagnostics() without editing core headers).
inline std::string& exp_tap_dump_dir() {
    static std::string dir;
    return dir;
}
inline std::string& exp_df2_parity_dump_dir() {
    static std::string dir;
    return dir;
}
inline bool tap_dump_configured() { return !exp_tap_dump_dir().empty(); }
inline bool df2_parity_dump_configured() { return !exp_df2_parity_dump_dir().empty(); }

/// Pure helper governing on-load Q8_0 -> NVFP4_PLANES repacking in dflash2_load.cpp.
/// Respects `--exp df2_fp4` (default 1) and `--exp df2_fc_fp4` (default 0): when `fc.weight` is stored as Q8_0 on
/// disk (including `--fc-q8` split packs where decoder blocks are already NVFP4_PLANES), it stays Q8 unless
/// `df2_fc_fp4=1` is explicitly requested.
inline bool dflash2_repack_q8_to_fp4(bool to_fp4, bool fc_fp4, const std::string& name, bool shape_fits) {
    return to_fp4 && shape_fits && (fc_fp4 || name != "fc.weight");
}

/// Optional per-chunk context passed to Dflash2Drafter::commit(lane=1, ...) when --exp tap_dump=DIR is armed.
/// Null during normal inference and startup warmup (zero overhead).
struct Dflash2TapDumpCtx {
    const int64_t* tokens = nullptr;            ///< host input token IDs for rows [0 .. n-1]
    const float* final_mixed_f32 = nullptr;     ///< device post-output-HC FP32 hidden [n, n_embd] on head_device
    const uint16_t* final_mixed_bf16 = nullptr; ///< device post-output-HC BF16 hidden [n, n_embd] on head_device (optional)
    const NativeHead* head = nullptr;           ///< target model's full-vocabulary NativeHead
    int head_device = 0;                        ///< CUDA device holding head and final_mixed_*
    void* head_stream = nullptr;                ///< CUDA stream on head_device (already synced before on_chunk)
    void* head_scratch = nullptr;               ///< optional idle device scratch region (e.g., prefill's region)
    size_t head_scratch_bytes = 0;              ///< byte capacity of head_scratch
    bool seq_start = false;                     ///< true when this chunk begins a new sequence (p0 == 0)
};

struct Dflash2TapShardConfig {
    std::string root_dir;
    int topk = 16;
    int64_t shard_target_tokens = 262144;
    int n_targets = 0;
    int64_t hidden_size = 0;
    int64_t vocab_size = 0;
    std::vector<int> target_layers;
    bool hc_mean = false;
    int mask_token_id = 0;
    std::string head_mode = "head_topk_bf16";
};

/// Rolling binary shard writer for --exp tap_dump=DIR.
/// Layout per shard `DIR/shard_XXXX/`:
///   - `tokens.i32`         [N]                int32   (input token ID at position i)
///   - `taps.bf16`          [N, n_targets, H]  uint16  (IEEE RNE BF16 of FP32 post_next_hc_mix taps at position i)
///   - `top{K}_ids.i32`     [N, K]             int32   (target model's top-K next-token IDs predicting tokens[i+1])
///   - `top{K}_logits.f16`  [N, K]             uint16  (IEEE RNE FP16 raw logits for top-K IDs, descending)
///   - `meta.json`          shard metadata, `n_tokens`, `seq_offsets`, and per-sequence records
/// Shards roll strictly at sequence boundaries so no sequence is ever split across two shards.
class Dflash2TapShardWriter {
public:
    Dflash2TapShardWriter() = default;
    ~Dflash2TapShardWriter();
    Dflash2TapShardWriter(const Dflash2TapShardWriter&) = delete;
    Dflash2TapShardWriter& operator=(const Dflash2TapShardWriter&) = delete;

    bool init(const Dflash2TapShardConfig& cfg, std::string& err);
    bool is_open() const { return initialized_; }
    const Dflash2TapShardConfig& config() const { return cfg_; }

    /// Append `n` aligned rows (`tokens`, `taps_f32` of shape [n, n_targets * hidden_size], `topk_ids` [n, topk],
    /// `topk_logits_f16` [n, topk]) starting at sequence position `start_pos` for `session`.
    /// Converts `taps_f32` -> BF16 via IEEE round-to-nearest-even (`kernels::bf16_from_f32`), writes and flushes all
    /// binary streams, and updates `meta.json` atomically.
    bool append(const int64_t* tokens, const float* taps_f32, const int32_t* topk_ids, const uint16_t* topk_logits_f16,
                int64_t n, int64_t start_pos, int session, bool force_new_seq, std::string& err);

    /// Marks the active prompt/sequence boundary closed and flushes all open files + `meta.json`.
    bool end_sequence(std::string& err);
    /// Flushes all open binary streams and rewrites `meta.json`.
    bool flush(std::string& err);
    /// Flushes and closes all open file handles.
    void close();

    int shard_index() const { return shard_index_; }
    int64_t shard_tokens() const { return shard_tokens_; }
    int64_t total_tokens() const { return total_tokens_; }
    int64_t total_sequences() const { return total_sequences_; }

private:
    struct SeqRec {
        int64_t index = 0;
        int64_t token_offset = 0;
        int64_t length = 0;
        int64_t start_pos = 0;
        int session = 0;
    };

    bool open_shard(int index, std::string& err);
    bool write_meta_locked(std::string& err);
    void close_files_locked();
    static std::string shard_dir_path(const std::string& root, int index);

    std::mutex mu_;
    Dflash2TapShardConfig cfg_;
    bool initialized_ = false;
    int shard_index_ = -1;
    std::string cur_dir_;
    std::string ids_filename_;
    std::string logits_filename_;
    std::FILE* f_tokens_ = nullptr;
    std::FILE* f_taps_ = nullptr;
    std::FILE* f_ids_ = nullptr;
    std::FILE* f_logits_ = nullptr;
    int64_t shard_tokens_ = 0;
    int64_t total_tokens_ = 0;
    int64_t total_sequences_ = 0;
    bool seq_open_ = false;
    int64_t active_seq_next_pos_ = -1;
    int active_seq_session_ = -1;
    std::vector<SeqRec> seqs_;
    std::vector<int32_t> tok_buf_;
    std::vector<uint16_t> bf16_buf_;
};

/// Per-session circular host shadow of committed taps (FP32) and post-fc+hidden_norm context (FP32, widened from
/// BF16 ln.act) for --exp df2_parity_dump=DIR. Indexed by sequence position `p % cap`.
class Dflash2ParityShadow {
public:
    void init(int64_t cap, int64_t tap_ld, int64_t hidden_size);
    void clear();
    void release();
    bool ready() const { return cap_ > 0 && !pos_tag_.empty(); }

    /// Invalidate positions strictly below `min_pos` (mirrors Dflash2Drafter::forget_before).
    void forget_before(int64_t min_pos);

    /// Record `n` committed rows at positions `[pos0, pos0 + n)`.
    /// `taps_f32`: [n, tap_ld] FP32; `ctx_bf16`: [n, hidden_size] BF16 (widened exactly to FP32).
    void record(int64_t pos0, int64_t n, const float* taps_f32, const uint16_t* ctx_bf16);

    /// Extract contiguous context rows `[ctx_pos0, kv_pos)` visible to a draft at `kv_pos` with floor `min_pos` and
    /// sliding `window`. Missing/unrecorded rows (if any) are zero-filled and counted in `missing_out`.
    void extract(int64_t min_pos, int64_t kv_pos, int window, std::vector<float>& taps_out, std::vector<float>& ctx_out,
                 int64_t& ctx_pos0_out, int64_t& ctx_rows_out, int64_t* missing_out = nullptr) const;

private:
    int64_t cap_ = 0;
    int64_t tap_ld_ = 0;
    int64_t hidden_ = 0;
    std::vector<int64_t> pos_tag_;
    std::vector<float> taps_;
    std::vector<float> ctx_;
};

/// Complete host snapshot of one DFlash2 draft step for --exp df2_parity_dump=DIR.
struct Dflash2ParityStepData {
    int step = 0;
    int session = 0;
    int32_t anchor_tok = 0;
    int64_t kv_pos = 0;
    int64_t min_pos = 0;
    int64_t ctx_pos0 = 0;
    int64_t ctx_rows = 0;
    int64_t ctx_missing_rows = 0;
    int block_size = 0;
    int layers = 0;
    int64_t hidden_size = 0;
    int n_targets = 0;
    std::vector<int> target_layers;
    bool hc_mean = false;
    int32_t mask_token_id = 0;
    int window = 0;
    bool causal = false;
    int heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int ff = 0;
    float rope_theta = 0.0f;
    float eps = 1e-6f;
    int conv_group = 0;
    int rank = 0;
    int top_k = 0;
    int64_t vocab_size = 0;
    bool draft_vocab_active = false;
    bool draft_vocab_extended = false;
    int64_t draft_vocab_rows = 0;
    std::string fc_fmt;
    std::string block_fmt;
    bool sampled = false;
    float temperature = 0.0f;

    std::vector<float> taps;                    ///< [ctx_rows, n_targets, hidden_size] FP32
    std::vector<float> ctx;                     ///< [ctx_rows, hidden_size] FP32
    std::vector<int32_t> block_tokens;          ///< [block_size] int32
    std::vector<float> embed_out;               ///< [block_size, hidden_size] FP32
    std::vector<std::vector<float>> layer_outs; ///< layers x [block_size, hidden_size] FP32
    std::vector<float> final_norm;              ///< [block_size, hidden_size] FP32
    std::vector<float> sel_hidden;              ///< [block_size - 1, rank] FP32
    std::vector<int32_t> selector_ids;          ///< [block_size - 1, top_k] int32
    std::vector<float> selector_scores;         ///< [block_size - 1, top_k] FP32
    std::vector<int32_t> drafted_tokens;        ///< [block_size - 1] int32
    std::vector<float> drafted_conf;            ///< [block_size - 1] FP32
    std::vector<float> draft_logits;            ///< optional [block_size - 1, vocab_size] FP32 (non-i8p heads only)
};

/// Summary entry written to `root_dir/steps.json` (directly consumed by `check_parity.py --cpp-parity-dir`).
struct Dflash2ParityIndexEntry {
    int step = 0;
    int64_t pos = 0;
    int32_t anchor_id = 0;
    int layers = 0;
    int top_k = 0;
    std::vector<int32_t> draft_ids;
    std::vector<int32_t> selector_ids;   ///< [n_drafts * top_k]
};

/// Writes one parity step directory `root_dir/step_XXXX/` with all binary tensors and `meta.json`.
bool write_dflash2_parity_step(const std::string& root_dir, const Dflash2ParityStepData& d, std::string& err);

/// Atomically writes `root_dir/steps.json` indexing all dumped parity steps for `check_parity.py`.
bool write_dflash2_parity_index(const std::string& root_dir, const std::vector<Dflash2ParityIndexEntry>& steps,
                                std::string& err);

}  // namespace basalt::core
