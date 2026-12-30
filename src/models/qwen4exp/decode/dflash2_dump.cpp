// src/models/qwen4exp/decode/dflash2_dump.cpp - host-only implementation of --exp tap_dump and --exp df2_parity_dump.
#include "basalt/models/qwen4exp/decode/dflash2_dump.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <locale>
#include <sstream>

namespace basalt::core {
namespace {

std::string join_path(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    const char last = dir.back();
    if (last == '/' || last == '\\') return dir + name;
    return dir + "/" + name;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back((char) c);
    }
    return out;
}

bool write_all(std::FILE* f, const void* data, size_t bytes, const std::string& path, std::string& err) {
    if (bytes == 0) return true;
    if (f == nullptr || std::fwrite(data, 1, bytes, f) != bytes) {
        err = "dflash2_dump: failed writing " + path;
        return false;
    }
    return true;
}

bool write_file_atomic(const std::string& path, const std::string& content, std::string& err) {
    const std::string tmp = path + ".tmp";
    std::FILE* f = basalt::platform::open_file_utf8(tmp, "wb");
    if (f == nullptr) {
        err = "dflash2_dump: cannot open " + tmp;
        return false;
    }
    const bool ok = write_all(f, content.data(), content.size(), tmp, err) && std::fflush(f) == 0;
    const int closed = std::fclose(f);
    if (!ok || closed != 0) {
        if (err.empty()) err = "dflash2_dump: failed flushing " + tmp;
        (void) basalt::platform::remove_file(tmp);
        return false;
    }
    if (!basalt::platform::rename_replace(tmp, path)) {
        (void) basalt::platform::remove_file(tmp);
        err = "dflash2_dump: failed replacing " + path;
        return false;
    }
    return true;
}

bool write_binary_file(const std::string& path, const void* data, size_t bytes, std::string& err) {
    std::FILE* f = basalt::platform::open_file_utf8(path, "wb");
    if (f == nullptr) {
        err = "dflash2_dump: cannot open " + path;
        return false;
    }
    const bool ok = write_all(f, data, bytes, path, err) && std::fflush(f) == 0;
    const int closed = std::fclose(f);
    if (!ok || closed != 0) {
        if (err.empty()) err = "dflash2_dump: failed flushing " + path;
        return false;
    }
    return true;
}

std::string format_index_name(const char* prefix, int index) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%s_%04d", prefix, index);
    return std::string(buf);
}

}  // namespace

// ================================ Dflash2TapShardWriter ================================

Dflash2TapShardWriter::~Dflash2TapShardWriter() { close(); }

std::string Dflash2TapShardWriter::shard_dir_path(const std::string& root, int index) {
    return join_path(root, format_index_name("shard", index));
}

bool Dflash2TapShardWriter::init(const Dflash2TapShardConfig& cfg, std::string& err) {
    std::lock_guard<std::mutex> lock(mu_);
    close_files_locked();
    if (cfg.root_dir.empty() || cfg.topk < 1 || cfg.topk > 64 || cfg.shard_target_tokens < 1 ||
        cfg.n_targets < 1 || cfg.hidden_size < 1 || cfg.vocab_size < 1) {
        err = "tap_dump: invalid shard writer configuration";
        return false;
    }
    if (!basalt::platform::make_dirs(cfg.root_dir)) {
        err = "tap_dump: cannot create directory " + cfg.root_dir;
        return false;
    }
    cfg_ = cfg;
    ids_filename_ = "top" + std::to_string(cfg_.topk) + "_ids.i32";
    logits_filename_ = "top" + std::to_string(cfg_.topk) + "_logits.f16";
    initialized_ = true;
    shard_index_ = -1;
    shard_tokens_ = 0;
    total_tokens_ = 0;
    total_sequences_ = 0;
    seq_open_ = false;
    active_seq_next_pos_ = -1;
    active_seq_session_ = -1;
    seqs_.clear();
    return true;
}

void Dflash2TapShardWriter::close_files_locked() {
    auto close_one = [](std::FILE*& f) {
        if (f != nullptr) {
            (void) std::fflush(f);
            (void) std::fclose(f);
            f = nullptr;
        }
    };
    close_one(f_tokens_);
    close_one(f_taps_);
    close_one(f_ids_);
    close_one(f_logits_);
}

bool Dflash2TapShardWriter::open_shard(int index, std::string& err) {
    close_files_locked();
    cur_dir_ = shard_dir_path(cfg_.root_dir, index);
    if (!basalt::platform::make_dirs(cur_dir_)) {
        err = "tap_dump: cannot create shard directory " + cur_dir_;
        return false;
    }
    const std::string p_tok = join_path(cur_dir_, "tokens.i32");
    const std::string p_taps = join_path(cur_dir_, "taps.bf16");
    const std::string p_ids = join_path(cur_dir_, ids_filename_);
    const std::string p_logits = join_path(cur_dir_, logits_filename_);
    f_tokens_ = basalt::platform::open_file_utf8(p_tok, "wb");
    f_taps_ = basalt::platform::open_file_utf8(p_taps, "wb");
    f_ids_ = basalt::platform::open_file_utf8(p_ids, "wb");
    f_logits_ = basalt::platform::open_file_utf8(p_logits, "wb");
    if (!f_tokens_ || !f_taps_ || !f_ids_ || !f_logits_) {
        close_files_locked();
        err = "tap_dump: cannot open shard files in " + cur_dir_;
        return false;
    }
    shard_index_ = index;
    shard_tokens_ = 0;
    seqs_.clear();
    return write_meta_locked(err);
}

bool Dflash2TapShardWriter::write_meta_locked(std::string& err) {
    if (shard_index_ < 0 || cur_dir_.empty()) return true;
    std::ostringstream js;
    js.imbue(std::locale::classic());
    js << "{\n";
    js << "  \"format_version\": 1,\n";
    js << "  \"shard_index\": " << shard_index_ << ",\n";
    js << "  \"n_tokens\": " << shard_tokens_ << ",\n";
    js << "  \"n_targets\": " << cfg_.n_targets << ",\n";
    js << "  \"hidden_size\": " << cfg_.hidden_size << ",\n";
    js << "  \"vocab_size\": " << cfg_.vocab_size << ",\n";
    js << "  \"top_k\": " << cfg_.topk << ",\n";
    js << "  \"topk\": " << cfg_.topk << ",\n";
    js << "  \"target_layers\": [";
    for (size_t i = 0; i < cfg_.target_layers.size(); ++i) {
        if (i > 0) js << ", ";
        js << cfg_.target_layers[i];
    }
    js << "],\n";
    js << "  \"hc_mean\": " << (cfg_.hc_mean ? "true" : "false") << ",\n";
    js << "  \"mask_token_id\": " << cfg_.mask_token_id << ",\n";
    js << "  \"head_mode\": \"" << json_escape(cfg_.head_mode) << "\",\n";
    js << "  \"files\": {\n";
    js << "    \"tokens\": \"tokens.i32\",\n";
    js << "    \"taps\": \"taps.bf16\",\n";
    js << "    \"topk_ids\": \"" << json_escape(ids_filename_) << "\",\n";
    js << "    \"topk_logits\": \"" << json_escape(logits_filename_) << "\"\n";
    js << "  },\n";
    js << "  \"seq_offsets\": [0";
    for (const SeqRec& s : seqs_) js << ", " << (s.token_offset + s.length);
    js << "],\n";
    js << "  \"seqs\": [";
    for (size_t i = 0; i < seqs_.size(); ++i) {
        const SeqRec& s = seqs_[i];
        js << (i == 0 ? "\n" : ",\n");
        js << "    {\"index\": " << s.index
           << ", \"offset\": " << s.token_offset
           << ", \"length\": " << s.length
           << ", \"start_pos\": " << s.start_pos
           << ", \"session\": " << s.session << "}";
    }
    if (!seqs_.empty()) js << "\n  ";
    js << "],\n";
    js << "  \"sequences\": [";
    for (size_t i = 0; i < seqs_.size(); ++i) {
        const SeqRec& s = seqs_[i];
        js << (i == 0 ? "\n" : ",\n");
        js << "    {\"index\": " << s.index
           << ", \"token_offset\": " << s.token_offset
           << ", \"length\": " << s.length
           << ", \"start_pos\": " << s.start_pos
           << ", \"session\": " << s.session << "}";
    }
    if (!seqs_.empty()) js << "\n  ";
    js << "]\n";
    js << "}\n";
    return write_file_atomic(join_path(cur_dir_, "meta.json"), js.str(), err);
}

bool Dflash2TapShardWriter::append(const int64_t* tokens, const float* taps_f32, const int32_t* topk_ids,
                                   const uint16_t* topk_logits_f16, int64_t n, int64_t start_pos, int session,
                                   bool force_new_seq, std::string& err) {
    if (n <= 0) return true;
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_) {
        err = "tap_dump: shard writer is not initialized";
        return false;
    }
    if (tokens == nullptr || taps_f32 == nullptr || topk_ids == nullptr || topk_logits_f16 == nullptr) {
        err = "tap_dump: null input buffer";
        return false;
    }
    const bool continues = seq_open_ && !force_new_seq && start_pos > 0 &&
                           start_pos == active_seq_next_pos_ && session == active_seq_session_;
    const bool new_seq = !continues;
    if (shard_index_ < 0) {
        if (!open_shard(0, err)) return false;
    } else if (new_seq && shard_tokens_ >= cfg_.shard_target_tokens) {
        if (!write_meta_locked(err)) return false;
        if (!open_shard(shard_index_ + 1, err)) return false;
    }
    if (new_seq) {
        SeqRec rec;
        rec.index = total_sequences_++;
        rec.token_offset = shard_tokens_;
        rec.length = 0;
        rec.start_pos = start_pos;
        rec.session = session;
        seqs_.push_back(rec);
        seq_open_ = true;
        active_seq_session_ = session;
    }

    tok_buf_.resize((size_t) n);
    for (int64_t i = 0; i < n; ++i) tok_buf_[(size_t) i] = (int32_t) tokens[i];

    const size_t tap_elems = (size_t) n * (size_t) cfg_.n_targets * (size_t) cfg_.hidden_size;
    bf16_buf_.resize(tap_elems);
    for (size_t i = 0; i < tap_elems; ++i) bf16_buf_[i] = basalt::kernels::bf16_from_f32(taps_f32[i]);

    const size_t topk_elems = (size_t) n * (size_t) cfg_.topk;
    if (!write_all(f_tokens_, tok_buf_.data(), tok_buf_.size() * sizeof(int32_t), join_path(cur_dir_, "tokens.i32"), err) ||
        !write_all(f_taps_, bf16_buf_.data(), bf16_buf_.size() * sizeof(uint16_t), join_path(cur_dir_, "taps.bf16"), err) ||
        !write_all(f_ids_, topk_ids, topk_elems * sizeof(int32_t), join_path(cur_dir_, ids_filename_), err) ||
        !write_all(f_logits_, topk_logits_f16, topk_elems * sizeof(uint16_t), join_path(cur_dir_, logits_filename_), err)) {
        return false;
    }
    if (std::fflush(f_tokens_) != 0 || std::fflush(f_taps_) != 0 || std::fflush(f_ids_) != 0 || std::fflush(f_logits_) != 0) {
        err = "tap_dump: fflush failed in " + cur_dir_;
        return false;
    }

    seqs_.back().length += n;
    shard_tokens_ += n;
    total_tokens_ += n;
    active_seq_next_pos_ = start_pos + n;
    return write_meta_locked(err);
}

bool Dflash2TapShardWriter::end_sequence(std::string& err) {
    std::lock_guard<std::mutex> lock(mu_);
    seq_open_ = false;
    active_seq_next_pos_ = -1;
    active_seq_session_ = -1;
    if (!initialized_ || shard_index_ < 0) return true;
    if ((f_tokens_ && std::fflush(f_tokens_) != 0) || (f_taps_ && std::fflush(f_taps_) != 0) ||
        (f_ids_ && std::fflush(f_ids_) != 0) || (f_logits_ && std::fflush(f_logits_) != 0)) {
        err = "tap_dump: fflush failed in " + cur_dir_;
        return false;
    }
    return write_meta_locked(err);
}

bool Dflash2TapShardWriter::flush(std::string& err) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_ || shard_index_ < 0) return true;
    if ((f_tokens_ && std::fflush(f_tokens_) != 0) || (f_taps_ && std::fflush(f_taps_) != 0) ||
        (f_ids_ && std::fflush(f_ids_) != 0) || (f_logits_ && std::fflush(f_logits_) != 0)) {
        err = "tap_dump: fflush failed in " + cur_dir_;
        return false;
    }
    return write_meta_locked(err);
}

void Dflash2TapShardWriter::close() {
    std::lock_guard<std::mutex> lock(mu_);
    if (initialized_ && shard_index_ >= 0) {
        std::string ignore;
        (void) write_meta_locked(ignore);
    }
    close_files_locked();
    seq_open_ = false;
    active_seq_next_pos_ = -1;
    active_seq_session_ = -1;
}

// ================================ Dflash2ParityShadow ================================

void Dflash2ParityShadow::init(int64_t cap, int64_t tap_ld, int64_t hidden_size) {
    cap_ = cap;
    tap_ld_ = tap_ld;
    hidden_ = hidden_size;
    pos_tag_.assign((size_t) cap_, -1);
    taps_.assign((size_t) cap_ * (size_t) tap_ld_, 0.0f);
    ctx_.assign((size_t) cap_ * (size_t) hidden_, 0.0f);
}

void Dflash2ParityShadow::clear() {
    std::fill(pos_tag_.begin(), pos_tag_.end(), -1);
}

void Dflash2ParityShadow::release() {
    cap_ = tap_ld_ = hidden_ = 0;
    pos_tag_.clear();
    pos_tag_.shrink_to_fit();
    taps_.clear();
    taps_.shrink_to_fit();
    ctx_.clear();
    ctx_.shrink_to_fit();
}

void Dflash2ParityShadow::forget_before(int64_t min_pos) {
    for (int64_t& tag : pos_tag_)
        if (tag >= 0 && tag < min_pos) tag = -1;
}

void Dflash2ParityShadow::record(int64_t pos0, int64_t n, const float* taps_f32, const uint16_t* ctx_bf16) {
    if (!ready() || n <= 0) return;
    if (pos0 == 0) clear();
    for (int64_t i = 0; i < n; ++i) {
        const int64_t p = pos0 + i;
        if (p < 0) continue;
        const size_t slot = (size_t) (p % cap_);
        pos_tag_[slot] = p;
        if (taps_f32 != nullptr) {
            std::memcpy(taps_.data() + slot * (size_t) tap_ld_,
                        taps_f32 + (size_t) i * (size_t) tap_ld_,
                        (size_t) tap_ld_ * sizeof(float));
        }
        if (ctx_bf16 != nullptr) {
            float* dst = ctx_.data() + slot * (size_t) hidden_;
            const uint16_t* src = ctx_bf16 + (size_t) i * (size_t) hidden_;
            for (int64_t d = 0; d < hidden_; ++d) dst[d] = basalt::kernels::f32_from_bf16(src[d]);
        }
    }
}

void Dflash2ParityShadow::extract(int64_t min_pos, int64_t kv_pos, int window, std::vector<float>& taps_out,
                                  std::vector<float>& ctx_out, int64_t& ctx_pos0_out, int64_t& ctx_rows_out,
                                  int64_t* missing_out) const {
    const int64_t floor_pos = std::max<int64_t>(0, std::max(min_pos, kv_pos - (int64_t) window));
    const int64_t end_pos = std::max<int64_t>(floor_pos, kv_pos);
    const int64_t rows = end_pos - floor_pos;
    ctx_pos0_out = floor_pos;
    ctx_rows_out = rows;
    int64_t missing = 0;
    taps_out.assign((size_t) rows * (size_t) tap_ld_, 0.0f);
    ctx_out.assign((size_t) rows * (size_t) hidden_, 0.0f);
    if (ready()) {
        for (int64_t i = 0; i < rows; ++i) {
            const int64_t p = floor_pos + i;
            const size_t slot = (size_t) (p % cap_);
            if (pos_tag_[slot] == p) {
                std::memcpy(taps_out.data() + (size_t) i * (size_t) tap_ld_,
                            taps_.data() + slot * (size_t) tap_ld_,
                            (size_t) tap_ld_ * sizeof(float));
                std::memcpy(ctx_out.data() + (size_t) i * (size_t) hidden_,
                            ctx_.data() + slot * (size_t) hidden_,
                            (size_t) hidden_ * sizeof(float));
            } else {
                ++missing;
            }
        }
    } else {
        missing = rows;
    }
    if (missing_out != nullptr) *missing_out = missing;
}

// ================================ write_dflash2_parity_step ================================

bool write_dflash2_parity_step(const std::string& root_dir, const Dflash2ParityStepData& d, std::string& err) {
    if (root_dir.empty()) {
        err = "df2_parity_dump: empty root directory";
        return false;
    }
    const std::string step_dir = join_path(root_dir, format_index_name("step", d.step));
    if (!basalt::platform::make_dirs(step_dir)) {
        err = "df2_parity_dump: cannot create directory " + step_dir;
        return false;
    }

    if (!write_binary_file(join_path(step_dir, "taps.f32"), d.taps.data(), d.taps.size() * sizeof(float), err) ||
        !write_binary_file(join_path(step_dir, "ctx.f32"), d.ctx.data(), d.ctx.size() * sizeof(float), err) ||
        !write_binary_file(join_path(step_dir, "block_tokens.i32"), d.block_tokens.data(), d.block_tokens.size() * sizeof(int32_t), err) ||
        !write_binary_file(join_path(step_dir, "embed_out.f32"), d.embed_out.data(), d.embed_out.size() * sizeof(float), err)) {
        return false;
    }
    for (size_t l = 0; l < d.layer_outs.size(); ++l) {
        const std::string fname = "layer_" + std::to_string(l) + "_out.f32";
        if (!write_binary_file(join_path(step_dir, fname), d.layer_outs[l].data(), d.layer_outs[l].size() * sizeof(float), err))
            return false;
    }
    if (!write_binary_file(join_path(step_dir, "final_norm.f32"), d.final_norm.data(), d.final_norm.size() * sizeof(float), err) ||
        !write_binary_file(join_path(step_dir, "sel_hidden.f32"), d.sel_hidden.data(), d.sel_hidden.size() * sizeof(float), err) ||
        !write_binary_file(join_path(step_dir, "selector_ids.i32"), d.selector_ids.data(), d.selector_ids.size() * sizeof(int32_t), err) ||
        !write_binary_file(join_path(step_dir, "selector_scores.f32"), d.selector_scores.data(), d.selector_scores.size() * sizeof(float), err) ||
        !write_binary_file(join_path(step_dir, "drafted_tokens.i32"), d.drafted_tokens.data(), d.drafted_tokens.size() * sizeof(int32_t), err) ||
        !write_binary_file(join_path(step_dir, "drafted_conf.f32"), d.drafted_conf.data(), d.drafted_conf.size() * sizeof(float), err)) {
        return false;
    }
    if (d.block_size > 1 && d.hidden_size > 0 && d.final_norm.size() >= (size_t) d.block_size * (size_t) d.hidden_size) {
        const size_t n_draft_elems = (size_t) (d.block_size - 1) * (size_t) d.hidden_size;
        if (!write_binary_file(join_path(step_dir, "final_normed.f32"), d.final_norm.data() + (size_t) d.hidden_size,
                               n_draft_elems * sizeof(float), err)) {
            return false;
        }
    }
    if (!d.draft_logits.empty()) {
        if (!write_binary_file(join_path(step_dir, "draft_logits.f32"), d.draft_logits.data(), d.draft_logits.size() * sizeof(float), err))
            return false;
    }

    std::ostringstream js;
    js.imbue(std::locale::classic());
    js << std::setprecision(9);
    js << "{\n";
    js << "  \"format_version\": 1,\n";
    js << "  \"step\": " << d.step << ",\n";
    js << "  \"session\": " << d.session << ",\n";
    js << "  \"anchor_tok\": " << d.anchor_tok << ",\n";
    js << "  \"kv_pos\": " << d.kv_pos << ",\n";
    js << "  \"min_pos\": " << d.min_pos << ",\n";
    js << "  \"ctx_pos0\": " << d.ctx_pos0 << ",\n";
    js << "  \"ctx_rows\": " << d.ctx_rows << ",\n";
    js << "  \"ctx_missing_rows\": " << d.ctx_missing_rows << ",\n";
    js << "  \"block_size\": " << d.block_size << ",\n";
    js << "  \"n_drafts\": " << std::max(0, d.block_size - 1) << ",\n";
    js << "  \"layers\": " << d.layers << ",\n";
    js << "  \"hidden_size\": " << d.hidden_size << ",\n";
    js << "  \"n_targets\": " << d.n_targets << ",\n";
    js << "  \"target_layers\": [";
    for (size_t i = 0; i < d.target_layers.size(); ++i) {
        if (i > 0) js << ", ";
        js << d.target_layers[i];
    }
    js << "],\n";
    js << "  \"hc_mean\": " << (d.hc_mean ? "true" : "false") << ",\n";
    js << "  \"mask_token_id\": " << d.mask_token_id << ",\n";
    js << "  \"window\": " << d.window << ",\n";
    js << "  \"causal\": " << (d.causal ? "true" : "false") << ",\n";
    js << "  \"heads\": " << d.heads << ",\n";
    js << "  \"kv_heads\": " << d.kv_heads << ",\n";
    js << "  \"head_dim\": " << d.head_dim << ",\n";
    js << "  \"ff\": " << d.ff << ",\n";
    js << "  \"rope_theta\": " << d.rope_theta << ",\n";
    js << "  \"eps\": " << d.eps << ",\n";
    js << "  \"conv_group\": " << d.conv_group << ",\n";
    js << "  \"rank\": " << d.rank << ",\n";
    js << "  \"top_k\": " << d.top_k << ",\n";
    js << "  \"vocab_size\": " << d.vocab_size << ",\n";
    js << "  \"draft_vocab_active\": " << (d.draft_vocab_active ? "true" : "false") << ",\n";
    js << "  \"draft_vocab_extended\": " << (d.draft_vocab_extended ? "true" : "false") << ",\n";
    js << "  \"draft_vocab_rows\": " << d.draft_vocab_rows << ",\n";
    js << "  \"fc_fmt\": \"" << json_escape(d.fc_fmt) << "\",\n";
    js << "  \"block_fmt\": \"" << json_escape(d.block_fmt) << "\",\n";
    js << "  \"sampled\": " << (d.sampled ? "true" : "false") << ",\n";
    js << "  \"temperature\": " << d.temperature << ",\n";
    js << "  \"has_full_draft_logits\": " << (!d.draft_logits.empty() ? "true" : "false") << "\n";
    js << "}\n";
    return write_file_atomic(join_path(step_dir, "meta.json"), js.str(), err);
}

bool write_dflash2_parity_index(const std::string& root_dir, const std::vector<Dflash2ParityIndexEntry>& steps,
                                std::string& err) {
    if (root_dir.empty()) {
        err = "df2_parity_dump: empty root directory";
        return false;
    }
    if (!basalt::platform::make_dirs(root_dir)) {
        err = "df2_parity_dump: cannot create directory " + root_dir;
        return false;
    }
    std::ostringstream js;
    js.imbue(std::locale::classic());
    js << "{\n  \"format_version\": 1,\n  \"steps\": [";
    for (size_t i = 0; i < steps.size(); ++i) {
        const Dflash2ParityIndexEntry& e = steps[i];
        const std::string sname = format_index_name("step", e.step);
        js << (i == 0 ? "\n" : ",\n");
        js << "    {\n";
        js << "      \"step\": " << e.step << ",\n";
        js << "      \"pos\": " << e.pos << ",\n";
        js << "      \"anchor_id\": " << e.anchor_id << ",\n";
        js << "      \"draft_ids\": [";
        for (size_t j = 0; j < e.draft_ids.size(); ++j) {
            if (j > 0) js << ", ";
            js << e.draft_ids[j];
        }
        js << "],\n";
        js << "      \"top16_ids\": [";
        const size_t n_drafts = e.draft_ids.size();
        const size_t k = e.top_k > 0 ? (size_t) e.top_k : 0u;
        for (size_t r = 0; r < n_drafts && k > 0 && (r + 1) * k <= e.selector_ids.size(); ++r) {
            if (r > 0) js << ", ";
            js << "[";
            for (size_t c = 0; c < k; ++c) {
                if (c > 0) js << ", ";
                js << e.selector_ids[r * k + c];
            }
            js << "]";
        }
        js << "],\n";
        js << "      \"layer_files\": {\n";
        js << "        \"ctx\": \"" << sname << "/ctx.f32\",\n";
        for (int l = 0; l < e.layers; ++l) {
            js << "        \"layer_" << l << "\": \"" << sname << "/layer_" << l << "_out.f32\",\n";
        }
        js << "        \"final_normed\": \"" << sname << "/final_normed.f32\",\n";
        js << "        \"sel_h\": \"" << sname << "/sel_hidden.f32\"\n";
        js << "      }\n";
        js << "    }";
    }
    if (!steps.empty()) js << "\n  ";
    js << "]\n}\n";
    return write_file_atomic(join_path(root_dir, "steps.json"), js.str(), err);
}

}  // namespace basalt::core
