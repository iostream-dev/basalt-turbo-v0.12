// tests/models/qwen4exp/dflash2_dump_test.cpp - host-only CPU unit tests for --exp tap_dump shard writing,
// --exp df2_parity_dump shadow/step serialization, and --fc-q8 repack gating (no GPU or pack file required).
#include "basalt/models/qwen4exp/decode/dflash2_dump.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/file.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace basalt::core;
namespace fs = std::filesystem;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

template <typename T>
bool read_bin(const fs::path& p, std::vector<T>& out) {
    uint64_t sz = 0;
    if (!basalt::platform::file_size(p.string(), sz) || sz % sizeof(T) != 0) return false;
    out.resize((size_t) (sz / sizeof(T)));
    std::FILE* f = basalt::platform::open_file_utf8(p.string(), "rb");
    if (!f) return false;
    const size_t got = out.empty() ? 0 : std::fread(out.data(), sizeof(T), out.size(), f);
    std::fclose(f);
    return got == out.size();
}

bool read_json_file(const fs::path& p, Json& out) {
    std::vector<char> bytes;
    if (!read_bin(p, bytes)) return false;
    std::string err;
    return parse_json(bytes.data(), bytes.size(), out, err);
}

void test_fc_q8_repack_policy() {
    check(!dflash2_repack_q8_to_fp4(true, false, "fc.weight", true),
          "df2_fp4=1, df2_fc_fp4=0 keeps Q8_0 fc.weight as Q8 (--fc-q8 compatible)");
    check(dflash2_repack_q8_to_fp4(true, false, "layers.0.self_attn.q_proj.weight", true),
          "df2_fp4=1, df2_fc_fp4=0 repacks Q8_0 block projections to NVFP4");
    check(dflash2_repack_q8_to_fp4(true, true, "fc.weight", true),
          "df2_fp4=1, df2_fc_fp4=1 repacks Q8_0 fc.weight to NVFP4");
    check(!dflash2_repack_q8_to_fp4(false, true, "fc.weight", true),
          "df2_fp4=0 disables all Q8_0->NVFP4 repacking");
    check(!dflash2_repack_q8_to_fp4(true, true, "layers.0.self_attn.q_proj.weight", false),
          "unsuitable projection shape is never repacked");
}

void test_tap_shard_writer(const fs::path& root) {
    const fs::path dump_dir = root / "tap_shards";
    Dflash2TapShardConfig cfg;
    cfg.root_dir = dump_dir.string();
    cfg.topk = 16;
    cfg.shard_target_tokens = 6;
    cfg.n_targets = 2;
    cfg.hidden_size = 4;
    cfg.vocab_size = 248320;
    cfg.target_layers = {19, 23};
    cfg.hc_mean = false;
    cfg.mask_token_id = 248077;
    cfg.head_mode = "head_topk_bf16";

    Dflash2TapShardWriter w;
    std::string err;
    check(w.init(cfg, err), "tap writer init");

    auto make_chunk = [&](int64_t n, int32_t tok_base, float tap_base,
                          std::vector<int64_t>& toks, std::vector<float>& taps,
                          std::vector<int32_t>& ids, std::vector<uint16_t>& logits) {
        toks.resize((size_t) n);
        taps.resize((size_t) n * (size_t) cfg.n_targets * (size_t) cfg.hidden_size);
        ids.resize((size_t) n * (size_t) cfg.topk);
        logits.resize((size_t) n * (size_t) cfg.topk);
        for (int64_t i = 0; i < n; ++i) {
            toks[(size_t) i] = tok_base + (int32_t) i;
            for (size_t j = 0; j < (size_t) cfg.n_targets * (size_t) cfg.hidden_size; ++j)
                taps[(size_t) i * (size_t) cfg.n_targets * (size_t) cfg.hidden_size + j] =
                    tap_base + (float) i * 0.25f + (float) j * 0.0625f;
            for (int k = 0; k < cfg.topk; ++k) {
                ids[(size_t) i * (size_t) cfg.topk + (size_t) k] = (int32_t) (tok_base + i * 100 + k);
                logits[(size_t) i * (size_t) cfg.topk + (size_t) k] =
                    basalt::kernels::f16_from_f32(12.0f - (float) k * 0.5f + (float) i * 0.125f);
            }
        }
    };

    // Sequence 0 split across 2 prefill chunks: [0..2] (len 3) + [3..4] (len 2) => total len 5 in shard_0000.
    // Include exact IEEE round-to-nearest-even BF16 tie cases in taps[0, 0..1]:
    //   0x3F808000 (1.0 + 2^-8, LSB=0, tie -> 0x3F80 even)
    //   0x3F818000 (1.0 + 3*2^-8, LSB=1, tie -> 0x3F82 even)
    std::vector<int64_t> t0, t1, t2, t3;
    std::vector<float> p0, p1, p2, p3;
    std::vector<int32_t> i0, i1, i2, i3;
    std::vector<uint16_t> l0, l1, l2, l3;
    make_chunk(3, 100, 1.0f, t0, p0, i0, l0);
    {
        const uint32_t tie_even = 0x3F808000u;
        const uint32_t tie_odd = 0x3F818000u;
        std::memcpy(&p0[0], &tie_even, 4);
        std::memcpy(&p0[1], &tie_odd, 4);
    }
    make_chunk(2, 103, 2.0f, t1, p1, i1, l1);
    check(w.append(t0.data(), p0.data(), i0.data(), l0.data(), 3, 0, 0, true, err), "append seq0 chunk0");
    check(w.append(t1.data(), p1.data(), i1.data(), l1.data(), 2, 3, 0, false, err), "append seq0 chunk1");
    check(w.end_sequence(err), "end seq0");

    // Sequence 1 (len 4): shard_0000 had 5 < 6 tokens, so seq1 stays in shard_0000 (n_tokens = 9) without splitting.
    make_chunk(4, 200, -1.5f, t2, p2, i2, l2);
    check(w.append(t2.data(), p2.data(), i2.data(), l2.data(), 4, 0, 0, true, err), "append seq1");
    check(w.end_sequence(err), "end seq1");

    // Sequence 2 (len 3): shard_0000 now has 9 >= 6 tokens, so seq2 rolls cleanly into shard_0001.
    make_chunk(3, 300, 0.5f, t3, p3, i3, l3);
    check(w.append(t3.data(), p3.data(), i3.data(), l3.data(), 3, 0, 0, true, err), "append seq2 (rolls shard)");
    check(w.end_sequence(err), "end seq2");
    check(w.flush(err), "flush tap writer");
    w.close();

    check(w.shard_index() == 1 && w.total_tokens() == 12 && w.total_sequences() == 3,
          "writer counters match 2 shards / 12 tokens / 3 sequences");

    // Verify shard_0000 meta.json & binary files
    Json m0, m1;
    check(read_json_file(dump_dir / "shard_0000" / "meta.json", m0), "parse shard_0000/meta.json");
    check(read_json_file(dump_dir / "shard_0001" / "meta.json", m1), "parse shard_0001/meta.json");
    check(m0.get("n_tokens") && m0.get("n_tokens")->u64() == 9, "shard_0000 n_tokens == 9");
    check(m0.get("top_k") && m0.get("top_k")->u64() == 16 && m0.get("topk") && m0.get("topk")->u64() == 16,
          "shard_0000 top_k & topk == 16");
    check(m0.get("mask_token_id") && m0.get("mask_token_id")->u64() == 248077, "shard_0000 mask_token_id");
    const Json* seqs0 = m0.get("seqs");
    check(seqs0 && seqs0->is_array() && seqs0->items.size() == 2 &&
              seqs0->items[0].get("offset") && seqs0->items[0].get("offset")->u64() == 0 &&
              seqs0->items[0].get("length") && seqs0->items[0].get("length")->u64() == 5 &&
              seqs0->items[1].get("offset") && seqs0->items[1].get("offset")->u64() == 5 &&
              seqs0->items[1].get("length") && seqs0->items[1].get("length")->u64() == 4,
          "shard_0000 seqs entries match train_dflash2 schema");
    const Json* off0 = m0.get("seq_offsets");
    check(off0 && off0->is_array() && off0->items.size() == 3 &&
              off0->items[0].u64() == 0 && off0->items[1].u64() == 5 && off0->items[2].u64() == 9,
          "shard_0000 seq_offsets == [0, 5, 9] (multi-chunk stitched)");
    check(m1.get("n_tokens") && m1.get("n_tokens")->u64() == 3, "shard_0001 n_tokens == 3");
    const Json* off1 = m1.get("seq_offsets");
    check(off1 && off1->is_array() && off1->items.size() == 2 &&
              off1->items[0].u64() == 0 && off1->items[1].u64() == 3,
          "shard_0001 seq_offsets == [0, 3]");

    std::vector<int32_t> r_tok, r_ids;
    std::vector<uint16_t> r_taps, r_logits;
    check(read_bin(dump_dir / "shard_0000" / "tokens.i32", r_tok) && r_tok.size() == 9, "shard_0000 tokens.i32 size");
    check(r_tok[0] == 100 && r_tok[3] == 103 && r_tok[5] == 200 && r_tok[8] == 203, "shard_0000 tokens.i32 values");
    check(read_bin(dump_dir / "shard_0000" / "taps.bf16", r_taps) && r_taps.size() == 9 * 2 * 4, "shard_0000 taps.bf16 size");
    check(r_taps[0] == 0x3F80u && r_taps[1] == 0x3F82u, "taps.bf16 IEEE round-to-nearest-even ties");
    check(read_bin(dump_dir / "shard_0000" / "top16_ids.i32", r_ids) && r_ids.size() == 9 * 16, "shard_0000 top16_ids.i32 size");
    check(r_ids[0] == 100 && r_ids[15] == 115 && r_ids[5 * 16 + 0] == 200, "shard_0000 top16_ids.i32 alignment");
    check(read_bin(dump_dir / "shard_0000" / "top16_logits.f16", r_logits) && r_logits.size() == 9 * 16,
          "shard_0000 top16_logits.f16 size");
    check(r_logits[0] == basalt::kernels::f16_from_f32(12.0f) && r_logits[15] == basalt::kernels::f16_from_f32(4.5f),
          "shard_0000 top16_logits.f16 exact FP16 bits");

    // Verify configurable topk=32 filenames (top32_ids.i32 / top32_logits.f16)
    Dflash2TapShardConfig cfg32 = cfg;
    cfg32.root_dir = (root / "tap_shards_k32").string();
    cfg32.topk = 32;
    Dflash2TapShardWriter w32;
    check(w32.init(cfg32, err), "tap writer init topk=32");
    std::vector<int64_t> tk32 = {7, 8};
    std::vector<float> tp32(2 * 8, 0.5f);
    std::vector<int32_t> id32(2 * 32, 42);
    std::vector<uint16_t> lg32(2 * 32, basalt::kernels::f16_from_f32(3.25f));
    check(w32.append(tk32.data(), tp32.data(), id32.data(), lg32.data(), 2, 0, 0, true, err), "append topk=32");
    w32.close();
    std::vector<int32_t> r_id32;
    std::vector<uint16_t> r_lg32;
    check(read_bin(root / "tap_shards_k32" / "shard_0000" / "top32_ids.i32", r_id32) && r_id32.size() == 64,
          "topk=32 writes top32_ids.i32");
    check(read_bin(root / "tap_shards_k32" / "shard_0000" / "top32_logits.f16", r_lg32) && r_lg32.size() == 64,
          "topk=32 writes top32_logits.f16");
}

void test_parity_shadow_and_step(const fs::path& root) {
    Dflash2ParityShadow sh;
    const int64_t cap = 8, tap_ld = 6, hidden = 4;
    sh.init(cap, tap_ld, hidden);

    // Record 10 rows (wraps cap=8), overwrite positions 6..7 with updated values
    std::vector<float> taps(10 * tap_ld);
    std::vector<uint16_t> ctx_bf(10 * hidden);
    for (int64_t p = 0; p < 10; ++p) {
        for (int64_t d = 0; d < tap_ld; ++d) taps[(size_t) (p * tap_ld + d)] = (float) (p * 10 + d);
        for (int64_t d = 0; d < hidden; ++d) ctx_bf[(size_t) (p * hidden + d)] = basalt::kernels::bf16_from_f32((float) (p + d * 0.5f));
    }
    sh.record(0, 6, taps.data(), ctx_bf.data());
    sh.record(6, 4, taps.data() + 6 * tap_ld, ctx_bf.data() + 6 * hidden);

    // Overwrite positions 6..7 as if rejected draft rows were replaced by newly accepted rows
    std::vector<float> taps_fix(2 * tap_ld, -9.0f);
    std::vector<uint16_t> ctx_fix(2 * hidden, basalt::kernels::bf16_from_f32(-3.5f));
    sh.record(6, 2, taps_fix.data(), ctx_fix.data());

    std::vector<float> out_taps, out_ctx;
    int64_t pos0 = -1, rows = -1, missing = -1;
    sh.extract(0, 10, 6, out_taps, out_ctx, pos0, rows, &missing);
    check(pos0 == 4 && rows == 6 && missing == 0, "parity shadow ring-wrap extract [4..10) with 0 missing");
    check(out_taps[0] == 40.0f && out_taps[(size_t) (2 * tap_ld)] == -9.0f && out_taps[(size_t) (4 * tap_ld)] == 80.0f,
          "parity shadow preserves pos 4, overwrites pos 6..7, retains pos 8..9");
    check(out_ctx[(size_t) (2 * hidden)] == -3.5f && out_ctx[(size_t) (5 * hidden)] == 9.0f,
          "parity shadow BF16->FP32 ctx values exact");

    sh.forget_before(7);
    sh.extract(7, 10, 6, out_taps, out_ctx, pos0, rows, &missing);
    check(pos0 == 7 && rows == 3 && missing == 0, "parity shadow forget_before(7) extracts [7..10)");

    // Write full parity step_0000 and verify all files + meta.json
    Dflash2ParityStepData step;
    step.step = 0;
    step.session = 0;
    step.anchor_tok = 42;
    step.kv_pos = 10;
    step.min_pos = 7;
    step.ctx_pos0 = pos0;
    step.ctx_rows = rows;
    step.ctx_missing_rows = missing;
    step.block_size = 8;
    step.layers = 2;
    step.hidden_size = hidden;
    step.n_targets = 2;
    step.target_layers = {19, 23};
    step.hc_mean = false;
    step.mask_token_id = 248077;
    step.window = 2048;
    step.causal = true;
    step.heads = 16;
    step.kv_heads = 2;
    step.head_dim = 128;
    step.ff = 6144;
    step.rope_theta = 1e7f;
    step.eps = 1e-6f;
    step.conv_group = 16;
    step.rank = 4;
    step.top_k = 4;
    step.vocab_size = 32;
    step.fc_fmt = "Q8_0";
    step.block_fmt = "NVFP4_PLANES";
    step.taps = out_taps;
    step.ctx = out_ctx;
    step.block_tokens = {42, 248077, 248077, 248077, 248077, 248077, 248077, 248077};
    step.embed_out.assign((size_t) (step.block_size * hidden), 1.25f);
    step.layer_outs.resize(2);
    step.layer_outs[0].assign((size_t) (step.block_size * hidden), 2.5f);
    step.layer_outs[1].assign((size_t) (step.block_size * hidden), 3.75f);
    step.final_norm.assign((size_t) (step.block_size * hidden), -0.5f);
    step.sel_hidden.assign((size_t) (7 * step.rank), 0.75f);
    step.selector_ids.assign((size_t) (7 * step.top_k), 11);
    step.selector_scores.assign((size_t) (7 * step.top_k), 5.5f);
    step.drafted_tokens = {11, 12, 13, 14, 15, 16, 17};
    step.drafted_conf = {0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f};
    step.draft_logits.assign((size_t) (7 * step.vocab_size), -1.0f);

    const fs::path parity_dir = root / "parity";
    std::string err;
    check(write_dflash2_parity_step(parity_dir.string(), step, err), "write_dflash2_parity_step");
    std::vector<Dflash2ParityIndexEntry> idx = {
        {step.step, step.kv_pos, step.anchor_tok, step.layers, step.top_k, step.drafted_tokens, step.selector_ids}};
    check(write_dflash2_parity_index(parity_dir.string(), idx, err), "write_dflash2_parity_index");

    Json steps_j;
    check(read_json_file(parity_dir / "steps.json", steps_j), "parse parity steps.json");
    const Json* slist = steps_j.get("steps");
    check(slist && slist->is_array() && slist->items.size() == 1 &&
              slist->items[0].get("pos") && slist->items[0].get("pos")->u64() == 10 &&
              slist->items[0].get("anchor_id") && slist->items[0].get("anchor_id")->u64() == 42 &&
              slist->items[0].get("layer_files") &&
              slist->items[0].get("layer_files")->get("final_normed") &&
              slist->items[0].get("layer_files")->get("final_normed")->s == "step_0000/final_normed.f32",
          "parity steps.json matches check_parity.py schema");

    const fs::path s0 = parity_dir / "step_0000";
    Json pm;
    check(read_json_file(s0 / "meta.json", pm), "parse parity step_0000/meta.json");
    check(pm.get("anchor_tok") && pm.get("anchor_tok")->u64() == 42, "parity meta anchor_tok");
    check(pm.get("kv_pos") && pm.get("kv_pos")->u64() == 10, "parity meta kv_pos");
    check(pm.get("ctx_rows") && pm.get("ctx_rows")->u64() == 3, "parity meta ctx_rows");
    check(pm.get("fc_fmt") && pm.get("fc_fmt")->s == "Q8_0", "parity meta fc_fmt");
    check(pm.get("block_fmt") && pm.get("block_fmt")->s == "NVFP4_PLANES", "parity meta block_fmt");
    check(pm.get("has_full_draft_logits") && pm.get("has_full_draft_logits")->b, "parity meta has_full_draft_logits");

    std::vector<float> fbuf;
    std::vector<int32_t> ibuf;
    check(read_bin(s0 / "taps.f32", fbuf) && fbuf == step.taps, "parity taps.f32 exact");
    check(read_bin(s0 / "ctx.f32", fbuf) && fbuf == step.ctx, "parity ctx.f32 exact");
    check(read_bin(s0 / "block_tokens.i32", ibuf) && ibuf == step.block_tokens, "parity block_tokens.i32 exact");
    check(read_bin(s0 / "embed_out.f32", fbuf) && fbuf == step.embed_out, "parity embed_out.f32 exact");
    check(read_bin(s0 / "layer_0_out.f32", fbuf) && fbuf == step.layer_outs[0], "parity layer_0_out.f32 exact");
    check(read_bin(s0 / "layer_1_out.f32", fbuf) && fbuf == step.layer_outs[1], "parity layer_1_out.f32 exact");
    check(read_bin(s0 / "final_norm.f32", fbuf) && fbuf == step.final_norm, "parity final_norm.f32 exact");
    std::vector<float> expected_normed(step.final_norm.begin() + (size_t) hidden, step.final_norm.end());
    check(read_bin(s0 / "final_normed.f32", fbuf) && fbuf == expected_normed, "parity final_normed.f32 [7,H] exact");
    check(read_bin(s0 / "sel_hidden.f32", fbuf) && fbuf == step.sel_hidden, "parity sel_hidden.f32 exact");
    check(read_bin(s0 / "selector_ids.i32", ibuf) && ibuf == step.selector_ids, "parity selector_ids.i32 exact");
    check(read_bin(s0 / "selector_scores.f32", fbuf) && fbuf == step.selector_scores, "parity selector_scores.f32 exact");
    check(read_bin(s0 / "drafted_tokens.i32", ibuf) && ibuf == step.drafted_tokens, "parity drafted_tokens.i32 exact");
    check(read_bin(s0 / "drafted_conf.f32", fbuf) && fbuf == step.drafted_conf, "parity drafted_conf.f32 exact");
    check(read_bin(s0 / "draft_logits.f32", fbuf) && fbuf == step.draft_logits, "parity draft_logits.f32 exact");
}

}  // namespace

int main() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path root = fs::path(basalt::platform::temp_dir()) / ("basalt_df2_dump_test_" + std::to_string(stamp));
    std::error_code ec;
    fs::remove_all(root, ec);

    test_fc_q8_repack_policy();
    test_tap_shard_writer(root);
    test_parity_shadow_and_step(root);

    fs::remove_all(root, ec);
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
