// src/models/qwen4exp/load/split.cpp - see split.hpp.
#include "split.hpp"

#include "basalt/core/weights.hpp"
#include "basalt/models/qwen4exp/decode/native_dense.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"

#include <cstdlib>

namespace basalt::models::qwen4exp::engine_local {

bool LayerSplit::DenseBytes::read(const basalt::core::PackFiles& pack, const std::vector<std::string>& shards,
                                  int64_t layers, const DenseI8& i8, const std::set<std::string>* skip) {
    std::vector<uint64_t> native, projections;
    uint64_t native_shared = 0;
    std::string err;
    if (!basalt::core::WeightTable::pool_bytes_by_layer(pack, layers, layer, shared, err, skip) ||
        !basalt::core::NativeDense::plan_bytes_by_layer(shards, true, layers, native, native_shared, err))
        return false;
    i8.bytes_by_layer(layers, projections, first);
    shared += native_shared;
    for (size_t l = 0; l < layer.size(); ++l) layer[l] += native[l] + projections[l];
    return true;
}

// Add the current sessions and card room to the invariant weights.
basalt::model::SplitSpec LayerSplit::bytes(const basalt::model::GpuCards& c, const DenseBytes& dense) const {
    constexpr uint64_t kMainOtherBytes = 100ull << 20;   // what CUDA0 holds beside its dense weights before the experts: buffers and tables
    const basalt::core::ModelGeometry& g = *in_.g;
    basalt::model::SplitSpec spec;
    if (dense.layer.size() != (size_t) g.n_layers) return spec;
    auto block_of = [](const std::string& n) -> long {
        return n.rfind("blk.", 0) == 0 ? std::strtol(n.c_str() + 4, nullptr, 10) : -1;
    };
    const uint64_t hc8_sh = basalt::core::Verifier::hc8_plan_bytes([&](const std::string& n) { return block_of(n) < 0; }, g);
    const uint64_t sess0 = basalt::core::session_bytes(g, in_.max_context, in_.k, 0, 0);   // a session's part outside any layer
    for (int64_t l = 0; l < g.n_layers; ++l)
        spec.layer.push_back(dense.layer[(size_t) l] +
                             basalt::core::Verifier::hc8_plan_bytes([&](const std::string& n) { return block_of(n) == l; }, g) +
                             basalt::core::session_bytes(g, in_.max_context, in_.k, l, l + 1) - sess0);
    for (size_t i = 0; i < c.cards.size(); ++i) {
        spec.fixed.push_back(dense.shared + hc8_sh + sess0 + (i == 0 ? kMainOtherBytes + dense.first : 0));
        spec.room.push_back(in_.room ? in_.room(i) : 0);
    }
    return spec;
}

basalt::model::SplitSpec LayerSplit::split_spec(const basalt::model::GpuCards& c) const {
    DenseBytes dense;
    if (!dense.read(*in_.pack, *in_.native_shards, in_.g->n_layers, *in_.dense_i8, in_.skip)) return {};
    return bytes(c, dense);
}

bool LayerSplit::split_place(const basalt::model::SplitCut& cut, const std::vector<int>& devices, std::string& err) {
    (void) err;
    in_.split_at->assign(cut.first.begin() + 1, cut.first.end());
    in_.split_devs->assign(devices.begin() + 1, devices.end());
    return true;
}

}  // namespace basalt::models::qwen4exp::engine_local
