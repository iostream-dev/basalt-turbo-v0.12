// include/basalt/models/qwen4exp/decode/phase_sampler.hpp - per-phase sampling for the verify window's head.
//
// A request may run its thinking block at one temperature and its answer at another (`thinking_temperature`,
// serve/configuration/sampling.md).  The closing tag arrives either as one added special token or as the
// ordinary tokens that spell it (`</`, `think`, `>`), so the engine takes both forms.  While the reply is inside
// its thinking block the head samples at the thinking temperature; the tag ends that block and `temperature`
// applies from then on.  The state is per reply: reset() takes a request's settings, observe() sees each
// window's picks in order, so a window's picks never depend on an earlier request's phase.
#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp {

struct PhaseSampler {
    bool enabled = false;             // think_temperature >= 0 and a closing tag is known
    bool answer = false;              // the closing tag has been seen: `temperature` applies
    float think_temperature = -1.0f;  // the thinking block's temperature
    int32_t close_id = -1;            // a single-token `</think>`, when the vocabulary has one
    int32_t seq[4] = {-1, -1, -1, -1};// or the tag spelled as ordinary tokens
    int seq_n = 0;
    int matched = 0;                  // the seq prefix matched so far
    // Opt-in thinking-only relaxed speculative acceptance (default 0.0f = OFF).
    // Active only while inside `<think>` (a closing tag is known and has not been seen yet) and unconstrained.
    float relax_p = 0.0f;
    bool grammar_constrained = false;
    bool relax_track = false;         // relax_p > 0 and a closing tag is known (tracks `</think>` even without think_temperature)

    /// A request's phase settings; a negative temperature or no closing tag disables the phase.
    void reset(float think, int32_t id, const int32_t* sequence = nullptr, int n = 0) {
        think_temperature = think;
        close_id = id;
        seq_n = n > 0 && n <= 4 ? n : 0;
        for (int i = 0; i < 4; ++i) seq[i] = i < seq_n ? sequence[i] : -1;
        matched = 0;
        enabled = think >= 0.0f && (id >= 0 || seq_n > 0);
        answer = false;
        relax_p = 0.0f;
        grammar_constrained = false;
        relax_track = false;
    }
    /// Opt-in thinking-only relaxed acceptance settings for the current reply (default OFF: p <= 0).
    /// Requires a known closing tag (`close_id >= 0 || seq_n > 0`) so relaxation always snaps to exact at `</think>`.
    void set_relax(float p, bool grammar = false) {
        grammar_constrained = grammar;
        relax_p = (p > 0.0f && !grammar) ? p : 0.0f;
        relax_track = relax_p > 0.0f && (close_id >= 0 || seq_n > 0);
    }
    /// The phase whose temperature applies now: thinking until the closing tag has been seen.
    bool active() const { return enabled && !answer; }
    /// Inside the thinking block (for either thinking_temperature or thinking-only relaxed acceptance).
    bool thinking() const { return (enabled || relax_track) && !answer; }
    /// Effective relaxed-acceptance parameter (0.0f = OFF unless opted in, inside `<think>`, and unconstrained).
    float active_relax() const { return (relax_p > 0.0f && !grammar_constrained && thinking()) ? relax_p : 0.0f; }
    /// True when thinking-only relaxed acceptance is active right now.
    bool relax_active() const { return active_relax() > 0.0f; }
    /// The temperature the head samples at: the thinking one inside the block, `answer_temperature` after.
    float effective(float answer_temperature) const { return active() ? think_temperature : answer_temperature; }
    /// True if observing `tok` would close the thinking block right now (without mutating state).
    bool closes_on(int32_t tok) const {
        if (!thinking()) return false;
        if (close_id >= 0 && tok == close_id) return true;
        return seq_n > 0 && tok == seq[matched] && matched + 1 == seq_n;
    }
    /// True if any token in `tokens[0..n)` would close the thinking block from the current state (non-mutating).
    bool window_has_close(const int32_t* tokens, int n) const {
        if (!thinking() || tokens == nullptr || n <= 0) return false;
        PhaseSampler sim = *this;
        return sim.observe(tokens, n);
    }
    /// Feed the window's picks in order; true when this call ended the thinking block.
    bool observe(const int32_t* tokens, int n) {
        if (!thinking() || tokens == nullptr) return false;
        for (int t = 0; t < n; ++t) {
            bool hit = close_id >= 0 && tokens[t] == close_id;
            if (!hit && seq_n > 0) {
                if (tokens[t] == seq[matched]) {
                    if (++matched == seq_n) hit = true;
                } else {
                    matched = tokens[t] == seq[0] ? 1 : 0;
                }
            }
            if (hit) {
                answer = true;
                return true;
            }
        }
        return false;
    }
};

}  // namespace basalt::models::qwen4exp

namespace basalt::core {
class Verifier;
/// Thinking-only relaxed acceptance pass after a verify window finishes (`sampling.cpp`).
/// Strictly opt-in: returns exact accepted draft count when `!phase.relax_active()`, and snaps immediately to
/// 100% exact verification the instant `</think>` is emitted or a special/control token is encountered.
int verify_thinking_relax(Verifier& ver, models::qwen4exp::PhaseSampler& phase, const int32_t* tokens, int32_t* out,
                          int T, bool sampled, bool has_probe);
}  // namespace basalt::core
