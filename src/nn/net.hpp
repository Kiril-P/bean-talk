// The bean network (docs/IMPLEMENTATION.md section 11): weight layout, initialisation and
// our own daytime forward pass. The forward pass never calls LibTorch.
//
//   e  = tanh(W_enc x + b_enc)
//   r  = sigmoid(W_ir e + b_ir + W_hr h + b_hr)
//   z  = sigmoid(W_iz e + b_iz + W_hz h + b_hz)
//   n  = tanh(W_in e + b_in + r * (W_hn h + b_hn))
//   h' = (1 - z) * n + z * h
//   type = softmax(W_type h' + b_type); target = sigmoid(W_tgt h' + b_tgt)
//   signal = sigmoid(W_sig h' + b_sig); value = W_val h' + b_val
#pragma once
#include <cstddef>
#include <vector>

#include "core/rng.hpp"

namespace bt {

const int ACTION_TYPES = 3;  // go home, stay, go to
enum ActionType { GO_HOME = 0, STAY = 1, GO_TO = 2 };

// Offsets of each tensor in the flat parameter vector, in the pinned flat order:
// W_enc, b_enc, W_ih (r, z, n), W_hh (r, z, n), b_ih, b_hh, W_type, b_type, W_tgt, b_tgt,
// W_sig, b_sig, W_val, b_val. Matrices are row-major [out, in].
struct NetShape {
    int I = 0, H = 0, M = 0, T = 0, B = 0;  // inputs, encoder, memory, target bits, signal bits
    size_t W_enc = 0, b_enc = 0, W_ih = 0, W_hh = 0, b_ih = 0, b_hh = 0, W_type = 0,
           b_type = 0, W_tgt = 0, b_tgt = 0, W_sig = 0, b_sig = 0, W_val = 0, b_val = 0;
    size_t total = 0;

    static NetShape make(int inputs, int hidden, int memory, int target_bits, int signal_bits);

    // fan_in of the layer that owns flat parameter i (for the initialisation).
    int fan_in(size_t i) const;
};

// Uniform in [-1/sqrt(fan_in), 1/sqrt(fan_in)] from INIT_WEIGHTS draws
// (entity = bean, global tick 0, draw_index = flat index).
void init_weights(const NetShape& s, float* w, int bean, const Rng& rng);

// Scratch space for one forward step (one per thread).
struct ForwardScratch {
    std::vector<float> e, gi, gh;
    explicit ForwardScratch(const NetShape& s)
        : e(size_t(s.H)), gi(size_t(3 * s.M)), gh(size_t(3 * s.M)) {}
};

// One step for one bean. Every dot product is summed in index order by one thread.
// h and h_new may not alias. Outputs: type_p[3], target_p[T], signal_p[B], value[1].
void forward(const NetShape& s, const float* w, const float* x, const float* h, float* h_new,
             float* type_p, float* target_p, float* signal_p, float* value,
             ForwardScratch& scratch);

// Joint log-probability of the sampled variables that affect this action and message.
float sampled_logp(const NetShape& s, bool beans_talk, uint8_t type,
                   const uint8_t* tgt, const uint8_t* sig, const float* type_p,
                   const float* tgt_p, const float* sig_p);

}  // namespace bt
