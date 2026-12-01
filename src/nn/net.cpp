#include "nn/net.hpp"

#include <cmath>
#include <stdexcept>

namespace bt {

NetShape NetShape::make(int inputs, int hidden, int memory, int target_bits, int signal_bits) {
    NetShape s;
    s.I = inputs;
    s.H = hidden;
    s.M = memory;
    s.T = target_bits;
    s.B = signal_bits;
    const size_t I = size_t(inputs), H = size_t(hidden), M = size_t(memory);
    const size_t T = size_t(target_bits), B = size_t(signal_bits), A = ACTION_TYPES;
    size_t o = 0;
    s.W_enc = o; o += H * I;
    s.b_enc = o; o += H;
    s.W_ih = o;  o += 3 * M * H;
    s.W_hh = o;  o += 3 * M * M;
    s.b_ih = o;  o += 3 * M;
    s.b_hh = o;  o += 3 * M;
    s.W_type = o; o += A * M;
    s.b_type = o; o += A;
    s.W_tgt = o; o += T * M;
    s.b_tgt = o; o += T;
    s.W_sig = o; o += B * M;
    s.b_sig = o; o += B;
    s.W_val = o; o += M;
    s.b_val = o; o += 1;
    s.total = o;
    return s;
}

int NetShape::fan_in(size_t i) const {
    // The encoder sees the input; the GRU uses M for every tensor, as PyTorch does;
    // every head reads h' (size M).
    return i < W_ih ? I : M;
}

void init_weights(const NetShape& s, float* w, int bean, const Rng& rng) {
    for (size_t i = 0; i < s.total; ++i) {
        const double bound = 1.0 / std::sqrt(double(s.fan_in(i)));
        const double u = rng.uniform(uint32_t(bean), 0, INIT_WEIGHTS, uint32_t(i));
        w[i] = float((2.0 * u - 1.0) * bound);
    }
}

namespace {

// y[o] = b[o] + sum_j W[o, j] x[j], with the sum in index order.
inline void affine(const float* W, const float* b, const float* x, int out, int in, float* y) {
    for (int o = 0; o < out; ++o) {
        const float* row = W + size_t(o) * size_t(in);
        float acc = 0.0f;
        for (int j = 0; j < in; ++j) acc += row[j] * x[j];
        y[o] = acc + b[o];
    }
}

inline float sigmoidf(float v) { return 1.0f / (1.0f + std::exp(-v)); }

}  // namespace

void forward(const NetShape& s, const float* w, const float* x, const float* h, float* h_new,
             float* type_p, float* target_p, float* signal_p, float* value,
             ForwardScratch& scratch) {
    const int M = s.M;
    float* e = scratch.e.data();
    float* gi = scratch.gi.data();
    float* gh = scratch.gh.data();

    affine(w + s.W_enc, w + s.b_enc, x, s.H, s.I, e);
    for (int k = 0; k < s.H; ++k) e[k] = std::tanh(e[k]);

    affine(w + s.W_ih, w + s.b_ih, e, 3 * M, s.H, gi);  // rows r, z, n
    affine(w + s.W_hh, w + s.b_hh, h, 3 * M, M, gh);
    for (int k = 0; k < M; ++k) {
        const float r = sigmoidf(gi[k] + gh[k]);
        const float z = sigmoidf(gi[M + k] + gh[M + k]);
        const float n = std::tanh(gi[2 * M + k] + r * gh[2 * M + k]);
        h_new[k] = (1.0f - z) * n + z * h[k];
    }

    float logits[ACTION_TYPES];
    affine(w + s.W_type, w + s.b_type, h_new, ACTION_TYPES, M, logits);
    float mx = logits[0];
    for (int a = 1; a < ACTION_TYPES; ++a) mx = logits[a] > mx ? logits[a] : mx;
    float sum = 0.0f;
    for (int a = 0; a < ACTION_TYPES; ++a) {
        type_p[a] = std::exp(logits[a] - mx);
        sum += type_p[a];
    }
    for (int a = 0; a < ACTION_TYPES; ++a) type_p[a] /= sum;

    affine(w + s.W_tgt, w + s.b_tgt, h_new, s.T, M, target_p);
    for (int k = 0; k < s.T; ++k) target_p[k] = sigmoidf(target_p[k]);
    affine(w + s.W_sig, w + s.b_sig, h_new, s.B, M, signal_p);
    for (int k = 0; k < s.B; ++k) signal_p[k] = sigmoidf(signal_p[k]);
    affine(w + s.W_val, w + s.b_val, h_new, 1, M, value);
}

float sampled_logp(const NetShape& s, bool beans_talk, uint8_t type,
                   const uint8_t* tgt, const uint8_t* sig, const float* type_p,
                   const float* tgt_p, const float* sig_p) {
    auto bit_logp = [](int count, const uint8_t* bits, const float* probabilities) {
        double lp = 0;
        for (int j = 0; j < count; ++j) {
            const double p = probabilities[j];
            lp += bits[j] ? std::log(p) : std::log1p(-p);
        }
        return lp;
    };
    double lp = std::log(double(type_p[type]));
    if (type == GO_TO) lp += bit_logp(s.T, tgt, tgt_p);
    if (beans_talk) lp += bit_logp(s.B, sig, sig_p);
    if (!std::isfinite(lp) || lp > 0) throw std::runtime_error("invalid sampled policy log probability");
    return float(lp);
}

}  // namespace bt
