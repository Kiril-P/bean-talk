// Night training with LibTorch: PPO per bean (docs/IMPLEMENTATION.md section 18).
// A line-for-line port of prototype/bean_net.py, which is the reference (test T6).
//
// - LibTorch runs with 1 internal thread; our OpenMP threads and MPI ranks give the
//   parallelism.
// - Fed beans (sorted by index) are cut into chunks of ppo.train_chunk. A chunk stacks its
//   beans' weights as [chunk, out, in] (batched products); the last chunk is padded with masked
//   dummy beans whose loss is zero.
// - Each bean's loss is reduced over its own ticks only; the chunk backward runs on the
//   sum, so a bean's gradient depends only on its own loss (test T5).
// - Gradient clipping and Adam are ours, per bean, with per-bean step counts.
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

#include "nn/train.hpp"
#include "core/parallel.hpp"
#include "nn/rollout_workers.hpp"

namespace bt {

namespace {

using torch::Tensor;
namespace F = torch::nn::functional;

struct Params {
    Tensor W_enc, b_enc, W_ih, W_hh, b_ih, b_hh, W_type, b_type, W_tgt, b_tgt, W_sig, b_sig,
        W_val, b_val;
};

// Views of flat [C, P] in the pinned flat order: matrices [C, rows, cols], biases [C, rows].
Params unflatten(const NetShape& s, const Tensor& flat) {
    const int64_t C = flat.size(0);
    auto mat = [&](size_t off, int rows, int cols) {
        return flat.narrow(1, int64_t(off), int64_t(rows) * cols).reshape({C, rows, cols});
    };
    auto vec = [&](size_t off, int rows) { return flat.narrow(1, int64_t(off), rows); };
    const int A = ACTION_TYPES;
    Params p;
    p.W_enc = mat(s.W_enc, s.H, s.I);
    p.b_enc = vec(s.b_enc, s.H);
    p.W_ih = mat(s.W_ih, 3 * s.M, s.H);
    p.W_hh = mat(s.W_hh, 3 * s.M, s.M);
    p.b_ih = vec(s.b_ih, 3 * s.M);
    p.b_hh = vec(s.b_hh, 3 * s.M);
    p.W_type = mat(s.W_type, A, s.M);
    p.b_type = vec(s.b_type, A);
    p.W_tgt = mat(s.W_tgt, s.T, s.M);
    p.b_tgt = vec(s.b_tgt, s.T);
    p.W_sig = mat(s.W_sig, s.B, s.M);
    p.b_sig = vec(s.b_sig, s.B);
    p.W_val = mat(s.W_val, 1, s.M);
    p.b_val = vec(s.b_val, 1);
    return p;
}

// y = W x + b per bean, as a broadcast multiply and a sum over the input dimension rather
// than bmm: bmm picks its kernel by batch size, so a bean's result would depend on how many
// beans share its chunk (test T5). Same maths as the prototype's bmm, within float rounding.
Tensor affine(const Tensor& W, const Tensor& b, const Tensor& x) {
    return (W * x.unsqueeze(1)).sum(2) + b;
}

struct DayOut {
    Tensor type_logits, tgt_logits, sig_logits, value;  // [C, D, ...]
};

// Rerun a whole day from zero memory (backpropagation through time when grads are on).
DayOut run_day(const NetShape& s, const Tensor& flat, const Tensor& x, int episode_ticks = 0) {
    const Params p = unflatten(s, flat);
    const int64_t C = x.size(0), D = x.size(1), M = s.M;
    Tensor h = torch::zeros({C, M}, flat.options().requires_grad(false));
    std::vector<Tensor> a, b, c, v;
    for (int64_t t = 0; t < D; ++t) {
        if (episode_ticks && t > 0 && t % episode_ticks == 0)
            h = torch::zeros_like(h);
        const Tensor xt = x.select(1, t);
        const Tensor e = torch::tanh(affine(p.W_enc, p.b_enc, xt));
        const Tensor gi = affine(p.W_ih, p.b_ih, e);
        const Tensor gh = affine(p.W_hh, p.b_hh, h);
        const Tensor r = torch::sigmoid(gi.narrow(1, 0, M) + gh.narrow(1, 0, M));
        const Tensor z = torch::sigmoid(gi.narrow(1, M, M) + gh.narrow(1, M, M));
        const Tensor n = torch::tanh(gi.narrow(1, 2 * M, M) + r * gh.narrow(1, 2 * M, M));
        h = (1 - z) * n + z * h;
        a.push_back(affine(p.W_type, p.b_type, h));
        b.push_back(affine(p.W_tgt, p.b_tgt, h));
        c.push_back(affine(p.W_sig, p.b_sig, h));
        v.push_back(affine(p.W_val, p.b_val, h).squeeze(1));
    }
    return DayOut{torch::stack(a, 1), torch::stack(b, 1), torch::stack(c, 1), torch::stack(v, 1)};
}

Tensor bernoulli_logp(const Tensor& logits, const Tensor& bits) {
    return -(F::softplus(-logits) * bits + F::softplus(logits) * (1 - bits));
}

Tensor bernoulli_entropy(const Tensor& logits) {
    return F::softplus(logits) - torch::sigmoid(logits) * logits;
}

// Section 18: log-probability of what the bean did, and the entropy, per tick.
void logp_entropy(const DayOut& o, const Tensor& act_type, const Tensor& tgt_bits,
                  const Tensor& sig_bits, bool beans_talk, Tensor& lp, Tensor& ent,
                  const Tensor& free_movement = {}) {
    const Tensor logp_type = torch::log_softmax(o.type_logits, -1);
    lp = logp_type.gather(-1, act_type.unsqueeze(-1)).squeeze(-1);
    const Tensor go_to = (act_type == GO_TO).to(lp.dtype());
    lp = lp + go_to * bernoulli_logp(o.tgt_logits, tgt_bits).sum(-1);
    ent = -(logp_type.exp() * logp_type).sum(-1) + bernoulli_entropy(o.tgt_logits).sum(-1);
    if (free_movement.defined()) {
        lp = lp * free_movement;
        ent = ent * free_movement;
    }
    if (beans_talk) {
        lp = lp + bernoulli_logp(o.sig_logits, sig_bits).sum(-1);
        ent = ent + bernoulli_entropy(o.sig_logits).sum(-1);
    }
}

// Recompute the log probability of the recorded decision with the daytime CPU forward
// pass. Replaying each bean's input sequence preserves the recurrent state.
void check_daytime_logp(const NetShape& s, const DayLogView& logs, bool beans_talk,
                        int bean, int slot, const float* weights, const Tensor& night_logp,
                        TrainingProbe& probe) {
    std::vector<float> memory(size_t(s.M)), next_memory(size_t(s.M));
    float action[ACTION_TYPES], value;
    std::vector<float> target(size_t(s.T)), signal(size_t(s.B));
    ForwardScratch scratch(s);
    const auto logp = night_logp.accessor<float, 1>();
    auto bit_logp = [](const std::vector<float>& p, const uint8_t* bits) {
        double total = 0.0;
        for (size_t j = 0; j < p.size(); ++j)
            total += bits[j] ? std::log(double(p[j])) : std::log1p(-double(p[j]));
        return total;
    };
    for (int t = 0; t < logs.D; ++t) {
        if (logs.episode_ticks && t % logs.episode_ticks == 0)
            std::fill(memory.begin(), memory.end(), 0.0f);
        const size_t entry = size_t(bean) * size_t(logs.D) + size_t(t);
        const size_t own = size_t(slot) * size_t(logs.D) + size_t(t);
        forward(s, weights, logs.x + own * size_t(logs.I), memory.data(),
                next_memory.data(), action, target.data(), signal.data(), &value, scratch);
        memory.swap(next_memory);
        const uint8_t type = logs.type[entry];
        double day_logp = std::log(double(action[type]));
        if (type == GO_TO) day_logp += bit_logp(target, logs.tgt + own * size_t(logs.T));
        if (beans_talk) day_logp += bit_logp(signal, logs.sig + own * size_t(logs.B));
        const double error = std::abs(day_logp - logp[t]);
        const double checked_error =
            std::isfinite(error) ? error : std::numeric_limits<double>::infinity();
        probe.max_logp_error = std::max(probe.max_logp_error, checked_error);
    }
}

class TorchTrainer : public Trainer {
public:
    TorchTrainer(const Config& c, const NetShape& s, int slot_div)
        : c_(c),
          s_(s),
          div_(slot_div),
          m_(size_t(slot_count(c.max_beans, slot_div)) * s.total, 0.0f),
          v_(size_t(slot_count(c.max_beans, slot_div)) * s.total, 0.0f),
          steps_(size_t(slot_count(c.max_beans, slot_div)), 0) {
        if (slot_div < 1) throw std::invalid_argument("slot_div must be >= 1");
        torch::set_num_threads(1);
        if (c.train_chunk < 1) throw std::runtime_error("ppo.train_chunk must be >= 1");
    }

    std::string name() const override {
        const char* cap = std::getenv("ATEN_CPU_CAPABILITY");
        return std::string("LibTorch ") + TORCH_VERSION + " (ATen CPU capability " +
               (cap ? cap : "auto") + ", 1 thread)";
    }
    bool trains() const override { return true; }

    void reset_optimizer(int bean) override {
        const size_t o = slot(bean) * s_.total;
        std::fill(m_.begin() + long(o), m_.begin() + long(o + s_.total), 0.0f);
        std::fill(v_.begin() + long(o), v_.begin() + long(o + s_.total), 0.0f);
        steps_[slot(bean)] = 0;
    }

    void train(const std::vector<int>& fed, std::vector<float>& weights,
               const DayLogView& logs) override {
        const int ticks = logs.update_ticks ? logs.update_ticks : logs.D;
        if (ticks < 1 || ticks > logs.D || logs.epochs < 0 ||
            bool(logs.behavior_logp) != bool(logs.behavior_value) ||
            bool(logs.bootstrap) != (ticks < logs.D) ||
            (ticks < logs.D && !logs.behavior_logp) ||
            (logs.behavior_logp && (logs.valid || logs.episode_ticks || logs.probe)) ||
            (c_.automatic_return && (logs.behavior_logp || logs.probe || logs.I < 3)))
            throw std::invalid_argument("invalid PPO prefix or behavior-policy log");
        if (logs.episode_ticks < 0 || (logs.episode_ticks && logs.D % logs.episode_ticks != 0))
            throw std::runtime_error("PPO batch must contain whole episodes");
        for (int b : fed) {
            if (!logs.valid && logs.len[size_t(b)] != ticks)
                throw std::runtime_error("incomplete trajectory for PPO update");
            if (logs.valid && (logs.len[size_t(b)] < 1 || logs.len[size_t(b)] > logs.D))
                throw std::runtime_error("invalid PPO sample count");
        }
        // Shorter chunks bound the memory of a 16-episode graph and expose independent
        // neural networks to the allocated workers. Chunk shape does not depend on workers.
        const int chunk = logs.valid ? std::min(c_.train_chunk, 8) : c_.train_chunk;
        const int count = (int(fed.size()) + chunk - 1) / chunk;
        if (logs.workers < 1 || (logs.probe && logs.workers != 1))
            throw std::invalid_argument("invalid worker count for PPO");
        auto one = [&](int index) {
            const size_t start = size_t(index) * chunk;
            const size_t n = std::min(size_t(chunk), fed.size() - start);
            train_chunk(std::vector<int>(fed.begin() + long(start), fed.begin() + long(start + n)),
                        weights, logs, chunk);
        };
        // Section 20.3: chunks are independent (test T5), so the night's chunks run on our
        // OpenMP threads, each with LibTorch's single internal thread. The studies' own
        // worker pool keeps its explicit count.
        if (logs.workers == 1 && !logs.probe) parallel_chunks(count, one);
        else run_rollout_workers(count, logs.workers, one);
    }

    void imitate(const std::vector<int>& beans, std::vector<float>& weights,
                 const std::vector<DayLogView>& days) override {
        if (days.empty() || c_.instinct_steps < 1) return;
        for (const DayLogView& L : days)
            for (int b : beans)
                if (L.len[size_t(b)] != L.D)
                    throw std::runtime_error("internal: a practice log is not a whole day");
        const size_t chunk = size_t(c_.train_chunk);
        const int count = int((beans.size() + chunk - 1) / chunk);
        parallel_chunks(count, [&](int index) {
            const size_t start = size_t(index) * chunk;
            const size_t n = std::min(chunk, beans.size() - start);
            imitate_chunk(
                std::vector<int>(beans.begin() + long(start), beans.begin() + long(start + n)),
                weights, days);
        });
    }

private:
    size_t slot(int bean) const { return size_t(bean / div_); }

    void train_chunk(const std::vector<int>& beans, std::vector<float>& weights,
                     const DayLogView& L, int64_t C) {
        torch::NoGradGuard outer_no_grad;  // grads are switched on only where needed
        const int64_t n = int64_t(beans.size()), P = int64_t(s_.total);
        const int64_t D = L.update_ticks ? L.update_ticks : L.D;
        const int epochs = L.epochs ? L.epochs : c_.ppo_epochs;
        const auto f32 = torch::TensorOptions().dtype(torch::kFloat32);

        // Stack the chunk; padded dummy slots copy the first bean's weights, zero logs.
        Tensor flat = torch::empty({C, P}, f32), m = torch::zeros({C, P}, f32),
               v = torch::zeros({C, P}, f32);
        Tensor x = torch::zeros({C, D, L.I}, f32), tgt = torch::zeros({C, D, L.T}, f32),
               sig = torch::zeros({C, D, L.B}, f32), rew = torch::zeros({C, D}, f32);
        Tensor old_lp = L.behavior_logp ? torch::zeros({C, D}, f32) : Tensor();
        Tensor old_value = L.behavior_value ? torch::zeros({C, D}, f32) : Tensor();
        Tensor bootstrap = L.bootstrap ? torch::zeros({C}, f32) : Tensor();
        Tensor valid = L.valid ? torch::zeros({C, D}, f32) : Tensor();
        float* validity = valid.defined() ? valid.data_ptr<float>() : nullptr;
        Tensor act = torch::zeros({C, D}, torch::TensorOptions().dtype(torch::kInt64));
        Tensor mask = torch::zeros({C}, f32), steps = torch::zeros({C, 1}, torch::kFloat64);
        float* pf = flat.data_ptr<float>();
        float* pm = m.data_ptr<float>();
        float* pv = v.data_ptr<float>();
        float* px = x.data_ptr<float>();
        float* pt = tgt.data_ptr<float>();
        float* ps = sig.data_ptr<float>();
        float* pr = rew.data_ptr<float>();
        int64_t* pa = act.data_ptr<int64_t>();
        for (int64_t k = 0; k < C; ++k) {
            const int b = beans[size_t(k < n ? k : 0)];
            const size_t wo = slot(b) * s_.total;
            std::copy(&weights[wo], &weights[wo] + s_.total, pf + k * P);
            if (k >= n) continue;  // a dummy: zero Adam state, zero log, mask 0
            std::copy(&m_[wo], &m_[wo] + s_.total, pm + k * P);
            std::copy(&v_[wo], &v_[wo] + s_.total, pv + k * P);
            mask.data_ptr<float>()[k] = 1.0f;
            steps.data_ptr<double>()[k] = double(steps_[slot(b)]);
            if (L.bootstrap) {
                if (!std::isfinite(L.bootstrap[b])) throw std::runtime_error("nonfinite bootstrap value");
                bootstrap.data_ptr<float>()[k] = L.bootstrap[b];
            }
            for (int64_t t = 0; t < D; ++t) {
                const size_t e = size_t(b) * size_t(L.D) + size_t(t);
                const size_t es = slot(b) * size_t(L.D) + size_t(t);  // x, tgt, sig
                if (L.behavior_logp) {
                    if (!std::isfinite(L.behavior_logp[e]) || L.behavior_logp[e] > 0 ||
                        !std::isfinite(L.behavior_value[e]) || !std::isfinite(L.r[e]))
                        throw std::runtime_error("invalid recorded PPO experience");
                    old_lp.data_ptr<float>()[k * D + t] = L.behavior_logp[e];
                    old_value.data_ptr<float>()[k * D + t] = L.behavior_value[e];
                }
                if (validity) {
                    if (!L.valid[e]) continue;
                    validity[k * D + t] = 1;
                }
                std::copy(L.x + es * size_t(L.I), L.x + (es + 1) * size_t(L.I), px + (k * D + t) * L.I);
                for (int j = 0; j < L.T; ++j) pt[(k * D + t) * L.T + j] = L.tgt[es * size_t(L.T) + size_t(j)];
                for (int j = 0; j < L.B; ++j) ps[(k * D + t) * L.B + j] = L.sig[es * size_t(L.B) + size_t(j)];
                pr[k * D + t] = float(L.r[e]);
                pa[k * D + t] = L.type[e];
            }
        }

        // Carrying is the first of the three final own-state inputs. The world
        // selects GO_HOME on these ticks, while the policy still chooses a signal.
        const Tensor free_movement = c_.automatic_return ? 1 - x.select(2, L.I - 3) : Tensor();
        const Tensor counts = valid.defined() ? valid.sum(1).clamp_min(1) : Tensor();
        auto mean_ticks = [&](const Tensor& term) {
            return valid.defined() ? (term * valid).sum(1) / counts : term.mean(1);
        };
        // The ordinary night used one policy all day. A mixed-policy day must keep
        // the likelihood and critic value from the policy that made each decision.
        if (!L.behavior_logp) {
            const DayOut o = run_day(s_, flat, x, L.episode_ticks);
            Tensor entropy;
            logp_entropy(o, act, tgt, sig, c_.beans_talk, old_lp, entropy, free_movement);
            old_value = o.value;
        }
        Tensor adv, returns, raw_adv_std;
        gae(rew, old_value, adv, returns, raw_adv_std, L.episode_ticks, valid, bootstrap);
        if (L.probe) {
            for (int64_t k = 0; k < n; ++k) {
                const int b = beans[size_t(k)];
                check_daytime_logp(s_, L, c_.beans_talk, b, int(slot(b)), &weights[slot(b) * s_.total],
                                   old_lp[k], *L.probe);
            }
        }

        for (int epoch = 0; epoch < epochs; ++epoch) {
            Tensor w = flat.detach().clone();
            {
                torch::AutoGradMode grads_on(true);
                w.requires_grad_(true);
                const DayOut o = run_day(s_, w, x, L.episode_ticks);
                Tensor lp, ent;
                logp_entropy(o, act, tgt, sig, c_.beans_talk, lp, ent, free_movement);
                const Tensor ratio = torch::exp(lp - old_lp);
                const Tensor l_clip =
                    -mean_ticks(torch::min(ratio * adv, ratio.clamp(1 - c_.ppo_clip, 1 + c_.ppo_clip) * adv));
                const Tensor l_v = mean_ticks((o.value - returns).pow(2));
                const Tensor l_h = -mean_ticks(ent);
                const Tensor loss = l_clip + c_.value_coef * l_v + c_.entropy_coef * l_h;
                (loss * mask).sum().backward();
            }
            clip_and_adam(w.grad().detach(), c_.learning_rate, flat, m, v, steps);
        }

        if (L.probe) {
            const DayOut updated = run_day(s_, flat, x, L.episode_ticks);
            Tensor lp, ent;
            logp_entropy(updated, act, tgt, sig, c_.beans_talk, lp, ent, free_movement);
            const Tensor change = (lp - old_lp).narrow(0, 0, n);
            L.probe->beans += int(n);
            L.probe->advantage_std_sum += raw_adv_std.narrow(0, 0, n).sum().item<double>();
            L.probe->kl_sum += (torch::expm1(change) - change).mean(1).sum().item<double>();
            L.probe->clip_fraction_sum +=
                ((change.exp() - 1).abs() > c_.ppo_clip).to(torch::kFloat32)
                    .mean(1).sum().item<double>();
        }

        // Copy the real beans back into our own arrays.
        flat = flat.contiguous();
        pf = flat.data_ptr<float>();
        pm = m.data_ptr<float>();
        pv = v.data_ptr<float>();
        for (int64_t k = 0; k < n; ++k) {
            const int b = beans[size_t(k)];
            const size_t wo = slot(b) * s_.total;
            std::copy(pf + k * P, pf + (k + 1) * P, &weights[wo]);
            std::copy(pm + k * P, pm + (k + 1) * P, &m_[wo]);
            std::copy(pv + k * P, pv + (k + 1) * P, &v_[wo]);
            steps_[slot(b)] += epochs;
        }
    }

    // Clip each bean's gradient to global norm max_grad_norm, its own parameters only, then
    // our Adam, per bean: m-hat / (sqrt(v-hat) + eps), bias correction from each bean's own
    // step count.
    void clip_and_adam(Tensor grad, double lr, Tensor& flat, Tensor& m, Tensor& v,
                       Tensor& steps) const {
        const Tensor norm = grad.norm(2, {1}, true);
        grad = grad * (c_.max_grad_norm / (norm + 1e-6)).clamp_max(1.0);
        steps = steps + 1;
        m.mul_(c_.adam_beta1).add_((1 - c_.adam_beta1) * grad);
        v.mul_(c_.adam_beta2).add_((1 - c_.adam_beta2) * grad * grad);
        const Tensor bc1 = (1 - torch::pow(c_.adam_beta1, steps)).to(torch::kFloat32);
        const Tensor bc2 = (1 - torch::pow(c_.adam_beta2, steps)).to(torch::kFloat32);
        const Tensor m_hat = m / bc1, v_hat = v / bc2;
        flat = flat - lr * m_hat / (v_hat.sqrt() + c_.adam_eps);
    }

    // Behaviour cloning for one chunk (section 11.1). Same chunking, masking, per-bean loss,
    // clipping and Adam as PPO, so a bean's result does not depend on its chunk either.
    // Loss per bean = -mean over the day's ticks of log pi(type) + [go to] x log p(target
    // bits). The signal bits are left out: the instinct teaches nothing about talking.
    // With instinct.train_value, + ppo.value_coef x mean (V_t - G_t)^2, where G_t is the
    // practice day's discounted return from tick t (gamma = ppo.discount, nothing after the
    // last tick): the critic starts out predicting what a forager earns.
    void imitate_chunk(const std::vector<int>& beans, std::vector<float>& weights,
                       const std::vector<DayLogView>& days) {
        torch::NoGradGuard outer_no_grad;
        const int64_t C = c_.train_chunk, n = int64_t(beans.size()), K = int64_t(days.size());
        const int64_t D = days[0].D, I = days[0].I, T = days[0].T, P = int64_t(s_.total);
        const auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
        Tensor flat = torch::empty({C, P}, f32), m = torch::zeros({C, P}, f32),
               v = torch::zeros({C, P}, f32), mask = torch::zeros({C}, f32),
               steps = torch::zeros({C, 1}, torch::kFloat64);
        float* pf = flat.data_ptr<float>();
        for (int64_t k = 0; k < C; ++k) {
            const size_t wo = slot(beans[size_t(k < n ? k : 0)]) * s_.total;
            std::copy(&weights[wo], &weights[wo] + s_.total, pf + k * P);
            if (k < n) mask.data_ptr<float>()[k] = 1.0f;
        }
        std::vector<Tensor> xs, acts, tgts, rets;
        for (int64_t d = 0; d < K; ++d) {
            const DayLogView& L = days[size_t(d)];
            Tensor x = torch::zeros({C, D, I}, f32), tgt = torch::zeros({C, D, T}, f32);
            Tensor act = torch::zeros({C, D}, torch::TensorOptions().dtype(torch::kInt64));
            Tensor ret = torch::zeros({C, D}, f32);
            float* px = x.data_ptr<float>();
            float* pt = tgt.data_ptr<float>();
            float* pg = ret.data_ptr<float>();
            int64_t* pa = act.data_ptr<int64_t>();
            for (int64_t k = 0; k < n; ++k) {
                const int b = beans[size_t(k)];
                for (int64_t t = 0; t < D; ++t) {
                    const size_t e = size_t(b) * size_t(D) + size_t(t);
                    const size_t es = slot(b) * size_t(D) + size_t(t);  // x, tgt
                    std::copy(L.x + es * size_t(I), L.x + (es + 1) * size_t(I), px + (k * D + t) * I);
                    for (int64_t j = 0; j < T; ++j) pt[(k * D + t) * T + j] = L.tgt[es * size_t(T) + size_t(j)];
                    pa[k * D + t] = L.type[e];
                }
                if (c_.instinct_train_value) {  // discounted returns, in double, last tick first
                    double g = 0.0;
                    for (int64_t t = D - 1; t >= 0; --t) {
                        g = L.r[size_t(b) * size_t(D) + size_t(t)] + c_.discount * g;
                        pg[k * D + t] = float(g);
                    }
                }
            }
            xs.push_back(x);
            acts.push_back(act);
            tgts.push_back(tgt);
            rets.push_back(ret);
        }
        const Tensor no_sig = torch::zeros({C, D, int64_t(s_.B)}, f32);
        for (int step = 0; step < c_.instinct_steps; ++step) {
            const size_t d = size_t(step % K);
            Tensor w = flat.detach().clone();
            {
                torch::AutoGradMode grads_on(true);
                w.requires_grad_(true);
                const DayOut o = run_day(s_, w, xs[d]);
                Tensor lp, ent;
                logp_entropy(o, acts[d], tgts[d], no_sig, /*beans_talk=*/false, lp, ent);
                Tensor loss = -lp.mean(1);
                if (c_.instinct_train_value)
                    loss = loss + c_.value_coef * (o.value - rets[d]).pow(2).mean(1);
                (loss * mask).sum().backward();
            }
            clip_and_adam(w.grad().detach(), c_.instinct_learning_rate, flat, m, v, steps);
        }
        flat = flat.contiguous();
        pf = flat.data_ptr<float>();
        for (int64_t k = 0; k < n; ++k) {
            const size_t wo = slot(beans[size_t(k)]) * s_.total;
            std::copy(pf + k * P, pf + (k + 1) * P, &weights[wo]);
        }
    }

    // GAE terminates at each day boundary. Normalise once over the update's samples.
    void gae(const Tensor& rewards, const Tensor& values, Tensor& adv, Tensor& returns,
             Tensor& advantage_std, int episode_ticks, const Tensor& valid, const Tensor& bootstrap) const {
        const int64_t C = rewards.size(0), D = rewards.size(1);
        adv = torch::zeros_like(rewards);
        Tensor last = torch::zeros({C}, rewards.options());
        for (int64_t t = D - 1; t >= 0; --t) {
            const bool boundary = episode_ticks && (t + 1) % episode_ticks == 0;
            if (boundary && t + 1 < D) last.zero_();
            Tensor v_next = t + 1 < D && !boundary
                ? values.select(1, t + 1) : torch::zeros({C}, rewards.options());
            if (bootstrap.defined() && t + 1 == D) v_next = bootstrap;
            if (valid.defined() && t + 1 < D && !boundary)
                v_next = v_next * valid.select(1, t + 1);
            const Tensor delta = rewards.select(1, t) + c_.discount * v_next - values.select(1, t);
            last = delta + c_.discount * c_.gae_lambda * last;
            if (valid.defined()) last = last * valid.select(1, t);
            adv.select(1, t).copy_(last);
        }
        returns = adv + values;
        if (valid.defined()) {
            const Tensor count = valid.sum(1, true).clamp_min(1);
            const Tensor mean = (adv * valid).sum(1, true) / count;
            const Tensor centered = (adv - mean) * valid;
            advantage_std = (centered.square().sum(1, true) / count).sqrt();
            adv = centered / (advantage_std + 1e-8);
        } else {
            const Tensor mean = adv.mean(1, true);
            advantage_std = adv.std(1, /*unbiased=*/false, /*keepdim=*/true);
            adv = (adv - mean) / (advantage_std + 1e-8);
        }
    }

    const Config c_;
    const NetShape s_;
    const int div_;  // slot of bean b = b / div_ (section 20.4)
    std::vector<float> m_, v_;
    std::vector<int64_t> steps_;
};

}  // namespace

// T5 needs a bean's result to be independent of its chunk. LibTorch's SIMD kernels for
// tanh, exp, sigmoid and friends treat the vector body and the leftover tail of a tensor
// differently, so the same bean gets different last bits in chunks of different sizes
// (measured with GCC 13 and AVX2, 29 Nov 2026). Its plain ("default") kernels don't. They
// cost ~20% against AVX2 chunks, where the fallback ppo.train_chunk = 1 costs ~4.7x.
// ATen reads ATEN_CPU_CAPABILITY when the library loads, before main(), so it can't be set
// from here: the trainer refuses to start without it. The Slurm scripts and ctest set it.
std::unique_ptr<Trainer> make_trainer(const Config& c, const NetShape& shape, int slot_div) {
    (void)omp_threads();  // read the thread count before LibTorch is set to one thread
    const char* cap = std::getenv("ATEN_CPU_CAPABILITY");
    if (!cap || std::string(cap) != "default")
        throw std::runtime_error(
            "set ATEN_CPU_CAPABILITY=default before starting (LibTorch's SIMD kernels make a "
            "bean's training depend on its chunk, which breaks test T5; see "
            "docs/IMPLEMENTATION.md section 18)");
    return std::unique_ptr<Trainer>(new TorchTrainer(c, shape, slot_div));
}

}  // namespace bt
