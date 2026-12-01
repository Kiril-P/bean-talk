// Four ticks, a message at tick 1, and a delivery at tick 2. At dusk that later
// reward must change the probability of the earlier signal through full-day GAE.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

#include "nn/train.hpp"

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Fixture {
    static constexpr int D = 4;
    bt::Config c;
    bt::NetShape net = bt::NetShape::make(1, 1, 1, 1, 1);
    // Fitting only bean 1 catches accidental use of the shorter prefix as the bean stride.
    static constexpr int bean = 1;
    std::array<float, 2 * D> x{}, lp{}, value{};
    std::array<uint8_t, 2 * D> type{}, tgt{}, sig{};
    std::array<double, 2 * D> rewards{};
    std::array<int, 2> len{};
    std::array<float, 2> bootstrap{};
    bt::DayLogView log;

    Fixture() {
        bt::RawConfig raw;
        raw.load_file("data/default.ini");
        c = bt::resolve(raw);
        c.max_beans = 2;
        c.train_chunk = 2;
        c.discount = .9;
        c.gae_lambda = 1.;
        c.entropy_coef = c.value_coef = 0.;  // isolate the policy gradient
        c.ppo_epochs = 4;
        const float thirds[] = {1.f/3, 1.f/3, 1.f/3}, half = .5f;
        sig[D + 1] = 1;
        for (int i = 0; i < 2 * D; ++i) {
            type[i] = bt::GO_HOME;
            lp[i] = bt::sampled_logp(net, true, type[i], &tgt[i], &sig[i], thirds, &half, &half);
        }
        log = {D, 1, 1, 1, x.data(), type.data(), tgt.data(), sig.data(), rewards.data(), len.data()};
        log.behavior_logp = lp.data();
        log.behavior_value = value.data();
        log.epochs = 1;
        len[bean] = D;
    }

    float signal_bias() const {
        std::vector<float> weights(2 * net.total, 0);
        auto trainer = bt::make_trainer(c, net);
        trainer->train({bean}, weights, log);
        return weights[net.total + net.b_sig];
    }
};

void test_cross_midday_credit() {
    Fixture f;
    require(f.signal_bias() == 0, "zero advantage changed the signal");
    f.rewards[Fixture::D + 2] = 1;
    const float positive = f.signal_bias();
    f.rewards[Fixture::D + 2] = -1;
    const float negative = f.signal_bias();
    // With no split, lambda=1 gives unnormalised advantages [.81,.9,1,0].
    // The tick-1 message gains probability. A spurious midday terminal would instead
    // give [0,0,1,0] and reduce it. A negative delivery should reverse the result.
    require(positive > 0 && negative < 0, "later return did not credit earlier signal");
    std::printf("earlier signal bias after late +/- reward: %.7g / %.7g\n", positive, negative);
}

void test_sampled_policy() {
    const auto net = bt::NetShape::make(1, 1, 1, 1, 1);
    const float action[] = {.2f, .3f, .5f}, tgt = .25f, sig = .75f;
    const uint8_t one = 1, zero = 0;
    require(std::abs(bt::sampled_logp(net, true, bt::GO_TO, &one, &zero, action, &tgt, &sig)
                     - std::log(.5 * .25 * .25)) < 1e-6, "joint sampled probability is wrong");
    require(std::abs(bt::sampled_logp(net, false, bt::STAY, &one, &zero, action, &tgt, &sig)
                     - std::log(.3)) < 1e-6, "inactive target/message likelihood included");

    Fixture f;
    f.rewards[Fixture::D + 2] = 1;
    // The first three advantages are positive and the final one is negative. These
    // old action probabilities put every new/old ratio outside its active clip bound.
    for (int t = 0; t < Fixture::D; ++t) f.lp[Fixture::D + t] += t == 3 ? .5f : -.5f;
    require(f.signal_bias() == 0, "PPO recomputed likelihood instead of using the behavior policy");

    Fixture critic;
    critic.value[Fixture::D + 1] = -1;
    require(critic.signal_bias() > 0, "GAE ignored the actual rollout critic");
}

void test_midday_information() {
    Fixture f;
    f.log.update_ticks = Fixture::D / 2;
    f.len[Fixture::bean] = f.log.update_ticks;
    f.log.bootstrap = f.bootstrap.data();
    // Neither the row for bean 0 nor this afternoon can legitimately be read yet.
    for (int i = 0; i < 2 * Fixture::D; ++i)
        if (i < Fixture::D || i >= Fixture::D + f.log.update_ticks) {
            f.x[i] = f.lp[i] = f.value[i] = std::numeric_limits<float>::quiet_NaN();
            f.rewards[i] = std::numeric_limits<double>::quiet_NaN();
        }
    require(f.signal_bias() == 0, "midday update used future data");
    f.bootstrap[Fixture::bean] = 1.f;
    require(f.signal_bias() > 0, "midday update lost the next-observation bootstrap");
}

// With one behavior policy, a recorded full-day update should reproduce the original
// recurrent trainer. Repeat with persistent Adam moments to check the pass override.
void test_recurrent_snapshot_parity() {
    Fixture f;
    f.c.value_coef = .5;
    f.c.entropy_coef = .01;
    auto c3 = f.c;
    c3.ppo_epochs = 3;
    auto scheduled = bt::make_trainer(f.c, f.net);
    auto stock = bt::make_trainer(c3, f.net);
    std::vector<float> a(2 * f.net.total), b;
    bt::init_weights(f.net, a.data() + f.net.total, 1, bt::Rng(731));
    b = a;
    bt::ForwardScratch scratch(f.net);
    f.log.epochs = 3;
    f.rewards[Fixture::D + 2] = .7;
    bt::DayLogView reference = f.log;
    reference.epochs = 0;
    reference.behavior_logp = reference.behavior_value = nullptr;
    for (int night = 0; night < 2; ++night) {
        float h = 0, hn, prob[bt::ACTION_TYPES], target, signal;
        for (int t = 0; t < Fixture::D; ++t) {
            const size_t j = Fixture::D + t;
            f.x[j] = t % 2 ? -.75f : .45f;
            bt::forward(f.net, a.data() + f.net.total, &f.x[j], &h, &hn,
                        prob, &target, &signal, &f.value[j], scratch);
            h = hn;
            f.lp[j] = bt::sampled_logp(f.net, true, f.type[j], &f.tgt[j], &f.sig[j],
                                       prob, &target, &signal);
        }
        scheduled->train({1}, a, f.log);
        stock->train({1}, b, reference);
        for (size_t j = f.net.total; j < a.size(); ++j)
            require(std::abs(a[j] - b[j]) <= 1e-6f,
                    "recorded recurrent history or scheduled Adam steps diverged");
    }
}

void test_automatic_return_policy_gradient() {
    Fixture f;
    auto c = f.c;
    c.max_beans = 1;
    c.automatic_return = true;
    c.entropy_coef = .01;
    const auto net = bt::NetShape::make(3, 1, 1, 1, 1);
    std::array<float, 12> inputs{1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0};
    std::array<uint8_t, 4> moves{bt::GO_HOME, bt::GO_HOME, bt::GO_HOME, bt::GO_HOME};
    std::array<uint8_t, 4> targets{}, signals{0, 1, 0, 0};
    std::array<double, 4> rewards{0, 0, 1, 0};
    int length = Fixture::D;
    bt::DayLogView log{length, 3, 1, 1, inputs.data(), moves.data(), targets.data(),
                       signals.data(), rewards.data(), &length};
    std::vector<float> initial(net.total, 0);
    initial[net.b_type + bt::STAY] = 0.5;
    initial[net.b_tgt] = 0.5;
    auto automatic = initial;
    bt::make_trainer(c, net)->train({0}, automatic, log);
    for (size_t i = net.W_type; i < net.W_sig; ++i)
        require(automatic[i] == initial[i], "forced movement changed the movement policy loss");
    require(automatic[net.b_sig] != initial[net.b_sig], "forced movement dropped the signal policy loss");
    c.automatic_return = false;
    auto learned = initial;
    bt::make_trainer(c, net)->train({0}, learned, log);
    require(learned[net.b_type + bt::STAY] != initial[net.b_type + bt::STAY],
            "ordinary movement lost its policy gradient");
}

}  // namespace

int main() {
    try {
        test_cross_midday_credit();
        test_sampled_policy();
        test_midday_information();
        test_recurrent_snapshot_parity();
        test_automatic_return_policy_gradient();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
