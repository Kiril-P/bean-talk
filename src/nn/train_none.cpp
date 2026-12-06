// Linked when the binary is built without BT_TORCH: night training is skipped.
// Such a binary is for developing and testing the day loop only, never for results.
#include "nn/train.hpp"

namespace bt {

namespace {

class NoTrainer : public Trainer {
public:
    std::string name() const override { return "none (built without BT_TORCH: beans do not train)"; }
    bool trains() const override { return false; }
    void train(const std::vector<int>&, std::vector<float>&, const DayLogView&) override {}
    void reset_optimizer(int) override {}
    void imitate(const std::vector<int>&, std::vector<float>&,
                 const std::vector<DayLogView>&) override {}
};

}  // namespace

std::unique_ptr<Trainer> make_trainer(const Config&, const NetShape&, int) {
    return std::unique_ptr<Trainer>(new NoTrainer());
}

}  // namespace bt
