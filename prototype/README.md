# PyTorch prototype

A single-process Python/PyTorch implementation of the bean network and nightly PPO, following `docs/IMPLEMENTATION.md` sections 9 to 18 exactly (input layout, network, sampling, rewards, PPO).

It has two jobs:

1. **Check that learning works** on the small world before the C++ exists (milestone M0): fruit per bean should rise over days, compared with an untrained population.
2. **Be the numerical reference** for the C++: `make_vectors.py` writes weights, inputs, expected outputs and one PPO night's expected weights to `tests/vectors/`, used by tests T4 and T6.

It does **not** have to match a C++ run tick for tick (its RNG and world loop may be simpler). It must not change any rule: if the prototype needs a rule change to learn, raise it with the team (docs/WHAT_CAN_CHANGE.md).
