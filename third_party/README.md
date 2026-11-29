# Third-party code

- `random123/`: Random123 headers (D. E. Shaw Research, BSD licence, `random123/LICENSE`), for Philox4x32-10.
  **Version 1.14.0**, tag `v1.14.0` of https://github.com/DEShawResearch/random123 (commit `726a093cd9a73f3ec3c8d7a70ff10ed8efec8d13`), the `include/Random123/` folder copied unchanged.
  In this release the 10-round generator is `r123::Philox4x32_R<10>` (there is no `Philox4x32_10` typedef). `tests/test_core.cpp` checks it against the release's known-answer vectors.
