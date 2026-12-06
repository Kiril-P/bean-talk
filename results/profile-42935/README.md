# Profile with Valgrind (SciTech job 42935, commit 1ab04f0)

`slurm/59_profile.sbatch`. `perf` isn't installed on the compute nodes and hardware counters are closed to users (`perf_event_paranoid` = 4), so we used Valgrind 3.23.0 from EESSI (`Valgrind/3.23.0-gompi-2023b`, the same GCC 13.2 toolchain). Valgrind can't run AVX-512, so the job builds a non-native copy (`build-prof/`, `BT_NATIVE=OFF`, `-g`, no MPI) and runs it on one thread. Counts are instructions and simulated cache misses, not time.

## A. Callgrind: where the instructions go (whole short run with training)

Scale 1 (50 beans), 20 imitation steps, then 3 days with nights; 58.0 billion instructions. Files: `callgrind-self.txt`, `callgrind-inclusive.txt`.

| Function (self cost) | Share of instructions |
|---|---:|
| LibTorch element-wise multiply (`mul_kernel`) | 35.3% |
| LibTorch element-wise add (`add_kernel`) | 23.8% |
| LibTorch sums (`multi_row_sum`, `cascade_sum`) | 24.2% |
| Everything else (other LibTorch, MKL, libc, libm and our code) | 15.6% |
| Our forward pass (`bt::forward`) | 0.3% |
| Philox draws (`bt::Rng::raw`) | 0.8% |

The imitation trainer (`TorchTrainer::imitate`) is 75.7% inclusive. 83% of all instructions are LibTorch's element-wise loops, run with the plain kernels (`ATEN_CPU_CAPABILITY=default`). Most of them are the broadcast multiply-and-sum `(W * x.unsqueeze(1)).sum(2)` that `src/nn/train_torch.cpp` uses instead of `bmm`, because `bmm` picks its kernel by batch size and would make a bean's result depend on its chunk (test T5). Bit-identical training is what costs the most here.

## B. Cachegrind: the day's forward pass and memory

Scale 16 (783 beans, about 154 kB of weights each, 120 MB in all), one 103-tick day with untrained beans, cache model of one EPYC 9005 core: 32 KiB L1i, 48 KiB L1d, 32 MiB last level (one CCD's L3). Files: `cachegrind-functions.txt`, `cachegrind.log`.

| | Instructions | Data reads | L1 read misses | Last-level read misses |
|---|---:|---:|---:|---:|
| `bt::forward` | 42.0% | 39.3% | 92.6% | **99.2%** (164.4 million, 10.5 GB) |
| `bt::init_weights` | 3.2% | 4.9% | 0.0% | 0.0% |
| Everything else | 54.8% | 55.8% | 7.4% | 0.8% |

Almost every read from memory is the forward pass reading weights. The 120 MB of weights don't fit in a 32 MB cache, so each tick streams every live bean's weights from memory again (10.5 GB over the day, while beans were being caught). This is the evidence for report section 6: the forward pass is bound by memory bandwidth, not arithmetic.
