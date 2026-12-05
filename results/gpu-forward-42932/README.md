# The forward pass on one GPU (SciTech job 42932)

The additional-technology test of report section 8. Script: `slurm/58_gpu_forward.sbatch` running `prototype/gpu_forward_bench.py`, on one NVIDIA RTX PRO 6000 Blackwell (96 GB) of fortran, with 32 CPUs of the same node (AMD EPYC 9755). PyTorch 2.12.1+cu130 from a miniforge environment; driver 580.126.09 (CUDA 13.0). The cluster checkout was at commit 1ab04f0 with the two new scripts copied in (`git-commit.txt`); both are committed unchanged in this repository. Our own CUDA kernel couldn't be built, because the GPU nodes have no `nvcc` and EESSI has no CUDA module (job 42551).

**What runs.** The reference network of `prototype/bean_net.py` (encoder → GRU cell → heads, IMPLEMENTATION.md section 11) at scale 256: 12,538 beans, each with its own 41,194 weights (2.07 GB per tick), 410 ticks. All beans run every tick, as batched matrix-vector products in float32 with TF32 off. "End to end" copies each tick's inputs in and the 42 numbers per bean that the CPU needs to sample a decision (type softmax, target and signal bits, value) back, which is what the simulation would need. Weights and inputs come from PyTorch's own generator, which the simulation never uses.

| Per tick, 12,538 beans | ms | Weights read |
|---|---:|---:|
| PyTorch, 32 CPU threads | 17.02 | 121 GB/s |
| GPU, compute only | 1.68 | 1,233 GB/s |
| **GPU, end to end** | **2.13** | **972 GB/s** |
| GPU with `torch.compile`, compute only | 1.59 | 1,301 GB/s |
| GPU with `torch.compile`, end to end | 2.05 | 1,009 GB/s |
| Our C++ decide phase, 32 threads (job 42584; also samples, live beans only) | 21.0 | about 87 GB/s |

End to end the GPU is 8.0× faster than PyTorch on the node's CPU and about 10× faster than our C++ forward pass at 32 threads. Peak GPU memory was 4.8 GiB.

**Accuracy** (first 26 ticks, every bean; `gpu_forward.json`):

| Max absolute difference | Memory | Outputs |
|---|---:|---:|
| GPU vs CPU float32 | 2.5e-7 | 1.8e-7 |
| GPU vs float64 | 1.8e-7 | 1.0e-7 |
| CPU float32 vs float64 | 2.1e-7 | 1.5e-7 |

The GPU passes the T4 rule (within 1e-5 of the CPU) and is as close to float64 as the CPU is. Two GPU runs are bit-identical, but the GPU and the CPU are not, so a run with a GPU forward pass would not reproduce a CPU run's `days.csv` and weights hash.

**Why it isn't in the simulation.** The forward pass is 1.7% of a serial run, and training 98.1% (job 42936), so even an infinitely fast forward pass would save under 2%. Training has to stay bit-identical on any thread or rank count, and GPU maths isn't bit-identical to the CPU.

Files: `gpu_forward.json` (all numbers), `bench.log`, `nvidia-smi.txt`, `lscpu.txt`, `hostname.txt`, `git-commit.txt`; the job log is `results/logs/bt-gpu-forward-42932.out`. Home directories in the logs are replaced by `$HOME`.
