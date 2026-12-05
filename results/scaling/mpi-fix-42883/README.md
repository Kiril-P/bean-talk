# The 2-node MPI points after the network fix (SciTech job 42883, commit 1ab04f0)

`slurm/57_mpi_two_nodes.sbatch` repeats the 2-node rows of job 42611 (`results/scaling/mpi-42611`) with the multi-node settings now in `env/modules.sh` (`results/scaling/netprobe-42846`). The binary, worlds and settings are the same, and so are the weights hashes (training `50c0ec5a93444df1`, day `d182bad3dd064eb2`). It ran on 2 nodes in 2 min 3 s.

| Run | CPUs | Instinct | Day | Night | Total | All-gather |
|---|---:|---:|---:|---:|---:|---:|
| Training, scale 64: 1 × 16, one node (42611) | 16 | 120.2 s | 1.8 s | 1.9 s | 124.0 s | 0.0 s |
| Training: 4 × 16, one node (42611) | 64 | 39.0 s | 0.7 s | 1.3 s | 41.0 s | 0.1 s |
| Training: 8 × 16, 2 nodes, before (42611) | 128 | 161.4 s | 30.8 s | 1.2 s | 193.4 s | 30.4 s (in the practice days) |
| **Training: 8 × 16, 2 nodes, after** | 128 | **21.5 s** | 0.6 s | 1.1 s | **23.2 s** | 0.2 s |
| Training: 2 × 64, 2 nodes, after | 128 | 31.1 s | 10.4 s | 1.1 s | 42.6 s | 4.7 s |
| Day phases, scale 256: 1 × 64, one node (42611) | 64 | | 10.0 s | 2.5 s | 12.5 s | 0.2 s |
| Day: 8 × 16, 2 nodes, before (42611) | 128 | | 73.9 s | 2.6 s | 76.6 s | 69.1 s |
| Day: 8 × 16, 2 nodes, after | 128 | | 33.6 s | 2.2 s | 35.8 s | 15.3 s |
| Day: 2 × 64, 2 nodes, after | 128 | | 30.9 s | 2.1 s | 32.9 s | 13.8 s |

- **Training:** 2 nodes went from the slowest layout to the fastest. 8 × 16 is 5.6× faster than 1 × 16 in the instinct, and 1.8× faster than the best one-node layout.
- **Day phases at scale 256:** the fix halves the 2-node day, but it is still slower than one node. The all-gather averages 37 ms per tick (slowest rank, so it includes waiting), and the replicated phases took longer than in 42611 on shared nodes. Not isolated further.
- The 2 × 64 steps printed an `srun` warning (the step asks for more CPUs per task than the job's 16) but ran.

`train/` and `day/` hold the `analysis/scaling.py` tables and plots of these runs next to the 42611 baselines.
