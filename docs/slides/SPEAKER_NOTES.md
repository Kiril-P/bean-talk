# Bean Talk: final presentation, speaker notes

Slides: [bean-talk-final.pdf](bean-talk-final.pdf). Five minutes, live, no video. The notes give the full story and the job numbers behind each slide.

## 1. Cover

Research question: can agents learn to cooperate via communication? We built a colony of “beans” that forage fruit for a shared City while scripted predators hunt them. Every bean is driven by its own recurrent neural network and learns on its own experience. HPC is how we run as many learning agents as possible: up to 41,795 in one world, and hundreds of independent colonies to get a statistical answer.

## 2. The problem

Each tick, every bean senses its 3 nearest trees and predators and hears the messages of its 3 nearest beans. Its own GRU network, with a 64-unit memory, picks one action and one 16-bit message. At night in the City each bean trains on its own day with PPO; children are exact copies of their parent’s network. Nobody is told what the messages mean. The question is whether colonies that can talk end up surviving and eating better than silent ones. That needs thousands of separately trained networks and many colonies: the HPC problem.

## 3. Architecture and technologies

Profiling a serial run on SciTech (job 42936) showed training is 98.1% of the days, 99.8% with the instinct, and it is independent per bean. So we split by bean, not by map area: at night almost every bean is in the City, so map strips would put them all on one rank. Four levels: many independent maps per MPI job with MPI_Comm_split; inside a map, bean b lives on rank b mod P and each tick one Allgatherv shares 28 bytes per bean; inside a rank, OpenMP spreads beans, predators and training chunks over threads, with LibTorch held to one thread per chunk; and a cell grid so sensing only reads nearby cells. Determinism is our correctness test: all randomness is Philox keyed on entity, tick, purpose and draw, so every layout gives bit-identical results.

## 4. Scaling on one node

OpenMP over training chunks, job 42605 at scale 16 (783 beans). With 32 beans per chunk, 783 beans make only 25 chunks, so threads ran out of work at 7.9×. With 8 beans per chunk there are 98 chunks and training keeps scaling: 20.8× on 32 threads and 23.2× on 64 hardware threads; the chunk size doesn’t change results (test T5). Day phases stop at about 8 threads: the forward pass is memory-bound, 99% of the last-level cache misses, because it streams every bean’s weights every tick. Memory: weights, Adam state and day logs live only on the bean’s owner rank, so memory per rank falls from 17.4 GiB to 3.6 GiB on 8 ranks (job 42610). The cell grid cut sensing from 34.8 s to 2.2 s at scale 256 on 64 threads (job 42584), with identical results.

## 5. Bottleneck and optimisation

MPI by bean shares every bean’s decision each tick with one Allgatherv. On one node more ranks helped, but on 2 nodes training got slower than on one node: 169 ms per tick in the all-gather, although the nodes ping in 0.065 ms. A small 2-rank benchmark of one tick’s exchange (job 42841) showed every call took exactly 10 ms: Open MPI’s default TCP event tick, and it used the routed default network. env/modules.sh now sets a 1 µs tick and leaves out that network in multi-node jobs. The 351 kB exchange went from 9.7 to 0.26 ms, and training on 8 ranks × 16 threads over 2 nodes went from 193 s to 23 s, 5.3× faster than 1 × 16 in total time (5.6× in the instinct phase), and the fastest layout we measured (job 42883). Other cluster fixes: PSM3 hung MPI_Init, and thread pinning put all threads on one core because LibTorch ships its own OpenMP runtime.

## 6. The answer

Can the networks learn a code? Yes: in a two-choice game where one bean sees which choice pays and the other chooses from one bit, they reach 99.4% with real messages, against about 50% when messages are muted or shuffled. Did colonies learn useful communication? No, in every setting. The final test was 480 colonies with predators, talk vs no talk, at teamwork 0.5 and 0.9, 120 maps each, paired by seed: survival and food were the same within noise; the only significant difference goes against talking (293 less lifetime fruit at 0.5). Why: we gave a scripted forager perfect “nearest tree with fruit” information, and it was worth nothing without predators and at most 17% with them. This colony barely needs communication.

## 7. Lessons and EuroHPC

Lessons. Parallelise where the time is: training was almost all of the run, so splitting by bean and fixing the chunk size gave 23.2× on one node and 5.6× on 2 nodes. Determinism was worth its cost: bit-identical results on any layout prove every faster layout does the same work and make the 480-colony statistics repeatable; it costs speed, which the profile shows. Measure the cluster, not just the code: three of our biggest problems were configuration, and a small micro-benchmark found the worst one. EuroHPC: the answer is no in the world we built, so the next step is worlds where information is valuable, such as patchy short-lived fruit or predators only some beans see. The plan asks for about 16,500 core-hours, about 130 node-hours on 128-core nodes such as LUMI-C: 9 ensemble jobs of 256 maps (2,304 colonies), 10 large-world runs of up to 41,795 agents on 2 nodes, and a 1 to 16 node scaling study, with a 35% margin.

## 8. Thank you, questions

Thank the audience and open for questions. Likely questions: why not a GPU forward pass (memory-bound, small networks, MPI by bean already gives 5.3×); why the colony doesn't need talk (the perfect-information forager is worth at most 17%); how determinism is checked (same days.csv and weights hash on every layout).
