# Bean Talk: recorded final presentation, script and runbook

Slides: [bean-talk-recorded.pdf](bean-talk-recorded.pdf), 13 slides. Target **10 minutes** (about 1,400 spoken words). Every number below is from the report.

## Who says what

| Speaker | Slides | About |
|---|---|---|
| Kiril | 1 Cover, 2 Problem, 12 Contributions, 13 End | 2 min |
| Ali | 3 Baseline, 4 Architecture, 8 Bottleneck, 9 GPU and limits | 3 min |
| Declan | 5 How we ran it, 6 Scaling on one node, 7 MPI scaling | 2 min 20 |
| Matteo | 10 The answer (first half), 11 Lessons | 1 min 30 |
| Javier | 10 The answer (second half), 11 EuroHPC box | 1 min 10 |

**Before recording, each person checks their line on slide 12 ("Who did what")** and tells Kiril if it's wrong. It's written from the git history.

---

## Runbook: what to do, in order

### The day before (10 min, Kiril)
1. Book a 45-minute Zoom or Teams call with all five. Cloud recording on, layout "shared screen with active speaker".
2. Send everyone this file and the PDF. Each person reads their part aloud once with a timer.

### On the call, before pressing record (10 min)
1. Everyone: headphones on, phone notifications off, quiet room, camera on if you like (the speaker's face shows in the corner).
2. Kiril shares the PDF **full screen** (Preview: View → Slideshow, or Acrobat Ctrl/⌘+L). Kiril is the only one who clicks.
3. Everyone else opens this script on their own screen.
4. Dry run of the hand-offs only: each speaker says their first sentence, then "next slide", Kiril clicks.

### Recording
- Kiril presses record, waits 2 seconds, starts slide 1.
- **Rule for clicking:** the speaker says the last line of a slide; Kiril clicks straight away. Lines marked **[click]** are where Kiril moves to the next slide.
- If someone stumbles: pause 3 seconds, start that slide again from its first sentence. Cut it out later. Don't restart the whole video.
- Aim for 9:30 to 10:30. The time marks below say where you should be.

### After recording (20 min, Kiril)
1. Download the recording. Trim the start, the end and any restarted slides (QuickTime: Edit → Trim, or Clipchamp/iMovie).
2. Upload as **unlisted** to YouTube, or to OneDrive/Google Drive with "anyone with the link can view".
3. Open the link in a private window, logged out, and play 10 seconds. If it asks for a login, fix the permission.
4. Put the link in the Blackboard submission (see the checklist at the end).

---

## Script

### Slide 1: Cover. Kiril (0:00 → 0:30)

Hi, we're Group 01: Ali, Declan, Javi, Kiril and Matteo. Our project is Bean Talk. The research question is: can neural-network agents learn to cooperate by talking? And the HPC question behind it: what does it take to run tens of thousands of separately learning agents, and hundreds of colonies, fast enough to answer that? **[click]**

### Slide 2: The problem. Kiril (0:30 → 1:20)

We built a colony of "beans". They forage fruit for a shared City while scripted predators hunt them. Every tick, each bean senses its three nearest trees and predators, and hears the messages of its three nearest beans. Its own recurrent network, a GRU with a 64-unit memory, picks one action and one short binary message. At night in the City, every bean that brought fruit home trains on its own day with PPO, and a child starts as an exact copy of its parent's network. Nobody tells the beans what the messages mean. The test is simple: do colonies that can talk survive and eat better than silent ones, on the same seeds? Answering that needs thousands of individually trained networks and many colonies. That's the HPC problem. Ali. **[click]**

### Slide 3: Workload and baseline. Ali (1:20 → 2:05)

There's no input dataset: every world is generated from a config file and a seed, so we scale the workload by turning up the world size, from 50 beans to over 12,000. Our baseline is the default world run serially on one hardware thread of SciTech, job 42936. The table is the answer to "where does the time go": night training is 98.1% of the days, and 99.8% if you count the instinct phase before day zero, which uses the same trainer. Our own forward pass is 1.7%. At large scale a second cost appears: all-pairs sensing and predator search grow with the square of the bean count. **[click]**

### Slide 4: Architecture. Ali (2:05 → 3:00)

So we parallelise the training, and we split the work by bean, not by map area: at night almost every bean is in the City, so map strips would put them all on one rank. There are four levels. Many maps: MPI_Comm_split runs independent colonies inside one Slurm job, 30 per job step. MPI by bean: bean b lives on rank b mod P, and each tick one Allgatherv shares a 28-byte decision per bean. OpenMP: inside a rank, beans, predators and training chunks spread over threads, with LibTorch held to one thread per chunk. And a cell grid, so sensing and the predator chase only read nearby cells. Declan. **[click]**

### Slide 5: How we ran the experiments. Declan (3:00 → 3:45)

Everything ran on SciTech through Slurm: one numbered script per job, submitted with sbatch and launched with srun, nothing on the login node. We build on a compute node, and the build job runs all 15 tests. For a scaling sweep, every layout is its own srun step inside one allocation, so they all share the same nodes and binary. Our correctness test is determinism: all randomness comes from Philox, keyed on entity, tick, purpose and draw, so a run gives the same output and weights hash on one thread, four threads, two ranks by two, four ranks, and two nodes. Every speedup we show is checked against that hash. **[click]**

### Slide 6: Scaling on one node. Declan (3:45 → 4:35)

This is OpenMP strong scaling of training on one node, 783 beans. The first version stopped at about 8× because with 32 beans per training chunk there were only 25 chunks for 64 threads. Going to 8 beans per chunk gives 98 chunks, with identical results, and training reaches 20.8× on 32 threads and 23.2× on 64. The day phases stop at about 8 threads: the forward pass is memory-bound, because it streams every bean's weights each tick. Two more wins on the right: storing weights only on the owner rank cuts memory per rank from 17.4 to 3.6 GiB on 8 ranks, and the cell grid cut sensing from 34.8 to 2.2 seconds, with the same hash. **[click]**

### Slide 7: MPI scaling, OpenMP vs hybrid. Declan (4:35 → 5:25)

Here is MPI, against one rank of 16 threads. One to two ranks is 2.4×, better than linear, because each rank's data halves and stays in cache. At 64 CPUs on one node, OpenMP only and hybrid are about equal for training, 40 versus 39 seconds, and OpenMP is better for the day phases because there's no all-gather. MPI is what gets us onto a second node: 8 ranks of 16 threads over 2 nodes trains in 21.5 seconds, 5.6× faster and our fastest layout. Day phases don't gain from more ranks; they're a small part of a run, so we pick the layout that trains fastest. But the 2-node row only looks like this after a fix. Ali. **[click]**

### Slide 8: Bottleneck and optimisation. Ali (5:25 → 6:20)

The first time we ran on 2 nodes, training was slower than on one node: 169 milliseconds per tick in the all-gather, although the nodes ping in 0.065 milliseconds. We wrote a small two-rank benchmark of one tick's exchange, and every call took exactly 10 milliseconds. Two causes: Open MPI's TCP path polls on a 10-millisecond event tick by default, and it was using the routed default network. Our environment script now sets a 1-microsecond tick and leaves out that network in multi-node jobs. The exchange went from 9.7 to 0.26 milliseconds, and training on 2 nodes from 161 seconds to 21.5: 5.6× faster than one node with 16 threads, and 5.3× over the whole run. We also fixed an MPI_Init hang on the nodes' network card and thread pinning that put every thread on one core. **[click]**

### Slide 9: GPU and limitations. Ali (6:20 → 7:05)

For the GPU, SciTech has no nvcc and no CUDA module, so our own CUDA kernel couldn't be built. We ran the same forward pass with PyTorch's CUDA build on one GPU, all 12,538 beans: 2.1 milliseconds a tick, against 21 for our C++ on 32 threads, about 10× faster. It stays off, because it isn't bit-identical to the CPU and the forward pass is under 2% of a run. Our limits: day phases don't speed up across nodes, the 2-node weak-scaling point was measured before the network fix, each timing is a single run on shared nodes, and map strips are designed but not built. Matteo. **[click]**

### Slide 10: The answer. Matteo, then Javier (7:05 → 8:05)

**Matteo:** So, can the networks learn a code? Yes. In a two-choice game, where one bean sees which choice pays and the other chooses from one bit, they reach 99.4% with real messages, and stay at chance, about 50%, when messages are muted or shuffled. Javi.

**Javier:** But in the colony, talking never helped. Our final test was 480 colonies with predators, talk versus silent, at two reward settings, 120 maps each, paired by seed, in one hour twelve on 120 CPUs. Survival and food were the same within noise; the only significant difference goes against talking. To see why, we gave a scripted forager perfect information about the nearest tree with fruit: it was worth nothing without predators and at most 17% with them. This colony barely needs communication. Matteo. **[click]**

### Slide 11: Lessons and EuroHPC. Matteo, then Javier (8:05 → 9:05)

**Matteo:** Three lessons. Parallelise where the time is: training was almost all of the run, so splitting by bean and fixing the chunk size gave 23× on one node and 5.6× on two. Determinism was worth its cost: bit-identical results prove every faster layout does the same work, and make 480 colonies repeatable, though it costs speed, which the profile shows. And measure the cluster, not just the code: three of our worst problems were configuration, and a small benchmark found the worst one. Javi.

**Javier:** The next step is worlds where information is valuable, like patchy, short-lived fruit, or predators only some beans can see. Our EuroHPC plan asks for about 130 node-hours on a CPU partition like LUMI-C: about 2,300 colonies, large worlds of up to 41,795 agents on 2 nodes, and a 1-to-16-node scaling study. CPU, not GPU, because training must stay bit-identical. Kiril. **[click]**

### Slide 12: Who did what. Kiril (9:05 → 9:40)

Our contributions. Ali built the serial C++ core and the whole parallel layer, and ran the scaling, profiling, network fix and GPU work. I redesigned the model, wrote the build contract, made both presentations and reviewed and integrated the pull requests. Matteo designed and ran our communication experiments: the two-choice game that showed the networks can learn a code, a replay test comparing real, muted and shuffled messages on the same maps, and eight colony studies, from more training experience to midday learning and 2,000-night colonies. Javi built the talk versus no-talk job arrays and the outcome and message analysis. Declan wrote and assembled the final report. **[click]**

### Slide 13: End. Kiril (9:40 → 9:55)

The report, the EuroHPC plan, every Slurm script and the instructions to reproduce each number are in our repository, linked on screen. Thank you.

---

## Hand-in checklist (deadline Tue 15 Dec, 23:00 Madrid)

- [ ] **Report PDF**: `docs/report/Group01_Part2_Final_Report.pdf`.
- [ ] **Supporting files**: a zip of tag `final-report` (`git archive --format=zip -o bean-talk.zip final-report`), or the repo link. The repo is private: add Oscar as a collaborator, or upload the zip.
- [ ] **Video**: link (unlisted / anyone with the link), tested in a private window.
- [ ] **Slides**: `docs/slides/bean-talk-recorded.pdf` (optional but useful).
- [ ] Open every uploaded file once from Blackboard to check it opens.
