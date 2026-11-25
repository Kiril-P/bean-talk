# Bean Talk: speaker script

About 35 seconds per slide, under 10 minutes in total. Press **N** in the deck to open the presenter view with these notes, a timer and the next slide.

| Speaker | Slides |
|---|---|
| Kiril | 1, 2, 3 |
| Ali | 4, 5, 6 |
| Declan | 7, 8, 9 |
| Javi | 10, 11, 12, 13 |
| Matteo | 14, 15, 16 |
| Matteo (everyone) | 17 |

## 1. Bean Talk

**Kiril** · ~36 s

Hello everyone, we're Ali, Declan, Javi, Matteo and me, Kiril, and this is Bean Talk. Our question is: can agents learn to cooperate by talking to each other? Every bean in our world will have its own small neural network, and we want as many of them as the cluster can hold. One honest note before we start: the animation behind us is our old toy model. The new model is fully designed, but not built yet, and we'll be clear on every slide about what exists and what doesn't.

## 2. A small world, on purpose

**Kiril** · ~34 s

The world is deliberately small. There's one City, a single safe cell where beans live and drop their food. There are thirty-three trees with five fruit each, and predator lairs on the edge. We don't pick these numbers by hand: we choose a few knobs, like how many trips a bean can make in a day, and formulas derive the rest. That gives a sixty-four by sixty-four map and twenty-six ticks a day. The calculator that does this already works and checks every config we write.

## 3. Everyone moves at once

**Kiril** · ~34 s

This is what makes it parallel. Each tick has four steps: everyone reads a frozen snapshot of the last tick, everyone decides at the same time, all moves land together, and then we resolve pickups and catches. Ties go to a seeded lottery, never to whoever happens to be first. Because nobody reads what someone else is writing, one core and three full nodes must give exactly the same result. That bit-for-bit test is our correctness check. It's designed, but not built yet. Ali?

## 4. A brain for every bean

**Ali** · ~36 s

Thanks Kiril. Instead of fixed rules, every bean gets its own network. Each tick it sees the three nearest trees, the three nearest predators, and the three nearest beans together with what they're saying. The network has memory, which matters: it lets a bean remember a tree, or a warning, from earlier in the day. It then does one thing, go home, stay, or go to a tree or bean by its number, and it also says thirteen bits. That's about thirty-five thousand weights per bean. Not built yet.

## 5. Every tree and bean has a number

**Ali** · ~37 s

Every tree and every bean has an ID, and the same number is used by our code and by the beans themselves. A message is thirteen bits: one bit for tree or bean, eight for the ID, and four spare. So a message is big enough to name any tree or any bean, and in principle a bean can say: everyone, go to tree seventeen. Each bean hears its three nearest neighbours, the same rule everywhere, inside the City too. What the bits mean is never given; the beans have to learn it.

## 6. Learning happens at night

**Ali** · ~36 s

During the day the networks only run. Learning happens at night in the City, in three steps. First, feeding: beans are fed in a random order, and if food runs out, the rest starve. Then every fed bean trains its own network on its own day, using PPO. Then leftover food makes kids, which are exact copies of their parent. The reward is half my own fruit and half the whole colony's. Talking earns nothing by itself; it only pays if it brings in food. Not built yet. Declan?

## 7. Predators never change

**Declan** · ~34 s

Thanks Ali. Predators are the fixed pressure, not something we study. They follow simple rules that never change: chase the loneliest bean you can see, otherwise circle a tree. That makes staying in a group worth something. A predator catches exactly one bean, then stops to eat for two ticks, so the rest of the group can run. They're a bit faster than beans and see just as far, so a warning from another bean is the best early alarm. Also designed, not built yet.

## 8. Old toy: talking vs silent

**Declan** · ~32 s

Now, what we actually have run. This is our old toy model, with fixed rules and evolving codes. Two copies of the same world; on the right, nobody talks. On the cluster, over twelve runs each, talking beans agreed on a danger code fifty-eight percent of the time, but silent beans still got to fifty, just because kids copy their parents. And talking populations were smaller: fifty-two beans against sixty-five. So in the old model, talking mostly cost lives.

## 9. Why we changed the question

**Declan** · ~33 s

Ali ran a hundred and eight toy runs on SciTech as one Slurm job array, twelve at a time. Copying parents did most of the work: silent beans understood each other almost as well as talking ones. Scrambling the messages did cost lives, so they weren't useless. But the lesson was clear: beans with fixed rules can't really use what they hear. So we changed the question from inventing a word to cooperating, and gave every bean a brain that can learn. Javi?

## 10. Why this needs a cluster

**Javi** · ~37 s

Thanks Declan. So why does this need a cluster? When we grow the world, we keep the density the same: sixteen times the area gives two thousand six hundred beans, and two hundred fifty-six times gives about forty-two thousand. Because there's one City, a bigger map also means longer days: four hundred ten ticks at the largest scale. Each bean costs roughly seventy thousand operations per tick just to act, and several times that to train at night. That's an estimate, not measured yet. And we need dozens of runs per experiment.

## 11. How we split the work

**Javi** · ~36 s

Here's the plan for the hardware. MPI splits the beans by ID across processes and nodes, and every tick they share positions and messages. OpenMP threads share the beans inside each process. CUDA runs every bean's network at once on the GPU, with our own kernel. LibTorch only computes the training gradients at night, in chunks of thirty-two beans. After that, we'll split the map into strips with halo exchange, like in Practice 2, and compare. Everything is measured against a serial C++ baseline. None of it is built yet.

## 12. The cluster we have

**Javi** · ~32 s

This part is real. Our probe job on SciTech found three nodes, fortran, haskell and julia, each with two hundred fifty-six AMD cores, between four hundred and seven hundred fifty gigabytes of memory, and RTX 6000 graphics cards. That's seven hundred sixty-eight cores in total. We've already run the probe and the toy job array there. What's next on the cluster is a test that LibTorch works on a compute node, and pinning the exact modules we build with.

## 13. First measurement: toy profile

**Javi** · ~36 s

Our first measurement is also from the old toy. With eight hundred beans on one core, about seventy percent of every tick goes to one question: who is near me? Listening, catching and seeing all loop over every bean, so twice the beans means four times the work. The new model has the same kind of search, so our first planned optimization is a cell grid, where each bean only checks the cells around it. That's not built yet, and we have no C++ timings, speedup or scaling so far. Matteo?

## 14. Where we are today

**Matteo** · ~32 s

Thanks Javi. So, honestly: the design is done. We have the full rules written down, a balance calculator, configs, the repo layout, the cluster probe, and the old toy running on SciTech. What's not built yet is everything that runs the new model: the bean network and its training, the serial C++ version, OpenMP, MPI, the CUDA kernel, and any experiment. The good news is that all five of us now build from the same spec, so the pieces should fit.

## 15. Plan to 15 December

**Matteo** · ~34 s

Here's the plan, and none of it has started yet. By the twenty-seventh, the LibTorch test on the cluster and a Python prototype that shows beans actually learn. By the first of December, Ali has the serial C++ with training. Declan adds OpenMP and the cell grid by the fourth, I add MPI across nodes by the eighth, Kiril the CUDA kernel by the tenth, and Javi runs the experiments by the twelfth. The last days are for the report, slides, video and the EuroHPC plan.

## 16. Still open

**Matteo** · ~28 s

A few things are still open, and we'd love your input. First: is one learning network per bean fine as our realistic application? Second: we'd like to check our plan against the final assignment brief. Third: we still need to prove LibTorch runs on SciTech. And fourth, a small one: should a predator stop to eat for one tick or two? And overall: does this plan look doable by the fifteenth?

## 17. Thanks!

**Matteo (everyone)** · ~5 s

That's Bean Talk. Thanks for listening, and we're happy to take questions.

