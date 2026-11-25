# Bean Talk check-in: speaker script

About 35 seconds per slide, under 10 minutes in total. Press **N** in the deck to open the presenter view with these notes, a timer and the next slide.

| Speaker | Slides |
|---|---|
| Kiril | 1, 2, 3, 4 |
| Declan | 5, 6, 7, 8, 9 |
| Javi | 10, 11, 12, 13 |
| Matteo | 14, 15, 16 |
| Matteo (everyone) | 17 |

## 1. Bean Talk

**Kiril** · ~44 s

Hello everyone! We're Declan, Javi, Matteo and me, Kiril, and Ali, who sadly couldn't make it today. When we started this project, we wanted to build something a bit more fun than multiplying matrices, and this is where we ended up: Bean Talk. By the way, what's behind me isn't a video. It's our simulation, running live. These little beans collect fruit, carry it home, and try very hard not to get eaten. And the question we're asking is simple: can they invent their own word for danger, without anyone programming it? As you'll see, answering that takes a lot of compute. But first, let me show you their world.

## 2. A grid with three places

**Kiril** · ~44 s

So, the world is a grid with three places. Right in the middle is the City. That's home: beans are born there, they drop off their fruit there, and nothing can eat them inside. Around it are the trees, full of fruit, which refill every night. And out on the edge is the Evil Lair, where the predators live. As for time, every tick a bean can move up to five cells, and thirty ticks make one day. One thing we were strict about from the start: every number here is a config value. That way, we can make the world as big as we like without touching the code.

## 3. Everyone moves at once

**Kiril** · ~44 s

Now, this next slide matters most for HPC, because it's what makes the whole thing parallel. Every tick happens in four steps. First, everyone reads a frozen snapshot of the previous tick. Next, everyone decides their move, all at the same time. Then all the moves land together, and if two beans want the same fruit, a seeded lottery decides, rather than whoever happens to go first. Finally, we resolve pickups and catches. Since nobody ever reads what someone else is writing, there are no race conditions. That means one core and sixty-four cores must give exactly the same result, and that's exactly how we'll test our parallel code.

## 4. How a bean picks its move

**Kiril** · ~41 s

So that's how everyone moves together. But how does a single bean decide what to do? It's just five rules, checked in order, and the first one that fits wins. See a predator? Run. Carrying fruit? Go home. See a tree? Go to it. Heard something from a friend? React to it. And if nothing's going on, just wander. Here we're following one bean, so you can see which rule it's using right now. Importantly, beans have no memory, so the only way they learn about anything out of sight is when someone tells them. And that's where talking comes in. Declan?

## 5. Four situations, one code each

**Declan** · ~40 s

Thanks Kiril. This is the bit that actually evolves. Every bean has four little eight-bit codes, one for each situation: I see food, I see danger, I'm carrying, or I've got nothing to say. Each tick it shouts the code for whatever it's doing. When another bean hears it, it compares it to its own codes and picks the closest one. So two beans only understand each other if their codes happen to be similar. Babies copy their parent's codes with the odd bit flipped. And fun detail: the bean's colour is its danger code, so watch the colours.

## 6. Who hears whom

**Declan** · ~39 s

So who hears whom? Each bean listens to the two closest beans that are talking. The red lines are beans running away because someone warned them, and the green lines are beans heading to food they heard about. But talking isn't free: a bean that talks is easier for predators to spot. At night, the City shares the food out down a ranking, and whoever's at the bottom doesn't eat. And keep this slide in mind, because finding the two closest beans turns out to be our biggest performance problem. I'll come back to it in a second.

## 7. Prototype: talking vs silent

**Declan** · ~42 s

Before writing any C++, we wanted to check the idea actually works, so we built a quick toy version in Python and JavaScript. Here are two copies of the same world, and on the right the beans can't talk at all. And this surprised us: over twelve runs on the cluster, the talking beans agree on a danger code fifty-eight percent of the time, but the silent ones still get to fifty, just because kids copy their parents. And talking populations are smaller: fifty-two beans against sixty-five. So agreement on its own proves nothing, and every experiment needs a silent version next to it.

## 8. First runs on the cluster

**Declan** · ~37 s

We then ran the toy on SciTech: a hundred and eight runs as one Slurm job array, twelve at a time. The bars show how often two beans understand each other. With random codes it's thirty-one percent. Talking gets seventy-three, silent sixty-nine, so copying parents does most of the work. The mutation rate matters more: eighty-one percent with few mutations, forty-seven with many. Then the key test: we swapped every message for noise in the talking populations, and fewer beans survived in ten of twelve runs. The messages are doing real work.

## 9. Twice the beans, 4 times the work

**Declan** · ~40 s

Which brings us to why this needs HPC. We timed the toy on a single core. Every time you double the number of beans, each tick gets about four times slower, because every bean is checking every other bean. That's n squared. And then the science needs lots of runs: four experiment phases, around thirty seeds each, and about ten parameter settings. That's roughly twelve hundred runs. With sixteen hundred beans, one run takes thirty-five minutes, so we're looking at around seven hundred core-hours. So we need two things: big worlds, and lots of runs. Javi will show you how.

## 10. Split the map, thread the agents

**Javi** · ~40 s

Thanks Declan. So here's how we handle big worlds. We cut the map into strips, and each strip goes to its own MPI process, spread over two nodes. A bean can only see and hear so far, so each tick the neighbouring strips just swap a thin border, these green bands, and beans that walk across get handed over. Inside each strip, OpenMP threads split up the beans. And look at the bars on the right: beans crowd around the City, so the middle strips do way more work. We expect that load imbalance to be our second bottleneck.

## 11. Why these four tools

**Javi** · ~39 s

So why these four tools? MPI, because a really big map won't fit on one node, and only the borders need to talk. OpenMP, because inside a strip every bean decides on its own from the same snapshot, so splitting them over threads is the easiest win. CUDA as a side experiment, because it's the same few rules for thousands of beans, which is exactly what GPUs like, and we'll race it against a full OpenMP node. And Slurm job arrays, because every seed is its own run. Everything gets compared to a plain serial C++ version.

## 12. Where we are today

**Javi** · ~38 s

So, honestly, where are we? On the done side: the full spec and our list of open decisions, the toy model, the repo with config files, CMake and Slurm scripts, and some timing and profiling of the toy. On SciTech, the environment probe has run, so we know the nodes, cores and GPUs, and the toy has run there as a hundred-and-eight-task job array. Not done yet: the C++ version, so no OpenMP, MPI or CUDA code yet. So right now, what actually runs on the cluster is the toy, serially, one run per task.

## 13. Where a tick goes

**Javi** · ~38 s

But we did get some first numbers. We profiled the toy with eight hundred beans, and about seventy percent of every tick goes to one question: who's near me? Listening for the two closest speakers, checking if a predator caught someone, looking for trees. All of that loops over every single bean. So our first optimization is a cell grid: each bean only checks its own cell and the ones around it. We'll measure before and after. What's still missing is the real stuff: C++ timings, speedup and scaling. Matteo will take it from here.

## 14. Problems so far

**Matteo** · ~37 s

Thanks Javi. We've already hit a few problems. First, a bean could end up with two identical codes, and its whole family inherited the confusion, so now codes have to differ by at least two bits. Second, as Declan showed, codes agree even without talking, so we added the silent control. Third, beans have no memory, so nothing tells them to go home at night, and they starve. The toy cheats with a dusk rule, but we haven't decided that yet. And fourth, the n squared search, which the cell grid should fix.

## 15. Plan to 15 December

**Matteo** · ~40 s

So here's the plan to get to the fifteenth. This week: the serial C++ version, plus a test that it gives the same output every time. By the first of December: OpenMP and the cell grid, with a first speedup on one node. By the eighth: MPI across two nodes, scaling tests, profiling and the CUDA experiment. And the last week is for running all the experiments, writing the report and recording the video. On the right you can see who owns what: Ali the C++ core, Declan OpenMP, me MPI, Javi the analysis, and Kiril Slurm and CUDA.

## 16. Four questions for you

**Matteo** · ~29 s

And we'd really love your feedback on a few things. One: who should eat first: random, whoever brought the most food, or a score that rewards talking? Two: does our model count as a realistic application? Three: is splitting the map over two nodes plus job arrays enough for the multi-node part? Four: how much GPU time can we get for CUDA? And honestly, does this plan look doable by the fifteenth?

## 17. Thanks!

**Matteo (everyone)** · ~5 s

That's Bean Talk! Thanks for listening, and we're happy to take any questions.

