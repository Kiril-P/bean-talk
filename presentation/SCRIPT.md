# Bean Talk check-in: speaker script

About 35 seconds per slide, under 10 minutes in total. Press **N** in the deck to open the presenter view with these notes, a timer and the next slide.

| Speaker | Slides |
|---|---|
| Kiril | 1, 2, 3, 4 |
| Declan | 5, 6, 7, 8 |
| Javi | 9, 10, 11, 12 |
| Matteo | 13, 14, 15 |
| Matteo (everyone) | 16 |

## 1. Bean Talk

**Kiril** · ~41 s

Hello everyone! We're Declan, Javi, Matteo and me, Kiril, plus Ali, who couldn't be here today. For this project we wanted to do something a bit more fun than multiplying matrices, and we landed on this: Bean Talk. What you see behind me isn't a video, it's our simulation running live. These little beans collect fruit, bring it home and try not to get eaten. And the question we're asking is: can they invent their own word for danger, one that nobody programmed? Spoiler: to answer that properly, you need a lot of compute. So let me show you the world first.

## 2. A grid with three places

**Kiril** · ~41 s

So the world is just a grid with three places. In the middle there's the City, which is home: beans are born there, they drop off their fruit, and nothing can eat them inside. Around it you've got trees full of fruit that refill every night. And on the edge, the Evil Lair, where the predators live. Every tick a bean moves up to five cells, and thirty ticks make a day. And one thing we were strict about: every number you see is a config value, so we can make the world as big as we want without touching the code.

## 3. Everyone moves at once

**Kiril** · ~40 s

Now, this slide is the one that makes the whole thing parallel. A tick has four steps. First, everyone reads a frozen snapshot of the last tick. Then everyone decides their move at the same time. Then all the moves land together, and if two beans want the same fruit, a seeded lottery decides, not whoever happens to go first. Then we resolve pickups and catches. Because nobody reads what anyone else is writing, there are no race conditions. So one core and sixty-four cores have to give exactly the same result, and that's how we'll test our parallel code.

## 4. How a bean picks its move

**Kiril** · ~40 s

So how does a bean actually decide what to do? It's five simple rules, checked in order, and the first one that fits wins. See a predator? Run. Carrying fruit? Go home. See a tree? Go to it. Heard something from a friend? React to it. Nothing going on? Just wander around. We're following one bean here, and you can see which rule it's using right now. Beans have no memory, so the only way to know about something out of sight is if someone tells them. The predators are even simpler: chase a bean, or hang around a tree. Declan?

## 5. Four situations, one code each

**Declan** · ~40 s

Thanks Kiril. This is the bit that actually evolves. Every bean has four little eight-bit codes, one for each situation: I see food, I see danger, I'm carrying, or I've got nothing to say. Each tick it shouts the code for whatever it's doing. When another bean hears it, it compares it to its own codes and picks the closest one. So two beans only understand each other if their codes happen to be similar. Babies copy their parent's codes with the odd bit flipped. And fun detail: the bean's colour is its danger code, so watch the colours.

## 6. Who hears whom

**Declan** · ~39 s

So who hears whom? Each bean listens to the two closest beans that are talking. The red lines are beans running away because someone warned them, and the green lines are beans heading to food they heard about. But talking isn't free: a bean that talks is easier for predators to spot. At night, the City shares the food out down a ranking, and whoever's at the bottom doesn't eat. And keep this slide in mind, because finding the two closest beans turns out to be our biggest performance problem. I'll come back to it in a second.

## 7. Prototype: talking vs silent

**Declan** · ~39 s

Before writing any C++, we wanted to check the idea actually works, so we built a quick toy version in Python and JavaScript. Here are two copies of the same world, and on the right the beans can't talk at all. And this surprised us: over eight runs, the talking beans agree on a danger code fifty-nine percent of the time, but the silent ones still get to forty-eight, just because kids copy their parents. So agreement on its own doesn't prove anything. Every experiment needs a silent version next to it, which means even more runs.

## 8. Twice the beans, 4 times the work

**Declan** · ~40 s

Which brings us to why this needs HPC. We timed the toy on a single core. Every time you double the number of beans, each tick gets about four times slower, because every bean is checking every other bean. That's n squared. And then the science needs lots of runs: four experiment phases, around thirty seeds each, and about ten parameter settings. That's roughly twelve hundred runs. With sixteen hundred beans, one run takes thirty-five minutes, so we're looking at around seven hundred core-hours. So we need two things: big worlds, and lots of runs. Javi will show you how.

## 9. Split the map, thread the agents

**Javi** · ~40 s

Thanks Declan. So here's how we handle big worlds. We cut the map into strips, and each strip goes to its own MPI process, spread over two nodes. A bean can only see and hear so far, so each tick the neighbouring strips just swap a thin border, these green bands, and beans that walk across get handed over. Inside each strip, OpenMP threads split up the beans. And look at the bars on the right: beans crowd around the City, so the middle strips do way more work. We expect that load imbalance to be our second bottleneck.

## 10. Why these four tools

**Javi** · ~39 s

So why these four tools? MPI, because a really big map won't fit on one node, and only the borders need to talk. OpenMP, because inside a strip every bean decides on its own from the same snapshot, so splitting them over threads is the easiest win. CUDA as a side experiment, because it's the same few rules for thousands of beans, which is exactly what GPUs like, and we'll race it against a full OpenMP node. And Slurm job arrays, because every seed is its own run. Everything gets compared to a plain serial C++ version.

## 11. Where we are today

**Javi** · ~36 s

So, honestly, where are we? On the done side: the full spec and our list of open decisions, the toy model, the repo with config files, CMake and Slurm scripts, and some timing and profiling of the toy. Not done yet: the C++ version, so no OpenMP, MPI or CUDA code yet. On SciTech, our first job is an environment probe that tells us the nodes, cores, GPUs and modules, so we can set up our builds properly. So right now, what actually runs is the toy, on a laptop.

## 12. Where a tick goes

**Javi** · ~38 s

But we did get some first numbers. We profiled the toy with eight hundred beans, and about seventy percent of every tick goes to one question: who's near me? Listening for the two closest speakers, checking if a predator caught someone, looking for trees. All of that loops over every single bean. So our first optimization is a cell grid: each bean only checks its own cell and the ones around it. We'll measure before and after. What's still missing is the real stuff: C++ timings, speedup and scaling. Matteo will take it from here.

## 13. Problems so far

**Matteo** · ~37 s

Thanks Javi. We've already hit a few problems. First, a bean could end up with two identical codes, and its whole family inherited the confusion, so now codes have to differ by at least two bits. Second, as Declan showed, codes agree even without talking, so we added the silent control. Third, beans have no memory, so nothing tells them to go home at night, and they starve. The toy cheats with a dusk rule, but we haven't decided that yet. And fourth, the n squared search, which the cell grid should fix.

## 14. Plan to 15 December

**Matteo** · ~40 s

So here's the plan to get to the fifteenth. This week: the serial C++ version, plus a test that it gives the same output every time. By the first of December: OpenMP and the cell grid, with a first speedup on one node. By the eighth: MPI across two nodes, scaling tests, profiling and the CUDA experiment. And the last week is for running all the experiments, writing the report and recording the video. On the right you can see who owns what: Ali the C++ core, Declan OpenMP, me MPI, Javi the analysis, and Kiril Slurm and CUDA.

## 15. Four questions for you

**Matteo** · ~29 s

And we'd really love your feedback on a few things. One: who should eat first: random, whoever brought the most food, or a score that rewards talking? Two: does our model count as a realistic application? Three: is splitting the map over two nodes plus job arrays enough for the multi-node part? Four: how much GPU time can we get for CUDA? And honestly, does this plan look doable by the fifteenth?

## 16. Thanks!

**Matteo (everyone)** · ~5 s

That's Bean Talk! Thanks for listening, and we're happy to take any questions.

