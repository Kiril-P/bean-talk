# Bean Talk check-in: speaker script

About 40 seconds per slide, 10 minutes in total. Press **N** in the deck to open the presenter view with these notes, a timer and the next slide.

| Speaker | Slides |
|---|---|
| Kiril | 1, 2, 3 |
| Ali | 4, 5, 6 |
| Declan | 7, 8, 9 |
| Javi | 10, 11, 12, 13 |
| Matteo | 14, 15 |
| Matteo (everyone) | 16 |

## 1. Bean Talk

**Kiril** · ~32 s

Hi, we're Ali, Declan, Javi, Matteo and Kiril, and this is Bean Talk. What's behind us isn't a video: it's our toy simulation running live. Little beans gather fruit, carry it home and try not to get eaten. Our question is whether a population of these beans can invent a language that nobody designed. In the next ten minutes we'll show you the rules, a first prototype and our HPC plan, and then we'd like your feedback on four decisions.

## 2. Can beans invent a word for danger?

**Kiril** · ~28 s

Our main question: does a shared word for danger emerge? Each bean can broadcast a short bit pattern. Over many generations, does the population settle on one pattern that reliably means 'predator'? Our second question is whether talking actually helps them survive, compared with beans that can't talk. The important part is that we never design the words. Behaviour is fixed; only the message codes are inherited and mutate.

## 3. A grid with three places

**Kiril** · ~31 s

The world is a grid with three places. The City in the middle is home: beans spawn there, drop fruit into a shared store, and can't be eaten inside. Trees hold fruit and refill every night. The Evil Lair on the edge is where the predators live. Every tick an agent moves up to five cells, and a day is thirty ticks. Food, death and babies only happen at night. Ali will now walk you through one tick.

## 4. Everyone moves at once

**Ali** · ~33 s

Each tick has four phases. Read: everyone looks at a frozen snapshot of the last tick. Decide: every agent picks one move and one message, all at the same time. Apply: all moves land together, and ties go to a seeded lottery, never to agent ID. Resolve: pickups, deliveries and catches. Because nobody reads what anyone else is writing, there are no data races, and with seeded randomness one core or two full nodes give exactly the same run. That's our correctness test.

## 5. How a bean picks its move

**Ali** · ~32 s

Bean behaviour is five hand-coded rules, and the first one that matches wins. Predator in sight: run. Carrying fruit: go home. Tree in sight: go to it. Heard a message: react to it. Otherwise: wander. The camera is following one bean, and the highlighted rule is what it's doing right now. Beans have no memory, so hearing is the only way to know what's out of sight. Predators are simpler: chase a bean they see, otherwise patrol a tree.

## 6. Four situations, one code each

**Ali** · ~38 s

This is the part that evolves. Each bean has four eight-bit codes: food, danger, carrying and nothing to say. Every tick it broadcasts the code for its situation. When it hears a code, it matches it to its own closest code, so two beans only understand each other if their codes have drifted together. Kids copy their parent's codes and each bit flips with a one percent chance. A bean's four codes must differ by at least two bits, so it can't confuse them. And the bean's colour is its danger code; that matters later.

## 7. Who hears whom

**Declan** · ~28 s

Who hears whom? Each bean listens to its two closest speakers within range, with ties broken by a seeded hash so nobody has fixed favourites. Red dashed lines are beans running from a warning; green lines are beans walking to food they heard about. Talking isn't free, though: a bean that talks is easier for predators to spot. So there's a real trade-off between warning your friends and staying hidden.

## 8. Shared food, hunger from the bottom

**Declan** · ~30 s

At night all food is shared. The City ranks the beans that made it home and feeds them one food each from the top down. When the store runs out, everyone below starves, and beans still outside starve too. If food is left over, fed beans have one kid each, again from the top. This panel is the real ranking from last night in the simulation. The predators follow the same rules at their Lair.

## 9. Who eats first?

**Declan** · ~38 s

So who eats first? We have three options. Random is our control. Food brought ranks you by how much you carried today. The talk-chain score gives you credit for your own food, plus a shrinking share of food brought by beans you talked to, and by the beans they talked to. Here X brought nothing but talked to Y and Z, so X scores four point one four. Each bean counts once and the chain stops at three hops, so talking to everyone doesn't pay. Which ranking to use is our first question for you.

## 10. Colour is genetics

**Javi** · ~28 s

Here's the fun part. Every bean is coloured by its danger code, and we're running about three days a second. At the start the field is confetti: every bean has its own code. Watch the chart and the colour bar. As generations pass, one colour takes over. That's the population agreeing on one code for danger. When agreement passes seventy percent, we call it: a language has emerged in this run.

## 11. Talking vs silent

**Javi** · ~29 s

But is that really language? These are two copies of the same world; on the right the beans can't talk at all. Over twelve runs of three hundred days on the cluster, talking beans reach fifty-eight percent agreement, but silent beans still reach fifty, just from genetic drift, because kids copy their parents. And talking populations are smaller: fifty-two beans against sixty-five. So agreement alone proves nothing, and the silent control is essential.

## 12. First runs on the cluster

**Javi** · ~36 s

We then ran the toy on the cluster: a hundred and eight runs as one Slurm job array. The bars show how often two beans understand each other. With random codes it's thirty-one percent. Talking gets seventy-three, silent sixty-nine, so copying parents does most of the work. The mutation rate matters more: eighty-one percent with few mutations, forty-seven with many. Then the key test: we swapped every message for noise in the talking populations, and fewer beans survived in ten of twelve runs. The messages are doing real work.

## 13. Four phases, many seeds

**Javi** · ~16 s

So we'll run four phases, each over many seeds: nobody talks, only beans, only predators, and both. We'll measure agreement, meaning and usefulness, and repeat the scramble test, then sweep message length, range and mutation rate. Matteo takes the HPC side.

## 14. Split the map, thread the agents

**Matteo** · ~44 s

Now, how we make it fast. We cut the map into strips and give each strip to one MPI process, spread over two nodes. A bean near a border needs to see across it, so every tick neighbours swap a thin copy of their edge cells, the green bands. A bean that walks across a border is handed to the next process. Inside each strip, OpenMP threads share the beans. The bars show the catch: beans crowd around the City, so the middle strips do most of the work. That imbalance is the bottleneck we expect, and profiling will tell us if we're right. CUDA is a side experiment.

## 15. Four questions for you

**Matteo** · ~29 s

We'd love your input on four decisions. One: which ranking should decide who eats first? Two: do hand-coded rules with evolving message codes count as a realistic application? Three: is a two-node map split plus job-array sweeps enough for the multi-node requirement? Four: how much GPU time can we use for the CUDA experiment? We also have a few open questions of our own, like what should send beans home at dusk.

## 16. Thanks!

**Matteo (everyone)** · ~5 s

That's Bean Talk. Thanks for listening! We're happy to take any questions.

