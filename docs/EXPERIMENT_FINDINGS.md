# What the beans learned

**The beans learned to communicate in a controlled two-choice game. We found no reliable benefit from emergent messages in the colony settings we tested.** Giving colonies more practice, training them at midday, and making fruit easier to bring home improved foraging or survival in some runs. In the strongest colony test, both groups survived well, but real messages delivered about the same amount of fruit as silence or shuffled messages.

[Reproduce a run](../REPRODUCE.md) · [Download the per-map tables](../results/communication-studies/)

## What counts as learning to communicate?

1. Train a colony with messages. Freeze it at a checkpoint and replay it on new tree layouts with the same starting state and random draws across channels.
2. Compare real messages with silence and with shuffled messages. Silence tests whether the channel helps. Shuffling tests whether the message fits the situation. The older survival study used random bits as its second control.
3. Repeat the comparisons before colony training. A useful learned message should improve the outcome against both controls and improve those gaps with training. Keep the separately trained muted cohort for lifetime food, survival and deaths. That comparison includes any effects of training with messages.
4. Count independent maps, not individual decisions or replay days. The intervals below are paired 95% map-bootstrap intervals unless stated otherwise. Late frozen evaluations cover survivors only. Lifetime totals include every scheduled colony.

An individual bean reacting to a different message shows that the channel can influence movement. A reaction also happens when changing the input of an untrained network. A useful signal should send the receiver in a better direction or improve a real outcome such as fruit delivered or survival.

## Results at a glance

| Study | What we changed | What we found |
| --- | --- | --- |
| [Learning and foraging](../results/communication-studies/learning/) | Frozen policy, nightly PPO, and fresh rollout batches in a fixed cohort | Five fresh days per update beat one after ten updates. Both delivered less fruit than the frozen instinct. |
| [Two-choice game](../results/communication-studies/channel-controls/) | One bean has a clue, the other chooses, both share the reward | With tuned training, **99.40%** correct with real messages, **49.94%** muted, **51.32%** shuffled. |
| [Original colony](../results/communication-studies/channel-controls/) | Actual messages, silence, or random bits in a world with predators | Actual messages produced **763 fewer fruit** per colony than silence. Survival and catch differences were less certain. |
| [More experience per update](../results/communication-studies/rollout-scale/) | 1, 4 or 16 independently sampled copies of each daylight period | 16 copies delivered **930 more fruit** per colony than one. Real messages still showed no consistent advantage in replays. |
| [Uneven food](../results/communication-studies/fruit-ecology/) | Uniform vs uneven fruit per tree with the same daily total | Uneven stock increased starvation. Too few paired colonies survived for the primary late comparison. |
| [Midday training](../results/communication-studies/midday/) | Midday plus nightly PPO vs nightly only | Midday colonies lasted **30.4 more nights** on average. The primary communication test had one surviving pair. |
| [Predator-free, 2,000 nights](../results/communication-studies/predator-free/) | Uneven food, 8-bit channel, smaller colony and no predators | Real messages beat shuffled messages on food among the ten talking survivors and lost to silence. Return trips failed in both cohorts. |
| [Automatic return, 2,000 nights](../results/communication-studies/automatic-return/) | Beans walk home after pickup in both talking and muted arms | **27/30** colonies survived in each arm. Real, muted and shuffled replays delivered **18.11, 18.10 and 18.07** fruit per day. |

## Did the starting policy learn to forage better?

The [early sweeps](../results/learning-29nov/README.md) used two seeds per setting. Increasing pretraining from 200 to 1,000 imitation steps improved the starting forager. Raising PPO epochs or learning rate, training the critic during imitation and changing reward weights did not establish a benefit over the matching frozen controls. Ranking the best food deliverers first improved population even with PPO disabled. Approximately half of signal bits were ones, which by itself cannot tell us whether the signals carried information.

A ten-map paired before/after test found 92.675 deliveries per frozen evaluation day before the first PPO update and 92.295 after, a change of **−0.380** [−1.010, +0.120]. Invalid targets stayed near 0.1%. After ten updates in a fixed cohort, mean deliveries were **92.675 frozen**, **86.800 with one fresh day per update** and **89.390 with five**. The five-day batch gained **2.590** [+1.465, +3.710] over the one-day batch. Both lagged the same starting policy. [Learning tables](../results/communication-studies/learning/)

## Could the same network learn a signal at all?

In the positive control, the sender saw which of two choices paid, and the listener chose using just one bit. Four pairs trained independently with the repository's full-sized networks. They invented either convention for the bit. Default PPO scored **49.85%** intact. Changing the learning rate from 0.0003 to 0.003 and the discount from 0.99 to zero gave **99.40%** intact, with both controls around chance. In the local factorial, either change alone stayed around chance. Scripted-partner warmup followed by joint training also worked, at **98.47%** intact, with the original learning rate and zero discount.

A separate local control gave the same reward three ticks after the decision. At a discount of 0.9 and learning rate of 0.003, scores were **99.95%** intact, **50.26%** muted and **49.26%** shuffled. At discount zero, intact accuracy was **64.86%**. These games check whether the learner can discover and use a code under favorable conditions. The colony experiments leave every bean free to forage alone, use the normal food rewards, and assign no signaling roles or meanings. [Control tables](../results/communication-studies/channel-controls/)

## What happened with predators?

Thirty fresh maps each ran for 100 nights with each channel used throughout training and play.

| Channel | Alive at night 100 | Mean nights ending alive | Mean lifetime fruit |
| --- | ---: | ---: | ---: |
| Real | 12/30 | 62.03 | 2,496.3 |
| Muted | 17/30 | 75.77 | 3,259.3 |
| Random bits | 16/30 | 73.83 | 3,062.2 |

Real messages delivered **763 fewer fruit** [−1,317, −141] than silence and **566 fewer** [−1,086, −43] than random bits. Both survival intervals crossed zero. Predators accounted for **17 of 18** talking extinctions and **12 of 13** muted extinctions. The remaining extinction in each arm was starvation. Averaging the rate across maps, predators caught **18.37** beans with real messages and **18.60** with silence per 100 starting bean-days. Each bean present at sunrise counts once that day. Talking colonies did not have a clearly higher catch rate.

In eight-map frozen replay settings, changing reward share, learning rate, discount and reducing the channel to one bit never established a repeatable advantage against both controls. Some fast-update settings showed fewer catches with real messages than with silence, with random bits performing similarly to the real messages. [Original replay and survival tables](../results/communication-studies/channel-controls/)

## More experience, uneven fruit and midday updates

- **Bigger nightly batches.** Four and sixteen fresh daylight rollouts per update gained **610** [+187, +1,073] and **930** [+367, +1,492] lifetime fruit over one rollout on 30 maps. Sixteen copies gained **13.9 nights** [+0.5, +27.1]. Only the designated world determined survival and reproduction. For the main night-30 test on 22 shared surviving maps, sixteen copies improved the learned real-vs-shuffle gap by **1.16 fruit per 100 starting beans** [−0.71, +2.79] relative to one copy. At night 100, real messages delivered about the same as shuffled messages across all three batch sizes. [Rollout study design](NATURAL_COMMUNICATION.md) · [Result tables](../results/communication-studies/rollout-scale/)
- **Uneven fruit with predators.** Thirty paired maps ran for up to 300 nights. Varying fruit per tree kept the daily total fixed. Uneven stock increased starvation by **3.24 deaths per 100 starting bean-days** [+2.72, +3.78]. The lifetime survival difference was **−47.1 nights** [−99.5, +7.6]. Only one pair survived to the primary night-200 comparison and none to night 300. The experiment could not determine whether uneven fruit improved learned signals. [Ecology study design](LONG_COLONIES.md) · [Result tables](../results/communication-studies/fruit-ecology/)
- **Earlier updates.** On 30 new paired maps with uneven fruit and predators, colonies under the midday schedule lived **74.2 vs 43.8** nights on average, a paired gain of **30.4** [+4.9, +60.9]. They delivered **952 more fruit** [+156, +1,893]. At night 100, 9 midday and 3 nightly colonies remained, with just one common pair. Nightly PPO made four passes over a fed bean's full day. The midday arm made two passes over the morning for each bean still alive, then three passes over the whole day for fed beans. This changed timing, optimizer steps and which beans trained. Neither used data from older days. [Midday study design](MIDDAY_STUDY.md) · [Result tables](../results/communication-studies/midday/)

### Could we have missed a predator warning?

An audit replayed 91 saved midday-study checkpoints. A known single-bit warning reached the receiver on the next tick and caused the expected movement change in all 39 tested slot/bit positions. Replacing a message with itself preserved the observed decisions. The original decoder looked at each bit separately. A second decoder detected a known two-bit XOR code and also read pairs of bits in the colony data.

For the same 217 senders on unfamiliar layouts, single-bit decoding went from **51.9% to 52.0%** at night 10, and pairwise decoding went from **53.6% to 49.3%**. Across 2,392 paired night-10 trials swapping one warning, **12** receivers survived daylight only with the real message and **14** only with its replacement. The audit covered 149,594 matched encounters and 7,014 paired survival replays in total. It had limited sensitivity to rare signals and did not test codes spread across several ticks. [Warning summary and decoder audit](../results/communication-studies/midday/)

## What stopped the predator-free colonies?

Both groups used eight bits, 19 starting beans, a cap of 64, 16 trees, and 20 ticks per day. Eight trees had one fruit and eight had seven, reassigned each morning for the same total of 64. Nearby beans can see each visible tree's remaining fruit. Hearing extends beyond sight. The nightly schedule trained fed beans with four PPO passes over that day's own decisions.

At 2,000 nights, **10/30 talking** and **9/30 muted** colonies were alive, with **five** common maps. On the ten living talking checkpoints, replaying actual messages delivered **11.78 fruit**, muting delivered **13.38**, and shuffling delivered **11.33**. Real minus silence was **−1.60** [−2.31, −1.00]. Real minus shuffle was **+0.45** [+0.18, +0.76]. The study required at least 20 surviving talking maps and an improvement over both controls. It met neither requirement.

Both cohorts left most fruit unpicked on an average day. All **41 extinctions** were by starvation. On the last day, **37** of those colonies picked fruit and delivered none. In one replay, all five remaining beans picked fruit by tick 3, then kept targeting the same tree for the remaining 17 ticks. The City was three normal moves away. The observation includes a carrying flag. The replay shows a policy failing to act on it in that situation. [Study design](FOOD_COMMUNICATION.md) · [Per-map results](../results/communication-studies/predator-free/)

## What automatic return fixed

Both channels used the same rule. A bean carrying fruit at tick start walked toward the City at normal speed while continuing to choose messages. The rule kept the time cost of travel. PPO excluded the forced movement from the action loss and retained signal and value learning. Colonies still had to discover trees and reach them before the day ended.

The 100-night, eight-map pilot increased the fraction of pickups delivered from **83.9% to 93.6%** in the talking cohort and from **81.5% to 93.7%** in the muted cohort. All eight automatic-return colonies in each cohort survived, versus seven talking and five muted with learned movement. The main run used 30 fresh pairs. Both cohorts delivered about **97%** of their pickups and **27/30** in each reached night 2,000. Mean lifetime totals were **48,728 talking** and **48,680 muted** per colony, a paired difference of **+48** [−5,108, +5,061].

On the 27 living talking checkpoints, the held-out comparison at night 2,000 was:

| Outcome | Real | Muted | Shuffled |
| --- | ---: | ---: | ---: |
| Fruit delivered per replay day | 18.115 | 18.104 | 18.067 |
| Pickups from previously unseen, potentially reported trees per replay day | 1.637 | 1.574 | 1.581 |

Real delivered **+0.011** [−0.459, +0.493] vs silence and **+0.048** [−0.207, +0.289] vs shuffle. The changes from the pretraining gap also crossed zero. At night 2,000 the average held-out evaluation day contained 128 pairs of listener and tick where the listener could hear about a rich tree beyond its sight. More food-related message swaps changed an immediate move at night 2,000 than at night zero (**1,680/22,937** vs **569/21,311** on the same maps). The real and replacement messages moved listeners closer to the rich tree **714** and **718** times respectively at night 2,000. Real signals affected movement without a measurable improvement in food discovery or delivery. [Pilot gate, final effects and mechanism counts](../results/communication-studies/automatic-return/)

The first full job hit its time limit. Recovery reused complete validated arms and restarted unfinished arms at sunrise zero. The final validation recomputed outcomes for all **60 colonies** and checked their archives, which captured **58,438,900 decisions**. The earlier predator-free study captured **23,541,640**. Training checkpoints contain the morning state and weights for frozen evaluation. They omit the optimizer state required to continue training in place.

## Next experiment

Measure how much useful communication could improve this colony before spending more compute. At a frozen automatic-return checkpoint, compare ordinary play with a test-only source of truthful information about a nearby rich tree outside the receiver's sight. Include an equally frequent irrelevant tip and the same evaluation maps and random draws. First verify that receivers can act on such a tip. This would test the value of the information under the current map and time constraints. Whether the beans learn their own code remains the separate colony test. The truthful-tip experiment has not been run.
