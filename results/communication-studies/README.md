# Colony and communication results

Use the [findings](../../docs/EXPERIMENT_FINDINGS.md) to interpret the outcomes and the [reproduction guide](../../REPRODUCE.md#match-a-historical-result-to-its-inputs) for the source revisions and job IDs.

| Directory | Contents |
| --- | --- |
| [learning](learning/) | Before and after the first PPO update. One vs five fresh days in a fixed cohort. |
| [channel-controls](channel-controls/) | Two-choice accuracy by training seed, eight-map frozen replay summaries, and lifetime outcomes and extinction causes from 30 maps. Older CSVs call real messages `none` (no ablation), mute `silence`, and random bits `scramble`. |
| [rollout-scale](rollout-scale/) | All colony lifetimes and replay contrasts for 1, 4 and 16 fresh daylight rollouts per update. |
| [fruit-ecology](fruit-ecology/) | Uniform and uneven fruit outcomes, paired communication changes across ecologies, and later checkpoint contrasts. |
| [midday](midday/) | Paired schedules, primary held-out comparison, training workload and predator-warning audit. |
| [predator-free](predator-free/) | Pilot gate, 30 full map pairs, lifetime contrasts and frozen evaluation effects. |
| [automatic-return](automatic-return/) | Pilot walking-rule comparison, 30 full map pairs, frozen effects, and food-direction and opportunity counts. |

A map is the paired unit for colony comparisons. A trial, decision or bean is part of that map's measurement. Later replay rows require a live checkpoint, while lifetime tables retain extinctions. Check the eligible and scheduled population columns and treat an empty interval as insufficient paired data.

These are curated tables and validation summaries. The full jobs wrote separate per-map archives for replay. Use the [trajectory guide](../../docs/TRAINING_TRAJECTORY.md) to read them after reproducing a run.
