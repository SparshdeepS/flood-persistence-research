# The First Five Minutes

**Can early sensor readings predict urban flood persistence?**

Rastin Hosseini and Sparshdeep Singh · CSAI Research Winter 26

[Read the paper](paper/flood-persistence-paper.pdf) · [Watch the presentation](https://youtu.be/XF2Y3-2MJxY) · [View the test results](results/final_2026.json)

When two streets flood at once, knowing which will stay underwater could help a city decide where to send a crew first. We used New York City's FloodNet data to ask whether a flood still active at minute five would last beyond minute 65.

## What we found

**At non-tidal sites, the model performed near chance in 2026.** The same model had looked promising in 2025, when it scored 0.663 on this group.

| 2026 test | Eligible floods | ROC AUC |
| --- | ---: | ---: |
| Depth readings and tidal classification, non-tidal sites only (primary test) | 684 | 0.498 |
| Depth readings and tidal classification, all sites | 1,526 | 0.736 |
| Tidal classification alone, all sites | 1,526 | 0.707 |

An AUC of 0.5 means chance ranking. Across all sites, adding the first five minutes of readings improved AUC by 0.029, but the 95% interval ranged from −0.015 to +0.081. We could not establish a reliable improvement over knowing whether a site was tidal.

## How we tested it

Of 3,829 recorded floods at 325 sensors, 2,731 met the five-minute eligibility rule. We used 688 events through 2024 for training, 517 from 2025 for exploration and 1,526 from 2026 for the final test.

We compared five model families using time-ordered cross-validation. The selected Random Forest used 21 features from early water depths and a tidal site label. We resampled both storms and sensors to account for related observations.

The eligibility rule excluded 44% of training events. Through 2025, excluded floods still active at minute five were more likely to persist than eligible floods. We also could not verify when the tidal labels were assigned. The paper describes these limitations and the 2026 summary statistics and example outcomes seen during an early audit.

## Explore the analysis

- [Methods](METHODOLOGY.md) and [research log](RESEARCH_LOG.md)
- [Cross-validation folds](results/cv_folds.csv) and [event-level test predictions](results/final_2026_predictions.csv)
- [Figures](figures/) and [analysis code](src/)
- [Original pilot instructions](README.txt) for the earlier experiment
