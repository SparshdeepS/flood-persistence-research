# Flood persistence manuscript review

Reviewed [main at 11041c4](https://github.com/SparshdeepS/flood-persistence-research/tree/11041c4807b01d2926009cc0da81ca43fd872145). The five other remote branch tips were ancestors of this snapshot. The revised PDF and sources are in the paper directory. The original repository data, modeling code, frozen plan and forecasts are unchanged.

## What the data support

The prespecified question was whether the combined forest ranked persistent floods above shorter floods at non-tidal sites in 2026. With 246 persistent events among 684, the AUC was 0.49754 and the two-way 95% interval was 0.36327 to 0.63755. The lower limit did not exceed 0.5. This is a failed confirmation of the exploratory result. It does not establish that no early signal could exist.

| Comparison in 2026 | Estimate | Paired 95% interval | Interpretation |
|---|---:|---:|---|
| Non-tidal Brier change | +0.014 | −0.017 to +0.048 | Lower is better. The point estimate favors the indicator. |
| Pooled AUC change | +0.029 | −0.015 to +0.081 | Higher is better. An improvement was not established. |
| Pooled Brier change | −0.002 | −0.021 to +0.016 | Lower is better. An improvement was not established. |

Changes are the combined forest minus the tidal-group baseline. The headline 0.736 is a pooled ranking statistic, not a percentage of correct forecasts. The baseline based on sensor history and tidal group also achieved 0.733. The tidal subgroup result of 0.630 was exploratory. Do not present it as a replacement primary test or infer a significant difference between years from separate intervals.

## Revisions and evidence

| Issue | Revision and evidence |
|---|---|
| Ambiguous main claim | Made the question, 65-minute endpoint, primary subgroup, and negative finding explicit. Preserved the selection after 2025 exploration and prior exposure to some 2026 outcomes. See the [frozen protocol](https://github.com/SparshdeepS/flood-persistence-research/blob/6ba34ce/METHODOLOGY.md) and [archived evaluation](https://github.com/SparshdeepS/flood-persistence-research/blob/4e823bc/results/final_2026.json). |
| Uncertainty | Added the missing pooled Brier difference and bounds. Explained why a storm-only interval for the 2025 AUC gain excludes zero while the storm-and-sensor interval includes it. The independent verification uses seed 20261227 and slightly different endpoints. The original seed 20261226 governs the main results. |
| Timing | The main analysis uses 300 seconds and a last reading at or after 235 seconds. The window analysis uses 321 and 963 seconds for nominal 5 and 15 minutes, an endpoint fixed at minute 65, 531 training and 409 validation events, and storm-only intervals. See experiments/observation_windows.py and results/observation_window_paired.csv. |
| Rain screening | The proxy uses Central Park and two airports. It includes the peak hour and three previous hourly bins. Among 760 events with no recorded rain in that comparison, 748 were at tidal sensors and only 462 met the main eligibility rule. The number 760 is not an OTTER-NYC exclusion count. |
| Selection | Reconstructed 2,731 eligible profiles out of 3,829, including 688 training, 517 validation and 1,526 test events. Training exclusions were concentrated at Beach 84th Street. Coverage among 681 active validation events differs from the proportion of all 682 validation events included. |
| Validation | Added AUC and uncertainty for the 590 test events at previously seen sites and the 936 at sites absent from training. Added the missing sensor-history comparison, distinguished the two tuning rounds and clarified which inputs reached the selected forest. |
| Restart analysis | Verified 68 flagged 2026 restarts, 50 eligible restarts and 12 changed outcomes. The code uses a gap strictly less than ten minutes. The analysis is exploratory. |
| Interpretation | Removed claims of novelty, causal attribution, and guaranteed availability that the records cannot establish. The tidal designation identifies a sensor, not the cause of an individual flood. The archive does not identify historical assignment dates or real-time arrival times. |
| Presentation | Rewrote the title and all six sections, retained both named authors and their order, added a vector interval chart and completed the acknowledgment with a proposed data and AI disclosure. Removed the unfilled affiliation and public repository placeholders. |

## Evidence checked in the literature

- [Jin et al., published OTTER-NYC paper, p. 13](https://www.nature.com/articles/s41597-026-08642-w_reference.pdf#page=13) uses 60 minutes of history to predict maximum depth over three horizons. The [rainfall check on p. 9](https://www.nature.com/articles/s41597-026-08642-w_reference.pdf#page=9) is distinct from the proxy used here. [Alternate preprint](https://doi.org/10.21203/rs.3.rs-10224398/v1).
- [Hino et al., full text on PubMed Central](https://pmc.ncbi.nlm.nih.gov/articles/PMC12129808/) documents differences between tide-gauge threshold exceedances and on-land flood duration at three sites in North Carolina. See [pages 2 and 3](https://www.nature.com/articles/s43247-025-02326-w.pdf#page=2). The results concern those locations.
- [Mydlarz et al.](https://doi.org/10.1029/2023WR036806) describes the sensor network and a data-release goal. [NYC event records](https://data.cityofnewyork.us/d/aq7i-eu5q) and [sensor metadata](https://data.cityofnewyork.us/d/kb2e-tjy3) provide different units of observation.
- [Haghpanah](https://arxiv.org/abs/1802.01042) describes a simulated motorway. [Panakkal et al.](https://doi.org/10.1061/NHREFO.NHENG-1753) report stakeholder interviews. Neither establishes an operational threshold for NYC.
- The spelling “noval” in [Yao et al.](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0286821) is part of the published title. All 23 bibliography entries resolve in the compiled paper. This was a targeted source check, not an exhaustive systematic literature review or a full-text audit of every reference.

## Checks before submission

1. Both authors should confirm the byline, author order and AI-use statement, including any additional tools or assistance. No affiliation was provided. Add one only if accurate.
2. The supplied archive is private. Share the manuscript PDF separately. The full archive includes the team's code, predictions and data. No public release or license is implied. If a public reproducibility link is desired, confirm redistribution terms and access first.
3. The source repository contains historical notes. README.md only contains “e”, README.txt is the 687-event pilot, and parts of docs/DATA_CARD.md, METHODOLOGY.md and RESEARCH_LOG.md describe the period before scoring. Treat these as chronology. Do not follow older instructions to run the test again. The frozen study is complete.
4. The observed model performance is conditional on eligible reviewed floods. No operational forecast, road-safety threshold, deployment claim or generalization to another city was validated.

## Verification and handoff

From the repository root, run python3 review/audit.py with NumPy and pandas to check the source checksum, reconstruct eligibility, check fold separation, match IDs, and recover AUC, Brier scores and two-way intervals from saved predictions. The audit contains no training, tuning, or call to a final evaluator. For 30 model-year-group rows, the maximum absolute differences were under 0.000001 for AUC, Brier and all 60 AUC endpoints. The raw checks are printed to the console and the comparison is in review/verified.csv. Restart sensitivity intervals and window interval bounds were checked against the archived analyses, not independently refitted. The 2025 alternative window AUCs were recomputed.

The manuscript source is paper/main.tex. Build in paper/ with tectonic main.tex. The supplied paper/flood-persistence-paper.pdf is the final build. Both figure PDFs are in figures/. The optional command python3 review/chart.py uses ReportLab to recreate the interval plot from saved summaries.
