# Literature review (working draft)

**How far this was checked** (26 December 2026). Titles, authors, venues and dates come from Crossref.

- **Main passages read:** Mydlarz (measurement, filtering, transmission, tidal examples).
- **Partly read:** Yao, Wang, Zhang, Fan, Kalair (about the first half of each, or more).
- **Abstract only:** Zahura, Roberts.
- **Not read:** OTTER-NYC and Hino (the Nature site returned errors), Kapoor. Read these before submission.

The paper's version is `paper/sections/related_work.tex`.

| Work | What it does | Difference from our question |
|---|---|---|
| Jin et al. 2026, *Scientific Data*, [OTTER-NYC](https://doi.org/10.1038/s41597-026-08642-w) | Minute-scale dataset joining FloodNet depth, airport rain, terrain and catch basins, with depth forecasting tests | Closest work, same sensors. **Full text did not load**, so its windows, splits and any duration analysis are unconfirmed |
| Mydlarz et al. 2024, *Water Resources Research*, [FloodNet](https://doi.org/10.1029/2023WR036806) | Describes the sensors, the 10 mm event rule, noise filters and data loss from weak signal | Source of the data. Aims to release data within 5 to 10 minutes of a flood starting. Offers no duration forecast in the passages read |
| Zhang et al. 2025, *Sustainability*, [Coupled risk assessment](https://doi.org/10.3390/su17104564) | XGBoost for flood occurrence and LSTM for flood duration, Yangtze River Delta | Regional, not street sensors in the first minutes |
| Wang et al. 2025, *PLOS One*, [BiTCN-GRU](https://doi.org/10.1371/journal.pone.0321637) | Waterlogging depth from rain and past depth at two roads | Predicts depth, not persistence |
| Yao et al. 2023, *PLOS ONE*, [TCN-LSTM](https://doi.org/10.1371/journal.pone.0286821) | Waterlogging depth from a rain and water gauge station | Predicts depth, not persistence |
| Fan et al. 2020, *Scientific Reports*, [Contagion model](https://doi.org/10.1038/s41598-020-70524-x) | Spread and recession of flooding over Harris County roads in Hurricane Harvey | Network-wide share of flooded roads, not one site |
| Zahura et al. 2020, *Water Resources Research*, [Surrogate models](https://doi.org/10.1029/2019WR027038) | Random forest imitating a physics model of street flooding in Norfolk, Virginia | Trained on simulated depths, not sensor readings |
| Hino et al. 2025, *Communications Earth & Environment*, [Land-based sensors](https://doi.org/10.1038/s43247-025-02326-w) | Land sensors measuring coastal flooding. News coverage says tide gauges generally underestimate flood duration on land | Useful support for street sensors. **Confirm in the paper before citing the duration claim** |
| Kalair and Connaughton 2021, *Frontiers in Future Transportation*, [Incident durations](https://doi.org/10.3389/ffutr.2021.669015) | Updates traffic-incident duration predictions as sensor data arrives | Same type of question in another field |
| Roberts et al. 2017, [Ecography](https://doi.org/10.1111/ecog.02881); Kapoor and Narayanan 2023, [Patterns](https://doi.org/10.1016/j.patter.2023.100804) | Dependence and leakage in model evaluation | Justify our splits |

## Weak spots in earlier work

- Yao and Wang: we found no statement of whether the split was random or chronological, and no uncertainty intervals.
- Zhang: we found no units for predicted duration and no baseline for the duration model.

These come from partial reads, so check before making the criticism in print.

## Corrections to the earlier list

- **OTTER-NYC:** the 60-minute input and 10, 30 and 60-minute horizons in our earlier list are **unconfirmed**.
- **"Urban Waterlogging Prediction (2025)":** probably Wang et al., but its abstract does not describe a comparison of
  observation windows. Check the original link.
- **"Urban Flood Depth Forecasting (2022)":** not identified. Supply the link or drop it.

## Gap we can claim

Our searches found no study predicting, from the first five minutes of street-sensor readings, whether a flood will
persist. Suggested wording: "To our knowledge, no published study has..." Do not claim to be first to use FloodNet for
forecasting: OTTER-NYC does that, and unreviewed GitHub projects also forecast depth at these sensors.

## Still to do

1. Read OTTER-NYC in full, especially its splits and quality control.
2. Search Google Scholar for tidal flood duration and for survival models of flood recession.
