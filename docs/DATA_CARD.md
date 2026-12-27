# Data card: cleaned FloodNet events, tidal labels and splits

**Use for modelling:** `data/processed/events_model.csv` (one row per eligible event) and
`data/processed/first5_readings.csv` (its readings up to minute five).

## Findings that affect the models

1. **The tidal flag is the baseline to beat.** On 2025 events, a forecast using only the city's tidal flag scores
   AUC 0.695 and Brier 0.200. The pilot's early-history model scores 0.619 and 0.235. The AUC difference is -0.076
   (95% interval -0.136 to -0.011 resampling storms, but -0.181 to 0.035 resampling storms and sensors together, so the
   deficit itself is not certain). The pilot was never given the flag, so this shows a missing input and a missing
   baseline. It does not show that the first five minutes carry no signal.
2. **Early readings may help most at non-tidal sensors.** There the early-history model ranks events better than chance
   (AUC 0.598, interval 0.537 to 0.766), but its probabilities are far too high (Brier 0.353 against 0.230 for the flag).
   This rests on 166 events in 36 storms.
3. **Non-tidal training data is scarce:** 91 of 688 training events.
4. **Three sensors supply 33% of eligible 2020-2025 events**, and one (Ditmars St, Bronx) supplies 18%.
5. **One storm matters.** The storm of 30 October 2025 is 102 of the 517 validation events. Without it the ordering is
   the same: flag 0.661, pilot early history 0.583.

## Splits

| Split | Start dates (UTC) | Events | Eligible | Storm groups | Sensors | From sensors unseen in training |
|---|---|---|---|---|---|---|
| train | through 2024 | 1,226 | 688 | 240 | 62 | 0 |
| val | 2025 | 682 | 517 | 141 | 127 | 157 |
| test | 2026, to 30 November | 1,921 | 1,526 | 174 | 265 | 936 |

- 2025 is validation because the pilot already reported results on it. It cannot also be the untouched test.
- 2026 outcomes are blank in `events_model.csv`. Score 2026 once, with `--final`, after the models are frozen.
- **Disclosure:** before the lock, yearly persistence rates including 2026 (59% overall, 77% tidal, 40% non-tidal) were
  seen during the audit. No forecast has been scored on 2026. The labels can still be derived from the raw CSV, so the
  lock relies on discipline. The pilot README also quotes the durations of two 2026 events.
- A storm group ends after 6 hours with no recorded flood anywhere in the city. No group crosses a split.
- For tuning, use `cv_storm_fold` (new storms) or `cv_sensor_fold` (new locations). Random folds would leak.
  Once tuning uses the validation events, 2025 scores are no longer independent.

## Eligibility and target

Both match the pilot: longer than 5 minutes, at least three positive readings in (0, 300] seconds, and the last at 235
seconds or later. `target` is 1 when the recorded duration exceeds 65 minutes.

The rule removes 44% of training-period events, 24% of validation and 21% of test. Among 2020-2025 events longer than 5
minutes, removed events persisted more often (85%) than kept ones (73%). Results describe sensors that report often
enough, not all floods.

## Anomalies

Flagged in `events_audit.csv`. Nothing is deleted or repaired, and the raw file is unchanged.

| Flag | Events | Meaning |
|---|---|---|
| `flag_bad_onset_field` | 1 | Event 3396 reports a 1,679,976-minute onset. Its readings look normal |
| `flag_time_not_increasing` | 1 | Event 3794 repeats a timestamp |
| `flag_peak_mismatch` | 54 | Reported peak differs from the profile peak by over 0.02 in. 45 are in 2025 |
| `flag_starts_wet` | 119 | First reading is already above zero |
| `flag_before_install` | 2 | Starts before the listed installation date |
| `flag_over_72h` | 1 | Longer than 72 hours |
| `flag_overlaps_previous` | 13 | Starts before the same sensor's previous event ends. All in 2026 |
| `flag_continuation` | 72 | Starts within 10 minutes of the previous event's end, or overlaps it. 68 are in 2026 |

The concentration in 2026 suggests event segmentation changed. That is an inference that we have not confirmed with FloodNet. `target_episode`
joins restarts under 10 minutes apart. It changes no train or validation target and 14 of all 2026 events. Report it as
a sensitivity check on the test set.

## Tidal and non-tidal

- **`tidal_sensor`** is the city's `tidally_influenced` flag. It is fixed per location and safe as a predictor.
- **`event_cause`** is our label for each event, in `events_audit.csv`. It uses tide and rain from **after** minute five.
  **Never use it as a predictor.**
  - High tide: Battery level at or above mean higher high water, from 1 hour before to 3 hours after the onset hour.
  - Wet: at least 0.05 in of rain at the wettest of Central Park, LaGuardia and JFK, from 3 hours before to 1 hour after.

| | tidal | compound | rain | undetermined |
|---|---|---|---|---|
| Tidal sensors | 1,487 | 764 | 220 | 85 |
| Non-tidal sensors | 0 | 0 | 1,134 | 139 |

One tide gauge and three airports cannot resolve local surge or cloudbursts. The thresholds are judgement calls, and no
ground truth was available to check the labels.

## Context columns

`ctx_tide_ft`, `ctx_tide_change_1h_ft` and `ctx_rain_prev3h_in` use only hours completed by onset. A live system would
also need to account for reporting delay.

## Evaluation

`pipeline/evaluate.py` reports AUC, Brier score and calibration, overall and by tidal type and seen or unseen sensor.
Intervals are 95% percentile bootstraps that resample whole storms (2,000 draws). They do not account for repeated
sensors across storms, so they are often too narrow. Use the two-way intervals from `pipeline/verify_2025.py` or
`experiments/tidal_analysis.py` for conclusions. Nothing is adjusted for many comparisons.

## Rebuild

    uv venv .venv && uv pip install --python .venv -r requirements.txt
    .venv/bin/python pipeline/build_dataset.py
    .venv/bin/python pipeline/evaluate.py results/pilot_val_predictions.csv --out results
    .venv/bin/python pipeline/make_figures.py
    .venv/bin/python -m pytest

## Sources

- [FloodNet events](https://data.cityofnewyork.us/d/aq7i-eu5q), pinned by SHA-256 in `reproduce.py`
- [FloodNet sensor metadata](https://data.cityofnewyork.us/d/kb2e-tjy3) and
  [borough boundaries](https://data.cityofnewyork.us/d/gthc-hcne), downloaded 26 December 2026
- [NOAA station 8518750, The Battery](https://tidesandcurrents.noaa.gov/stationhome.html?id=8518750), hourly height, MHHW
- [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/request/download.phtml), hourly airport precipitation
