# Street flood persistence in New York City

Can the first five minutes of readings help predict whether a street flood will still be underway an hour later?

This pilot compares two logistic regression models on [NYC FloodNet observations](https://data.cityofnewyork.us/d/aq7i-eu5q). Both estimate whether a recorded flood lasts beyond minute 65. One uses the latest depth alone. The other also uses the rate of change, variability and most recent change in depth.

## Explore the data

| File | Contents |
| --- | --- |
| [pilot_events.csv](pilot_events.csv) | 1,204 events with training and test labels, outcomes and predictions. Filter to `split = test` for evaluation. |
| [floodnet_events.csv](floodnet_events.csv) | Original snapshot of 3,829 recorded events from 325 sensors. Keep this file unchanged for reproducibility. |
| [readings.csv.zip](readings.csv.zip) | Extract this archive to get 495,163 timestamped depth readings. Join it to the pilot table by `event_no`. |
| [models.json](models.json) | Saved coefficients, intercepts and training statistics for both models. |
| [README.txt](README.txt) | Field definitions, selection criteria, preprocessing details and data credit. |

## Run the models

From the repository folder, use Python 3.9 or later. Prediction uses the standard library and works without unzipping the readings.

```sh
python3 predict.py --event 1353
python3 predict.py --event 1673
python3 predict.py --depths 0.51 0.63 0.79 0.91 1.22
```

The example events came from the same sensor in Queens. Both measured 1.22 inches at minute five. Event 1353 lasted 235 minutes and event 1673 lasted 10. The final command uses the first five one-minute readings from event 1353, in inches.

## Reproduce the pilot

In a Python environment with NumPy installed, run `python3 reproduce.py`. The original environment used Python 3.9.6 and NumPy 2.0.2. The script verifies the source file, refits both models, reports the metrics and checks every prediction against the saved models. It writes a separate `refitted_models.json`.

We trained on 687 eligible events through December 28, 2024 and evaluated 517 events from January 1 through December 28, 2025. All dates are UTC.

| Test group | Events | Depth only, ROC AUC | Early history, ROC AUC |
| --- | ---: | ---: | ---: |
| All test events | 517 | 0.542 | 0.619 |
| Sensors absent from training | 158 | 0.446 | 0.626 |
| Sensors present in training | 359 | 0.574 | 0.550 |

The early history improved ranking overall, with poorer results at sensors already represented in training. The time split does not explicitly separate entire storms, and the analysis pools tidal and non-tidal locations. These retrospective estimates are unsuitable for road safety or emergency decisions.

## Data source

FloodNet (New York University and The City University of New York), [NYC Open Data, dataset aq7i-eu5q](https://data.cityofnewyork.us/d/aq7i-eu5q). Snapshot downloaded December 26, 2026.

Mydlarz et al. (2024). [FloodNet: Low-Cost Ultrasonic Sensors for Real-Time Measurement of Hyperlocal, Street-Level Floods in New York City](https://doi.org/10.1029/2023WR036806). *Water Resources Research*, 60, e2023WR036806.
