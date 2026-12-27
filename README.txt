FLOODNET NYC  /  FIVE-MINUTE PERSISTENCE PILOT
Research handoff  •  Dataset snapshot downloaded December 26, 2026

Question
For a recorded street flood still underway at minute five, how likely is it
that the same recorded event will last beyond minute 65?

Start here
Open pilot_events.csv and filter split to test. Each row shows the outcome
(duration_over_65_min, 1 for yes and 0 for no) and two model estimates
(p_depth_only and p_early_history, each on a 0 to 1 scale). Use the test
rows to evaluate the models. Training scores are included for diagnostics.

To graph one event, filter readings.csv to its event_no, then plot
depth_inches against seconds_from_start. Use actual elapsed times because
some sensors skip readings. For an illustration outside both pilot splits,
compare events 1353 and 1673 at the same Queens sensor. Each measured
1.22 inches at minute five, but the two events lasted 235 and 10 minutes.

Run the saved models
Open a terminal at the root of the repository. Extract readings.csv.zip for graphing.
Python 3.9 or newer is sufficient for prediction. On Windows use py in
place of python3 if needed.

    python3 predict.py --event 1353
    python3 predict.py --event 1673
    python3 predict.py --depths 0.51 0.63 0.79 0.91 1.22
    python3 predict.py --seconds 60 120 240 300 --depths 0.51 0.63 0.91 1.22

Depths are in inches. The default times are minutes 1, 2, 3, 4 and 5.
The first and third commands give the same estimates, 80.98% for depth
alone and 88.33% with the early history. These are research scores.
Their reliability as probabilities has not been established. The models
do not predict onset, maximum depth, exact drainage time or road safety.

Reproduce the experiment
The saved models.json contains the two logistic regression fits, including
the training means, scales, coefficients and intercepts. predict.py reads
this file directly. Rebuilding the models is optional. In a Python environment
with NumPy installed, run the following commands to reproduce the fit.
The original run used Python 3.9.6 and NumPy 2.0.2.

    python3 -m pip install numpy==2.0.2
    python3 reproduce.py

The second command checks the source file, fits both models from the original
CSV, prints the results, writes refitted_models.json and checks every score
against the saved models to a tolerance of 1e-9. It leaves models.json intact.

How the files relate
* floodnet_events.csv is the unchanged NYC Open Data export. It contains
  3,829 sensor events from 325 sensor IDs. Start dates range from November
  16, 2020 to November 30, 2026 UTC. Multiple sensors can record one storm.
  Preserve this file. Spreadsheet software can truncate the long arrays.
* readings.csv expands the two profile arrays into 495,163 paired readings.
  event_no is the 1-based row number of the original CSV excluding its header.
  Use sensor_id plus the start timestamp when matching other downloads.
* pilot_events.csv contains 687 training and 517 test events. The flag
  sensor_in_train indicates whether a sensor had an eligible training row.
  Of the test events, 158 came from sensors with no eligible training rows.
  The file includes outcomes and predictions. Do not use them as inputs.

Pilot design
Select events with duration_mins > 5 and at least three non-null readings
in the interval 0 < t <= 300 seconds. The last must be at or after second
235 and every retained depth must be positive. The target is duration_mins
> 65. The baseline uses the last log-transformed depth and its square.
The second model adds the slope per minute, population standard deviation
and final change of the transformed readings. The transform is ln(1 + depth).
Both models use the same events and training-only standardization.
No measurements after minute five enter either model as predictors.

The pilot trains on start dates through December 28, 2024 and tests on
January 1 through December 28, 2025 inclusive, in UTC. December 29–31 of 2024 and 2025 are outside the split. The 2026 records do not enter either
split. This date split does not explicitly group entire storms.

Pilot test results                     Depth alone     Early history
All 517 events, ROC AUC                    0.542            0.619
All 517 events, Brier score                0.249            0.235
158 events at unseen sensors, ROC AUC       0.446            0.626
359 events at seen sensors, ROC AUC         0.574            0.550

Higher ROC AUC means better ranking. Lower Brier score means smaller
squared probability error. The benefit varied by sensor group. This is
a retrospective pilot on verified events. It pools tidal and non-tidal
locations and has yet to be evaluated with entire storms held out.

Data credit
FloodNet (New York University and The City University of New York)
City of New York, NYC Open Data, dataset aq7i-eu5q
FloodNet: Street Flooding Events Measured by FloodNet Sensors
https://data.cityofnewyork.us/Environment/FloodNet-Street-Flooding-Events-Measured-by-FloodN/aq7i-eu5q
The live dataset can change. Use this snapshot for exact replication.
Source SHA-256
074bc3991b3188773dd2d627a5a951e113abec49468bf50bb82907044c4e0eec

Mydlarz, C., et al. (2024). FloodNet: Low-Cost Ultrasonic Sensors for
Real-Time Measurement of Hyperlocal, Street-Level Floods in New York City.
Water Resources Research, 60, e2023WR036806.
https://doi.org/10.1029/2023WR036806

The derived tables, models and scripts are project work. The data providers
did not produce or endorse these forecasts.
