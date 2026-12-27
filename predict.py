"""Apply the two saved logistic models with the Python standard library."""
import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FEATURES = ["log_depth", "log_depth_squared", "slope", "variation", "last_change"]


def load_models(path=HERE / "models.json"):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def window(seconds, depths):
    """Retain only the first five minutes after time zero."""
    if len(seconds) != len(depths):
        raise ValueError("Match each depth to its elapsed time.")
    points = [(s, x) for s, x in zip(seconds, depths) if 0 < s <= 300 and x is not None]
    if len(points) < 3 or points[-1][0] < 235:
        raise ValueError("Need at least 3 readings in (0, 300] seconds, with the last at 235 seconds or later.")
    if any(not math.isfinite(x) or x <= 0 for s, x in points):
        raise ValueError("The pilot requires strictly positive, finite depths up to minute five.")
    if any(a[0] >= b[0] for a, b in zip(points, points[1:])):
        raise ValueError("Timestamps must be strictly increasing.")
    return points


def features(seconds, depths):
    points = window(seconds, depths)
    t = [s / 60 for s, _ in points]
    u = [math.log1p(x) for _, x in points]
    mt, mu = sum(t) / len(t), sum(u) / len(u)
    slope = sum((s-mt)*(x-mu) for s, x in zip(t, u)) / sum((s-mt)**2 for s in t)
    spread = math.sqrt(sum((x-mu)**2 for x in u) / len(u))
    return dict(zip(FEATURES, [u[-1], u[-1]**2, slope, spread, u[-1]-u[-2]]))


def predict(seconds, depths, bundle=None):
    """Estimate P(recorded duration > 65 minutes) for a qualifying event."""
    if bundle is None:
        bundle = load_models()
    values = features(seconds, depths)
    result = {}
    for name, model in bundle["models"].items():
        logit = model["intercept"]
        for term in model["terms"]:
            x = values[term["feature"]]
            logit += term["weight"] * ((x-term["mean"])/term["scale"])
        result[name] = 1 / (1 + math.exp(-max(-40, min(40, logit))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--depths", nargs="+", type=float, help="Positive depths in inches, separated by spaces.")
    src.add_argument("--event", type=int, help="Event number in the included snapshot, starting at 1.")
    parser.add_argument("--seconds", nargs="+", type=float, help="Elapsed seconds. Default is 60, 120, 180, 240, 300.")
    args = parser.parse_args()
    if args.event is not None:
        if args.seconds is not None:
            parser.error("--seconds only applies to --depths.")
        with (HERE / "floodnet_events.csv").open(newline="", encoding="utf-8") as f:
            row = next((r for i, r in enumerate(csv.DictReader(f), 1) if i == args.event), None)
        if not row:
            parser.error("Unknown event number.")
        seconds = json.loads(row["flood_profile_time_secs"])
        depths = json.loads(row["flood_profile_depth_inches"])
        print(row["sensor_name"], row["flood_start_time"], "UTC")
    else:
        seconds = args.seconds or [60, 120, 180, 240, 300]
        depths = args.depths
        if any(not math.isfinite(t) or t <= 0 or t > 300 for t in seconds):
            parser.error("Use elapsed seconds in (0, 300].")
    try:
        scores = predict(seconds, depths)
    except ValueError as exc:
        parser.error(str(exc))
    print("Pilot estimates for a recorded flood lasting beyond minute 65")
    for name, score in scores.items():
        print(f"{name:16s} {score:.2%}")
    print("Research use only. These estimates have not been calibrated for operational decisions.")


if __name__ == "__main__":
    main()
