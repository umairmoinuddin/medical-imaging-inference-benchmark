"""Compare recorded Brier scores at fixed checkpoints. No patient data needed."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).parent / "reports"


def score(row, n):
    raw, cal = row["brier"], row["calibrated_brier"]
    if n <= 0 or not (0 <= raw <= 1 and 0 <= cal <= 1):
        raise ValueError("Invalid count or Brier score")
    # For either binary outcome, squared error at probability 0.5 is 0.25.
    return dict(units=n, raw=round(raw, 6), calibrated=round(cal, 6), constant=0.25,
                gain_vs_raw=round(raw - cal, 6), gain_vs_constant=round(0.25 - cal, 6),
                beats_both=cal < min(raw, 0.25))


def compare(model, external):
    if not model["weights_sha256"] or model["weights_sha256"] != external["weights"]:
        raise ValueError("Mismatched checkpoint")
    if not math.isclose(model["cnn"]["threshold"], external["metrics"]["threshold"]):
        raise ValueError("Different threshold")
    def count(row):
        return sum(row[k] for k in ("tn", "tp", "fn", "fp"))
    if count(external["metrics"]) != external["units"]:
        raise ValueError("Inconsistent external denominator")
    return dict(checkpoint=external["weights"], source=score(model, count(model["cnn"])),
                external=score(external, external["units"]))


def run():
    models = json.loads((ROOT / "models.json").read_text())
    return {task: compare(models[task + "/cnn-42"],
                          json.loads((ROOT / (task + "-external.json")).read_text()))
            for task in ("breastmnist", "pneumoniamnist")}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
