"""Recalculate the report's MAEs and MSEs from the saved test predictions."""
import csv
import math
from pathlib import Path

root = Path(__file__).resolve().parent
def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))

test = {r["image_path"]: r for r in rows(root / "skyfinder-dir/data/test.csv")}
assert len(test) == 1771
for ref in rows(root / "results/table2_full.csv"):
    method = ref["method"].lower().replace("+", "_")
    predictions = rows(root / "results" / method / "test_predictions.csv")
    assert len(predictions) == len(test)
    assert {r["image_path"] for r in predictions} == set(test)
    errors = []
    for pred in predictions:
        target = test[pred["image_path"]]
        recorded = float(pred["target_temperature_c"])
        assert math.isclose(float(target["TempM_C"]), recorded, abs_tol=2e-6)
        assert target["shot_category"] == pred["shot_category"]
        if ref["scope"] in ("overall", target["shot_category"]):
            errors.append(float(pred["predicted_temperature_c"]) - recorded)
    assert len(errors) == int(ref["sample_count"])
    for metric, values in (("mae", map(abs, errors)), ("mse", (e * e for e in errors))):
        mean = sum(values) / len(errors)
        assert math.isclose(mean, float(ref[metric]), abs_tol=1e-8)
    if ref["scope"] == "overall":
        print(f"{method:20s} overall MAE {float(ref['mae']):.3f} C")
print("Verified all five methods across all five evaluation groups.")
