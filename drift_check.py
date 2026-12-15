"""Step 5: monitoring. Compare what production sees now (current.csv)
with what the model was trained on (train.csv) and write an HTML report.

If drift is found, this is where a real system would trigger retraining.
"""

from config import FEATURES  # first: sets env vars before MLflow loads
import json
import os
import sys

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


DRIFT_SHARE_ALERT = 0.5  # alert if half or more of the features drifted


def main() -> None:
    reference = pd.read_csv("data/train.csv")[FEATURES]
    current = pd.read_csv("data/current.csv")[FEATURES]

    report = Report([DataDriftPreset()])
    result = report.run(current_data=current, reference_data=reference)

    os.makedirs("reports", exist_ok=True)
    result.save_html("reports/drift_report.html")

    # Pull the summary number out of the report
    drift_share = None
    for metric in result.dict()["metrics"]:
        if "DriftedColumnsCount" in metric.get("metric_name", ""):
            drift_share = metric["value"]["share"]
    if drift_share is None:
        sys.exit("Could not read the drift summary from the report.")

    drifted = drift_share >= DRIFT_SHARE_ALERT
    with open("reports/drift.json", "w") as f:
        json.dump({"drift_share": drift_share, "drift_detected": drifted}, f)

    print(f"Share of features drifted: {drift_share:.0%}  (report: reports/drift_report.html)")
    if drifted:
        print("ALERT: data drift detected -> trigger the retraining pipeline")
    else:
        print("OK: no significant drift")


if __name__ == "__main__":
    main()
