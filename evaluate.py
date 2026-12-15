"""Step 3: quality gate + model registry.

1. Pick the best training run (highest accuracy).
2. Gate 1: reject it if accuracy is below the threshold  -> pipeline FAILS, nothing deploys.
3. Gate 2: keep the live model if the candidate isn't better -> pipeline passes, nothing deploys.
4. Otherwise register it as the new "production" version and export it for serving.

"What is live right now" is read from the MLflow registry (local runs) or from
production_model_info.json (in CI, fetched from the deployed production branch).
"""

from config import (ACCURACY_THRESHOLD, EXPERIMENT_NAME, MODEL_NAME,  # first: sets env vars before MLflow loads
                    PRODUCTION_ALIAS, SERVE_MODEL_PATH, TRACKING_URI)
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

LIVE_INFO_FILE = "production_model_info.json"  # optional: info about the model already deployed
NEW_INFO_FILE = "serve/model_info.json"        # written when a model is promoted


def set_output(name: str, value: str) -> None:
    """Tell GitHub Actions what we decided (ignored when run locally)."""
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"{name}={value}\n")


def current_production(client: MlflowClient):
    """Return (version, accuracy, run_id) of the live model, or (0, -1, None)."""
    try:
        prod = client.get_model_version_by_alias(MODEL_NAME, PRODUCTION_ALIAS)
        return int(prod.version), client.get_run(prod.run_id).data.metrics["accuracy"], prod.run_id
    except Exception:
        pass
    if os.path.exists(LIVE_INFO_FILE):
        with open(LIVE_INFO_FILE) as f:
            live = json.load(f)
        return int(live["model_version"]), float(live["accuracy"]), live.get("run_id")
    return 0, -1.0, None


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        sys.exit("No experiment found. Run train.py first.")
    best = client.search_runs([experiment.experiment_id],
                              order_by=["metrics.accuracy DESC"], max_results=1)[0]
    best_acc = best.data.metrics["accuracy"]
    print(f"Best candidate: run {best.info.run_id[:8]}  accuracy={best_acc:.3f}")

    # Gate 1: absolute threshold
    if best_acc < ACCURACY_THRESHOLD:
        print(f"REJECTED: accuracy {best_acc:.3f} is below the gate of {ACCURACY_THRESHOLD}")
        set_output("promote", "false")
        sys.exit(1)  # non-zero exit = the pipeline fails here, nothing is deployed

    # Gate 2: must beat the model that is live now
    prod_version, prod_acc, prod_run = current_production(client)
    if prod_version:
        print(f"Live production model: version {prod_version}  accuracy={prod_acc:.3f}")
    else:
        print("No production model yet.")

    if prod_version and (prod_run == best.info.run_id or best_acc <= prod_acc):
        print("KEPT: candidate is not better than production. No new release.")
        set_output("promote", "false")
        return

    version = mlflow.register_model(best.data.tags["model_uri"], MODEL_NAME)
    client.set_registered_model_alias(MODEL_NAME, PRODUCTION_ALIAS, version.version)
    new_version = max(int(version.version), prod_version + 1)

    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{PRODUCTION_ALIAS}")
    joblib.dump(model, SERVE_MODEL_PATH)
    params = best.data.params
    with open(NEW_INFO_FILE, "w") as f:
        json.dump({
            "model_version": new_version,
            "accuracy": round(best_acc, 4),
            "f1": round(best.data.metrics.get("f1", 0.0), 4),
            "n_estimators": int(params.get("n_estimators", 0)),
            "max_depth": int(params.get("max_depth", 0)),
            "run_id": best.info.run_id,
            "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "git_commit": os.environ.get("GITHUB_SHA", "local")[:7],
        }, f, indent=2)
    print(f"PROMOTED: version {new_version} is now '{PRODUCTION_ALIAS}' "
          f"(exported to {SERVE_MODEL_PATH})")
    set_output("promote", "true")


if __name__ == "__main__":
    main()
