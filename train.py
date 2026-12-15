"""Step 2: train a model and track the experiment in MLflow.

Run it a few times with different settings, e.g.
    python train.py
    python train.py --n-estimators 200 --max-depth 8
Then open the MLflow UI to compare runs:  mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from config import EXPERIMENT_NAME, FEATURES, TARGET, TRACKING_URI  # first: sets env vars before MLflow loads
import argparse

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=50)
    parser.add_argument("--max-depth", type=int, default=3)
    args = parser.parse_args()

    df = pd.read_csv("data/train.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42, stratify=df[TARGET]
    )

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run() as run:
        model = RandomForestClassifier(
            n_estimators=args.n_estimators, max_depth=args.max_depth, random_state=42
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        accuracy = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        # Everything needed to reproduce and compare this run:
        mlflow.log_params({"n_estimators": args.n_estimators, "max_depth": args.max_depth})
        mlflow.log_metrics({"accuracy": accuracy, "f1": f1})
        mlflow.log_artifact("data/train.csv", artifact_path="data")  # the exact data used
        info = mlflow.sklearn.log_model(
            model, name="model", input_example=X_test.head(3),
            skops_trusted_types=["sklearn.tree._tree.Tree"],  # we trained it ourselves, so we trust it
        )
        mlflow.set_tag("model_uri", info.model_uri)  # where the model file lives

        print(f"Run {run.info.run_id[:8]}  n_estimators={args.n_estimators}  "
              f"max_depth={args.max_depth}  accuracy={accuracy:.3f}  f1={f1:.3f}")


if __name__ == "__main__":
    main()
