"""Shared settings, so every script agrees on names and locations."""
import logging
import os
import warnings

# Keep the terminal readable during the live demo
warnings.filterwarnings("ignore")
logging.getLogger("mlflow").setLevel(logging.WARNING)

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

TRACKING_URI = "sqlite:///mlflow.db"      # MLflow stores runs + model registry in this local file
EXPERIMENT_NAME = "late-delivery"
MODEL_NAME = "late-delivery-model"        # name in the model registry
PRODUCTION_ALIAS = "production"           # label that marks the live model

FEATURES = ["distance_km", "is_raining", "orders_in_queue", "hour"]
TARGET = "late"

ACCURACY_THRESHOLD = 0.87                 # quality gate: never ship a model below this
SERVE_MODEL_PATH = "serve/model.joblib"   # file the API container loads
