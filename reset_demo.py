"""Wipe all runs, registered models and reports so you can run the demo from scratch.
Run this right before the session:  python reset_demo.py
"""
import os
import shutil

for path in ["mlflow.db", "serve/model.joblib"]:
    if os.path.exists(path):
        os.remove(path)
for folder in ["mlruns", "mlartifacts", "reports"]:
    shutil.rmtree(folder, ignore_errors=True)
print("Demo reset: no runs, no registered models, no reports.")
