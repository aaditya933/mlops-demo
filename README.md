# MLOps demo: late-delivery predictor

A tiny, complete MLOps loop you can run on a laptop in about 10 minutes.

**The story:** a food-delivery app predicts whether an order will arrive late.
The model is trained on *summer* data. Then the *monsoon* arrives, the data changes,
and monitoring catches it.

| Step | What it shows | Tool | File |
| --- | --- | --- | --- |
| 1 | Version the data | DVC | `data/*.dvc` |
| 1b | Test the data like code | pytest | `tests/test_data.py` |
| 2 | Train + track every experiment | MLflow | `train.py` |
| 3 | Quality gate + model registry | MLflow | `evaluate.py` |
| 4 | Serve the model as an API in a container | FastAPI + Docker | `serve/` |
| 5 | Detect data drift | Evidently | `drift_check.py` |
| Glue | Run it all automatically on every push + weekly | GitHub Actions | `.github/workflows/mlops-pipeline.yml` |

---

## A. One-time setup (do this a day before)

You need: **Python 3.10–3.13**, **Git**, and **Docker Desktop** (Docker is only for step 4; everything else works without it).

Open a terminal in this folder.

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If PowerShell refuses to run the activate script, run this once, then try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**Mac / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then set up Git + DVC and create the data:
```
git init
dvc init
python make_data.py
dvc add data/train.csv data/current.csv
git add -A
git commit -m "MLOps demo"
```

Pre-build the Docker image so nothing downloads live (run steps 2–3 below once first, so `serve/model.joblib` exists):
```
docker build -t late-delivery-api serve
```

Finally, reset so the live demo starts clean:
```
python reset_demo.py
```

---

## B. The live demo (≈ 12 minutes)

Keep two terminals open (both with the virtual environment activated) and one browser.

### 1. Version the data — DVC (1 min)
```
type data\train.csv.dvc        # Windows
cat data/train.csv.dvc         # Mac/Linux
```
**Say:** "Git doesn't store the 5,000-row CSV. It stores this small pointer with a hash. The data lives in DVC storage. Every model can point to the exact data it learned from."

### 1b. Data tests (1 min)
```
pytest -q tests/test_data.py
```
**Say:** "These are unit tests, but for data: right columns, no nulls, valid ranges. If they fail, the pipeline stops before training."

### 2. Train and track — MLflow (3 min)
```
python train.py
python train.py --n-estimators 200 --max-depth 8
```
In the **second terminal**:
```
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open **http://localhost:5000** → experiment **late-delivery** → tick both runs → **Compare**.

**Say:** "Every run logged its settings, its accuracy and the model file automatically. Nobody has to remember which run was good."

### 3. Quality gate + registry (2 min)
Tip: for a nice "gate fails" moment, run `python evaluate.py` right after the *first* `train.py`, before the second one.
```
python evaluate.py
```
You'll see either:
- `REJECTED: accuracy 0.865 is below the gate of 0.87` (the first, small model), or
- `PROMOTED: version 1 is now 'production'` (the bigger model).

Run `python evaluate.py` again → `KEPT: candidate is not better than production`.

In the MLflow UI, open **Models → late-delivery-model**: version 1 with the alias **production**.

**Say:** "A model only ships if it passes the gate *and* beats what's live. Rollback = moving the production label back."

### 4. Serve it — FastAPI + Docker (3 min)
```
docker run --rm -p 8000:8000 late-delivery-api
```
(No Docker? `cd serve` then `uvicorn app:app --port 8000` does the same thing.)

Open **http://localhost:8000/docs** → **POST /predict** → **Try it out** → **Execute**.
The example is a rainy 6.5 km order at 8 pm → `"late": true`.
Change to `distance_km: 1.5`, `is_raining: 0`, `hour: 16` → `"late": false`.

**Say:** "This is a normal REST service in a normal container. Nothing new for us."

### 5. Detect drift — Evidently (2 min)
```
python drift_check.py
```
Open `reports/drift_report.html` in the browser.

**Say:** "The API is healthy, zero errors. But the monsoon data looks different: more rain, longer trips. This alert is what triggers retraining. That closes the loop."

### Glue — GitHub Actions (1 min)
Open `.github/workflows/mlops-pipeline.yml`.

**Say:** "One workflow runs every step above on every push, plus every Sunday on a schedule. That schedule is continuous training."

(Optional: push this folder to a GitHub repo beforehand and show a green run in the **Actions** tab.)

---

## C. If something breaks on the day
- Re-run from scratch: `python reset_demo.py`, then start at step 2.
- Port 5000 busy (common on Mac): `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001`.
- Docker not running: use the `uvicorn` command instead; the point is the same.
- Keep a screen recording of a full run open in a browser tab as a backup.
