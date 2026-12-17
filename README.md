# ML Model Serving Pipeline

End-to-end model deployment for support-ticket triage: training and
evaluation with scikit-learn, a versioned model registry artifact, a
Flask prediction API, and live drift monitoring — containerised with
Docker and tested in CI.

## What it does

- **Training** (`app/model.py`, `train.py`) — TF-IDF (1–2 grams) +
  logistic regression over 160 labelled tickets in 4 classes (billing,
  technical, account, feature request), evaluated on a stratified
  held-out split. The artifact is saved with a metadata record: version,
  algorithm, training size, label distribution and held-out metrics, so
  what is evaluated is exactly what is deployed.
- **Serving** (`app/main.py`) — Flask API:
  - `GET /health` — liveness and loaded model version
  - `POST /predict` — `{"text": "..."}` → label, confidence, per-class
    probabilities, model version
  - `GET /metrics` — request counts, predicted-label distribution and
    drift status
  - `GET /model` — full versioned model metadata
- **Drift monitoring** — Population Stability Index (PSI) between the
  training label distribution and live predictions. PSI < 0.1 stable,
  0.1–0.25 moderate shift, > 0.25 retrain. This is the maintenance loop
  that catches a model going stale in production.
- **Deployment** — Dockerfile (gunicorn) and GitHub Actions CI running
  the offline pytest suite on every push.

## Run it

```bash
pip install -r requirements.txt
python train.py                 # train + register artifact
flask --app app.main run        # or: gunicorn app.main:app
# or
docker build -t ml-model-serving-pipeline .
docker run -p 8000:8000 ml-model-serving-pipeline
```

```bash
curl localhost:8000/health
curl -X POST localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text": "I was charged twice and want a refund"}'
curl localhost:8000/metrics
```

## Tests

```bash
pytest -q
```

Covers training accuracy and metadata, prediction, API behaviour,
input validation, metrics and PSI drift detection.

## Layout

```
app/model.py    Training, registry save/load, prediction, PSI drift
app/main.py     Flask API (/health, /predict, /metrics, /model)
data/tickets.py Labelled sample tickets (160, 4 classes)
train.py        Train and register the artifact
tests/          Offline pytest suite
```
