"""Flask serving API for the ticket-triage model.

Endpoints:
  GET  /health   liveness + loaded model version
  POST /predict  {"text": "..."} -> label, confidence, probabilities
  GET  /metrics  request counts, label distribution, PSI drift status
  GET  /model    versioned model metadata (metrics from training)

Run:  flask --app app.main run   (or: gunicorn app.main:app)
"""
import os
from collections import Counter
from pathlib import Path

from flask import Flask, jsonify, request

from app.model import load, population_stability_index, predict, save, train
from data.tickets import LABELS, TEXTS

BASE = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = Path(os.environ.get("MODEL_DIR", BASE / "artifacts"))


def _load_or_train():
    if (ARTIFACT_DIR / "model.pkl").exists():
        return load(ARTIFACT_DIR)
    model = train(TEXTS, LABELS)
    save(model, ARTIFACT_DIR)
    return model


def create_app() -> Flask:
    app = Flask(__name__)
    model = _load_or_train()
    stats = {"requests": 0, "labels": Counter()}

    @app.get("/health")
    def health():
        return jsonify(
            status="ok",
            model_version=model.metadata["version"],
            labels=model.metadata["labels"],
        )

    @app.post("/predict")
    def predict_endpoint():
        payload = request.get_json(silent=True) or {}
        text = (payload.get("text") or "").strip()
        if not text:
            return jsonify(error="Field 'text' is required"), 422
        result = predict(model, text)
        stats["requests"] += 1
        stats["labels"][result["label"]] += 1
        return jsonify(result)

    @app.get("/metrics")
    def metrics():
        psi = population_stability_index(
            model.metadata["label_distribution"], stats["labels"]
        )
        status = "stable" if psi < 0.1 else "moderate_shift" if psi < 0.25 else "retrain"
        return jsonify(
            requests=stats["requests"],
            predicted_label_counts=dict(stats["labels"]),
            drift_psi=psi,
            drift_status=status,
        )

    @app.get("/model")
    def model_info():
        return jsonify(model.metadata)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
