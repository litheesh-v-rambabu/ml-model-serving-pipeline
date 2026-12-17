"""Support-ticket triage model: training, versioned registry, drift.

A scikit-learn TF-IDF + logistic-regression classifier is trained on
labelled tickets, evaluated on a held-out split, and saved with a
metadata record (version, metrics, training label distribution). The
serving layer loads exactly that artifact, so what is evaluated is
what is deployed. Drift is measured with Population Stability Index
(PSI) between the training label distribution and live predictions.
"""
import json
import math
import pickle
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

MODEL_VERSION = "1.0.0"


@dataclass
class TrainedModel:
    pipeline: Pipeline
    metadata: dict


def train(texts: list[str], labels: list[str]) -> TrainedModel:
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
            ("clf", LogisticRegression(max_iter=1000, C=4.0)),
        ]
    )
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    distribution = Counter(labels)
    metadata = {
        "version": MODEL_VERSION,
        "algorithm": "TF-IDF (1-2 grams) + LogisticRegression",
        "training_examples": len(texts),
        "labels": sorted(distribution),
        "label_distribution": {
            label: round(count / len(labels), 4)
            for label, count in sorted(distribution.items())
        },
        "held_out_accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
    }
    return TrainedModel(pipeline=pipeline, metadata=metadata)


def save(model: TrainedModel, directory: str | Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / "model.pkl", "wb") as fh:
        pickle.dump(model.pipeline, fh)
    (directory / "metadata.json").write_text(
        json.dumps(model.metadata, indent=2), encoding="utf-8"
    )
    return directory


def load(directory: str | Path) -> TrainedModel:
    directory = Path(directory)
    with open(directory / "model.pkl", "rb") as fh:
        pipeline = pickle.load(fh)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    return TrainedModel(pipeline=pipeline, metadata=metadata)


def predict(model: TrainedModel, text: str) -> dict:
    probabilities = model.pipeline.predict_proba([text])[0]
    classes = list(model.pipeline.classes_)
    best = int(probabilities.argmax())
    return {
        "label": classes[best],
        "confidence": round(float(probabilities[best]), 4),
        "probabilities": {
            label: round(float(p), 4) for label, p in zip(classes, probabilities)
        },
        "model_version": model.metadata["version"],
    }


def population_stability_index(expected: dict, actual_counts: Counter) -> float:
    """PSI < 0.1: stable. 0.1-0.25: moderate shift. > 0.25: retrain."""
    total = sum(actual_counts.values())
    if total == 0:
        return 0.0
    psi = 0.0
    for label, expected_share in expected.items():
        actual_share = max(actual_counts.get(label, 0) / total, 1e-4)
        expected_share = max(expected_share, 1e-4)
        psi += (actual_share - expected_share) * math.log(
            actual_share / expected_share
        )
    return round(psi, 4)
