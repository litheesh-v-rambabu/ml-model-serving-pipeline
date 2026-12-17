from collections import Counter

from app.main import create_app
from app.model import population_stability_index, predict, train
from data.tickets import LABELS, TEXTS

client = create_app().test_client()


def test_training_accuracy_and_metadata():
    model = train(TEXTS, LABELS)
    assert model.metadata["held_out_accuracy"] >= 0.85
    assert model.metadata["training_examples"] == len(TEXTS)
    assert set(model.metadata["labels"]) == {
        "billing", "technical", "account", "feature_request"
    }


def test_predict_billing_ticket():
    model = train(TEXTS, LABELS)
    result = predict(model, "I was charged twice and want a refund on my invoice")
    assert result["label"] == "billing"
    assert result["confidence"] > 0.4


def test_health_and_predict_endpoints():
    health = client.get("/health").get_json()
    assert health["status"] == "ok"
    body = client.post(
        "/predict", json={"text": "The app crashes with a server error"}
    ).get_json()
    assert body["label"] == "technical"
    assert "model_version" in body


def test_predict_requires_text():
    assert client.post("/predict", json={}).status_code == 422


def test_metrics_reports_drift():
    client.post("/predict", json={"text": "Please refund my invoice payment"})
    body = client.get("/metrics").get_json()
    assert body["requests"] >= 1
    assert body["drift_status"] in {"stable", "moderate_shift", "retrain"}


def test_psi_detects_shift():
    expected = {"a": 0.5, "b": 0.5}
    assert population_stability_index(expected, Counter({"a": 50, "b": 50})) < 0.1
    assert population_stability_index(expected, Counter({"a": 99, "b": 1})) > 0.25
