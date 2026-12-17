"""Train and register the model artifact: python train.py"""
from pathlib import Path

from app.model import save, train
from data.tickets import LABELS, TEXTS

if __name__ == "__main__":
    model = train(TEXTS, LABELS)
    save(model, Path(__file__).parent / "artifacts")
    print(
        f"version={model.metadata['version']} "
        f"held_out_accuracy={model.metadata['held_out_accuracy']} "
        f"examples={model.metadata['training_examples']}"
    )
