"""
Question 2: Hyperparameter exploration for the word-level LSTM.
Trains several model variants (different embedding sizes, LSTM units,
sequence lengths and learning rates) for a few epochs each on the same
data split, then saves a comparison table (JSON) and comparison plots
of the validation loss and accuracy curves.

Usage:
    python experiments.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import (
    DATA_PATH,
    PLOTS_DIR,
    build_model,
    build_vocab,
    load_and_tokenize,
    make_sequences,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIGS = [
    {"name": "baseline",      "seq_len": 8,  "embed_dim": 128, "lstm_units": 192, "lr": 1e-3},
    {"name": "small-model",   "seq_len": 8,  "embed_dim": 64,  "lstm_units": 64,  "lr": 1e-3},
    {"name": "long-context",  "seq_len": 16, "embed_dim": 128, "lstm_units": 192, "lr": 1e-3},
    {"name": "high-lr",       "seq_len": 8,  "embed_dim": 128, "lstm_units": 192, "lr": 5e-3},
]

EPOCHS = 5
VOCAB_SIZE = 8000
BATCH_SIZE = 256


def run_config(cfg, tokens, word2idx, vocab_size):
    """Trains one hyperparameter configuration for a fixed number of epochs
    on a 90/10 train/validation split and returns its Keras history dict.
    The sequences are rebuilt per configuration because seq_len differs
    between configurations."""
    X, y = make_sequences(tokens, word2idx, cfg["seq_len"])
    split = int(0.9 * len(X))
    model = build_model(
        vocab_size, cfg["seq_len"], cfg["embed_dim"],
        cfg["lstm_units"], 0.2, cfg["lr"],
    )
    history = model.fit(
        X[:split], y[:split],
        validation_data=(X[split:], y[split:]),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=2,
    )
    return history.history


def plot_comparison(results, out_dir):
    """Draws the validation loss and validation top-1 accuracy curves of all
    configurations on shared axes so the effect of each hyperparameter
    change is directly visible, and saves both figures as PNGs."""
    os.makedirs(out_dir, exist_ok=True)

    for metric, fname, ylabel in [
        ("val_loss", "hp_val_loss.png", "Validation loss"),
        ("val_accuracy", "hp_val_accuracy.png", "Validation top-1 accuracy"),
    ]:
        plt.figure(figsize=(7, 4.5))
        for name, hist in results.items():
            plt.plot(range(1, len(hist[metric]) + 1), hist[metric], marker="o", label=name)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(f"Hyperparameter comparison: {ylabel.lower()}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, fname), dpi=150)
        plt.close()


def main():
    """Loads the corpus once, then trains every configuration in CONFIGS,
    stores all histories in model/experiments.json and produces the
    comparison plots in the plots directory."""
    tokens = load_and_tokenize(DATA_PATH)
    word2idx, idx2word = build_vocab(tokens, VOCAB_SIZE)

    results = {}
    for cfg in CONFIGS:
        print(f"\n=== Training config: {cfg['name']} {cfg} ===")
        results[cfg["name"]] = run_config(cfg, tokens, word2idx, len(idx2word))

    os.makedirs(os.path.join(BASE_DIR, "model"), exist_ok=True)
    with open(os.path.join(BASE_DIR, "model", "experiments.json"), "w") as f:
        json.dump({"configs": CONFIGS, "results": results}, f)

    plot_comparison(results, PLOTS_DIR)

    print("\nFinal-epoch validation metrics:")
    for name, hist in results.items():
        print(
            f"  {name:12s} val_loss={hist['val_loss'][-1]:.3f} "
            f"val_acc={hist['val_accuracy'][-1]:.3f} "
            f"val_top5={hist['val_top5_accuracy'][-1]:.3f}"
        )


if __name__ == "__main__":
    main()
