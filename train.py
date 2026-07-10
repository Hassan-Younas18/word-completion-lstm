"""
Question 2: Word Completion using LSTM
Trains a word-level LSTM on Shakespeare's plays to predict the next word
in a sequence. Saves the trained model, the vocabulary and the training
history plots (loss and accuracy for train/validation).

Usage:
    python train.py                # full training run
    python train.py --epochs 5     # shorter run
"""

import argparse
import json
import os
import re

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "shakespeare.txt")
MODEL_DIR = os.path.join(BASE_DIR, "model")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")


def load_and_tokenize(path):
    """Reads the raw Shakespeare text file and converts it to a flat list of
    lowercase word tokens. Punctuation is stripped and only alphabetic words
    (including internal apostrophes such as 'tis) are kept, which keeps the
    vocabulary compact and focused on actual words."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().lower()
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", text)
    return tokens


def build_vocab(tokens, vocab_size):
    """Builds the word-to-index mapping from the token stream. The most
    frequent (vocab_size - 2) words receive ids starting at 2; id 0 is
    reserved for padding and id 1 for the out-of-vocabulary token <unk>.
    Returns the word->id dict and the id->word list."""
    from collections import Counter

    counts = Counter(tokens)
    most_common = [w for w, _ in counts.most_common(vocab_size - 2)]
    idx2word = ["<pad>", "<unk>"] + most_common
    word2idx = {w: i for i, w in enumerate(idx2word)}
    return word2idx, idx2word


def make_sequences(tokens, word2idx, seq_len):
    """Encodes the token stream as integer ids and slices it into
    fixed-length training samples using a sliding window: each sample is
    seq_len consecutive words as input (X) and the following word as the
    prediction target (y)."""
    ids = np.array([word2idx.get(t, 1) for t in tokens], dtype=np.int32)
    n = len(ids) - seq_len
    X = np.lib.stride_tricks.sliding_window_view(ids[:-1], seq_len)[:n]
    y = ids[seq_len:]
    return X, y


def build_model(vocab_size, seq_len, embed_dim, lstm_units, dropout, lr):
    """Constructs and compiles the word-level LSTM model:
    Embedding -> LSTM -> Dropout -> Dense softmax over the vocabulary.
    Uses sparse categorical cross-entropy so the targets can stay as
    integer ids, and also tracks top-5 accuracy which reflects how often
    the correct word appears among the 5 suggestions shown in the UI."""
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(seq_len,)),
            keras.layers.Embedding(vocab_size, embed_dim),
            keras.layers.LSTM(lstm_units),
            keras.layers.Dropout(dropout),
            keras.layers.Dense(vocab_size, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5_accuracy"),
        ],
    )
    return model


def plot_history(history, out_dir):
    """Saves two PNG figures comparing training and validation curves over
    the epochs: one for loss and one for accuracy (top-1 and top-5)."""
    os.makedirs(out_dir, exist_ok=True)
    h = history.history

    plt.figure(figsize=(7, 4.5))
    plt.plot(h["loss"], label="train loss")
    plt.plot(h["val_loss"], label="validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title("Training vs validation loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(h["accuracy"], label="train top-1")
    plt.plot(h["val_accuracy"], label="validation top-1")
    plt.plot(h["top5_accuracy"], label="train top-5", linestyle="--")
    plt.plot(h["val_top5_accuracy"], label="validation top-5", linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs validation accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "accuracy.png"), dpi=150)
    plt.close()


def main():
    """Runs the complete pipeline: tokenize the corpus, build the vocabulary,
    create sliding-window sequences, split into train/validation sets, train
    the LSTM with early stopping, then save the model, vocabulary, training
    history and the loss/accuracy plots."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--lstm-units", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    tokens = load_and_tokenize(DATA_PATH)
    print(f"Corpus: {len(tokens)} tokens, {len(set(tokens))} unique words")

    word2idx, idx2word = build_vocab(tokens, args.vocab_size)
    X, y = make_sequences(tokens, word2idx, args.seq_len)
    print(f"Sequences: {X.shape[0]} samples of length {args.seq_len}")

    split = int(0.9 * len(X))
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    model = build_model(
        len(idx2word), args.seq_len, args.embed_dim,
        args.lstm_units, args.dropout, args.lr,
    )
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
    ]
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(os.path.join(MODEL_DIR, "lstm_word_model.keras"))
    with open(os.path.join(MODEL_DIR, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({"idx2word": idx2word, "seq_len": args.seq_len}, f)
    with open(os.path.join(MODEL_DIR, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history.history, f)

    plot_history(history, PLOTS_DIR)
    print("Saved model, vocabulary and plots.")


if __name__ == "__main__":
    main()
