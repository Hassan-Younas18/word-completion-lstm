"""
Question 2: Generates example sentence completions from the trained model
for the report. For each seed phrase it prints the top-5 next-word
suggestions and a full completion at two different temperatures.

Usage:
    python generate_examples.py
"""

import json
import os
import re

import numpy as np
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

SEEDS = [
    "to be or not to",
    "the king shall",
    "my lord i have",
    "what say you to",
    "love is a",
]


def encode(text, word2idx, seq_len):
    """Tokenizes a phrase the same way as training, maps to ids with <unk>
    fallback and left-pads to the model's fixed input length."""
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())
    ids = [word2idx.get(t, 1) for t in tokens][-seq_len:]
    return np.array([[0] * (seq_len - len(ids)) + ids], dtype=np.int32)


def top_k(model, text, word2idx, idx2word, seq_len, k=5):
    """Returns the k most probable next words and their probabilities for
    the given partial sentence, excluding the <pad>/<unk> tokens."""
    probs = model.predict(encode(text, word2idx, seq_len), verbose=0)[0]
    probs[0] = probs[1] = 0.0
    top = np.argsort(probs)[::-1][:k]
    return [(idx2word[i], float(probs[i])) for i in top]


def complete(model, text, word2idx, idx2word, seq_len, n_words, temperature, rng):
    """Extends the phrase by n_words via iterative temperature sampling and
    returns the completed sentence."""
    sentence = text
    for _ in range(n_words):
        probs = model.predict(encode(sentence, word2idx, seq_len), verbose=0)[0]
        probs[0] = probs[1] = 0.0
        logits = np.log(probs + 1e-9) / temperature
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        sentence += " " + idx2word[rng.choice(len(probs), p=probs)]
    return sentence


def main():
    """Loads the saved model and vocabulary, then prints suggestions and
    completions for every seed phrase; also writes them to
    model/examples.txt for inclusion in the report."""
    model = keras.models.load_model(os.path.join(MODEL_DIR, "lstm_word_model.keras"))
    with open(os.path.join(MODEL_DIR, "vocab.json"), "r", encoding="utf-8") as f:
        vocab = json.load(f)
    idx2word = vocab["idx2word"]
    word2idx = {w: i for i, w in enumerate(idx2word)}
    seq_len = vocab["seq_len"]
    rng = np.random.default_rng(42)

    lines = []
    for seed in SEEDS:
        sugg = top_k(model, seed, word2idx, idx2word, seq_len)
        lines.append(f'Seed: "{seed}"')
        lines.append("  top-5: " + ", ".join(f"{w} ({p:.1%})" for w, p in sugg))
        for temp in (0.7, 1.2):
            out = complete(model, seed, word2idx, idx2word, seq_len, 12, temp, rng)
            lines.append(f'  completion (T={temp}): "{out}"')
        lines.append("")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(MODEL_DIR, "examples.txt"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
