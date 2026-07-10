"""
Question 2: Real-time word completion UI.
Streamlit app that loads the trained word-level LSTM and, as the user
types a partial sentence, dynamically shows the top next-word suggestions.
Clicking a suggestion appends it to the sentence. A sidebar exposes
decoding settings (number of suggestions, sampling temperature) and a
"complete my sentence" button generates several words automatically.

Usage:
    streamlit run app.py
"""

import json
import os
import re

import numpy as np
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")


@st.cache_resource
def load_artifacts():
    """Loads the trained Keras model and the saved vocabulary exactly once
    per server session (cached by Streamlit) and returns the model, the
    word->id dict, the id->word list and the sequence length used in
    training."""
    from tensorflow import keras

    model = keras.models.load_model(os.path.join(MODEL_DIR, "lstm_word_model.keras"))
    with open(os.path.join(MODEL_DIR, "vocab.json"), "r", encoding="utf-8") as f:
        vocab = json.load(f)
    idx2word = vocab["idx2word"]
    word2idx = {w: i for i, w in enumerate(idx2word)}
    return model, word2idx, idx2word, vocab["seq_len"]


def encode(text, word2idx, seq_len):
    """Tokenizes the user's partial sentence the same way the training
    corpus was tokenized, maps words to ids (unknown words become <unk>),
    and left-pads or truncates to the model's fixed input length."""
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())
    ids = [word2idx.get(t, 1) for t in tokens][-seq_len:]
    padded = [0] * (seq_len - len(ids)) + ids
    return np.array([padded], dtype=np.int32)


def predict_next_words(model, text, word2idx, idx2word, seq_len, k, temperature):
    """Runs the model on the encoded sentence and returns the k most likely
    next words with their probabilities. Temperature rescales the logits:
    values below 1 sharpen the distribution (safer suggestions), values
    above 1 flatten it (more diverse suggestions). The <pad> and <unk>
    tokens are never suggested."""
    x = encode(text, word2idx, seq_len)
    probs = model.predict(x, verbose=0)[0]
    probs[0] = probs[1] = 0.0
    if temperature != 1.0:
        logits = np.log(probs + 1e-9) / temperature
        probs = np.exp(logits - logits.max())
    probs = probs / probs.sum()
    top = np.argsort(probs)[::-1][:k]
    return [(idx2word[i], float(probs[i])) for i in top]


def generate_completion(model, text, word2idx, idx2word, seq_len, n_words, temperature):
    """Extends the sentence by n_words using iterative sampling: at each
    step the next word is drawn from the temperature-scaled predicted
    distribution and appended, so the model completes the sentence in the
    style it learned from Shakespeare."""
    sentence = text
    rng = np.random.default_rng()
    for _ in range(n_words):
        x = encode(sentence, word2idx, seq_len)
        probs = model.predict(x, verbose=0)[0]
        probs[0] = probs[1] = 0.0
        logits = np.log(probs + 1e-9) / temperature
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        idx = rng.choice(len(probs), p=probs)
        sentence = sentence.rstrip() + " " + idx2word[idx]
    return sentence


st.set_page_config(page_title="Shakespeare Word Completion", page_icon="🪶")
st.title("🪶 Word Completion using LSTM")
st.caption("Word-level LSTM trained on Shakespeare's plays — suggestions update as you type.")

model, word2idx, idx2word, seq_len = load_artifacts()

with st.sidebar:
    st.header("Settings")
    k = st.slider("Number of suggestions", 1, 10, 5)
    temperature = st.slider("Temperature", 0.2, 2.0, 1.0, 0.1)
    n_gen = st.slider("Words to auto-complete", 1, 30, 10)

if "sentence" not in st.session_state:
    st.session_state.sentence = ""


def append_word(word):
    """Callback for the suggestion buttons: appends the chosen word to the
    sentence stored in session state so the text box updates and fresh
    suggestions are computed on the rerun."""
    st.session_state.sentence = st.session_state.sentence.rstrip() + " " + word


st.text_area("Type a partial sentence:", key="sentence", height=100)

text = st.session_state.sentence
if text.strip():
    suggestions = predict_next_words(
        model, text, word2idx, idx2word, seq_len, k, temperature
    )
    st.subheader("Next-word suggestions")
    cols = st.columns(len(suggestions))
    for col, (word, p) in zip(cols, suggestions):
        col.button(f"{word}\n{p:.1%}", key=f"sugg_{word}", on_click=append_word, args=(word,))

    if st.button("✍️ Complete my sentence"):
        completed = generate_completion(
            model, text, word2idx, idx2word, seq_len, n_gen, temperature
        )
        st.success(completed)
else:
    st.info("Start typing above — e.g. “to be or not to” — and suggestions will appear.")
