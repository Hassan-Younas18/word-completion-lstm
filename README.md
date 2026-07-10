# Question 2 — Word Completion using LSTM

A word-level LSTM trained on Shakespeare's plays that predicts the next word
in a sequence, with a real-time Streamlit interface that suggests words as
you type.

## Project structure

| File | Purpose |
|---|---|
| `data/shakespeare.txt` | Shakespeare plays corpus (~1.1 MB, ~200k words) |
| `train.py` | Preprocessing + LSTM training; saves model, vocab and plots |
| `experiments.py` | Hyperparameter exploration (4 configs) with comparison plots |
| `app.py` | Streamlit UI: live next-word suggestions + sentence completion |
| `model/` | Saved model (`.keras`), vocabulary and training histories |
| `plots/` | Loss/accuracy curves and hyperparameter comparison figures |
| `report/` | IEEE-format LaTeX report (compile on Overleaf) |

## Setup

A virtual environment already exists at `C:\Users\Hassan Younas\venv-genai`
with everything installed. To recreate it elsewhere:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

> Note: keep the venv at a short path. The Microsoft Store Python's
> site-packages is nested so deeply that TensorFlow's install fails with
> the Windows 260-character path limit.

## Run

Using the existing venv (from this folder):

```
"C:\Users\Hassan Younas\venv-genai\Scripts\python.exe" train.py
"C:\Users\Hassan Younas\venv-genai\Scripts\python.exe" experiments.py
"C:\Users\Hassan Younas\venv-genai\Scripts\python.exe" generate_examples.py
"C:\Users\Hassan Younas\venv-genai\Scripts\python.exe" -m streamlit run app.py
```

## Notes

- The assignment's Kaggle dataset (kingburrito666/shakespeare-plays) requires
  Kaggle credentials; this project uses the identical public Shakespeare
  plays text mirror instead.
- The model predicts over an 8,000-word vocabulary; top-1 and top-5 accuracy
  are both tracked since the UI shows 5 suggestions.
