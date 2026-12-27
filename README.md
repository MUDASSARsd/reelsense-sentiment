# ReelSense

A movie review sentiment app built around a Bidirectional LSTM trained on the IMDB 50K dataset. You paste a review, get a Positive/Negative score, and see exactly which words made it into the model's 200-token window (and which ones got turned into `<OOV>`).

There is also a batch mode for scoring up to 50 reviews at once with CSV export.

## Why there's no TensorFlow in `requirements.txt`

The model was trained in Keras on Colab (`train_bilstm_v2.ipynb`), but installing full TensorFlow on Render's free tier (512 MB RAM) either runs out of memory on startup or takes forever to boot.

Instead, `model_engine.py` reads the trained weights straight out of `model.weights.h5` inside `sentiment_lstm_model.keras` and runs the forward pass in NumPy. `tokenizer_loader.py` does the same for `tokenizer.pkl` with a restricted unpickler. That keeps the whole service under ~70 MB of RAM and starts up in a second or two.

I also stripped the unused Adam optimizer state out of the saved `.keras` archive, which brought the model file down from 31.95 MB to 9.85 MB with identical predictions.

## Model details (v2)

Trained on the [IMDB 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) dataset (40K train + 8.3K short/negation clauses extracted from the training split, 10K untouched test split).

- Architecture: `Embedding(20000, 128, mask_zero=True)` → `SpatialDropout1D(0.2)` → `Bidirectional(LSTM(64, dropout=0.2))` → `Dropout(0.5)` → `Dense(1, sigmoid)`
- Parameters: 2,658,945
- Sequence length: 200 tokens (post-padded, post-truncated)
- Test accuracy: **87.77%** (`val_loss: 0.2909`, best epoch: 2 of 4 with early stopping)

### What changed from v1 to v2

| | v1 | v2 |
|---|---|---|
| Vocab cap | 5,000 | 20,000 |
| `mask_zero` on Embedding | `False` | `True` |
| HTML `<br />` cleanup | No | Yes |
| Val accuracy | 87.43% | 87.77% |
| Val loss | 0.3278 | 0.2909 |

### Known limitations

Short negated sentences are still hit-or-miss because this is a small BiLSTM trained from scratch with no pretrained embeddings. For example, `"not disappointed, actually loved it"` scores strongly positive (0.86), while `"movie is not bad"` still leans negative (0.32) and `"not worth my time at all"` flips positive (0.66). It works much better on normal-length reviews (15+ words) where there is enough context.

## Running locally

Requires Python 3.11+.

```bash
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

- Web UI: `http://localhost:8000`
- OpenAPI docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/api/health`

## API

- `GET /api/health` — load status for the tokenizer and model
- `GET /api/model-info` — architecture, metrics from `model_metadata.json`, and sample reviews
- `POST /api/tokenize` — returns the encoded token list without running inference (`{"text": "..."}`)
- `POST /api/predict` — sentiment prediction + token breakdown (`{"text": "..."}`)
- `POST /api/batch` — score up to 50 reviews in one call (`{"reviews": ["..."]}`)

## Project layout

```text
app.py                      FastAPI server and static file host
model_engine.py             NumPy BiLSTM loader/inference (optional TF fallback via USE_TF=1)
tokenizer_loader.py         Pure-Python Keras Tokenizer loader and inspector
sentiment_lstm_model.keras  Trained v2 weights (optimizer state stripped)
tokenizer.pkl               Fitted tokenizer (20K vocab cap)
model_metadata.json         Eval metrics shown in the UI
train_bilstm_v2.ipynb       Colab notebook used to train v2
static/                     HTML, CSS, and vanilla JS frontend
requirements.txt            Runtime dependencies
render.yaml                 Render deployment config
```

## Deploying on Render

This repo includes `render.yaml`, so you can deploy it directly as a Render Blueprint:

1. Open [render.com/deploy?repo=https://github.com/MUDASSARsd/reelsense-sentiment](https://render.com/deploy?repo=https://github.com/MUDASSARsd/reelsense-sentiment)
2. Give the Blueprint a name and click **Apply**

Free-tier services go to sleep after ~15 minutes of inactivity, so the first request after sitting idle takes around 30–60 seconds to wake back up.
