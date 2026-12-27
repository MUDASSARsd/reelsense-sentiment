# ReelSense — IMDB BiLSTM Sentiment Studio

Full-stack FastAPI + vanilla web UI for your Keras **Bidirectional LSTM** IMDB movie review sentiment classifier, preconfigured for **single-service deployment on Render's free tier**.

## Why it deploys fast on Render Free Tier

- **No heavy TensorFlow install required:** `tokenizer_loader.py` unpickles `tokenizer.pkl` safely in pure Python, and `model_engine.py` reads weights directly from `model.weights.h5` inside `sentiment_lstm_model.keras` to run the exact `Embedding → Bidirectional(LSTM) → Dense(sigmoid)` forward pass in **NumPy + `h5py`**.
- **Low RAM & fast cold starts:** Runs comfortably inside Render's 512 MB free-tier memory limit with sub-second startup.
- **Optional TensorFlow fallback:** If you ever need full Keras runtime (e.g., after changing the model architecture), uncomment `tensorflow-cpu` in `requirements.txt` and set `USE_TF=1` on Render.

---

## Project Structure

```text
.
├── app.py                     # FastAPI backend + static UI host
├── tokenizer_loader.py        # Pure-Python Keras Tokenizer loader & inspector
├── model_engine.py            # Pure-NumPy .keras BiLSTM engine (+ optional TF fallback)
├── tokenizer.pkl              # Your fitted IMDB tokenizer (present)
├── sentiment_lstm_model.keras # Export from Colab & place here (needed for predictions)
├── static/
│   ├── index.html             # Single-page UI (Analyze, Batch Studio, History)
│   ├── styles.css             # Dark/light cinema-editorial theme
│   └── app.js                 # Frontend controller
├── requirements.txt           # Lightweight runtime dependencies
├── render.yaml                # Render Blueprint config
├── Procfile                   # Fallback start command
└── .python-version            # Pins Python 3.11.11 for Render
```

---

## 1. Export the missing model file from Colab

`tokenizer.pkl` is already in this folder, and `sentiment_lstm_model.keras` still needs to be placed here for live predictions.

In your Colab notebook right after running the save cell:

```python
from google.colab import files
files.download("sentiment_lstm_model.keras")
```

Move the downloaded `sentiment_lstm_model.keras` into this project root folder (next to `app.py` and `tokenizer.pkl`).

> **Alternative:** Host `sentiment_lstm_model.keras` on a GitHub Release or Hugging Face repo and set the `MODEL_URL` environment variable on Render — the backend downloads it automatically on startup.

---

## 2. Run Locally

```bash
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Then open:
- **App UI:** http://localhost:8000
- **Interactive API Docs:** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/api/health

> Even before `sentiment_lstm_model.keras` is added, the app boots cleanly and **Token Inspection** works immediately using `tokenizer.pkl`. Once the `.keras` file is placed in the root folder, restart the server and predictions turn on automatically.

---

## 3. Security Warning Before Pushing to GitHub

Your `Untitled8.ipynb` currently contains a hardcoded Kaggle API token in cell 3 (`KGAT_...`).
- `.gitignore` excludes `Untitled8.ipynb` so `git add .` won't accidentally push it.
- You should still **revoke/rotate that Kaggle token** in your Kaggle account settings and strip it from the notebook if you ever plan to share it.

---

## 4. Deploy Live on Render

1. Create a new GitHub repository and push this project (with `sentiment_lstm_model.keras` and `tokenizer.pkl` included):
   ```bash
   git init
   git add .
   git commit -m "Initial ReelSense sentiment app"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
2. Go to [render.com](https://render.com) and sign in.
3. **Option A — Blueprint (Recommended):**
   - Click **New → Blueprint**, connect your GitHub repo, and Render reads `render.yaml` automatically.
   - Click **Apply**.
4. **Option B — Manual Web Service:**
   - Click **New → Web Service**, select your repo, and use:
     - **Runtime:** `Python 3`
     - **Build Command:** `pip install --upgrade pip && pip install -r requirements.txt`
     - **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT --workers 1`
     - **Health Check Path:** `/api/health`
     - **Environment Variable:** `PYTHON_VERSION` = `3.11.11`
5. Once live, open your `https://<service-name>.onrender.com` URL!

---

## Upgrading to Model v2 (Fixes Short Reviews & Negation)

The backend already supports **`mask_zero=True`**, **`SpatialDropout1D`**, dynamic vocabulary sizes, and optional **`model_metadata.json`** telemetry.

1. Open [train_bilstm_v2.ipynb](train_bilstm_v2.ipynb) in Google Colab (**Runtime → Change runtime type → T4 GPU**) and click **Run all**.
2. Replace `sentiment_lstm_model.keras` and `tokenizer.pkl` in this repo with the 3 downloaded files (and add `model_metadata.json`).
3. Commit and push to `main` — Render redeploys automatically and the UI updates its accuracy, vocab cap, and parameter count automatically.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | Service, tokenizer, and model load status |
| `GET` | `/api/model-info` | Architecture specs, training metrics, and sample reviews |
| `POST` | `/api/tokenize` | Tokenizes text with `tokenizer.pkl` (`{"text": "..."}`) |
| `POST` | `/api/predict` | Single-review sentiment prediction + token breakdown |
| `POST` | `/api/batch` | Batch prediction for up to 50 reviews (`{"reviews": ["..."]}`) |
