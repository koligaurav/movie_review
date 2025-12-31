# IMDB Sentiment Streamlit App

This repository contains a Streamlit web app that loads a pre-trained SimpleRNN model (`simple_rnn_imdb.h5`) and predicts the sentiment of IMDB movie reviews.

Files added/updated:
- `main.py` — Streamlit app (loads model, preprocesses input, predicts)
- `requirements.txt` — Python dependencies
- `Procfile` — for Heroku-style deployment

Quick start (local):

1. Create and activate a virtual environment (optional but recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
streamlit run main.py
```

Open the URL shown by Streamlit (usually http://localhost:8501).

Deployment options:

- Streamlit Community Cloud:
  - Push this repo to GitHub, then create a new app on Streamlit Cloud and point it to the GitHub repo and branch.
  - Set the `main.py` entrypoint.
  - Note: TensorFlow is large; Streamlit Cloud may have build-time limits. If the deployment fails due to limits, consider serving the model via a lightweight REST API (e.g., FastAPI) on a server with GPUs or using a smaller model.

- Heroku (not recommended for large TensorFlow models due to slug size limits):
  - Ensure you have a `Procfile` (added) and `requirements.txt`.
  - Create a Heroku app and push the repo. You may need to use an alternative approach (Docker image) if slug size is an issue.

Notes:
- The app expects `simple_rnn_imdb.h5` in the project root (same folder as `main.py`).
- The app uses Keras IMDB `word_index` to map words to integer tokens. Ensure the model was trained with the same preprocessing (num_words=10000).

If you want, I can:
- Add a lightweight FastAPI wrapper to serve predictions (useful for large models).
- Create a GitHub Actions workflow to auto-deploy to Streamlit Cloud or build a Docker image for deployment.
