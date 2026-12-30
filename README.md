# Verity — Fake News Detection Web Application

A BCA final-year project using Python, Natural Language Processing and supervised Machine Learning. The app is a local-first Streamlit web application with a SQLite-backed history. No paid AI APIs are used.

## Repository layout
The application and backend modules are in **new project/**. The space in the folder name is supported; quote it in terminal commands.

## Run locally (Windows PowerShell)
```powershell
cd "new project"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place the ISOT dataset files `True.csv` and `Fake.csv` in `new project/data/`. Each file must have a `text` column. Alternatively create `news.csv` with `text,label` columns where label is REAL or FAKE.

Train and launch:
```powershell
python train.py
streamlit run app.py
```
Open the local address shown by Streamlit, normally http://localhost:8501.

## Deploy a public web app
The app is compatible with Streamlit Community Cloud:
1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Select repository `g11553475-hub/Fake-news-detection-project`, branch `main`.
3. Set the main app file to `app.py` (the repository-root launcher added for cloud deployment).
4. Deploy.

**Model requirement:** The repository does not include the trained `new project/models/news_model.joblib` artifact or the news dataset. The public interface can start without the model, but prediction remains disabled until you train the model locally and add `new project/models/news_model.joblib` to the repository. Do not upload private data. GitHub file upload has size limits; if the model is too large, use a suitable model-artifact hosting method and configure a verified download.

## Features
- Custom midnight-navy, electric-teal and coral interface
- News text input and ML classification
- TF-IDF + Logistic Regression, Multinomial Naive Bayes and calibrated Linear SVM comparison
- Evaluation report with accuracy, precision, recall, F1-score and confusion matrix
- SQLite prediction history and CSV export
- Local inference; no paid API

## Responsible use
The classifier detects patterns associated with labels in its training dataset. It does not independently verify claims or prove whether a story is true or false. Training-data bias and changes in news topics can affect performance. Always verify important claims using independent, reliable sources.
