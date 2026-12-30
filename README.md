# Verity — Fake News Detection Web Application

This repository contains the BCA final-year project in the **new project/** directory.

## Run locally
1. Install Python 3.11.
2. Open a terminal in `new project`.
3. Create and activate a virtual environment.
4. Run `pip install -r requirements.txt`.
5. Add the labelled ISOT dataset as `data/True.csv` and `data/Fake.csv`.
6. Run `python train.py` to create `models/news_model.joblib`.
7. Run `streamlit run app.py`.

## Deploy a public web app (free tier)
The interface is built with Streamlit and can be deployed on Streamlit Community Cloud:
1. Sign in at https://share.streamlit.io/ using GitHub.
2. Choose this repository and the `main` branch.
3. Set the app file path to `new project/app.py`.
4. Deploy.

**Important:** The app UI can deploy without the model artifact, but predictions require `new project/models/news_model.joblib`. Train the model locally using the labelled dataset, then add the generated artifact to the repository (or configure an approved artifact download) before expecting predictions in the hosted app. Do not commit private or sensitive data.

## What it does
- Presents a custom midnight-navy / teal / coral interface.
- Uses a locally trained TF-IDF + scikit-learn classifier.
- Stores predictions in SQLite and allows CSV export.
- Uses no paid API or hosted AI service.

The model predicts resemblance to training labels. It is not a fact-checking authority and must not be used as proof that an article is true or false.
