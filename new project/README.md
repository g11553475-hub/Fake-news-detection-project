# NewsLens – Fake News Detection System

**BCA 3rd-Year Final-Year Project**  
**Title:** AI-Based Fake News Detection and Classification System Using Natural Language Processing and Machine Learning

## 1. Abstract
NewsLens is a Python-based academic web application that applies Natural Language Processing (NLP) and supervised machine learning to classify supplied news text as REAL-like or FAKE-like based on patterns learned from a labelled dataset. It includes text preprocessing, TF-IDF feature extraction, model comparison, prediction history and a Streamlit interface. It does not use paid APIs or cloud AI services.

## 2. Features
- News headline/article text input
- NLP text cleaning
- TF-IDF feature extraction
- Logistic Regression, Multinomial Naive Bayes and Linear SVM comparison
- Evaluation using accuracy, precision, recall, F1-score and confusion matrix
- Best-model saving with Joblib
- SQLite prediction history
- CSV export of history
- Local, API-free operation

## 3. Project structure
```text
fake_news_detection_bca/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── predictor.py
│   └── database.py
├── data/
│   └── README_DATASET.md
├── models/
├── tests/
│   └── test_preprocessing.py
└── docs/
    ├── project_report_outline.md
    └── viva_questions.md
```

## 4. Installation (Windows PowerShell)
```powershell
cd path\to\fake_news_detection_bca
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again.

## 5. Dataset setup
Place the ISOT dataset files `True.csv` and `Fake.csv` in `data/`, or create `data/news.csv` with `text,label` columns. See `data/README_DATASET.md`. Do not use a tiny demonstration dataset for final evaluation.

## 6. Train and run
```powershell
python train.py
streamlit run app.py
```
Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## 7. Testing
```powershell
pytest -q
```
Check `data/model_comparison.csv` after training. Report the actual measured metrics; never invent accuracy values.

## 8. Database
SQLite database is created automatically at `data/predictions.db`. It stores timestamp, submitted text, predicted class and model score. Do not submit sensitive or private text.

## 9. Limitations and ethical use
This model learns correlations in its training data. Dataset bias, political or topic imbalance, source leakage, duplicates and distribution shift can cause misleading results. A REAL prediction is not proof of truth; a FAKE prediction is not proof of deception. The score is not a calibrated probability of factual correctness. Use the system as an educational text classifier, not as a publication moderation or fact-checking authority.

## 10. Future enhancements
- Add source metadata and retrieval-based evidence checking
- Add multilingual support after collecting appropriate labelled data
- Add temporal and source-based validation
- Add calibration and explainability
- Deploy with access control and privacy safeguards
