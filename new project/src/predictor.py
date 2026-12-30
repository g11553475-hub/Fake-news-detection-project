from pathlib import Path
import joblib
from src.preprocessing import clean_text

def load_model(path):
    path = Path(path)
    if not path.exists():
        return None
    return joblib.load(path)

def predict_news(model, text):
    cleaned = clean_text(text)
    pipeline = model["pipeline"]
    prediction = int(pipeline.predict([cleaned])[0])
    label = "REAL" if prediction == 1 else "FAKE"
    score = 0.5
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([cleaned])[0]
        score = float(max(probs))
    elif hasattr(pipeline, "decision_function"):
        import numpy as np
        raw = float(pipeline.decision_function([cleaned])[0])
        score = float(1 / (1 + np.exp(-abs(raw))))
    details = f"Classifier: {model.get('classifier_name', 'Unknown')} | Training rows: {model.get('training_rows', 'Unknown')}"
    return label, score, details
