from pathlib import Path
import joblib
from src.preprocessing import clean_text

def load_model(path):
    """Load the trained scikit-learn bundle; return None when it is not installed yet."""
    path = Path(path)
    if not path.is_file():
        return None
    return joblib.load(path)

def predict_news(model, text):
    """Return predicted label, model score and model metadata."""
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("The submitted text contains no usable words.")
    pipeline = model["pipeline"]
    prediction = int(pipeline.predict([cleaned])[0])
    label = "REAL" if prediction == 1 else "FAKE"

    # The training pipeline uses calibrated classifiers where probability output is available.
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba([cleaned])[0]
        score = float(probabilities[prediction])
    else:
        # Fallback score is a normalized margin, not a calibrated probability.
        import numpy as np
        decision = float(pipeline.decision_function([cleaned])[0])
        score = float(1.0 / (1.0 + np.exp(-min(abs(decision), 30.0))))

    details = (
        f"Classifier: {model.get('classifier_name', 'Unknown')} · "
        f"Training rows: {model.get('training_rows', 'Unknown')}"
    )
    return label, score, details
