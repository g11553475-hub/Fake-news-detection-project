from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from src.preprocessing import clean_text

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def load_dataset():
    combined = DATA_DIR / "news.csv"
    true_file, fake_file = DATA_DIR / "True.csv", DATA_DIR / "Fake.csv"
    if combined.exists():
        df = pd.read_csv(combined)
        if not {"text", "label"}.issubset(df.columns):
            raise ValueError("news.csv must contain columns named text and label.")
        return df[["text", "label"]].dropna()
    if true_file.exists() and fake_file.exists():
        real = pd.read_csv(true_file)
        fake = pd.read_csv(fake_file)
        if "text" not in real.columns or "text" not in fake.columns:
            raise ValueError("True.csv and Fake.csv must both contain a 'text' column.")
        return pd.concat([
            pd.DataFrame({"text": real["text"].fillna(""), "label": "REAL"}),
            pd.DataFrame({"text": fake["text"].fillna(""), "label": "FAKE"}),
        ], ignore_index=True)
    raise FileNotFoundError(
        "Dataset not found. Place data/True.csv and data/Fake.csv here, "
        "or provide data/news.csv with text,label columns."
    )

def normalize_label(value):
    value = str(value).strip().upper()
    if value in {"REAL", "TRUE", "1", "GENUINE"}:
        return 1
    if value in {"FAKE", "FALSE", "0"}:
        return 0
    raise ValueError(f"Unknown label: {value}. Use REAL/FAKE or TRUE/FALSE.")

def main():
    df = load_dataset()
    df["text"] = df["text"].astype(str).map(clean_text)
    df["target"] = df["label"].map(normalize_label)
    df = df[df["text"].str.len() > 20].drop_duplicates(subset=["text"]).reset_index(drop=True)
    if df["target"].nunique() != 2 or len(df) < 100:
        raise ValueError("Use a labelled dataset with at least 100 usable rows and both classes.")
    print("Dataset rows:", len(df))
    print("Class counts:", df["target"].value_counts().to_dict())

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["target"], test_size=0.2, random_state=42, stratify=df["target"]
    )
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Calibrated Linear SVM": CalibratedClassifierCV(
            estimator=LinearSVC(class_weight="balanced", random_state=42), cv=3
        ),
    }
    rows, fitted = [], {}
    for name, classifier in classifiers.items():
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                stop_words="english", max_features=50000, ngram_range=(1, 2),
                min_df=2, max_df=0.95, sublinear_tf=True
            )),
            ("classifier", classifier),
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predictions, average="weighted", zero_division=0
        )
        accuracy = accuracy_score(y_test, predictions)
        rows.append({
            "Model": name, "Accuracy": accuracy, "Precision": precision,
            "Recall": recall, "F1-score": f1
        })
        fitted[name] = pipeline
        print(f"\n{name}\n", classification_report(
            y_test, predictions, target_names=["FAKE", "REAL"], zero_division=0
        ))
        print("Confusion matrix (rows=actual, columns=predicted):\n",
              confusion_matrix(y_test, predictions, labels=[0, 1]))

    comparison = pd.DataFrame(rows).sort_values("F1-score", ascending=False)
    print("\nMODEL COMPARISON\n", comparison.to_string(index=False))
    best_name = str(comparison.iloc[0]["Model"])
    bundle = {
        "pipeline": fitted[best_name],
        "classifier_name": best_name,
        "training_rows": len(X_train),
        "test_rows": len(X_test),
        "label_mapping": {"0": "FAKE", "1": "REAL"},
    }
    joblib.dump(bundle, MODEL_DIR / "news_model.joblib")
    comparison.to_csv(DATA_DIR / "model_comparison.csv", index=False)
    print(f"\nSaved best model: {best_name} -> {MODEL_DIR / 'news_model.joblib'}")

if __name__ == "__main__":
    main()
