from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from src.preprocessing import clean_text

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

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
        real_text = real.get("text", pd.Series(dtype=str)).fillna("")
        fake_text = fake.get("text", pd.Series(dtype=str)).fillna("")
        return pd.concat([
            pd.DataFrame({"text": real_text, "label": "REAL"}),
            pd.DataFrame({"text": fake_text, "label": "FAKE"})
        ], ignore_index=True)
    raise FileNotFoundError(
        "Dataset not found. Put data/news.csv (text,label) or data/True.csv and data/Fake.csv in the data folder."
    )

def normalize_label(value):
    value = str(value).strip().upper()
    if value in {"REAL", "TRUE", "1", "GENUINE"}: return 1
    if value in {"FAKE", "FALSE", "0"}: return 0
    raise ValueError(f"Unknown label: {value}. Use REAL/FAKE or TRUE/FALSE.")

def main():
    df = load_dataset()
    df["text"] = df["text"].astype(str).map(clean_text)
    df["target"] = df["label"].map(normalize_label)
    df = df[df["text"].str.len() > 20].drop_duplicates(subset=["text"])
    if df["target"].nunique() != 2 or len(df) < 100:
        raise ValueError("Use a properly labelled dataset with at least 100 usable rows and both classes.")
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["target"], test_size=0.2, random_state=42, stratify=df["target"]
    )
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(class_weight="balanced")
    }
    rows, fitted = [], {}
    for name, clf in models.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", max_features=50000, ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)),
            ("classifier", clf)
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
        acc = accuracy_score(y_test, pred)
        rows.append({"Model": name, "Accuracy": acc, "Precision": precision, "Recall": recall, "F1-score": f1})
        fitted[name] = (pipe, f1)
        print(f"\n{name}\n{classification_report(y_test, pred, target_names=['FAKE','REAL'], zero_division=0)}")
        print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    report = pd.DataFrame(rows).sort_values("F1-score", ascending=False)
    print("\nMODEL COMPARISON\n", report.to_string(index=False))
    best_name = report.iloc[0]["Model"]
    best_pipe = fitted[best_name][0]
    joblib.dump({"pipeline": best_pipe, "classifier_name": best_name, "training_rows": len(X_train)}, MODEL_DIR / "news_model.joblib")
    report.to_csv(DATA_DIR / "model_comparison.csv", index=False)
    print(f"\nSaved best model: {best_name} -> models/news_model.joblib")

if __name__ == "__main__":
    main()
