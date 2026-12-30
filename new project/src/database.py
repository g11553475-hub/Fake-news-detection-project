import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "predictions.db"

def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)

def init_db():
    with _connect() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            article_text TEXT NOT NULL,
            predicted_label TEXT NOT NULL,
            model_score REAL NOT NULL
        )
        """)

def save_prediction(text, label, score):
    with _connect() as conn:
        conn.execute(
            "INSERT INTO predictions(article_text, predicted_label, model_score) VALUES (?, ?, ?)",
            (text, label, float(score))
        )

def get_history():
    with _connect() as conn:
        return pd.read_sql_query(
            "SELECT id, created_at, predicted_label, ROUND(model_score, 4) AS model_score, "
            "SUBSTR(article_text, 1, 140) AS article_preview FROM predictions ORDER BY id DESC",
            conn
        )

def clear_history():
    with _connect() as conn:
        conn.execute("DELETE FROM predictions")
