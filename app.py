"""Streamlit Cloud entry point for the Verity application."""
from pathlib import Path
import runpy
import sys

APP_DIR = Path(__file__).resolve().parent / "new project"
if not APP_DIR.is_dir():
    raise RuntimeError(f"Application folder was not found: {APP_DIR}")

# Make the project's src package importable when Streamlit starts from the repo root.
sys.path.insert(0, str(APP_DIR))
runpy.run_path(str(APP_DIR / "app.py"), run_name="__main__")
