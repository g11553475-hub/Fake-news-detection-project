import streamlit as st
import pandas as pd
from pathlib import Path
from src.database import init_db, save_prediction, get_history, clear_history
from src.predictor import load_model, predict_news

st.set_page_config(page_title="NewsLens | Fake News Detection", page_icon="📰", layout="wide")
ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "news_model.joblib"

st.markdown("""
<style>
.main {background:#f5f7fb;}
.block-container {padding-top:2rem; max-width:1200px;}
.hero {padding:26px 30px; border-radius:18px; color:white;
background:linear-gradient(120deg,#101b3d,#244d83);}
.hero h1 {font-size:2.2rem; margin:0;}
.hero p {color:#dbeafe; margin-bottom:0;}
.result {padding:18px 20px;border-radius:14px;background:#eef4ff;border:1px solid #cbdaf5;}
.smallmuted {color:#64748b;font-size:.9rem;}
</style>
""", unsafe_allow_html=True)

init_db()
st.markdown('<div class="hero"><h1>📰 NewsLens</h1><p>Machine-learning powered news text classification</p></div>', unsafe_allow_html=True)
st.write("")
page = st.sidebar.radio("Navigation", ["Analyze News", "Prediction History", "About Project"])
st.sidebar.caption("BCA Final-Year Project • Python + NLP + ML")
model = load_model(MODEL_PATH)

if page == "Analyze News":
    st.subheader("Analyze a news article")
    st.write("Paste a headline or article below. The trained model will classify its language patterns.")
    text = st.text_area("News text", height=220, placeholder="Paste the headline or full news article here...")
    col1, col2 = st.columns([1, 4])
    with col1:
        analyze = st.button("Analyze news", type="primary", use_container_width=True)
    with col2:
        st.caption("For better results, provide a complete article rather than a very short headline.")
    if analyze:
        if len(text.strip()) < 30:
            st.warning("Please enter at least 30 characters for a more meaningful prediction.")
        elif model is None:
            st.error("The trained model was not found. First complete the dataset setup and run: python train.py")
        else:
            label, score, details = predict_news(model, text)
            save_prediction(text, label, score)
            st.divider()
            st.subheader("Classification result")
            if label == "REAL":
                st.success("Model prediction: REAL")
            else:
                st.error("Model prediction: FAKE")
            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted class", label)
            c2.metric("Model score", f"{score:.1%}")
            c3.metric("Words analyzed", len(text.split()))
            st.info("This score is a model confidence/probability estimate, not the probability that the article is factually true.")
            st.markdown("**Important:** This is an automated text-pattern classification, not independent fact verification. Check the original source and corroborating evidence before sharing news.")
            if details:
                with st.expander("Model details"):
                    st.write(details)

elif page == "Prediction History":
    st.subheader("Prediction history")
    history = get_history()
    if history.empty:
        st.info("No predictions have been saved yet.")
    else:
        st.dataframe(history, use_container_width=True, hide_index=True)
        csv = history.to_csv(index=False).encode("utf-8")
        st.download_button("Download history as CSV", csv, "prediction_history.csv", "text/csv")
        if st.button("Clear prediction history"):
            clear_history()
            st.rerun()

else:
    st.subheader("About NewsLens")
    st.markdown("""
**Project:** AI-Based Fake News Detection and Classification System Using NLP and Machine Learning.

**Objectives**
- Preprocess news text using NLP techniques.
- Convert text into numerical TF-IDF features.
- Train and compare machine-learning classifiers.
- Predict whether supplied text resembles the REAL or FAKE training examples.
- Store prediction history in a local SQLite database.

**Limitations**
- The system learns patterns from its training dataset and can inherit dataset bias.
- New topics, satire, paraphrasing and short headlines may be misclassified.
- The output is not a fact-check and must not be treated as proof.
""")
    st.caption("Developed as an academic demonstration project. No paid APIs or external AI services are used.")
