import streamlit as st
import pandas as pd
from pathlib import Path
from src.database import init_db, save_prediction, get_history, clear_history
from src.predictor import load_model, predict_news

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "news_model.joblib"

st.set_page_config(
    page_title="Verity | News Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Verity visual identity: midnight ink, electric teal and warm coral.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --ink:#101827; --muted:#728096; --teal:#12B8A6; --coral:#F27C68; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:linear-gradient(145deg,#f4f7fb 0%,#edf3f6 55%,#f7f4f1 100%); color:var(--ink); }
.block-container { max-width:1220px; padding-top:1.7rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:#101827; border-right:1px solid #243246; }
[data-testid="stSidebar"] * { color:#eaf1f8 !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#a9b7c9 !important; }
.brand { display:flex; align-items:center; gap:12px; padding:8px 0 22px; }
.brand-mark { width:42px;height:42px;border-radius:14px;background:linear-gradient(135deg,#12B8A6,#4DD4C4);display:flex;align-items:center;justify-content:center;color:#10212b;font-size:23px;font-weight:800;box-shadow:0 8px 22px #12b8a633; }
.brand-name { font-family:'Space Grotesk';font-size:23px;font-weight:700;letter-spacing:-.8px;color:#fff; }
.brand-sub { font-size:10px;letter-spacing:2px;text-transform:uppercase;color:#8fa2b9; }
.hero { background:linear-gradient(112deg,#101827 0%,#1b3450 65%,#155b62 100%); border-radius:25px; padding:30px 34px; color:white; position:relative; overflow:hidden; box-shadow:0 18px 42px #17324b20; }
.hero:after { content:'V';position:absolute;right:42px;top:-65px;font-family:'Space Grotesk';font-size:240px;font-weight:700;color:#ffffff08; }
.hero-kicker { color:#6ce1d2;font-size:11px;font-weight:800;letter-spacing:2.5px;text-transform:uppercase; }
.hero h1 { font-family:'Space Grotesk';font-size:clamp(32px,4vw,48px);line-height:1.05;letter-spacing:-1.8px;margin:12px 0 10px;color:#fff; }
.hero p { color:#c4d1df;font-size:15px;max-width:620px;margin:0; }
.hero-pill { display:inline-block;margin-top:22px;border:1px solid #ffffff2b;background:#ffffff12;border-radius:30px;padding:7px 12px;color:#d9f9f5;font-size:11px;letter-spacing:.5px; }
.section-title { font-family:'Space Grotesk';font-size:22px;font-weight:700;color:#142238;letter-spacing:-.5px; }
.info-card { background:#fff;border:1px solid #e3eaf0;border-radius:18px;padding:18px 20px;box-shadow:0 8px 24px #19324a08; }
.info-label { color:#78869a;font-size:11px;letter-spacing:1.4px;text-transform:uppercase;font-weight:700; }
.info-value { font-family:'Space Grotesk';font-size:25px;font-weight:700;color:#142238;margin-top:6px; }
.info-note { color:#8b98a8;font-size:12px;margin-top:2px; }
div.stButton > button[kind="primary"] { background:linear-gradient(110deg,#0e9f91,#12b8a6);border:0;border-radius:12px;color:white;font-weight:700;padding:.68rem 1.25rem;box-shadow:0 7px 18px #12b8a633; }
div.stButton > button { border-radius:11px;border:1px solid #d9e2ea;font-weight:600; }
textarea { border-radius:15px !important; }
[data-testid="stMetric"] { background:white;border:1px solid #e3eaf0;padding:15px 17px;border-radius:15px; }
.result-real { border-left:5px solid #12a88f;background:#eaf8f4;border-radius:14px;padding:18px 20px;color:#145d50; }
.result-fake { border-left:5px solid #e87965;background:#fff0ed;border-radius:14px;padding:18px 20px;color:#873b30; }
.note { color:#7c8999;font-size:12px;line-height:1.55; }
hr { border-color:#e3eaf0; }
</style>
""", unsafe_allow_html=True)

init_db()
model = load_model(MODEL_PATH)

with st.sidebar:
    st.markdown("""
    <div class="brand">
      <div class="brand-mark">V</div>
      <div><div class="brand-name">verity</div><div class="brand-sub">news intelligence</div></div>
    </div>
    """, unsafe_allow_html=True)
    page = st.radio("WORKSPACE", ["Overview", "Analyze a story", "Analysis history", "About Verity"], label_visibility="visible")
    page = st.session_state.pop("nav_override", page)
    st.markdown("---")
    if model:
        st.success("ML model is ready")
        st.caption("Local inference • No paid API")
    else:
        st.warning("Model not trained yet")
        st.caption("Train and add the model artifact to enable predictions.")
    st.markdown("---")
    st.caption("BCA FINAL-YEAR PROJECT")
    st.caption("Python · NLP · Machine Learning")

if page == "Overview":
    st.markdown("""
    <div class="hero">
      <div class="hero-kicker">Understand the signal behind the story</div>
      <h1>News deserves<br> a closer look.</h1>
      <p>Verity uses natural language processing and machine learning to examine news text patterns and produce an educational REAL-like / FAKE-like classification.</p>
      <span class="hero-pill">● PRIVATE LOCAL MODEL &nbsp; · &nbsp; NO PAID AI SERVICES</span>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    h = get_history()
    total = len(h)
    real_count = int((h["predicted_label"] == "REAL").sum()) if total else 0
    fake_count = int((h["predicted_label"] == "FAKE").sum()) if total else 0
    a,b,c = st.columns(3)
    for col, label, value, note in [
        (a,"STORIES ANALYZED",total,"Saved in this browser session's app database"),
        (b,"REAL-LIKE OUTPUTS",real_count,"Model classification"),
        (c,"FAKE-LIKE OUTPUTS",fake_count,"Model classification"),
    ]:
        with col:
            st.markdown(f'<div class="info-card"><div class="info-label">{label}</div><div class="info-value">{value}</div><div class="info-note">{note}</div></div>', unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="section-title">Your analysis workspace</div>', unsafe_allow_html=True)
    x,y = st.columns(2)
    with x:
        st.markdown('<div class="info-card"><div class="info-label">01 / DETECT</div><h3>Analyze a news story</h3><p>Paste a headline or article and inspect the model classification.</p></div>', unsafe_allow_html=True)
        if st.button("Open news analyzer", type="primary"):
            st.session_state["nav_override"] = "Analyze a story"
            st.rerun()
    with y:
        st.markdown('<div class="info-card"><div class="info-label">02 / REVIEW</div><h3>Explore analysis history</h3><p>Review previous predictions and export your activity as a CSV file.</p></div>', unsafe_allow_html=True)
        if st.button("View analysis history"):
            st.session_state["nav_override"] = "Analysis history"
            st.rerun()
    st.info("Verity is a text-pattern classifier, not an independent fact-checking service. Always verify important claims with reliable sources.")

elif page == "Analyze a story":
    st.markdown('<div class="section-title">Analyze a news story</div>', unsafe_allow_html=True)
    st.caption("Paste the headline or article text. Longer, context-rich articles generally provide more useful input than short headlines.")
    text = st.text_area("ARTICLE TEXT", height=250, placeholder="Paste a news headline or article here…", label_visibility="visible")
    left, right = st.columns([1,3])
    with left:
        analyze = st.button("◈  Analyze story", type="primary", use_container_width=True)
    with right:
        st.markdown('<p class="note">Your text is processed by the locally loaded machine-learning pipeline. No paid AI API is called.</p>', unsafe_allow_html=True)
    if analyze:
        if len(text.strip()) < 30:
            st.warning("Please enter at least 30 characters.")
        elif model is None:
            st.error("The interface is running, but the trained model file is missing. Train the model with the labelled dataset, then add models/news_model.joblib to this repository and redeploy.")
        else:
            label, score, details = predict_news(model, text)
            save_prediction(text, label, score)
            st.write("")
            if label == "REAL":
                st.markdown(f'<div class="result-real"><div class="info-label">MODEL CLASSIFICATION</div><h2 style="margin:5px 0;color:#145d50">REAL-like pattern detected</h2><p style="margin:0">The text resembles examples labelled REAL in the training dataset.</p></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="result-fake"><div class="info-label">MODEL CLASSIFICATION</div><h2 style="margin:5px 0;color:#873b30">FAKE-like pattern detected</h2><p style="margin:0">The text resembles examples labelled FAKE in the training dataset.</p></div>', unsafe_allow_html=True)
            st.write("")
            p,q,r = st.columns(3)
            p.metric("Model score", f"{score:.1%}")
            q.metric("Words analyzed", len(text.split()))
            r.metric("Characters", len(text))
            st.progress(min(max(score,0.0),1.0))
            st.caption(details)
            st.warning("This score is not the probability that the story is factually true. The model can be wrong, biased or outdated. Verify claims using independent, reliable sources.")

elif page == "Analysis history":
    st.markdown('<div class="section-title">Analysis history</div>', unsafe_allow_html=True)
    st.caption("Previous classifications saved in the app's SQLite database.")
    history = get_history()
    if history.empty:
        st.info("No stories have been analyzed yet. Your results will appear here.")
    else:
        st.dataframe(history, use_container_width=True, hide_index=True)
        st.download_button("↓  Download CSV report", history.to_csv(index=False).encode("utf-8"), "verity_analysis_history.csv", "text/csv")
        if st.button("Clear all history"):
            clear_history()
            st.rerun()

else:
    st.markdown('<div class="section-title">About Verity</div>', unsafe_allow_html=True)
    st.markdown("""
    **Verity** is an academic demonstration of supervised text classification using Natural Language Processing and Machine Learning.

    **Processing pipeline**
    1. Text normalization and cleaning
    2. TF-IDF feature extraction
    3. Supervised classification using Logistic Regression, Multinomial Naive Bayes or Linear SVM
    4. Result display and SQLite history storage

    **Technology stack:** Python, Streamlit, Pandas, Scikit-learn, Joblib and SQLite.

    **Responsible-use note:** Training datasets contain historical examples and may encode topic, publisher or time-period bias. The model detects learned textual patterns; it does not verify the evidence behind a claim or establish the truth of an article.
    """)
    st.markdown("---")
    st.caption("NewsLens / Verity · BCA 3rd-Year Final-Year Project · No paid APIs")
