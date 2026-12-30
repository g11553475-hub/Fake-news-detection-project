import streamlit as st
from pathlib import Path
from src.database import init_db, save_prediction, get_history, clear_history
from src.predictor import load_model, predict_news

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "news_model.joblib"

st.set_page_config(
    page_title="Verity | News Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root{--ink:#26151a;--muted:#806b70;--red:#c6283d;--red-dark:#8f172c;--red-soft:#fff0f1}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:linear-gradient(145deg,#fff7f7 0%,#fbe9eb 52%,#fff1ed 100%);color:var(--ink)}
.block-container{max-width:1220px;padding-top:1.7rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#2a1119;border-right:2px solid #d63b50}
[data-testid="stSidebar"] *{color:#fff0f1!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#e6bfc5!important}
.brand{display:flex;align-items:center;gap:12px;padding:8px 0 22px}
.brand-mark{width:42px;height:42px;border-radius:14px;background:linear-gradient(135deg,#ff6375,#c6283d);display:flex;align-items:center;justify-content:center;color:#fff;font-size:23px;font-weight:800}
.brand-name{font-family:'Space Grotesk';font-size:23px;font-weight:700;letter-spacing:-.8px;color:#fff}
.brand-sub{font-size:10px;letter-spacing:2px;text-transform:uppercase;color:#e6bfc5}
.hero{background:linear-gradient(112deg,#35121d 0%,#741d31 62%,#b52b42 100%);border:2px solid #e05a6c;border-radius:25px;padding:30px 34px;color:white;position:relative;overflow:hidden;box-shadow:0 18px 42px #8f172c20}
.hero-kicker{color:#ffb7c0;font-size:11px;font-weight:800;letter-spacing:2.5px;text-transform:uppercase}
.hero h1{font-family:'Space Grotesk';font-size:clamp(32px,4vw,48px);line-height:1.05;letter-spacing:-1.8px;margin:12px 0 10px;color:#fff}
.hero p{color:#f4dce0;font-size:15px;max-width:620px;margin:0}
.hero-pill{display:inline-block;margin-top:22px;border:1px solid #ffffff45;background:#ffffff14;border-radius:30px;padding:7px 12px;color:#ffe3e7;font-size:11px}
.section-title{font-family:'Space Grotesk';font-size:22px;font-weight:700;color:#4a1722;letter-spacing:-.5px}
.info-card{background:#fffafa;border:1.5px solid #e6a1aa;border-radius:18px;padding:18px 20px;box-shadow:0 8px 24px #8f172c0d}
.info-label{color:#98616a;font-size:11px;letter-spacing:1.4px;text-transform:uppercase;font-weight:700}
.info-value{font-family:'Space Grotesk';font-size:25px;font-weight:700;color:#4a1722;margin-top:6px}
.info-note{color:#987d82;font-size:12px;margin-top:2px}
div.stButton>button[kind="primary"]{background:linear-gradient(110deg,#a91f36,#dc4055);border:1px solid #a91f36;border-radius:12px;color:white;font-weight:700;padding:.68rem 1.25rem;box-shadow:0 7px 18px #c6283d33}
div.stButton>button{border-radius:11px;border:1.5px solid #d98b96;font-weight:600;color:#701c2b}
textarea{border-radius:15px!important}
[data-testid="stTextArea"] textarea,[data-testid="stDataFrame"],[data-testid="stMetric"]{border:1.5px solid #e2a0a9!important;border-radius:15px!important}
[data-testid="stMetric"]{background:#fffafa;padding:15px 17px}
.result-real{border:1.5px solid #72b9a7;border-left:5px solid #16856e;background:#eaf8f4;border-radius:14px;padding:18px 20px;color:#145d50}
.result-fake{border:1.5px solid #e87987;border-left:5px solid #c6283d;background:#fff0f1;border-radius:14px;padding:18px 20px;color:#873b30}
.note{color:#896f75;font-size:12px;line-height:1.55}
</style>
""", unsafe_allow_html=True)

init_db()

@st.cache_resource
def get_cached_model(model_path: str, modified: float):
    return load_model(model_path)

model = get_cached_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0.0)

def go_to(page_name):
    st.session_state["workspace_page"] = page_name

if "workspace_page" not in st.session_state:
    st.session_state["workspace_page"] = "Overview"

with st.sidebar:
    st.markdown("""
    <div class="brand"><div class="brand-mark">V</div>
      <div><div class="brand-name">verity</div><div class="brand-sub">news intelligence</div></div>
    </div>
    """, unsafe_allow_html=True)
    page = st.radio(
        "WORKSPACE",
        ["Overview", "Analyze a story", "Analysis history", "About Verity"],
        key="workspace_page",
        label_visibility="visible",
    )
    st.markdown("---")
    if model:
        st.success("ML model is ready")
        st.caption("Local inference · No paid API")
    else:
        st.warning("Model not trained yet")
        st.caption("Add the trained model artifact to enable predictions.")
    st.markdown("---")
    st.caption("BCA FINAL-YEAR PROJECT")
    st.caption("Python · NLP · Machine Learning")

if page == "Overview":
    st.markdown("""
    <div class="hero">
      <div class="hero-kicker">Understand the signal behind the story</div>
      <h1>News deserves<br>a closer look.</h1>
      <p>Verity uses natural language processing and machine learning to examine news text patterns and produce an educational REAL-like / FAKE-like classification.</p>
      <span class="hero-pill">● LOCAL MACHINE LEARNING &nbsp; · &nbsp; NO PAID AI SERVICES</span>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    history = get_history()
    total = len(history)
    real_count = int((history["predicted_label"] == "REAL").sum()) if total else 0
    fake_count = int((history["predicted_label"] == "FAKE").sum()) if total else 0
    cols = st.columns(3)
    cards = [
        ("STORIES ANALYZED", total, "Saved in the local app database"),
        ("REAL-LIKE OUTPUTS", real_count, "Model classification"),
        ("FAKE-LIKE OUTPUTS", fake_count, "Model classification"),
    ]
    for col, (label, value, note) in zip(cols, cards):
        with col:
            st.markdown(f'<div class="info-card"><div class="info-label">{label}</div><div class="info-value">{value}</div><div class="info-note">{note}</div></div>', unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="section-title">Your analysis workspace</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.markdown('<div class="info-card"><div class="info-label">01 / DETECT</div><h3>Analyze a news story</h3><p>Paste a headline or article and inspect the model classification.</p></div>', unsafe_allow_html=True)
        st.button("Open news analyzer", type="primary", on_click=go_to, args=("Analyze a story",))
    with right:
        st.markdown('<div class="info-card"><div class="info-label">02 / REVIEW</div><h3>Explore analysis history</h3><p>Review previous predictions and export activity as CSV.</p></div>', unsafe_allow_html=True)
        st.button("View analysis history", on_click=go_to, args=("Analysis history",))
    st.info("Verity is a text-pattern classifier, not an independent fact-checking service. Verify important claims with reliable sources.")

elif page == "Analyze a story":
    st.markdown('<div class="section-title">Analyze a news story</div>', unsafe_allow_html=True)
    st.caption("Paste a headline or article. Longer, context-rich articles generally provide more useful input than short headlines.")
    text = st.text_area("ARTICLE TEXT", height=250, placeholder="Paste a news headline or article here…")
    left, right = st.columns([1, 3])
    with left:
        analyze = st.button("◈  Analyze story", type="primary", use_container_width=True)
    with right:
        st.markdown('<p class="note">Text is processed by the locally loaded machine-learning pipeline. No paid AI API is called.</p>', unsafe_allow_html=True)
    if analyze:
        if len(text.strip()) < 30:
            st.warning("Please enter at least 30 characters.")
        elif model is None:
            st.error("The web interface is ready, but the trained model is missing. Train it using the labelled dataset and place models/news_model.joblib in this project folder.")
        else:
            label, score, details = predict_news(model, text)
            save_prediction(text, label, score)
            if label == "REAL":
                st.markdown('<div class="result-real"><div class="info-label">MODEL CLASSIFICATION</div><h2 style="margin:5px 0;color:#145d50">REAL-like pattern detected</h2><p style="margin:0">The text resembles examples labelled REAL in the training dataset.</p></div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="result-fake"><div class="info-label">MODEL CLASSIFICATION</div><h2 style="margin:5px 0;color:#873b30">FAKE-like pattern detected</h2><p style="margin:0">The text resembles examples labelled FAKE in the training dataset.</p></div>', unsafe_allow_html=True)
            st.write("")
            a, b, c = st.columns(3)
            a.metric("Model score", f"{score:.1%}")
            b.metric("Words analyzed", len(text.split()))
            c.metric("Characters", len(text))
            st.progress(min(max(score, 0.0), 1.0))
            st.caption(details)
            st.warning("The model score is not the probability that a story is factually true. The model can be wrong, biased or outdated. Verify claims using independent, reliable sources.")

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
    3. Supervised classification using Logistic Regression, Multinomial Naive Bayes or calibrated Linear SVM
    4. Result display and SQLite history storage

    **Technology stack:** Python, Streamlit, Pandas, Scikit-learn, Joblib and SQLite.

    **Responsible use:** Training datasets contain historical examples and may encode topic, publisher or time-period bias. The model detects learned textual patterns; it does not verify evidence or establish the truth of an article.
    """)
    st.markdown("---")
    st.caption("Verity · BCA 3rd-Year Final-Year Project · No paid APIs")
