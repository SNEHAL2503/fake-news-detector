"""AI Based Fake News Detection System - Streamlit web app.
Run:  streamlit run streamlit_app.py
"""
import contextlib
import io
import os

import joblib
import streamlit as st

import train
from preprocess import clean_text

MODEL_PATH = train.MODEL_PATH
UNCERTAIN_BELOW = 0.65

st.set_page_config(page_title="Fake News Detector", page_icon="📰",
                   layout="centered")

SAMPLES = {
    "Real-style sample": (
        "The U.S. Senate voted on Tuesday to approve a spending bill that "
        "would fund the federal government through the end of the fiscal "
        "year, officials said. The measure now goes to the House of "
        "Representatives for consideration."),
    "Fake-style sample": (
        "BREAKING: You won't believe what Obama just did! Liberals are "
        "FURIOUS and the mainstream media is hiding the truth from you! "
        "Share this before they delete it!"),
}


@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


def analyze_tab(model):
    st.subheader("Check a news headline or article")

    if "text" not in st.session_state:
        st.session_state.text = ""

    c1, c2 = st.columns(2)
    for col, (name, sample) in zip((c1, c2), SAMPLES.items()):
        if col.button(name, use_container_width=True):
            st.session_state.text = sample

    text = st.text_area("News text", key="text", height=200,
                        placeholder="Paste a headline or full article here...")

    if st.button("Analyze", type="primary", use_container_width=True):
        if model is None:
            st.error("No trained model found. Go to the 'Train model' tab first.")
            return
        cleaned = clean_text(text)
        if len(cleaned.split()) < 5:
            st.warning("Text is too short. Please enter a longer "
                       "headline or article.")
            return

        proba = model.predict_proba([cleaned])[0]   # [P(fake), P(real)]
        label = int(proba.argmax())
        confidence = float(proba[label])

        st.divider()
        if confidence < UNCERTAIN_BELOW:
            st.warning("### ❓ UNCERTAIN\nPlease verify from trusted sources.")
        elif label == 1:
            st.success("### ✅ LIKELY REAL")
        else:
            st.error("### 🚨 LIKELY FAKE")

        st.metric("Confidence", f"{confidence * 100:.1f}%")
        st.write("**Fake probability**")
        st.progress(float(proba[0]))
        st.write("**Real probability**")
        st.progress(float(proba[1]))
        st.caption("This prediction is based on writing patterns, not a "
                   "fact-check. Always verify important news from trusted "
                   "sources.")


def train_tab():
    st.subheader("Train your own model")
    st.write("Put `Fake.csv` and `True.csv` inside the `data/` folder, "
             "then click the button. Training takes 2-5 minutes.")
    if st.button("Start training", type="primary"):
        if not (os.path.exists("data/Fake.csv")
                and os.path.exists("data/True.csv")):
            st.error("Fake.csv / True.csv not found in the data/ folder.")
            return
        buffer = io.StringIO()
        with st.spinner("Training... please wait"):
            with contextlib.redirect_stdout(buffer):
                train.main()
        load_model.clear()
        st.success("Training complete. Model saved.")
        st.code(buffer.getvalue())


def about_tab():
    st.subheader("About")
    st.markdown(
        """
**AI Based Fake News Detection System**

- **Technology:** Python, NumPy, Pandas, Scikit-learn, NLTK, Streamlit
- **Method:** text cleaning (NLTK) -> TF-IDF features -> classifier
  (best of Logistic Regression, Naive Bayes, Random Forest)
- **Dataset:** Fake and Real News Dataset (ISOT, Kaggle)

**Limitations**
- The model learns writing style, it does not verify facts.
- The dataset is mostly US political news, so other topics may be less accurate.
- Always verify important news from trusted sources.
        """)


st.title("📰 AI Based Fake News Detection System")
st.caption("Paste a news headline or article and let the ML model analyze it.")

model = load_model()
tab1, tab2, tab3 = st.tabs(["🔍 Analyze", "⚙️ Train model", "ℹ️ About"])
with tab1:
    analyze_tab(model)
with tab2:
    train_tab()
with tab3:
    about_tab()