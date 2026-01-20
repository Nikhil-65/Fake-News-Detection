import streamlit as st
import joblib

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# -------------------- LOAD MODEL --------------------
@st.cache_resource
def load_model():
    return joblib.load("model.jb")

model = load_model()

# -------------------- UI --------------------
st.markdown(
    "<h1 style='text-align: center;'>📰 Fake News Detector</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center; color: grey;'>Paste a full news article or upload a TXT file</p>",
    unsafe_allow_html=True
)

# -------------------- INPUT + UPLOAD (SIDE BY SIDE) --------------------
col1, col2 = st.columns([3, 1])

with col1:
    news_input = st.text_area(
        "✍️ Enter News Article",
        height=220,
        placeholder="Paste the full news article here..."
    )

with col2:
    uploaded_file = st.file_uploader("📂 Browse TXT File", type=["txt"])
    if uploaded_file:
        news_input = uploaded_file.read().decode("utf-8")

# -------------------- PREDICTION --------------------
if st.button("🔍 Analyze News", use_container_width=True):

    if news_input.strip():

        prediction = model.predict([news_input])
        probability = model.predict_proba([news_input])
        confidence = round(max(probability[0]) * 100, 2)

        st.markdown("---")

        # LABEL FIXED: 0 = Real, 1 = Fake
        if prediction[0] == 0:
            st.success("✅ **Real News**")
        else:
            st.error("🚨 **Fake News**")

        st.info(f"📊 Confidence: **{confidence}%**")

    else:
        st.warning("⚠️ Please enter some text or upload a file.")
