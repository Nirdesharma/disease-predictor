import streamlit as st
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Disease Prediction Model",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #f0f4f8; }

    [data-testid="stSidebar"] {
        background: linear-gradient(160deg, #1a3c5e 0%, #0d6efd 100%);
        color: white;
    }
    [data-testid="stSidebar"] * { color: white !important; }

    .main-title {
        font-size: 2.8rem;
        font-weight: 600;
        color: #1a3c5e;
        text-align: center;
    }

    .sub-title {
        text-align: center;
        color: #6c757d;
        margin-bottom: 2.2rem;
    }

    .card {
        background: white;
        border-radius: 18px;
        padding: 1.8rem;
        box-shadow: 0 6px 24px rgba(0,0,0,0.07);
        margin-bottom: 1.5rem;
    }

    .result-box {
        background: linear-gradient(135deg, #0d6efd, #0099cc);
        border-radius: 18px;
        padding: 2.2rem;
        text-align: center;
        color: white;
    }

    div[data-testid="stButton"] > button {
        background: linear-gradient(135deg, #0d6efd, #0099cc);
        color: white;
        border-radius: 10.5px;
        width: 100%;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ── Load Model ───────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    base = Path(__file__).parent

    try:
        raw_cols = joblib.load(base / "Disease_Prediction_Columns.pkl")
        model = joblib.load(base / "RF_Disease_Prediction_Model.pkl")
        label_encoder = joblib.load(base / "label_encoder.pkl")   # ✅ NEW
    except Exception as e:
        st.error(f"Error loading model files: {e}")
        return None, None, None, None

    cols = [c.strip() for c in raw_cols]
    return model, cols, raw_cols, label_encoder


model, columns, raw_columns, label_encoder = load_artifacts()

if model is None:
    st.stop()

# ── Helper ───────────────────────────────────────────────────
def fmt_symptom(s):
    return s.replace("_", " ").title()

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.title("🩺 Disease Predictor")
    st.markdown("Select symptoms and predict disease.")

# ── Header ───────────────────────────────────────────────────
st.markdown('<div class="main-title">Disease Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">AI powered prediction using Random Forest</div>', unsafe_allow_html=True)

# ── Layout ───────────────────────────────────────────────────
col1, col2 = st.columns([3, 2])

# ── Left ─────────────────────────────────────────────────────
with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    display_options = [fmt_symptom(c) for c in columns]
    option_map = {fmt_symptom(c): c for c in columns}

    selected_display = st.multiselect(
        "Select Symptoms",
        options=display_options
    )

    selected_symptoms = [option_map[d] for d in selected_display]

    st.markdown('</div>', unsafe_allow_html=True)

    predict_clicked = st.button("Predict Disease")

# ── Right ────────────────────────────────────────────────────
with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    if predict_clicked and selected_symptoms:

        input_vector = np.zeros(len(raw_columns))
        raw_stripped = [c.strip() for c in raw_columns]

        for sym in selected_symptoms:
            if sym in raw_stripped:
                idx = raw_stripped.index(sym)
                input_vector[idx] = 1

        input_df = pd.DataFrame([input_vector], columns=raw_columns)

        # ✅ Convert label → disease name
        encoded_pred = model.predict(input_df)[0]
        prediction = label_encoder.inverse_transform([encoded_pred])[0]

        # Probabilities
        proba = model.predict_proba(input_df)[0]
        classes = label_encoder.inverse_transform(model.classes_)

        confidence = np.max(proba) * 100

        # ── Main Result ─────────────────────────────
        st.markdown(f"""
        <div class="result-box">
            <h3>{prediction}</h3>
            <p>Confidence: {confidence:.2f}%</p>
        </div>
        """, unsafe_allow_html=True)

        st.progress(int(confidence))

        # ── Top 3 Predictions ──────────────────────
        st.subheader("Top 3 Possible Diseases")

        top3_idx = np.argsort(proba)[::-1][:3]

        for i, idx in enumerate(top3_idx):
            disease = classes[idx]
            prob = proba[idx] * 100

            medal = ["🥇", "🥈", "🥉"][i]
            st.write(f"{medal} {disease} — {prob:.2f}%")

    elif predict_clicked:
        st.warning("Select at least one symptom")

    st.markdown('</div>', unsafe_allow_html=True)