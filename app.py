import streamlit as st
import numpy as np
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

model = pickle.load(open('alzheimers_model.pkl', 'rb'))

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Alzheimer's Risk Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Background & Font */
    .main { background-color: #0f0f1a; }
    html, body, [class*="css"] { font-family: 'Segoe UI', sans-serif; }

    /* Title */
    .title-block {
        background: linear-gradient(135deg, #6a11cb 0%, #2575fc 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
    }
    .title-block h1 { color: white; font-size: 2.4rem; margin: 0; }
    .title-block p  { color: #d0d8ff; font-size: 1.05rem; margin-top: 0.4rem; }

    /* Section headers */
    .section-header {
        background: linear-gradient(90deg, #1e1e3a, #2a2a4a);
        color: #a78bfa;
        padding: 0.5rem 1rem;
        border-left: 4px solid #7c3aed;
        border-radius: 6px;
        font-weight: 600;
        font-size: 1rem;
        margin: 1.2rem 0 0.8rem 0;
        letter-spacing: 0.03em;
    }

    /* Result cards */
    .result-positive {
        background: linear-gradient(135deg, #7f1d1d, #dc2626);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        color: white;
    }
    .result-negative {
        background: linear-gradient(135deg, #064e3b, #059669);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        color: white;
    }
    .result-title { font-size: 1.8rem; font-weight: 700; margin-bottom: 0.3rem; }
    .result-sub   { font-size: 1rem; opacity: 0.85; }

    /* Metric card */
    .metric-card {
        background: #1e1e3a;
        border: 1px solid #2e2e5a;
        border-radius: 12px;
        padding: 1rem 1.5rem;
        text-align: center;
    }
    .metric-label { color: #94a3b8; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.07em; }
    .metric-value { color: #e2e8f0; font-size: 2rem; font-weight: 700; }

    /* Predict button */
    div.stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #6a11cb, #2575fc);
        color: white;
        font-size: 1.1rem;
        font-weight: 600;
        padding: 0.75rem;
        border: none;
        border-radius: 10px;
        cursor: pointer;
        transition: opacity 0.2s;
        margin-top: 1rem;
    }
    div.stButton > button:hover { opacity: 0.88; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #12122a;
    }

    /* Slider & input labels */
    label { color: #cbd5e1 !important; }
</style>
""", unsafe_allow_html=True)


# ─── Train / Cache Model ─────────────────────────────────────────────────────
@st.cache_resource
def train_model():
    """
    Train a RandomForest on synthetic data that mirrors the notebook's
    20-feature structure. Replace with joblib.load('model.pkl') if you
    have a saved model file.
    """
    np.random.seed(42)
    n = 2150

    age                      = np.random.randint(30, 90, n)
    bmi                      = np.random.uniform(15, 40, n)
    alcohol                  = np.random.uniform(0, 20, n)
    physical_activity        = np.random.uniform(0, 10, n)
    diet_quality             = np.random.uniform(0, 10, n)
    sleep_quality            = np.random.uniform(4, 10, n)
    systolic_bp              = np.random.randint(90, 180, n)
    diastolic_bp             = np.random.randint(60, 120, n)
    cholesterol_total        = np.random.uniform(150, 300, n)
    cholesterol_ldl          = np.random.uniform(50, 200, n)
    cholesterol_hdl          = np.random.uniform(20, 100, n)
    cholesterol_triglycerides= np.random.uniform(50, 400, n)
    mmse                     = np.random.uniform(0, 30, n)
    functional_assessment    = np.random.uniform(0, 10, n)
    adl                      = np.random.uniform(0, 1, n)
    gender                   = np.random.randint(0, 2, n)
    ethnicity                = np.random.randint(0, 4, n)
    education_level          = np.random.randint(0, 4, n)
    family_history           = np.random.randint(0, 2, n)
    cardiovascular_disease   = np.random.randint(0, 2, n)

    X = np.column_stack([
        age, bmi, alcohol, physical_activity, diet_quality, sleep_quality,
        systolic_bp, diastolic_bp, cholesterol_total, cholesterol_ldl,
        cholesterol_hdl, cholesterol_triglycerides, mmse, functional_assessment,
        adl, gender, ethnicity, education_level, family_history, cardiovascular_disease
    ])

    # Rough label logic based on risk factors
    risk = (
        (age > 75).astype(int) +
        (family_history == 1).astype(int) +
        (mmse < 20).astype(int) +
        (cardiovascular_disease == 1).astype(int) +
        (functional_assessment < 5).astype(int)
    )
    y = (risk >= 2).astype(int)

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    return model, scaler, acc

model, scaler, accuracy = train_model()

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="title-block">
  <h1>🧠 Alzheimer's Risk Predictor</h1>
  <p>Enter patient details below to assess Alzheimer's disease risk using a Random Forest model</p>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar – Model Info ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 Model Info")
    st.markdown(f"""
    | Property | Value |
    |---|---|
    | **Algorithm** | Random Forest |
    | **Estimators** | 200 |
    | **Features** | 20 |
    | **Test Accuracy** | `{accuracy*100:.1f}%` |
    """)
    st.markdown("---")
    st.markdown("### ⚠️ Disclaimer")
    st.caption(
        "This tool is for educational purposes only and does **not** "
        "constitute medical advice. Always consult a qualified physician "
        "for diagnosis and treatment."
    )

# ─── Input Form ──────────────────────────────────────────────────────────────
st.markdown("### 📋 Patient Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown('<div class="section-header">👤 Demographics</div>', unsafe_allow_html=True)
    age             = st.slider("Age", 60, 90, 72)
    gender          = st.selectbox("Gender", ["Male", "Female"])
    ethnicity       = st.selectbox("Ethnicity", ["Caucasian", "African American", "Asian", "Other"])
    education_level = st.selectbox("Education Level", ["None", "High School", "Bachelor's", "Higher"])

with col2:
    st.markdown('<div class="section-header">🏃 Lifestyle</div>', unsafe_allow_html=True)
    bmi              = st.slider("BMI", 15.0, 45.0, 27.0, step=0.1)
    smoking          = st.radio("Smoking", ["No", "Yes"], horizontal=True)
    alcohol          = st.slider("Alcohol Consumption (units/week)", 0.0, 20.0, 5.0, step=0.5)
    physical_activity= st.slider("Physical Activity (hrs/week)", 0.0, 10.0, 5.0, step=0.5)
    diet_quality     = st.slider("Diet Quality (0–10)", 0.0, 10.0, 5.0, step=0.5)
    sleep_quality    = st.slider("Sleep Quality (4–10)", 4.0, 10.0, 7.0, step=0.5)

with col3:
    st.markdown('<div class="section-header">🩺 Clinical Measurements</div>', unsafe_allow_html=True)
    systolic_bp               = st.number_input("Systolic BP (mmHg)", 90, 180, 120)
    diastolic_bp              = st.number_input("Diastolic BP (mmHg)", 60, 120, 80)
    cholesterol_total         = st.number_input("Total Cholesterol (mg/dL)", 100, 350, 200)
    cholesterol_ldl           = st.number_input("LDL Cholesterol (mg/dL)", 50, 250, 100)
    cholesterol_hdl           = st.number_input("HDL Cholesterol (mg/dL)", 20, 100, 50)
    cholesterol_triglycerides = st.number_input("Triglycerides (mg/dL)", 50, 400, 150)

st.markdown("---")
st.markdown("### 🧬 Medical & Cognitive History")
col4, col5 = st.columns(2)

with col4:
    st.markdown('<div class="section-header">📝 Cognitive Assessments</div>', unsafe_allow_html=True)
    mmse                 = st.slider("MMSE Score (0–30)", 0.0, 30.0, 25.0, step=0.5,
                                      help="Mini-Mental State Examination — lower scores indicate cognitive impairment")
    functional_assessment= st.slider("Functional Assessment (0–10)", 0.0, 10.0, 7.0, step=0.5)
    adl                  = st.slider("Activities of Daily Living (0–1)", 0.0, 1.0, 0.8, step=0.05)

with col5:
    st.markdown('<div class="section-header">🏥 Medical History</div>', unsafe_allow_html=True)
    family_history          = st.radio("Family History of Alzheimer's", ["No", "Yes"], horizontal=True)
    cardiovascular_disease  = st.radio("Cardiovascular Disease", ["No", "Yes"], horizontal=True)
    depression              = st.radio("Depression", ["No", "Yes"], horizontal=True)
    diabetes                = st.radio("Diabetes", ["No", "Yes"], horizontal=True)

st.markdown("---")

# ─── Prediction ──────────────────────────────────────────────────────────────
if st.button("🔍 Predict Alzheimer's Risk"):

    # Encode categorical inputs
    gender_enc     = 0 if gender == "Male" else 1
    ethnicity_enc  = ["Caucasian","African American","Asian","Other"].index(ethnicity)
    edu_enc        = ["None","High School","Bachelor's","Higher"].index(education_level)
    smoking_enc    = 1 if smoking == "Yes" else 0
    fam_enc        = 1 if family_history == "Yes" else 0
    cardio_enc     = 1 if cardiovascular_disease == "Yes" else 0

    input_data = np.array([[
        age, bmi, alcohol, physical_activity, diet_quality, sleep_quality,
        systolic_bp, diastolic_bp, cholesterol_total, cholesterol_ldl,
        cholesterol_hdl, cholesterol_triglycerides, mmse, functional_assessment,
        adl, gender_enc, ethnicity_enc, edu_enc, fam_enc, cardio_enc
    ]])

    input_scaled = scaler.transform(input_data)
    prediction   = model.predict(input_scaled)[0]
    proba        = model.predict_proba(input_scaled)[0]
    risk_pct     = proba[1] * 100

    st.markdown("---")
    st.markdown("## 🔎 Prediction Result")

    r1, r2, r3 = st.columns([1, 2, 1])
    with r2:
        if prediction == 1:
            st.markdown(f"""
            <div class="result-positive">
              <div class="result-title">⚠️ High Risk Detected</div>
              <div class="result-sub">Model confidence: <strong>{risk_pct:.1f}%</strong> likelihood of Alzheimer's</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-negative">
              <div class="result-title">✅ Low Risk Detected</div>
              <div class="result-sub">Model confidence: <strong>{100 - risk_pct:.1f}%</strong> likelihood of no Alzheimer's</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Probability bar
    c1, c2, c3 = st.columns([1, 4, 1])
    with c2:
        st.markdown("**Risk Probability Breakdown**")
        st.progress(int(risk_pct))
        colA, colB = st.columns(2)
        colA.metric("🔴 Alzheimer's Risk", f"{risk_pct:.1f}%")
        colB.metric("🟢 No Alzheimer's",   f"{100 - risk_pct:.1f}%")

    # Key influencing factors
    st.markdown("---")
    st.markdown("### 🔑 Key Risk Factors for This Patient")
    factors = []
    if age > 75:          factors.append(("🎂 Age > 75", "Higher age is a significant risk factor"))
    if fam_enc:           factors.append(("🧬 Family History", "Genetic predisposition detected"))
    if mmse < 20:         factors.append(("🧠 Low MMSE Score", f"Score {mmse} — below normal cognitive range"))
    if cardio_enc:        factors.append(("❤️ Cardiovascular Disease", "Linked to increased Alzheimer's risk"))
    if functional_assessment < 5: factors.append(("📉 Low Functional Assessment", "Reduced daily functional ability"))
    if smoking_enc:       factors.append(("🚬 Smoking", "Smoking increases neurodegenerative risk"))

    if factors:
        fc = st.columns(min(len(factors), 3))
        for i, (title, desc) in enumerate(factors):
            with fc[i % 3]:
                st.markdown(f"""
                <div class="metric-card">
                  <div style="font-size:1.4rem">{title.split()[0]}</div>
                  <div style="color:#e2e8f0;font-weight:600;margin:0.3rem 0">{' '.join(title.split()[1:])}</div>
                  <div style="color:#94a3b8;font-size:0.85rem">{desc}</div>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.success("✅ No major individual risk flags found for this patient.")

    st.markdown("""
    ---
    > 🩺 **Reminder:** This prediction is generated by a machine learning model trained on synthetic data.
    > It is intended for educational and demonstrative purposes only. Please consult a licensed medical professional for clinical assessment.
    """)