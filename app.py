import streamlit as st
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Social Media Addiction Predictor",
    page_icon="📱",
    layout="centered"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

/* Dark background */
.stApp { background: #07080f; color: #e8eaf6; }

/* Hide default streamlit elements */
#MainMenu, footer, header { visibility: hidden; }

/* Big title */
.main-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(135deg, #ffffff, #a89cff, #ff6b9d);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    text-align: center;
    line-height: 1.2;
    margin-bottom: 0.3rem;
}
.subtitle {
    text-align: center;
    color: #6b7280;
    font-size: 0.95rem;
    margin-bottom: 2rem;
}
.badge {
    display: flex; justify-content: center; margin-bottom: 1.2rem;
}
.badge span {
    background: rgba(108,99,255,0.15);
    border: 1px solid rgba(108,99,255,0.35);
    color: #a89cff;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 5px 18px;
    border-radius: 100px;
}

/* Section headers */
.sec-header {
    font-family: 'Syne', sans-serif;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #6c63ff;
    border-bottom: 1px solid #1e2240;
    padding-bottom: 8px;
    margin: 1.5rem 0 1rem 0;
}

/* Result cards */
.result-low {
    background: linear-gradient(135deg, rgba(0,229,176,0.1), rgba(0,229,176,0.02));
    border: 1px solid rgba(0,229,176,0.3);
    border-radius: 20px; padding: 28px; margin-top: 1.5rem;
}
.result-moderate {
    background: linear-gradient(135deg, rgba(251,191,36,0.1), rgba(251,191,36,0.02));
    border: 1px solid rgba(251,191,36,0.3);
    border-radius: 20px; padding: 28px; margin-top: 1.5rem;
}
.result-high {
    background: linear-gradient(135deg, rgba(255,77,109,0.1), rgba(255,77,109,0.02));
    border: 1px solid rgba(255,77,109,0.3);
    border-radius: 20px; padding: 28px; margin-top: 1.5rem;
}
.result-label {
    font-family: 'Syne', sans-serif;
    font-size: 1.9rem;
    font-weight: 800;
    margin-bottom: 0.5rem;
}
.score-big {
    font-family: 'Syne', sans-serif;
    font-size: 3.5rem;
    font-weight: 800;
    line-height: 1;
}
.reco-box {
    background: rgba(255,255,255,0.05);
    border-radius: 12px;
    padding: 14px 18px;
    font-size: 14px;
    line-height: 1.7;
    color: #c4c8e8;
    margin: 1rem 0;
}
.risk-tag-bad  { background: rgba(255,77,109,0.15); border: 1px solid rgba(255,77,109,0.3); color: #ff9db5; padding: 4px 14px; border-radius: 100px; font-size: 12px; display: inline-block; margin: 3px; }
.risk-tag-good { background: rgba(0,229,176,0.1);  border: 1px solid rgba(0,229,176,0.3);  color: #00e5b0; padding: 4px 14px; border-radius: 100px; font-size: 12px; display: inline-block; margin: 3px; }

/* Input styling */
.stSelectbox > div > div, .stNumberInput > div > div > input, .stSlider {
    background: #0e1020 !important;
    border-color: #1e2240 !important;
    color: #e8eaf6 !important;
}
div[data-testid="stForm"] {
    background: #131629;
    border: 1px solid #1e2240;
    border-radius: 20px;
    padding: 2rem;
}

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #6c63ff, #ff6b9d) !important;
    color: white !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 0.75rem 3rem !important;
    width: 100% !important;
    margin-top: 1rem !important;
    transition: all 0.2s !important;
}
.stButton > button:hover { opacity: 0.88 !important; transform: translateY(-1px) !important; }
</style>
""", unsafe_allow_html=True)

# ── Load Models ───────────────────────────────────────────────────────────────
BASE = Path(__file__).parent

@st.cache_resource
def load_models():
    model  = joblib.load(BASE / "model.pkl")
    scaler = joblib.load(BASE / "scaler.pkl")
    return model, scaler

model, scaler = load_models()

# ── Label Mappings (exact LabelEncoder alphabetical order) ───────────────────
GENDER_MAP   = {"Female": 0, "Male": 1}
ACADEMIC_MAP = {"Graduate": 0, "High School": 1, "Undergraduate": 2}
PLATFORM_MAP = {
    "Facebook": 0, "Instagram": 1, "KakaoTalk": 2, "LINE": 3,
    "LinkedIn": 4, "Snapchat": 5, "TikTok": 6, "Twitter": 7,
    "VKontakte": 8, "WeChat": 9, "WhatsApp": 10, "YouTube": 11
}
AFFECTS_MAP  = {"No": 0, "Yes": 1}

FEATURE_ORDER = [
    "Age", "Gender", "Academic_Level", "Avg_Daily_Usage_Hours",
    "Most_Used_Platform", "Affects_Academic_Performance",
    "Sleep_Hours_Per_Night", "Mental_Health_Score", "Conflicts_Over_Social_Media"
]

# ── Prediction Function ───────────────────────────────────────────────────────
def predict(age, gender, academic, usage, platform, affects, sleep, mh, conflicts):
    row = pd.DataFrame([[
        age,
        GENDER_MAP[gender],
        ACADEMIC_MAP[academic],
        usage,
        PLATFORM_MAP[platform],
        AFFECTS_MAP[affects],
        sleep,
        mh,
        conflicts
    ]], columns=FEATURE_ORDER)

    X = scaler.transform(row)
    score = float(model.predict(X)[0])
    score = round(max(2.0, min(9.0, score)), 2)

    if score <= 4:
        level, emoji, css = "Low",      "🟢", "low"
    elif score <= 6:
        level, emoji, css = "Moderate", "🟡", "moderate"
    else:
        level, emoji, css = "High",     "🔴", "high"

    return score, level, emoji, css

def get_risks(usage, sleep, mh, affects, conflicts):
    risks = []
    if usage >= 6:   risks.append(f"⚠️ High daily usage ({usage}h/day)")
    if sleep < 6:    risks.append(f"⚠️ Poor sleep ({sleep}h/night)")
    if mh <= 4:      risks.append(f"⚠️ Low mental health score ({mh}/10)")
    if affects == "Yes": risks.append("⚠️ Social media affects studies")
    if conflicts >= 3:   risks.append(f"⚠️ Frequent conflicts (level {conflicts}/5)")
    return risks or ["✅ No major risk factors detected"]

RECO = {
    "Low":      "You have a healthy relationship with social media. Keep it balanced!",
    "Moderate": "Consider setting daily screen-time limits and take regular digital detox breaks.",
    "High":     "Your usage is concerning. We strongly recommend speaking with a counselor and building a structured digital wellness plan.",
}

# ── UI ────────────────────────────────────────────────────────────────────────
st.markdown('<div class="badge"><span>⚡ ML-Powered · Logistic Regression</span></div>', unsafe_allow_html=True)
st.markdown('<div class="main-title">Social Media<br/>Addiction Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Fill in your details — our trained model predicts your addiction score out of 9</div>', unsafe_allow_html=True)

with st.form("prediction_form"):

    st.markdown('<div class="sec-header">👤 Personal Info</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Age", min_value=10, max_value=30, value=20)
    with col2:
        gender = st.selectbox("Gender", ["Male", "Female"])
    with col3:
        academic = st.selectbox("Academic Level", ["High School", "Undergraduate", "Graduate"])

    st.markdown('<div class="sec-header">📱 Social Media</div>', unsafe_allow_html=True)
    col4, col5 = st.columns(2)
    with col4:
        platform = st.selectbox("Most Used Platform", [
            "Instagram", "TikTok", "YouTube", "Facebook", "Twitter",
            "Snapchat", "LinkedIn", "WhatsApp", "WeChat", "LINE", "KakaoTalk", "VKontakte"
        ])
    with col5:
        affects = st.selectbox("Affects Academic Performance?", ["No", "Yes"])

    usage = st.slider("Avg Daily Usage (hours)", 0.0, 24.0, 3.0, 0.5)

    st.markdown('<div class="sec-header">🏥 Health & Habits</div>', unsafe_allow_html=True)
    col6, col7 = st.columns(2)
    with col6:
        sleep = st.slider("Sleep Hours per Night", 0.0, 12.0, 7.0, 0.5)
    with col7:
        mh = st.slider("Mental Health Score (1=poor, 10=great)", 1, 10, 5)

    conflicts = st.select_slider(
        "Conflicts Over Social Media",
        options=[0, 1, 2, 3, 4, 5],
        value=0,
        format_func=lambda x: f"{x} — {['Never','Rarely','Sometimes','Often','Very Often','Always'][x]}"
    )

    submitted = st.form_submit_button("🔍 Predict Addiction Score")

# ── Result ────────────────────────────────────────────────────────────────────
if submitted:
    score, level, emoji, css = predict(age, gender, academic, usage, platform, affects, sleep, mh, conflicts)
    risks = get_risks(usage, sleep, mh, affects, conflicts)
    reco  = RECO[level]

    # Progress bar (score 2-9 mapped to 0-1)
    bar_val = (score - 2) / 7

    st.markdown(f'<div class="result-{css}">', unsafe_allow_html=True)

    col_a, col_b = st.columns([3, 1])
    with col_a:
        st.markdown(f'<div class="result-label">{emoji} {level} Addiction</div>', unsafe_allow_html=True)
    with col_b:
        st.markdown(f'<div class="score-big" style="color:{"#00e5b0" if css=="low" else "#fbbf24" if css=="moderate" else "#ff4d6d"}">{score}</div><div style="font-size:12px;color:#6b7280;">out of 9</div>', unsafe_allow_html=True)

    st.progress(bar_val)
    st.markdown(f'<div class="reco-box">💡 {reco}</div>', unsafe_allow_html=True)

    st.markdown("**Risk Factors:**")
    tags_html = " ".join([
        f'<span class="{"risk-tag-good" if "✅" in r else "risk-tag-bad"}">{r}</span>'
        for r in risks
    ])
    st.markdown(tags_html, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)