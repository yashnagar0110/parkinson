import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# Set page configuration
st.set_page_config(page_title="Parkinson's Detector", page_icon="🔬", layout="wide")

# --- Load Assets ---
@st.cache_resource
def load_model_assets():
    
    model = joblib.load("stacking_ensemble.pkl")
    scaler = joblib.load("advanced_scaler.pkl")
    features = joblib.load("feature_names.pkl")
    cv_metrics = pd.read_csv("model_cv_metrics.csv")
    return model, scaler, features, cv_metrics

model, scaler, feature_names, cv_metrics = load_model_assets()

# --- UI Header ---
st.title("🔬 Deep Ensemble Parkinson's Disease Detection")
st.markdown("Powered by a **Stacking Classifier** combining XGBoost, Random Forest, SVM, KNN, Naive Bayes, and Decision Trees.")

# --- Sidebar: Algorithm Metrics ---
# st.sidebar.header("⚙️ Algorithm Cross-Validation")
# st.sidebar.markdown("Performance of individual algorithms during training (5-Fold Stratified CV):")
# st.sidebar.dataframe(cv_metrics.style.format({"CV_Accuracy_Mean": "{:.2%}", "CV_Accuracy_Std": "{:.4f}"}))

# --- Main Section: Patient Profiles ---
st.header("👤 Patient Voice Biomarkers")
st.write("Input the 22 voice features. Use the quick-load profiles below for testing.")

# Quick-Load Buttons
col_btn1, col_btn2, col_btn3 = st.columns(3)
if 'patient_data' not in st.session_state:
    st.session_state.patient_data = np.zeros(22)

if col_btn1.button("Load Profile A (Healthy Pattern)"):
    # Typical values for healthy class in UCI dataset
    st.session_state.patient_data = [200.0, 240.0, 100.0, 0.003, 0.00001, 0.001, 0.001, 0.003, 
                                     0.015, 0.15, 0.01, 0.01, 0.01, 0.03, 0.01, 25.0, 
                                     0.4, 0.7, -6.5, 0.1, 2.0, 0.15]
if col_btn2.button("Load Profile B (Parkinson's Pattern)"):
    # Typical values for positive class in UCI dataset
    # st.session_state.patient_data = [116.6, 131.1, 111.5, 0.0105, 0.00009, 0.0054, 0.0078, 0.016, 
    #                                  0.052, 0.482, 0.027, 0.038, 0.035, 0.082, 0.013, 20.6, 
    #                                  0.42, 0.82, -4.4, 0.31, 2.3, 0.33]
    st.session_state.patient_data = [152.84500,163.30500,75.83600,0.00294,0.00002,0.00121,0.00149,0.00364,0.01828,0.15800,0.01064,0.00972,0.01246,0.03191,0.00609,24.92200,0.474791,0.654027,-6.105098,0.203653,2.125618,0.170100]

# --- Dynamic Input Fields ---
with st.form("patient_form"):
    cols = st.columns(3)
    user_inputs = []
    
    for i, feature in enumerate(feature_names):
        col_idx = i % 3
        with cols[col_idx]:
            val = st.number_input(f"{feature}", value=float(st.session_state.patient_data[i]), format="%.5f")
            user_inputs.append(val)
            
    submit = st.form_submit_button("Run Deep Diagnosis", use_container_width=True)

# --- Prediction and Explainability ---
if submit:
    input_array = np.array([user_inputs])
    
    # Preprocess
    scaled_input = scaler.transform(input_array)
    
    # Predict using Stacking Meta-Learner
    pred = model.predict(scaled_input)[0]
    prob = model.predict_proba(scaled_input)[0]

    st.markdown("---")
    st.header("📊 Diagnostic Results")
    
    res_col1, res_col2 = st.columns([1, 1])
    
    with res_col1:
        if pred == 1:
            st.error("### 🚨 High Risk of Parkinson's Disease")
            st.write(f"**Confidence Score:** {prob[1]:.2%}")
            st.progress(float(prob[1]))
        else:
            st.success("### ✅ Low Risk of Parkinson's Disease")
            st.write(f"**Confidence Score:** {prob[0]:.2%}")
            st.progress(float(prob[0]))
            
    with res_col2:
        # Plotly Radar Chart comparing Patient Frequency to Baseline
        st.subheader("Frequency Analysis")
        categories = ['Average Freq (Fo)', 'Max Freq (Fhi)', 'Min Freq (Flo)']
        patient_freq = [user_inputs[0], user_inputs[1], user_inputs[2]]
        
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=patient_freq,
            theta=categories,
            fill='toself',
            name='Current Patient',
            line_color='cyan'
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 300])),
            showlegend=False,
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)