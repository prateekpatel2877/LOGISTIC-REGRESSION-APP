import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler

# -------------------------------------------------------------
# 1️⃣ Load the trained model and scaler
# -------------------------------------------------------------
# Make sure to save these earlier using pickle in your notebook:
# with open('log_reg_model.pkl', 'wb') as file: pickle.dump(model, file)
# with open('scaler.pkl', 'wb') as file: pickle.dump(scaler, file)

log_reg = pickle.load(open('log_reg_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))


# -------------------------------------------------------------
# 2️⃣ Streamlit app setup
# -------------------------------------------------------------
st.set_page_config(page_title="Diabetes Prediction App", page_icon="🩺", layout="centered")

st.title("🩺 Diabetes Prediction using Logistic Regression")
st.markdown("Enter patient details below to predict the likelihood of diabetes.")

# -------------------------------------------------------------
# 3️⃣ Input fields
# -------------------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    Pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
    Glucose = st.number_input("Glucose Level", min_value=0, max_value=300, value=120)
    BloodPressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
    SkinThickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)

with col2:
    Insulin = st.number_input("Insulin Level", min_value=0, max_value=1000, value=80)
    BMI = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
    DiabetesPedigreeFunction = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=2.5, value=0.5)
    Age = st.number_input("Age", min_value=1, max_value=120, value=30)

# -------------------------------------------------------------
# 4️⃣ Prediction
# -------------------------------------------------------------
if st.button("🔍 Predict"):
    # Prepare input data
    input_data = np.array([[Pregnancies, Glucose, BloodPressure, SkinThickness,
                            Insulin, BMI, DiabetesPedigreeFunction, Age]])
    
    # Scale data using same scaler as training
    input_scaled = scaler.transform(input_data)
    
    # Predict
    prediction = log_reg.predict(input_scaled)
    probability = log_reg.predict_proba(input_scaled)[0][1]

    # ---------------------------------------------------------
    # 5️⃣ Display results
    # ---------------------------------------------------------
    st.subheader("🧠 Prediction Result")
    if prediction[0] == 1:
        st.error(f"The patient is **likely to have diabetes**.\n\nPredicted probability: {probability:.2f}")
    else:
        st.success(f"The patient is **not likely to have diabetes**.\n\nPredicted probability: {probability:.2f}")

# -------------------------------------------------------------
# 6️⃣ Footer
# -------------------------------------------------------------
st.markdown("---")
st.caption("Developed with ❤️ using Streamlit and Logistic Regression.")
