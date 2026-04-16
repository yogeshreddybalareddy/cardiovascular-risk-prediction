import streamlit as st
import pandas as pd
import joblib
import numpy as np
model=joblib.load("heart_disease_model.pkl")
scaler=joblib.load("scaler.pkl")
features=joblib.load("features.pkl")
st.set_page_config(page_title="Cardiovascular Risk Predictor",layout="wide")
st.title("Cardiovascular Disease Risk Prediction System")
st.write("This machine learning system predicts the risk of cardiovascular disease based on patient health indicators.")
st.sidebar.header("Patient Health Information")
age=st.sidebar.number_input("Age",18,100)
gender=st.sidebar.selectbox("Gender",("Female","Male"))
gender=0 if gender=="Female" else 1
height=st.sidebar.number_input("Height (cm)",format="%.1f")
weight=st.sidebar.number_input("Weight (kg)",format="%.1f")
bmi=st.sidebar.number_input("BMI",format="%.1f")
sys_bp=st.sidebar.number_input("Systolic BP",step=1)
dia_bp=st.sidebar.number_input("Diastolic BP",step=1)
chol_total=st.sidebar.number_input("Total Cholesterol",step=1)
chol_ldl=st.sidebar.number_input("LDL Cholesterol",step=1)
chol_hdl=st.sidebar.number_input("HDL Cholesterol",step=1)
fasting=st.sidebar.number_input("Fasting Blood Sugar",step=1)
smoking=st.sidebar.selectbox("Smoking Status",("No","Yes"))
smoking=0 if smoking=="No" else 1
alcohol=st.sidebar.selectbox("Alcohol Consumption",("No","Yes"))
alcohol=0 if alcohol=="No" else 1
physical=st.sidebar.slider("Physical Activity Level",0,5)
family=st.sidebar.selectbox("Family History",("No","Yes"))
family=0 if family=="No" else 1
stress=st.sidebar.slider("Stress Level",0,10)
sleep=st.sidebar.slider("Sleep Hours",0,12)
input_data=pd.DataFrame([[age,gender,height,weight,bmi,sys_bp,dia_bp,chol_total,chol_ldl,chol_hdl,
                          fasting,smoking,alcohol,physical,family,stress,sleep]],columns=features)
st.subheader("Patient Input Summary")
st.dataframe(input_data)
if st.button("Predict Cardiovascular Risk"):
    data_scaled=scaler.transform(input_data)
    prediction=model.predict(data_scaled)
    probability=model.predict_proba(data_scaled)[0][1]
    st.subheader("Prediction Result")
    if prediction[0]==1:
        st.error("High Risk of Cardiovascular Disease")
    else:
        st.success("Low Risk of Cardiovascular Disease")
    st.write("### Risk Probability")
    st.progress(int(probability*100))
    st.write(f"Predicted Risk Probability: **{probability:.2f}**")