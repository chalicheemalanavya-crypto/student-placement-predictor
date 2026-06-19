import streamlit as st
import pickle
import numpy as np

# Load trained model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# Title
st.set_page_config(page_title="Placement Predictor", page_icon="🎓")
st.sidebar.header("📋 Student Information")
st.sidebar.write("Enter your details to predict placement chances.")
st.title("🎓 Student Placement Predictor")
st.subheader("Predict your placement chances using AI")
st.write("Fill in your academic and skill details below.")

    
# Inputs
cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0)
aptitude = st.number_input("Aptitude Score", min_value=0, max_value=100)
communication = st.number_input("Communication Skill (1-10)", min_value=1, max_value=10)
internships = st.number_input("Number of Internships", min_value=0)
projects = st.number_input("Number of Projects", min_value=0)

# Prediction
input_data = np.array([[cgpa, aptitude,communication, internships, projects]])
prediction = model.predict(input_data)
probability = model.predict_proba(input_data)

if prediction[0] == 1:
    st.success("✅ High Chance of Placement")
    st.write(f"Placement Probability: {probability[0][1]*100:.2f}%")
else:
    st.error("❌ Low Chance of Placement")
    st.write(f"Placement Probability: {probability[0][0]*100:.2f}%")
    st.markdown("---")
st.write("Made with ❤️ by Navi's spot")