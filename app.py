import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
st.set_page_config(page_title="Student Placement Predictor",page_icon="🎓")
st.title("🎓 Student Placement Prediction System")
st.write("Educational demonstration using a synthetic dataset; not for real hiring decisions.")
model=joblib.load(Path(__file__).parent/"outputs"/"placement_model.joblib")
with st.form("inputs"):
 cgpa=st.number_input("CGPA",4.0,10.0,7.0,0.1)
 aptitude=st.number_input("Aptitude Score",20.0,100.0,65.0,1.0)
 communication=st.number_input("Communication Score",20.0,100.0,65.0,1.0)
 internships=st.number_input("Internships",0,3,1)
 projects=st.number_input("Projects",0,5,2)
 go=st.form_submit_button("Predict Placement")
if go:
 x=pd.DataFrame([{"CGPA":cgpa,"Aptitude_Score":aptitude,"Communication_Score":communication,"Internships":internships,"Projects":projects}])
 p=int(model.predict(x)[0])
 st.success("Likely to be PLACED" if p else "Likely NOT to be PLACED")
 st.metric("Estimated placement probability",f"{model.predict_proba(x)[0][1]:.1%}")
