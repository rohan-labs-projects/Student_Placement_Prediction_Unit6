# Student Placement Prediction — CIE Activity 6

Beginner-level binary classification project using only Unit VI concepts. Dataset: 600 synthetic records with CGPA, aptitude, communication, internships, projects and binary placement target.

## Run locally
1. Install Python 3.10+. 2. Run `pip install -r requirements.txt`. 3. Run `streamlit run app.py`.

## Unit VI coverage
Train-test split (80:20), baseline DummyClassifier, Decision Tree vs Random Forest, accuracy/precision/recall/F1, 5-fold cross-validation, learning curve, error analysis, feature importance, GridSearchCV tuning, saved model with joblib, fixed random seeds and Streamlit deployment.

## Public deployment
Upload this folder to GitHub. At https://share.streamlit.io/ choose New app, select the repository and set main file to `app.py`. Deploy and copy the public URL into your submission form. This package does not contain a live public URL because deployment requires your GitHub/Streamlit account. Keep `outputs/placement_model.joblib` in the repository.

Synthetic data is for academic demonstration only, not real hiring decisions.
