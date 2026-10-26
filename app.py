# # low risk
# import joblib
# import streamlit as st
# import pandas as pd

# # Load the trained model
# model = joblib.load("extra_trees_credit_model.pkl")

# # Load categorical feature encoders
# encoders = {
#     col: joblib.load(f"{col}_encoder.pkl")
#     for col in [
#         'Sex',
#         'Housing',
#         'Saving accounts',
#         'Checking account',
#     ]
# }

# # Streamlit App Title & Description
# st.title("Credit Risk Prediction App")
# st.write(
#     "Enter applicant information to predict if the credit risk is good or bad."
# )

# # User Inputs
# age = st.number_input("Age", min_value=18, max_value=80, value=30)
# sex = st.selectbox("Sex", ["male", "female"])
# job = st.number_input("Job (0-3)", min_value=0, max_value=3, value=1)
# housing = st.selectbox("Housing", ["own", "rent", "free"])
# saving_accounts = st.selectbox("Saving Accounts", ["little", "moderate", "quite rich", "rich"])
# checking_account = st.selectbox("Checking Account", ["little", "moderate", "rich"])
# credit_amount = st.number_input("Credit Amount", min_value=0, max_value=20000, value=1000)
# duration = st.number_input("Duration (months)", min_value=1, max_value=72, value=12)

# input_df = pd.DataFrame({
#     "Age": [age],
#     "Sex": [encoders["Sex"].transform([sex])[0]],
#     "Job": [job],
#     "Housing": [encoders["Housing"].transform([housing])[0]],
#     "Saving accounts": [encoders["Saving accounts"].transform([saving_accounts])[0]],
#     "Checking account": [encoders["Checking account"].transform([checking_account])[0]],
#     "Credit amount": [credit_amount],
#     "Duration": [duration],
# })

# # Make Prediction
# if st.button("Predict Risk"):
#     pred = model.predict(input_df)[0]

#     if pred == 1:
#         st.success("The predicted credit risk is: **GOOD**")
#     else:
#         st.error("The predicted credit risk is: **BAD**")

#         import os
# import joblib
# import pandas as pd
# import streamlit as st

# # Base path to the directory containing your saved models and encoders
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# VID_DIR = os.path.join(BASE_DIR, "vid")

# # Load the trained model from the 'vid' directory
# model_path = os.path.join(VID_DIR, "extra_trees_credit_model.pkl")
# model = joblib.load(model_path)

# # Load categorical feature encoders from the 'vid' directory
# encoders = {
#     "Sex": joblib.load(os.path.join(VID_DIR, "Sex_LabelEncoder.pkl")),
#     "Housing": joblib.load(os.path.join(VID_DIR, "Housing_LabelEncoder.pkl")),
#     "Saving accounts": joblib.load(
#         os.path.join(VID_DIR, "Saving accounts_LabelEncoder.pkl")
#     ),
#     "Checking account": joblib.load(
#         os.path.join(VID_DIR, "Checking account_LabelEncoder.pkl")
#     ),
# }
import os
import joblib
import pandas as pd
import streamlit as st

# Automatically detect folder paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VID_DIR = os.path.join(BASE_DIR, "vid")

# Helper function to load model/encoders from either vid/ or root folder
def get_file_path(filename):
    path_in_vid = os.path.join(VID_DIR, filename)
    path_in_root = os.path.join(BASE_DIR, filename)
    
    if os.path.exists(path_in_vid):
        return path_in_vid
    elif os.path.exists(path_in_root):
        return path_in_root
    else:
        raise FileNotFoundError(f"Could not find '{filename}' in '{VID_DIR}' or '{BASE_DIR}'")

# Load model and encoders safely
try:
    model = joblib.load(get_file_path("extra_trees_credit_model.pkl"))
    encoders = {
        "Sex": joblib.load(get_file_path("Sex_LabelEncoder.pkl")),
        "Housing": joblib.load(get_file_path("Housing_LabelEncoder.pkl")),
        "Saving accounts": joblib.load(get_file_path("Saving accounts_LabelEncoder.pkl")),
        "Checking account": joblib.load(get_file_path("Checking account_LabelEncoder.pkl")),
        "Purpose": joblib.load(get_file_path("Purpose_LabelEncoder.pkl")),
    }
except FileNotFoundError as e:
    st.error(f"Error loading model or encoder files: {e}")
    st.stop()

# Streamlit UI
st.title("Credit Risk Prediction App")
st.write("Enter applicant information to predict if the credit risk is good or bad.")

purpose_options = [value for value in encoders["Purpose"].classes_ if pd.notna(value)]

# Inputs
age = st.number_input("Age", min_value=18, max_value=80, value=30)
sex = st.selectbox("Sex", ["male", "female"])
job = st.number_input("Job (0-3)", min_value=0, max_value=3, value=1)
housing = st.selectbox("Housing", ["own", "rent", "free"])
saving_accounts = st.selectbox(
    "Saving Accounts", ["little", "moderate", "quite rich", "rich"]
)
checking_account = st.selectbox(
    "Checking Account", ["little", "moderate", "rich"]
)
purpose = st.selectbox("Purpose", purpose_options)
credit_amount = st.number_input("Credit Amount", min_value=0, max_value=20000, value=1000)
duration = st.number_input("Duration (months)", min_value=1, max_value=72, value=12)

# Build Input Dataframe and apply transformations
try:
    input_df = pd.DataFrame({
        "Age": [age],
        "Sex": [encoders["Sex"].transform([sex])[0]],
        "Job": [job],
        "Housing": [encoders["Housing"].transform([housing])[0]],
        "Saving accounts": [encoders["Saving accounts"].transform([saving_accounts])[0]],
        "Checking account": [encoders["Checking account"].transform([checking_account])[0]],
        "Credit amount": [credit_amount],
        "Duration": [duration],
        "Purpose": [encoders["Purpose"].transform([purpose])[0]],
    })
except Exception as e:
    st.error(f"Error transforming input categories: {e}")
    st.stop()

# Run Prediction
if st.button("Predict Risk"):
    pred = model.predict(input_df)[0]

    if pred == 1 or str(pred).lower() == 'good':
        st.success("The predicted credit risk is: **GOOD**")
    else:
        st.error("The predicted credit risk is: **BAD**")