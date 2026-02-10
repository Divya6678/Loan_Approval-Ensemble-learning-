import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier

st.title("Loan Approval Prediction using Ensemble Learning")

# Load dataset
df = pd.read_csv("loan_approval_dataset.csv")

# Clean column names and string values
df.columns = df.columns.str.strip().str.lower()
df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)

# Map target column safely
df["loan_status"] = df["loan_status"].map({"Approved": 1, "Rejected": 0})

# Drop ID column
df = df.drop("loan_id", axis=1)

X = df.drop("loan_status", axis=1)
y = df["loan_status"]

# Encode categorical columns
le = LabelEncoder()
for col in ["education", "self_employed"]:
    X[col] = le.fit_transform(X[col])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Models
rf = RandomForestClassifier(random_state=42)
gb = GradientBoostingClassifier(random_state=42)

# Ensemble model
model = VotingClassifier(
    estimators=[('rf', rf), ('gb', gb)],
    voting='hard'
)

model.fit(X_train, y_train)

# UI
st.subheader("Enter Applicant Details")

user_input = {
    "no_of_dependents": st.number_input("No of Dependents", 0, 10, 1),
    "education": st.selectbox("Education", ["Graduate", "Not Graduate"]),
    "self_employed": st.selectbox("Self Employed", ["Yes", "No"]),
    "income_annum": st.number_input("Annual Income", 0, 10000000, 500000),
    "loan_amount": st.number_input("Loan Amount", 0, 10000000, 200000),
    "loan_term": st.number_input("Loan Term (Months)", 0, 480, 120),
    "cibil_score": st.number_input("CIBIL Score", 300, 900, 700),
    "residential_assets_value": st.number_input("Residential Assets Value", 0, 10000000, 100000),
    "commercial_assets_value": st.number_input("Commercial Assets Value", 0, 10000000, 100000),
    "luxury_assets_value": st.number_input("Luxury Assets Value", 0, 10000000, 50000),
    "bank_asset_value": st.number_input("Bank Asset Value", 0, 10000000, 50000),
}

input_df = pd.DataFrame([user_input])

# Encode categorical inputs
input_df["education"] = le.fit_transform(input_df["education"])
input_df["self_employed"] = le.fit_transform(input_df["self_employed"])

if st.button("Predict Loan Status"):
    pred = model.predict(input_df)
    st.success("✅ Loan Approved" if pred[0] == 1 else "❌ Loan Rejected")
