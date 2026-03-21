import streamlit as st
import pickle
import os
import pandas as pd
import numpy as np

# ==========================================================
#  STEP 1 — PAGE SETUP
# ==========================================================
st.set_page_config(page_title="Revenue AI Agent", layout="centered")
st.title("Mahaboob Shaik - REVENUE AI AGENT")  
st.write("Predicting customer value using Random Forest Regression")

# ==========================================================
#  STEP 2 — LOAD MODEL + FEATURES
# ==========================================================
# Path is direct because 'models' is inside your 'app' folder
MODEL_PATH = "models/model.pkl"
FEATURE_PATH = "models/features.pkl"

@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(FEATURE_PATH):
        return None, None
    
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(FEATURE_PATH, "rb") as f:
        features = pickle.load(f)
    return model, features

model, feature_columns = load_artifacts()

if model is None:
    st.error("❌ Model files not found in /app/models/. Please check your folder structure.")
    st.stop()
else:
    st.success("✅ AI Model & Features Loaded Successfully!")

# ==========================================================
#  STEP 3 — USER INPUTS (Aligned with your Notebook)
# ==========================================================
st.subheader("📊 Customer Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Customer Age", min_value=18, max_value=100, value=25)
    total_spend = st.number_input("Total Spend to Date (£)", min_value=0.0, value=500.0)
    num_transactions = st.number_input("Total Transactions", min_value=1, value=10)

with col2:
    tenure_months = st.number_input("Tenure (Months)", min_value=1, value=12)
    last_login_days = st.number_input("Days Since Last Login", min_value=0, value=5)

# ==========================================================
#  STEP 4 — PREDICTION LOGIC
# ==========================================================
if st.button("🚀 Predict Revenue"):
    try:
        # 1. Create a blank DataFrame with all training columns (handles One-Hot encoding)
        input_df = pd.DataFrame(columns=feature_columns)
        input_df.loc[0] = 0  # Initialize with zeros

        # 2. Fill Base Features (Mapping UI names to CSV names)
        if "age" in input_df.columns: input_df["age"] = age
        if "total_spend" in input_df.columns: input_df["total_spend"] = total_spend
        if "num_transactions" in input_df.columns: input_df["num_transactions"] = num_transactions
        if "tenure_months" in input_df.columns: input_df["tenure_months"] = tenure_months
        if "last_login_days" in input_df.columns: input_df["last_login_days"] = last_login_days

        # 3. Calculate Engineered Features (MATCHING YOUR NOTEBOOK LOGIC)
        # spend_per_transaction
        if "spend_per_transaction" in input_df.columns:
            input_df["spend_per_transaction"] = total_spend / (num_transactions + 1)
        
        # activity_score
        if "activity_score" in input_df.columns:
            input_df["activity_score"] = num_transactions / (tenure_months + 1)
            
        # engagement_ratio
        if "engagement_ratio" in input_df.columns:
            input_df["engagement_ratio"] = last_login_days / (tenure_months + 1)

        # customer_value_score (The 'Golden' Feature)
        if "customer_value_score" in input_df.columns:
            input_df["customer_value_score"] = (total_spend * num_transactions) / (tenure_months + 1)

        # 4. Make Prediction
        prediction = model.predict(input_df)[0]

        # ==========================================================
        #  STEP 5 — RESULTS DISPLAY
        # ==========================================================
        st.divider()
        st.metric(label="Predicted Target Revenue", value=f"£{prediction:,.2f}")

        # Business Logic Labels
        if prediction > 200:
            st.success("💎 HIGH VALUE LEAD: Recommended for VIP Loyalty Program.")
        elif prediction > 50:
            st.info("⭐ POTENTIAL GROWTH: Recommended for targeted email campaign.")
        else:
            st.warning("📉 LOW VALUE: Monitor for churn.")

    except Exception as e:
        st.error("🚨 Prediction Error: There is a mismatch between your UI and the Model's expected columns.")
        st.write(f"Error Details: {e}")