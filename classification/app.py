# app.py

import streamlit as st
import pandas as pd
import pickle

# Load model and columns
model = pickle.load(open("model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

st.set_page_config(page_title="High Shortfall Risk Predictor", layout="centered")

st.title("🚚 High Delivery Shortfall Risk Prediction")
st.write("Predict whether an order has high shortfall risk.")

# User Inputs
ordered_qty = st.number_input("Ordered Quantity", min_value=1, value=100)
unit_cost = st.number_input("Unit Cost", min_value=1, value=500000)
inventory_stock = st.number_input("Inventory Stock Quantity", min_value=0, value=50)

supplier = st.selectbox("Supplier", [
    "Supplier 1", "Supplier 2", "Supplier 3",
    "Supplier 4", "Supplier 5", "Supplier 6"
])

location = st.selectbox("Location", [
    "Tamilnadu", "Uttar Pradesh",
    "Rajasthan", "Karnataka",
    "West Bengal", "Maharashtra"
])

# Predict button
if st.button("Predict Risk"):

    # Create input dictionary
    input_data = {
        'Ordered Quantity': ordered_qty,
        'Unit Cost': unit_cost,
        'Inventory Stock Quantity': inventory_stock,
        'Supplier': supplier,
        'Location': location
    }

    # Convert to dataframe
    input_df = pd.DataFrame([input_data])

    # One-hot encode
    input_df = pd.get_dummies(input_df)

    # Align with training columns
    input_df = input_df.reindex(columns=columns, fill_value=0)

    # Prediction
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"⚠ HIGH Shortfall Risk (Probability: {probability:.2%})")
        st.write("Recommendation: Review inventory planning and supplier scheduling.")
    else:
        st.success(f"✅ LOW Shortfall Risk (Probability: {probability:.2%})")
        st.write("Order is likely to be fulfilled within acceptable limits.")