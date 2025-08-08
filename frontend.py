import streamlit as st
import pandas as pd
import requests
import plotly.express as pl

st.set_page_config(page_title="Sales Forecasting and Inventory Management", layout="wide")
st.title("Sales Forecasting and Inventory Management")

tab1, tab2, tab3 = st.tabs(["Forecasting", "Inventory Management", "Sentiment Analysis"])

# ------------------------ Tab 1: Forecasting ------------------------
with tab1:
    st.header("📈 Future Sales Forecasting")

    product_id = st.text_input("Enter Product ID for Forecasting:")

    if st.button("Get Forecast"):
        res = requests.get(f"http://127.0.0.1:8000/forecast/{product_id}")
        
        if res.status_code == 200:
            df = pd.DataFrame(res.json())
            st.success("Forecast Data Loaded Successfully!")
            fig = pl.line(df, x="ds", y="yhat", title="📊 Next 30 Days Forecast")
            st.plotly_chart(fig)
        else:
            st.error("Failed to fetch forecast. Please check Product ID.")
    # Removed invalid second else

# ------------------------ Tab 2: Inventory ------------------------
with tab2:
    st.header("📦 Inventory Details")

    prdid = st.text_input("Enter the product ID:")

    if st.button("Give Inventory Details"):
        res = requests.get(f"http://127.0.0.1:8000/Inventory/{prdid}")
        if res.status_code == 200:
            response = res.json()
            st.write(f"Product ID: {prdid}")
            st.write("Current Quantity:", response.get("Current Quantity", "N/A"))
            st.write("Daily Avg:", response.get("Daily Avg", "N/A"))
            st.write("Reorder Quantity:", response.get("Reorder Quantity", "N/A"))
        else:
            st.error("Failed to fetch inventory details. Check Product ID.")
