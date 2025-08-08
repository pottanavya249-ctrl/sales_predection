from fastapi import FastAPI
from pydantic import BaseModel
from pymongo import MongoClient
from prophet import Prophet
import pandas as pd
import json
from transformers import pipeline
from bson.json_util import dumps
from datetime import datetime

# MongoDB setup
client = MongoClient("mongodb://localhost:27017/")
database = client["supply_chain_db"]
collection = database["sales_data"]

# Sentiment model
sentiment_analyzer = pipeline("sentiment-analysis")

# FastAPI app
app = FastAPI()


@app.get("/forecast/{product_id}")
def forecasting(product_id: str):
    data = list(collection.find({"product_id": product_id}))
    if not data:
        return {"error": "Product ID not found"}

    df = pd.DataFrame(data)

    # Ensure proper date parsing
    df["date"] = pd.to_datetime(df["date"])
    
    # Check if sales_quantity exists
    if "sales_quantity" not in df.columns:
        return {"error": "Missing sales_quantity field in data"}

    df_prf = df[["date", "sales_quantity"]].rename(columns={"date": "ds", "sales_quantity": "y"})

    model = Prophet()
    model.fit(df_prf)
    future = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)
    result = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(30)

    return json.loads(result.to_json(orient="records", date_format="iso"))


@app.get("/invent/{product_id}")
def inventory(product_id: str):
    data = list(collection.find({"product_id": product_id}))
    if not data:
        return {"error": "Product ID not found"}

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])

    if "sales_quantity" not in df.columns or "inventory_level" not in df.columns:
        return {"error": "Missing required fields: sales_quantity or inventory_level"}

    df_prf = df[["date", "sales_quantity"]].rename(columns={"date": "ds", "sales_quantity": "y"})

    model = Prophet()
    model.fit(df_prf)
    future = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)

    lead_days = 5
    next_30d = forecast.tail(30)
    safety_stock = next_30d["yhat"].std() * 1.65
    avg_daily = next_30d["yhat"].mean()
    
    # Handle missing or non-numeric inventory level safely
    try:
        cur_qua = float(df.iloc[-1]["inventory_level"])
    except (KeyError, ValueError):
        return {"error": "Invalid or missing inventory_level in data"}

    rsp = (avg_daily * lead_days) + safety_stock
    needed_qua = rsp - cur_qua
    reorder_qua = max(0, round(needed_qua))

    return {
        "Product_ID": product_id,
        "Current Quantity": cur_qua,
        "Daily Avg": round(avg_daily, 2),
        "Reorder Quantity": reorder_qua
    }


class SentimentInput(BaseModel):
    text: str

@app.post("/analysis")
def analysis(payload: SentimentInput):
    result = sentiment_analyzer(payload.text)
    label = result[0]["label"]

    if label == "POSITIVE":
        fd = "Positive sentiment detected."
    elif label == "NEGATIVE":
        fd = "Negative sentiment detected."
    else:
        fd = "Neutral sentiment detected."

    return {
        "text": payload.text,
        "Sentiment": label,
        "Statement": fd
    }
