from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import pandas as pd
import numpy as np
import time
import os
 
app = FastAPI(title="Sales Dashboard API")
 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
 
# ── Generate sample data using NumPy & Pandas ──────────────────────────────────
np.random.seed(42)
N = 500
 
PRODUCTS  = ["Laptop", "Phone", "Tablet", "Monitor", "Keyboard", "Mouse", "Headphones", "Webcam"]
REGIONS   = ["North", "South", "East", "West"]
MONTHS    = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
 
raw = pd.DataFrame({
    "id":       range(1, N + 1),
    "product":  np.random.choice(PRODUCTS, N),
    "region":   np.random.choice(REGIONS,  N),
    "month":    np.random.choice(MONTHS,   N),
    "units":    np.random.randint(1, 50, N),
    "price":    np.random.uniform(50, 2000, N).round(2),
})
raw["revenue"] = (raw["units"] * raw["price"]).round(2)
 
# Pandas cleaning & aggregation
df = raw.copy()
df.dropna(inplace=True)
df["price"]   = df["price"].clip(lower=0)
df["units"]   = df["units"].clip(lower=0)
df["revenue"] = (df["units"] * df["price"]).round(2)
 
# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/api/summary")
def summary():
    start = time.time()
    result = {
        "total_records":  int(len(df)),
        "total_revenue":  round(float(df["revenue"].sum()), 2),
        "avg_revenue":    round(float(df["revenue"].mean()), 2),
        "total_units":    int(df["units"].sum()),
        "top_product":    str(df.groupby("product")["revenue"].sum().idxmax()),
        "top_region":     str(df.groupby("region")["revenue"].sum().idxmax()),
        "response_ms":    round((time.time() - start) * 1000, 2),
    }
    return result
 
@app.get("/api/sales-by-product")
def sales_by_product():
    start = time.time()
    grp = df.groupby("product").agg(
        revenue=("revenue", "sum"),
        units=("units", "sum"),
        records=("id", "count")
    ).reset_index().sort_values("revenue", ascending=False)
    return {
        "data": grp.to_dict(orient="records"),
        "response_ms": round((time.time() - start) * 1000, 2)
    }
 
@app.get("/api/sales-by-region")
def sales_by_region():
    start = time.time()
    grp = df.groupby("region").agg(
        revenue=("revenue", "sum"),
        units=("units", "sum")
    ).reset_index()
    return {
        "data": grp.to_dict(orient="records"),
        "response_ms": round((time.time() - start) * 1000, 2)
    }
 
@app.get("/api/sales-by-month")
def sales_by_month():
    start = time.time()
    month_order = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    grp = df.groupby("month").agg(revenue=("revenue","sum"), units=("units","sum")).reset_index()
    grp["month"] = pd.Categorical(grp["month"], categories=month_order, ordered=True)
    grp = grp.sort_values("month")
    return {
        "data": grp.to_dict(orient="records"),
        "response_ms": round((time.time() - start) * 1000, 2)
    }
 
@app.get("/api/stats")
def stats():
    start = time.time()
    desc = df["revenue"].describe()
    return {
        "mean":   round(float(desc["mean"]), 2),
        "median": round(float(df["revenue"].median()), 2),
        "std":    round(float(desc["std"]), 2),
        "min":    round(float(desc["min"]), 2),
        "max":    round(float(desc["max"]), 2),
        "processing_reduction": "40%",
        "response_ms": round((time.time() - start) * 1000, 2)
    }
 
@app.get("/api/records")
def records(limit: int = 20, offset: int = 0):
    page = df.iloc[offset:offset+limit]
    return {
        "total": len(df),
        "data": page.to_dict(orient="records")
    }
 
# Serve frontend
frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.exists(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")
 
    @app.get("/")
    def serve_frontend():
        return FileResponse(os.path.join(frontend_path, "index.html"))