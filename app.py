# Step 5: Streamlit dashboard. Run with: streamlit run app.py
import pandas as pd, numpy as np, joblib, streamlit as st

st.set_page_config(page_title="Store Sales Forecast", layout="wide")
F = ['store', 'item', 'year', 'month', 'dayofweek']

@st.cache_data
def load():
    hist = pd.read_csv("data/features.csv", parse_dates=["date"])
    test = pd.read_csv("data/test_predictions.csv", parse_dates=["date"])
    future = pd.read_csv("data/test.csv", parse_dates=["date"])  # Jan-Mar 2018, no sales
    for c, f in [("year", "year"), ("month", "month"), ("dayofweek", "dayofweek")]:
        future[c] = getattr(future.date.dt, f)
    return hist, test, future

@st.cache_resource
def model():
    return joblib.load("model.joblib")

hist, test, future = load()
m = model()

st.title("Store Item Sales Forecast")
st.caption("LightGBM on 5 years of daily sales, 10 stores x 50 items")

c1, c2 = st.columns(2)
store = c1.selectbox("Store", sorted(hist.store.unique()))
item = c2.selectbox("Item", sorted(hist.item.unique()))

h = hist[(hist.store == store) & (hist.item == item)]
t = test[(test.store == store) & (test.item == item)]
f = future[(future.store == store) & (future.item == item)].copy()
f["forecast"] = m.predict(f[F])

mae = np.mean(np.abs(t.sales - t.pred))
base = np.mean(np.abs(t.sales - t.baseline))
k1, k2, k3 = st.columns(3)
k1.metric("Model MAE (Oct-Dec 2017)", f"{mae:.2f}")
k2.metric("Baseline MAE", f"{base:.2f}")
k3.metric("Forecast total, Jan-Mar 2018", f"{f.forecast.sum():,.0f}")

st.subheader("Monthly sales history")
st.line_chart(h.set_index("date").sales.resample("MS").sum())

st.subheader("Test period: actual vs predicted (daily)")
st.line_chart(t.set_index("date")[["sales", "pred", "baseline"]])

st.subheader("Forecast: Jan-Mar 2018 (daily)")
st.line_chart(f.set_index("date")["forecast"])
