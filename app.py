
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.optimize import minimize

st.set_page_config(page_title="AI Portfolio Optimization", page_icon="📈", layout="wide")

st.title("📈 AI-Assisted Portfolio Optimization")
st.markdown(
"""
This dashboard forecasts next-day stock returns using **Random Forest Regression**
and recommends an optimal portfolio allocation using **Modern Portfolio Theory (MPT)**.
"""
)

stocks = [
    "RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS",
    "SBIN.NS","LT.NS","ITC.NS","BHARTIARTL.NS","HINDUNILVR.NS"
]

@st.cache_data
def download_data():
    data = yf.download(
        stocks,
        start="2018-01-01",
        end="2025-01-01",
        auto_adjust=True,
        progress=False
    )
    return data

def create_features(close_series, volume_series):
    df = pd.DataFrame()
    df["Close"] = close_series
    df["Volume"] = volume_series

    df["Return"] = df["Close"].pct_change()
    df["MA10"] = df["Close"].rolling(10).mean()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA50"] = df["Close"].rolling(50).mean()
    df["Volatility"] = df["Return"].rolling(20).std()
    df["Momentum"] = df["Close"] - df["Close"].shift(10)
    df["VolumeChange"] = df["Volume"].pct_change()
    df["Lag1"] = df["Return"].shift(1)
    df["Lag2"] = df["Return"].shift(2)
    df["Lag3"] = df["Return"].shift(3)
    df["Target"] = df["Return"].shift(-1)

    return df.dropna()

with st.spinner("Downloading market data and training models..."):
    data = download_data()

    close = data["Close"]
    volume = data["Volume"]
    returns = close.pct_change().dropna()

    results = []
    predicted_returns = []

    for stock in stocks:

        df = create_features(close[stock], volume[stock])

        X = df.drop(columns=["Target"])
        y = df["Target"]

        split = int(len(df) * 0.8)

        X_train = X.iloc[:split]
        X_test = X.iloc[split:]
        y_train = y.iloc[:split]
        y_test = y.iloc[split:]

        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, pred))
        mae = mean_absolute_error(y_test, pred)
        r2 = r2_score(y_test, pred)

        predicted_returns.append(pred[-1])

        results.append({
            "Stock": stock,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2,
            "Predicted Return": pred[-1]
        })

results_df = pd.DataFrame(results)

cov_matrix = returns.cov()
expected_returns = np.array(predicted_returns)

def portfolio_return(weights):
    return np.sum(weights * expected_returns)

def portfolio_risk(weights):
    return np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

def negative_sharpe(weights):
    return -(portfolio_return(weights) / portfolio_risk(weights))

n = len(stocks)
initial = np.ones(n) / n
constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
bounds = tuple((0, 1) for _ in range(n))

opt = minimize(
    negative_sharpe,
    initial,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints
)

weights = opt.x

allocation = pd.DataFrame({
    "Stock": stocks,
    "Weight": weights
}).sort_values("Weight", ascending=False)

port_return = portfolio_return(weights)
port_risk = portfolio_risk(weights)
sharpe = port_return / port_risk

c1, c2, c3 = st.columns(3)

c1.metric("Expected Return", f"{port_return:.4f}")
c2.metric("Portfolio Risk", f"{port_risk:.4f}")
c3.metric("Sharpe Ratio", f"{sharpe:.4f}")

st.divider()

st.subheader("Model Performance")
st.dataframe(results_df.round(4), use_container_width=True)

st.subheader("Predicted Returns")

fig, ax = plt.subplots(figsize=(10,4))
ax.bar(results_df["Stock"], results_df["Predicted Return"])
plt.xticks(rotation=45)
plt.tight_layout()
st.pyplot(fig)

st.subheader("Optimal Portfolio Allocation")
st.dataframe(allocation.round(4), use_container_width=True)

fig2, ax2 = plt.subplots(figsize=(7,7))
ax2.pie(
    allocation["Weight"],
    labels=allocation["Stock"],
    autopct="%1.1f%%"
)
ax2.set_title("Portfolio Allocation")
st.pyplot(fig2)

st.subheader("Efficient Frontier")

num_portfolios = 3000
risk = []
ret = []
sr = []

for _ in range(num_portfolios):
    w = np.random.random(n)
    w /= np.sum(w)
    risk.append(portfolio_risk(w))
    ret.append(portfolio_return(w))
    sr.append(portfolio_return(w)/portfolio_risk(w))

fig3, ax3 = plt.subplots(figsize=(8,5))
sc = ax3.scatter(risk, ret, c=sr, cmap="viridis", s=8)
ax3.scatter(port_risk, port_return, color="red", marker="*", s=250)
ax3.set_xlabel("Risk")
ax3.set_ylabel("Expected Return")
ax3.set_title("Efficient Frontier")
plt.colorbar(sc, ax=ax3, label="Sharpe Ratio")
st.pyplot(fig3)

st.success("Portfolio optimization completed successfully.")
