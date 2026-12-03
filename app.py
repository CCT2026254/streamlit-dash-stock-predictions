from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# set the browser tab title and use a wide layout so the dashboard fits on one screen
st.set_page_config(page_title="Ireland Agricultural Peer Dashboard", layout="wide")

st.set_page_config(page_title="Stock Price Forecast Dashboard", page_icon="📈", layout="wide", initial_sidebar_state="collapsed")

DATA_DIR = Path(__file__).parent / "data" / "dashboard"

FILES = {
    "history": "dashboard_history.csv",
    "arimax_predictions": "arimax_predictions.csv",
    "arimax_metrics": "arimax_metrics.csv",
    "arimax_forward": "arimax_forward_forecasts.csv",
    "gru_predictions": "gru_test_predictions.csv",
    "gru_metrics": "gru_test_metrics.csv",
    "gru_forward": "gru_forward_forecasts.csv",
}

TICKER_NAMES = {
    "AAPL": "Apple",
    "AMZN": "Amazon",
    "BA": "Boeing",
    "DIS": "Disney",
    "MSFT": "Microsoft",
    "TSLA": "Tesla",
}
HORIZONS = [1, 3, 5]

@st.cache_data
def load_data():
    data = {}

    for key, filename in FILES.items():
        path = DATA_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")
        data[key] = pd.read_csv(path)

    # Parse dates once, at load time
    data["history"]["date"] = pd.to_datetime(data["history"]["date"])
    for key in ["arimax_predictions", "gru_predictions"]:
        data[key]["Target_Date"] = pd.to_datetime(data[key]["Target_Date"])
    for key in ["arimax_forward", "gru_forward"]:
        data[key]["Forecast_Origin"] = pd.to_datetime(data[key]["Forecast_Origin"])
    return data


# Load data
data = load_data()

# Add the main dashboard title
st.title("Stock Price Forecast Dashboard 📈")
# Add a short explanation so the user immediately understands the purpose of the dashboard
st.caption(
    "Historical prices, held-out test predictions and forward forecasts "
    "from ARIMAX and multivariate GRU models"
)