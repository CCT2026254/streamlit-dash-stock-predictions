from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# set the browser tab title and use a wide layout so the dashboard fits on one screen
st.set_page_config(page_title="Ireland Agricultural Peer Dashboard", layout="wide")

st.set_page_config(page_title="Stock Price Forecast Dashboard", page_icon="📈", layout="wide", initial_sidebar_state="collapsed")

DATA_DIR = Path(__file__).parent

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
st.caption("Historical prices, held-out test predictions and forward forecasts from ARIMAX and multivariate GRU models")

available_tickers = sorted(data["history"]["ticker"].unique())
ticker = st.pills(
    "Company",
    options=available_tickers,
    default=available_tickers[0],
    format_func=lambda x: f"{x} · {TICKER_NAMES.get(x, x)}",
    selection_mode="single",
)

history = (data["history"][data["history"]["ticker"] == ticker].sort_values("date").copy())

arimax_forward = data["arimax_forward"]
arimax_forward = arimax_forward[arimax_forward["Ticker"] == ticker].copy()
gru_forward = data["gru_forward"]
gru_forward = gru_forward[gru_forward["Ticker"] == ticker].copy()

forecast_origins = pd.concat([arimax_forward["Forecast_Origin"], gru_forward["Forecast_Origin"]], ignore_index=True,).dropna()
forecast_origin = forecast_origins.max() if not forecast_origins.empty else None

if forecast_origin is not None:
    st.caption(
        f"Selected company: **{TICKER_NAMES.get(ticker, ticker)}** · "
        f"Historical data through **{history['date'].max():%d %b %Y}** · "
        f"Forecast origin **{forecast_origin:%d %b %Y}**"
    )

if forecast_origin is not None and forecast_origin < pd.Timestamp.today().normalize():
    st.warning(
        f"These are historical forward forecasts generated from "
        f"{forecast_origin:%d %B %Y}, not live market predictions"
    )



# Historical price chart
st.subheader("Historical closing price")
fig_history = go.Figure()
fig_history.add_trace(
    go.Scatter(
        x=history["date"],
        y=history["Close"],
        mode="lines",
        name="Close",
        line=dict(width=2),
        hovertemplate="%{x|%d %b %Y}<br>Close: $%{y:.2f}<extra></extra>",
    )
)
fig_history.update_layout(
    height=260,
    margin=dict(l=10, r=10, t=10, b=10),
    xaxis_title=None,
    yaxis_title="Close price (USD)",
    hovermode="x unified",
    legend=dict(orientation="h", y=1.12, x=0),
)
st.plotly_chart(fig_history, use_container_width=True, config={"displayModeBar": False})



# Forward forecasts: 3 horizons x 2 models
st.subheader("Forward forecasts")
st.caption(
    f"Forecasted closing prices from the {forecast_origin:%d %b %Y} origin (ARIMAX on the left and multivariate GRU on the right)"
    if forecast_origin is not None
    else "Forecasted closing prices from each model"
)

model_cols = st.columns(2)
for model_col, model_name, forecast_data in [
    (model_cols[0], "ARIMAX", arimax_forward),
    (model_cols[1], "Multivariate GRU", gru_forward),
]:
    with model_col:
        st.markdown(f"**{model_name}**")
        horizon_cols = st.columns(3)
        for card_col, horizon in zip(horizon_cols, HORIZONS):
            with card_col:
                forecast_row = forecast_data[forecast_data["Horizon"] == horizon]
                with st.container(border=True):
                    st.caption(f"{horizon}-day")
                    if not forecast_row.empty:
                        value = forecast_row.iloc[0]["Forecast_Close"]
                        st.metric(label="Forecast Close", value=f"${value:,.2f}")
                    else:
                        st.metric(label="Forecast Close", value="—")



arimax_pred = data["arimax_predictions"]
arimax_pred = arimax_pred[arimax_pred["Ticker"] == ticker].copy()
gru_pred = data["gru_predictions"]
gru_pred = gru_pred[gru_pred["Ticker"] == ticker].copy()



# Test-set predictions: three horizons side by side
st.subheader("Held-out test predictions")
st.caption("Each panel compares actual closing prices with the ARIMAX and multivariate GRU predictions for that forecast horizon")

chart_cols = st.columns(3)
for col, horizon in zip(chart_cols, HORIZONS):
    with col:
        fig = go.Figure()

        a = arimax_pred[arimax_pred["Horizon"] == horizon].sort_values("Target_Date")
        g = gru_pred[gru_pred["Horizon"] == horizon].sort_values("Target_Date")

        # Actual values come from each model's own test dates. Use the same
        # visual style and a single legend entry because both represent Close.
        if not a.empty:
            fig.add_trace(go.Scatter(x=a["Target_Date"], y=a["Actual"], mode="lines", name="Actual", line=dict(color="#777777", width=1.5), legendgroup="actual"))
            fig.add_trace(go.Scatter( x=a["Target_Date"], y=a["Forecast"], mode="lines", name="ARIMAX", line=dict(color="#2878B5", width=2)))
        if not g.empty:
            fig.add_trace(go.Scatter(x=g["Target_Date"], y=g["Actual"], mode="lines", name="Actual", line=dict(color="#777777", width=1.5), legendgroup="actual", showlegend=False))
            fig.add_trace(go.Scatter(x=g["Target_Date"], y=g["Forecast"], mode="lines", name="GRU", line=dict(color="#E07A2D", width=2)))

        fig.update_layout(
            title=dict(text=f"{horizon}-trading-day horizon", x=0.02, xanchor="left", y=0.98, yanchor="top",),
            height=300,
            margin=dict(l=5, r=5, t=100, b=5),
            xaxis_title=None,
            yaxis_title="Close (USD)",
            hovermode="x unified",
            showlegend=(horizon == 1),
            legend=dict(orientation="h", y=1.10, yanchor="bottom", x=0, font=dict(size=9),),
        )
        fig.update_xaxes(tickformat="%d %b")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})



arimax_metrics = data["arimax_metrics"]
arimax_metrics = arimax_metrics[arimax_metrics["Ticker"] == ticker].copy()
gru_metrics = data["gru_metrics"]
gru_metrics = gru_metrics[gru_metrics["Ticker"] == ticker].copy()



# Test-set metrics and interpretation
st.subheader("Test-set performance")
st.caption("Lower MAE and RMSE indicate smaller prediction errors")

metrics_rows = []
for h in HORIZONS:
    am = arimax_metrics[arimax_metrics["Horizon"] == h]
    gm = gru_metrics[gru_metrics["Horizon"] == h]

    if not am.empty:
        row = am.iloc[0]
        metrics_rows.append({
            "Horizon": f"{h}-day",
            "Model": "ARIMAX",
            "MAE": row["MAE"],
            "RMSE": row["RMSE"],
        })
    if not gm.empty:
        row = gm.iloc[0]
        metrics_rows.append({
            "Horizon": f"{h}-day",
            "Model": "Multivariate GRU",
            "MAE": row["MAE"],
            "RMSE": row["RMSE"],
        })

metrics_display = pd.DataFrame(metrics_rows)
if not metrics_display.empty:
    st.dataframe(
        metrics_display.style.format({
            "MAE": "{:.3f}",
            "RMSE": "{:.3f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

# Interpret the selected company's actual exported metrics
interpretation = []
for h in HORIZONS:
    am = arimax_metrics[arimax_metrics["Horizon"] == h]
    gm = gru_metrics[gru_metrics["Horizon"] == h]
    if am.empty or gm.empty:
        continue

    ar, gr = am.iloc[0], gm.iloc[0]
    mae_winner = "ARIMAX" if ar["MAE"] < gr["MAE"] else "GRU"
    rmse_winner = "ARIMAX" if ar["RMSE"] < gr["RMSE"] else "GRU"

    if mae_winner == rmse_winner:
        interpretation.append(
            f"At the **{h}-day horizon**, **{mae_winner}** performs better "
            f"on both MAE and RMSE."
        )
    else:
        interpretation.append(
            f"At the **{h}-day horizon**, results are mixed: "
            f"**{mae_winner}** has lower MAE, while **{rmse_winner}** has lower RMSE."
        )

if interpretation:
    st.markdown("**What the metrics indicate**")
    st.markdown(" ".join(interpretation))

st.divider()
