
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
import requests
# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="StockSense AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CUSTOM DARK THEME
# ==========================================

st.markdown("""
<style>
    :root {
        --bg: #07121f;
        --surface: #0d1b2b;
        --surface-raised: #12263a;
        --border: rgba(148, 181, 211, .16);
        --muted: #91a6bb;
        --text: #edf5fb;
        --teal: #36d6c2;
        --green: #43d19e;
        --red: #ff7185;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 82% 0%, rgba(35, 126, 133, .13), transparent 32%),
            linear-gradient(145deg, #07121f 0%, #091827 52%, #0b1b2a 100%);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(7, 18, 31, .88);
        border-bottom: 1px solid rgba(148, 181, 211, .08);
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1540px;
        padding: 2.1rem 2.4rem 3.5rem;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1a29 0%, #091522 100%);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] > div { padding: 1.6rem 1rem 1.2rem; }
    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        color: #8198ad;
        font-size: .72rem;
        font-weight: 750;
        letter-spacing: .12em;
        padding: 0 .35rem .65rem;
    }
    [data-testid="stSidebar"] [role="radiogroup"] { gap: .28rem; }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        border: 1px solid transparent;
        border-radius: 11px;
        padding: .62rem .72rem;
        transition: background .18s ease, border-color .18s ease;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(54, 214, 194, .07);
        border-color: rgba(54, 214, 194, .15);
    }
    [data-testid="stSidebar"] [role="radiogroup"] label[data-checked="true"] {
        background: linear-gradient(100deg, rgba(54, 214, 194, .16), rgba(54, 214, 194, .045));
        border-color: rgba(54, 214, 194, .28);
    }

    h1 {
        color: var(--text) !important;
        font-size: 2.25rem !important;
        font-weight: 780 !important;
        letter-spacing: -.045em;
        margin: 0 0 .25rem !important;
    }
    h2, h3 { color: var(--text) !important; letter-spacing: -.025em; }
    h2 { font-size: 1.35rem !important; font-weight: 720 !important; }
    h3 { font-size: 1.08rem !important; font-weight: 680 !important; }
    p, label, .stCaption { color: var(--muted); }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(20, 43, 62, .98), rgba(13, 31, 47, .98));
        border: 1px solid rgba(115, 160, 190, .2);
        border-radius: 16px;
        padding: 1.1rem 1.25rem;
        min-height: 112px;
        box-shadow: 0 12px 28px rgba(0, 0, 0, .14);
        position: relative;
        overflow: hidden;
    }
    [data-testid="stMetric"]:before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, var(--teal), rgba(54, 214, 194, 0));
        opacity: .75;
    }
    [data-testid="stMetricLabel"] {
        color: #9bb1c5 !important;
        font-size: .82rem !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        color: #f2f8fc !important;
        font-size: 1.85rem !important;
        font-weight: 760 !important;
        letter-spacing: -.035em;
    }
    [data-testid="stMetricDelta"] { font-size: .8rem; }

    [data-testid="stVerticalBlock"] { gap: .95rem; }
    [data-testid="stPlotlyChart"] {
        background: rgba(13, 29, 44, .72);
        border: 1px solid rgba(115, 160, 190, .16);
        border-radius: 16px;
        padding: .35rem .45rem .1rem;
        overflow: hidden;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--border);
        border-radius: 13px;
        overflow: hidden;
    }
    [data-testid="stSelectbox"] > div > div,
    [data-testid="stNumberInput"] > div > div {
        background: #10263a;
        border-color: rgba(115, 160, 190, .24);
        border-radius: 11px;
    }
    [data-testid="stExpander"] {
        border: 1px solid var(--border);
        border-radius: 13px;
        background: rgba(13, 29, 44, .55);
    }
    hr { border-color: rgba(148, 181, 211, .15) !important; }

    .eyebrow {
        color: var(--teal);
        text-transform: uppercase;
        letter-spacing: .17em;
        font-size: .68rem;
        font-weight: 800;
        margin-bottom: .48rem;
    }
    .page-subtitle {
        color: #9aafc1;
        font-size: .94rem;
        margin: .15rem 0 1.2rem;
        max-width: 850px;
        line-height: 1.55;
    }
    .section-note {
        color: #8299ad;
        font-size: .78rem;
        margin-top: -.55rem;
    }
    div.stButton > button {
        border-radius: 11px;
        border: 1px solid rgba(54, 214, 194, .35);
        background: linear-gradient(100deg, #12645f, #124b59);
        color: #f1fffc;
        font-weight: 700;
        padding: .55rem 1.1rem;
        transition: all .18s ease;
    }
    div.stButton > button:hover {
        border-color: rgba(54, 214, 194, .7);
        background: linear-gradient(100deg, #16766f, #155b68);
        color: white;
    }
    [data-testid="stAlert"] { border-radius: 13px; }
</style>
""", unsafe_allow_html=True)


def page_header(title, subtitle, eyebrow="STOCKSENSE AI"):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def render_chart(fig, height=None):
    """Apply a consistent compact chart style across every dashboard page."""
    layout = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#c8d6e5", size=11),
        margin=dict(l=42, r=24, t=48, b=42),
        autosize=True,
        hoverlabel=dict(
            bgcolor="#142943", bordercolor="#355575",
            font=dict(color="#f2f7ff")
        ),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"
        ),
        xaxis=dict(
            showgrid=False, zeroline=False,
            linecolor="#29425c", tickfont=dict(color="#91a4ba")
        ),
        yaxis=dict(
            showgrid=True, gridcolor="rgba(130,158,188,.13)",
            zeroline=False, tickfont=dict(color="#91a4ba")
        )
    )
    if height is not None:
        layout["height"] = height
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "responsive": True, "scrollZoom": False})


# ==========================================
# 3. LOAD PROJECT DATA
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = BASE_DIR / "Notebook"

FEATURES_PATH = NOTEBOOK_DIR / "stocksense_features.csv"
NIFTY_PATH = NOTEBOOK_DIR / "NIFTY 50.csv"


@st.cache_data
def load_data():

    df = pd.read_csv(FEATURES_PATH)
    df.columns = df.columns.str.strip()

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Close Price"] = pd.to_numeric(
        df["Close Price"], errors="coerce"
    )
    df["Daily Return"] = pd.to_numeric(
        df["Daily Return"], errors="coerce"
    )

    df = df.dropna(subset=["Date", "Symbol", "Close Price"])
    df = df.sort_values(["Symbol", "Date"]).copy()

    # Load existing NIFTY CSV from Notebook folder
    nifty = pd.read_csv(NIFTY_PATH)
    nifty.columns = nifty.columns.str.strip()

    # Supports both ISO dates and dates such as 27-Dec-2021
    nifty["Date"] = pd.to_datetime(
        nifty["Date"], errors="coerce"
    )

    nifty["Close"] = pd.to_numeric(
        nifty["Close"], errors="coerce"
    )

    nifty = nifty.dropna(subset=["Date", "Close"])
    nifty = nifty.sort_values("Date").drop_duplicates(
        subset=["Date"]
    ).copy()

    # NIFTY market features
    nifty["NIFTY Daily Return"] = (
        nifty["Close"].pct_change() * 100
    )

    nifty["NIFTY_Return_Lag_1"] = (
        nifty["NIFTY Daily Return"].shift(1)
    )

    nifty["NIFTY_Volatility_20"] = (
        nifty["NIFTY Daily Return"].rolling(20).std()
    )

    # Remove older copies of market-derived columns before merging.
    # Otherwise pandas creates *_x and *_y columns, causing KeyError
    # when the code later requests the original column names.
    market_feature_columns = [
        "NIFTY Daily Return",
        "NIFTY_Return_Lag_1",
        "NIFTY_Volatility_20",
        "Excess_Return_vs_NIFTY",
        "Rolling_Beta_60",
    ]
    df = df.drop(
        columns=[
            column for column in market_feature_columns
            if column in df.columns
        ],
        errors="ignore"
    )

    # Merge freshly calculated NIFTY features into stock data.
    nifty_features = nifty[
        [
            "Date",
            "NIFTY Daily Return",
            "NIFTY_Return_Lag_1",
            "NIFTY_Volatility_20"
        ]
    ]

    df = df.merge(
        nifty_features,
        on="Date",
        how="left",
        validate="many_to_one"
    )

    # Relative performance against NIFTY
    df["Excess_Return_vs_NIFTY"] = (
        df["Daily Return"] - df["NIFTY Daily Return"]
    )

    # Rolling beta for each stock
    df["Rolling_Beta_60"] = np.nan

    for symbol, group in df.groupby("Symbol", sort=False):

        stock_returns = group["Daily Return"] / 100
        market_returns = group["NIFTY Daily Return"] / 100

        rolling_cov = stock_returns.rolling(
            60, min_periods=30
        ).cov(market_returns)

        rolling_var = market_returns.rolling(
            60, min_periods=30
        ).var()

        df.loc[group.index, "Rolling_Beta_60"] = (
            rolling_cov / rolling_var.replace(0, np.nan)
        )

    return df, nifty
try:
    df, nifty = load_data()

except Exception as e:
    st.error(f"Unable to load project data: {e}")
    st.stop()

# ==========================================
# 4. PORTFOLIO CALCULATIONS
# ==========================================

stocks = sorted(df["Symbol"].unique())

# Features expected by the trained FastAPI model (keep this order unchanged).
ML_FEATURES = ['Daily Return', 'SMA_5', 'SMA_20', 'SMA_50', 'EMA_5', 'EMA_20', 'EMA_50', 'RSI_14', 'MACD', 'MACD_Signal', 'MACD_Histogram', 'Volatility_5', 'Volatility_20', 'BB_Width', 'Return_Lag_1', 'Return_Lag_2', 'Return_Lag_3', 'Return_Lag_4', 'Return_Lag_5', 'Volume_Change_%', 'Volume_SMA_20', 'Relative_Volume', 'NIFTY Daily Return', 'NIFTY_Return_Lag_1', 'NIFTY_Volatility_20', 'Excess_Return_vs_NIFTY', 'Rolling_Beta_60']

API_URL = "http://127.0.0.1:8000"

returns = df.pivot(
    index="Date",
    columns="Symbol",
    values="Daily Return"
)

returns = returns.dropna(subset=stocks)

returns["Portfolio Return"] = returns[stocks].mean(axis=1)

returns["Portfolio Cumulative"] = (
    (1 + returns["Portfolio Return"] / 100).cumprod() - 1
) * 100

# Align portfolio with NIFTY dates
comparison = pd.merge(
    returns[["Portfolio Return"]],
    nifty[["Date", "NIFTY Daily Return"]],
    left_index=True,
    right_on="Date",
    how="inner"
)

comparison = comparison.reset_index(drop=True)
comparison = comparison.dropna().sort_values(by="Date")

comparison["Portfolio Cumulative"] = (
    (1 + comparison["Portfolio Return"] / 100).cumprod() - 1
) * 100

comparison["NIFTY Cumulative"] = (
    (1 + comparison["NIFTY Daily Return"] / 100).cumprod() - 1
) * 100

# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 📈 StockSense AI")
    st.markdown("<div style=\"color:#36d6c2;font-size:.66rem;font-weight:800;letter-spacing:.19em;margin-top:-.45rem;\">MARKET INTELLIGENCE</div>", unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">INDIAN EQUITY INTELLIGENCE</div>', unsafe_allow_html=True)
    st.caption("NSE · DATA SCIENCE PLATFORM")

    if st.button("↻ Refresh dashboard data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.caption("Run the daily updater first, then refresh this dashboard.")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Stock Analysis",
            "ML Predictions",
            "Actual vs Predictions",
            "Data Quality",
            "Model Evaluation",
            "Portfolio",
            "Risk Analytics",
            "Market Overview"
        ]
    )

    st.divider()

    st.caption("STOCKSENSE AI")
    st.caption("Data Science & Analytics Platform")

# ==========================================
# 6. DASHBOARD OVERVIEW
# ==========================================

if page == "Dashboard":

    page_header("Market Dashboard", "A clear view of Indian equity markets, portfolio performance and benchmark movement", "MARKET SNAPSHOT")

    st.divider()

    latest_date = df["Date"].max()
    latest_portfolio_return = returns["Portfolio Return"].iloc[-1]

    portfolio_total_return = returns["Portfolio Cumulative"].iloc[-1]

    if not comparison.empty:
        nifty_total_return = comparison["NIFTY Cumulative"].iloc[-1]
    else:
        nifty_total_return = 0

    # KPI CARDS
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Stocks Analysed",
        len(stocks)
    )

    col2.metric(
        "Latest Data",
        latest_date.strftime("%d %b %Y")
    )

    col3.metric(
        "Portfolio Return",
        f"{portfolio_total_return:.2f}%"
    )

    col4.metric(
        "NIFTY 50 Return",
        f"{nifty_total_return:.2f}%"
    )

    st.write("")

    # PORTFOLIO VS NIFTY CHART
    st.subheader("Portfolio Performance vs NIFTY 50")

    if not comparison.empty:

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=comparison["Date"],
            y=comparison["Portfolio Cumulative"],
            mode="lines",
            name="StockSense Portfolio",
            line=dict(color="#3B82F6", width=3)
        ))

        fig.add_trace(go.Scatter(
            x=comparison["Date"],
            y=comparison["NIFTY Cumulative"],
            mode="lines",
            name="NIFTY 50",
            line=dict(color="#F59E0B", width=3)
        ))

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#081326",
            plot_bgcolor="#0B1930",
            height=430,
            xaxis_title="Date",
            yaxis_title="Cumulative Return (%)",
            legend=dict(orientation="h", y=1.12),
            margin=dict(l=20, r=20, t=35, b=20)
        )

        render_chart(fig)

    # STOCK PERFORMANCE
    st.subheader("Individual Stock Performance")

    stock_performance = (
        (1 + returns[stocks] / 100).prod() - 1
    ) * 100

    stock_performance = stock_performance.sort_values(
        ascending=False
    )

    stock_fig = go.Figure(go.Bar(
        x=stock_performance.index,
        y=stock_performance.values,
        marker_color=[
            "#22C55E" if value >= 0 else "#EF4444"
            for value in stock_performance.values
        ]
    ))

    stock_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#081326",
        plot_bgcolor="#0B1930",
        height=350,
        xaxis_title="Stock",
        yaxis_title="Cumulative Return (%)"
    )

    render_chart(stock_fig)

    st.caption(
        "Historical analytics only. Model outputs and historical "
        "performance are not guaranteed future results."
    )


# ==========================================
# 7. STOCK ANALYSIS
# ==========================================

elif page == "Stock Analysis":

    page_header("Stock Analysis", "Explore price action, momentum and volatility indicators for an individual stock", "EQUITY RESEARCH")

    selected_stock = st.selectbox(
        "Select Stock",
        stocks
    )

    stock_df = df[
        df["Symbol"] == selected_stock
    ].sort_values("Date").copy()

    latest = stock_df.iloc[-1]

    # KPI CARDS
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Latest Close",
        f"₹{latest['Close Price']:,.2f}"
    )

    col2.metric(
        "Daily Return",
        f"{latest['Daily Return']:.2f}%"
    )

    col3.metric(
        "RSI (14)",
        f"{latest['RSI_14']:.2f}"
        if pd.notna(latest["RSI_14"]) else "N/A"
    )

    col4.metric(
        "MACD",
        f"{latest['MACD']:.2f}"
    )

    st.divider()

    # PRICE AND MOVING AVERAGES
    st.subheader("Price & Moving Averages")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=stock_df["Date"],
        y=stock_df["Close Price"],
        name="Close Price",
        line=dict(color="#FFFFFF", width=2)
    ))

    for column, color in [
        ("SMA_20", "#F59E0B"),
        ("SMA_50", "#EF4444"),
        ("EMA_20", "#22C55E")
    ]:
        fig.add_trace(go.Scatter(
            x=stock_df["Date"],
            y=stock_df[column],
            name=column,
            line=dict(color=color, width=1.5)
        ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#081326",
        plot_bgcolor="#0B1930",
        height=450,
        xaxis_title="Date",
        yaxis_title="Price (₹)",
        legend=dict(orientation="h", y=1.12)
    )

    render_chart(fig)

    indicator_left, indicator_right = st.columns(2, gap="large")

    with indicator_left:
        with indicator_left:
        # RSI
            st.subheader("Relative Strength Index (RSI)")

            rsi_fig = go.Figure()

            rsi_fig.add_trace(go.Scatter(
                x=stock_df["Date"],
                y=stock_df["RSI_14"],
                name="RSI 14",
                line=dict(color="#A78BFA", width=2)
            ))

            rsi_fig.add_hline(
                y=70,
                line_dash="dash",
                line_color="#EF4444"
            )

            rsi_fig.add_hline(
                y=30,
                line_dash="dash",
                line_color="#22C55E"
            )

            rsi_fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#081326",
                plot_bgcolor="#0B1930",
                height=300,
                yaxis_title="RSI",
                yaxis_range=[0, 100]
            )

            render_chart(rsi_fig)

    
    with indicator_right:
        # MACD
            st.subheader("MACD Analysis")

            macd_fig = go.Figure()

            macd_fig.add_trace(go.Scatter(
                x=stock_df["Date"],
                y=stock_df["MACD"],
                name="MACD",
                line=dict(color="#3B82F6", width=2)
            ))

            macd_fig.add_trace(go.Scatter(
                x=stock_df["Date"],
                y=stock_df["MACD_Signal"],
                name="Signal",
                line=dict(color="#F59E0B", width=2)
            ))

            macd_fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#081326",
                plot_bgcolor="#0B1930",
                height=300
            )

            render_chart(macd_fig)



    # BOLLINGER BANDS
    st.subheader("Bollinger Bands")

    bb_fig = go.Figure()

    bb_fig.add_trace(go.Scatter(
        x=stock_df["Date"],
        y=stock_df["BB_Upper"],
        name="Upper Band",
        line=dict(color="#EF4444", width=1)
    ))

    bb_fig.add_trace(go.Scatter(
        x=stock_df["Date"],
        y=stock_df["BB_Lower"],
        name="Lower Band",
        line=dict(color="#22C55E", width=1),
        fill="tonexty",
        fillcolor="rgba(59,130,246,0.08)"
    ))

    bb_fig.add_trace(go.Scatter(
        x=stock_df["Date"],
        y=stock_df["Close Price"],
        name="Close Price",
        line=dict(color="#FFFFFF", width=2)
    ))

    bb_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#081326",
        plot_bgcolor="#0B1930",
        height=350
    )

    render_chart(bb_fig)

    # HISTORICAL DATA
    with st.expander("View Historical Stock Data"):
        st.dataframe(
            stock_df[
                [
                    "Date", "Close Price", "Daily Return",
                    "SMA_20", "EMA_20", "RSI_14",
                    "MACD", "BB_Upper", "BB_Lower"
                ]
            ].sort_values("Date", ascending=False),
            use_container_width=True
        )

# ==========================================
# MACHINE LEARNING PREDICTIONS
# ==========================================

elif page == "ML Predictions":

    page_header(
        "ML Predictions",
        "Experimental next-trading-day direction and return estimates from the trained model",
        "MACHINE LEARNING"
    )

    st.warning(
        "These are experimental model estimates based on historical data. "
        "They are not reliable trading signals or investment advice."
    )

    missing_columns = [feature for feature in ML_FEATURES if feature not in df.columns]
    if missing_columns:
        st.error(f"The dataset is missing model features: {missing_columns}")
        st.stop()

    selected_stock = st.selectbox("Select Stock", stocks, key="ml_selected_stock")
    stock_ml = df[df["Symbol"] == selected_stock].sort_values("Date").copy()

    # Use the latest row that contains every feature required by the model.
    for feature in ML_FEATURES:
        stock_ml[feature] = pd.to_numeric(stock_ml[feature], errors="coerce")

    valid_rows = stock_ml.dropna(subset=ML_FEATURES)
    if valid_rows.empty:
        st.error("No complete feature row is available for this stock.")
        st.stop()

    latest_ml = valid_rows.iloc[-1]
    info1, info2, info3 = st.columns(3)
    info1.metric("Selected Stock", selected_stock)
    info2.metric("Latest Data Date", latest_ml["Date"].strftime("%d %b %Y"))
    info3.metric("Latest Close Price", f"₹{latest_ml['Close Price']:,.2f}")

    st.caption("The model uses the latest available feature values to estimate the next trading day's movement.")

    investment_amount = st.number_input(
        "Investment amount for illustration (₹)",
        min_value=100.0,
        value=10000.0,
        step=500.0,
        key="ml_investment_amount"
    )


    st.divider()
    st.subheader("Batch Prediction")
    st.caption(
        "Generate and record predictions for all available stocks in one click. "
        "Each stock uses its own latest complete feature row."
    )

    if st.button("Predict All Stocks", type="primary", key="predict_all_stocks"):
        batch_results = []
        progress = st.progress(0.0, text="Preparing stock predictions...")

        for index, symbol in enumerate(stocks, start=1):
            symbol_data = df[df["Symbol"] == symbol].sort_values("Date").copy()
            for feature in ML_FEATURES:
                symbol_data[feature] = pd.to_numeric(symbol_data[feature], errors="coerce")

            symbol_valid = symbol_data.dropna(subset=ML_FEATURES)
            if symbol_valid.empty:
                batch_results.append({
                    "Symbol": symbol,
                    "Latest Date": None,
                    "Direction": "Unavailable",
                    "Predicted Return (%)": None,
                    "Up Probability (%)": None,
                    "Down Probability (%)": None,
                    "History": "Not saved",
                    "Result": "No complete feature row",
                })
                progress.progress(index / len(stocks), text=f"Processed {symbol}")
                continue

            row = symbol_valid.iloc[-1]
            try:
                payload = {
                    "features": {feature: float(row[feature]) for feature in ML_FEATURES},
                    "symbol": symbol,
                    "prediction_date": pd.to_datetime(row["Date"]).strftime("%Y-%m-%d"),
                    "previous_close": float(row["Close Price"]),
                }
                batch_response = requests.post(
                    f"{API_URL}/predict",
                    json=payload,
                    timeout=30,
                )
                batch_response.raise_for_status()
                batch_prediction = batch_response.json()

                batch_direction = batch_prediction["predicted_direction"]
                batch_return = float(batch_prediction["predicted_return"])
                batch_probabilities = batch_prediction.get("direction_probabilities", {})
                return_direction = (
                    "Up" if batch_return > 0 else
                    "Down" if batch_return < 0 else "Flat"
                )
                disagreement = return_direction != batch_direction

                batch_results.append({
                    "Symbol": symbol,
                    "Latest Date": pd.to_datetime(row["Date"]).strftime("%d %b %Y"),
                    "Direction": batch_direction,
                    "Predicted Return (%)": round(batch_return, 4),
                    "Up Probability (%)": round(float(batch_probabilities.get("Up", 0.0)) * 100, 1),
                    "Down Probability (%)": round(float(batch_probabilities.get("Down", 0.0)) * 100, 1),
                    "History": batch_prediction.get("prediction_log_status", "Unknown"),
                    "Result": "Model disagreement" if disagreement else "Consistent",
                })
            except requests.exceptions.RequestException as error:
                batch_results.append({
                    "Symbol": symbol,
                    "Latest Date": pd.to_datetime(row["Date"]).strftime("%d %b %Y"),
                    "Direction": "Error",
                    "Predicted Return (%)": None,
                    "Up Probability (%)": None,
                    "Down Probability (%)": None,
                    "History": "Not saved",
                    "Result": str(error)[:120],
                })
            except (KeyError, TypeError, ValueError) as error:
                batch_results.append({
                    "Symbol": symbol,
                    "Latest Date": pd.to_datetime(row["Date"]).strftime("%d %b %Y"),
                    "Direction": "Error",
                    "Predicted Return (%)": None,
                    "Up Probability (%)": None,
                    "Down Probability (%)": None,
                    "History": "Not saved",
                    "Result": f"Invalid API response: {error}",
                })

            progress.progress(index / len(stocks), text=f"Processed {symbol}")

        progress.empty()
        batch_df = pd.DataFrame(batch_results)
        st.session_state["stock_sense_batch_predictions"] = batch_df

    if "stock_sense_batch_predictions" in st.session_state:
        st.markdown("**Latest batch prediction results**")
        st.dataframe(
            st.session_state["stock_sense_batch_predictions"],
            use_container_width=True,
            hide_index=True,
        )
        successful_count = int(
            (st.session_state["stock_sense_batch_predictions"]["Direction"].isin(["Up", "Down"])).sum()
        )
        st.caption(
            f"Successful predictions: {successful_count}/{len(st.session_state['stock_sense_batch_predictions'])}. "
            "Predictions are experimental estimates, not trading recommendations."
        )

    st.divider()

    if st.button("Generate Prediction", type="primary", key="generate_ml_prediction"):
        feature_payload = {feature: float(latest_ml[feature]) for feature in ML_FEATURES}

        try:
            response = requests.post(
                f"{API_URL}/predict",
                json={
                    "features": feature_payload,
                    "symbol": selected_stock,
                    "prediction_date": latest_ml["Date"].strftime("%Y-%m-%d"),
                    "previous_close": float(latest_ml["Close Price"]),
                },
                timeout=15
            )
            response.raise_for_status()
            prediction = response.json()

            direction = prediction["predicted_direction"]
            predicted_return = float(prediction["predicted_return"])
            probabilities = prediction.get("direction_probabilities", {})

            st.subheader("Model Output")
            result1, result2 = st.columns(2)
            result1.metric("Predicted Direction", direction)
            result2.metric("Predicted Next-Day Return", f"{predicted_return:+.3f}%")

            # The classifier and regressor are separate models and can disagree.
            regression_direction = "Up" if predicted_return > 0 else "Down" if predicted_return < 0 else "Flat"
            if regression_direction != direction:
                st.warning(
                    f"Model disagreement: the classifier predicts **{direction}**, "
                    f"while the regression estimate implies **{regression_direction}** "
                    f"({predicted_return:+.3f}%). Both raw model outputs are shown unchanged."
                )

            log_status = prediction.get("prediction_log_status", "metadata_not_provided")
            if log_status == "saved":
                st.success("This prospective prediction was saved to prediction history.")
            elif log_status == "already_exists":
                st.info("A prediction for this stock, date and model version is already recorded.")

            # Convert the predicted percentage return into an illustrative price/value estimate.
            latest_close = float(latest_ml["Close Price"])
            predicted_next_price = latest_close * (1 + predicted_return / 100)
            estimated_value = float(investment_amount) * (1 + predicted_return / 100)
            estimated_pnl = estimated_value - float(investment_amount)

            st.subheader("Estimated Money Outcome")
            money1, money2, money3 = st.columns(3)
            money1.metric("Estimated Next-Day Price", f"₹{predicted_next_price:,.2f}")
            money2.metric("Estimated Investment Value", f"₹{estimated_value:,.2f}")
            money3.metric(
                "Estimated Profit / Loss",
                f"₹{estimated_pnl:+,.2f}",
                delta=f"{predicted_return:+.3f}%"
            )

            if probabilities:
                st.subheader("Direction Probabilities")
                prob_left, prob_right = st.columns(2)
                prob_left.metric("Up", f"{float(probabilities.get('Up', 0.0)) * 100:.1f}%")
                prob_right.metric("Down", f"{float(probabilities.get('Down', 0.0)) * 100:.1f}%")
                st.progress(float(np.clip(probabilities.get(direction, 0.0), 0.0, 1.0)))

            st.caption(
                "Money figures are illustrative calculations from the model's predicted return, assuming the full "
                "amount is invested in this one stock. They exclude brokerage, taxes, slippage and other costs. "
                "They are not actual or guaranteed returns. Direction probabilities are model scores and may not be calibrated."
            )

        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to the FastAPI service. Make sure the backend is running at http://127.0.0.1:8000.")
        except requests.exceptions.Timeout:
            st.error("The prediction API took too long to respond. Please try again.")
        except requests.exceptions.HTTPError as error:
            detail = ""
            try:
                detail = response.json().get("detail", str(error))
            except ValueError:
                detail = str(error)
            st.error(f"Prediction API returned an error: {detail}")
        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Unexpected prediction response: {error}")


# ==========================================
# ACTUAL VS PREDICTIONS
# ==========================================

elif page == "Actual vs Predictions":

    page_header(
        "Actual vs Predictions",
        "Track recorded model forecasts against subsequently observed market prices",
        "PREDICTION TRACKER"
    )

    history_path = BASE_DIR / "backend" / "app" / "ml" / "artifacts" / "prediction_history.csv"

    if not history_path.exists():
        st.warning(f"Prediction history file was not found: {history_path}")
        st.info("Generate predictions from the ML Predictions page first. The API must be configured to save prediction history at the path above.")
    else:
        try:
            history = pd.read_csv(history_path)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Could not read prediction history: {error}")
            st.stop()

        required_history_columns = [
            "Prediction_ID", "Prediction_Date", "Target_Date", "Symbol",
            "Previous_Close", "Predicted_Return", "Predicted_Close",
            "Predicted_Direction", "Actual_Close", "Actual_Return",
            "Actual_Direction", "Absolute_Error", "Direction_Correct",
            "Model_Version", "Status"
        ]
        missing_history_columns = [c for c in required_history_columns if c not in history.columns]
        if missing_history_columns:
            st.error(f"Prediction history is missing required columns: {missing_history_columns}")
            st.stop()

        history["Prediction_Date"] = pd.to_datetime(history["Prediction_Date"], errors="coerce")
        history["Target_Date"] = pd.to_datetime(history["Target_Date"], errors="coerce")
        numeric_history_columns = [
            "Previous_Close", "Predicted_Return", "Predicted_Close",
            "Actual_Close", "Actual_Return", "Absolute_Error"
        ]
        for column in numeric_history_columns:
            history[column] = pd.to_numeric(history[column], errors="coerce")

        history["Status"] = history["Status"].fillna("Unknown").astype(str).str.strip().str.title()
        history["Symbol"] = history["Symbol"].fillna("Unknown").astype(str).str.strip()
        completed = history[history["Status"].eq("Completed")].copy()
        pending_count = int(history["Status"].eq("Pending").sum())
        completed_count = len(completed)

        total_col, pending_col, completed_col, accuracy_col = st.columns(4)
        total_col.metric("Total Predictions", len(history))
        pending_col.metric("Pending", pending_count)
        completed_col.metric("Completed", completed_count)

        if completed_count:
            direction_values = completed["Direction_Correct"].astype(str).str.strip().str.lower()
            correct_mask = direction_values.isin(["true", "1", "yes"])
            direction_accuracy = correct_mask.mean() * 100
            accuracy_col.metric("Directional Accuracy", f"{direction_accuracy:.2f}%")
        else:
            accuracy_col.metric("Directional Accuracy", "N/A")

        st.divider()

        # Always render a comparison chart. Pending records have no actual
        # close yet, so their Actual Close bar remains absent rather than
        # displaying a fabricated value.
        st.subheader("Predicted vs Actual Closing Price — All Stocks")
        chart_rows = history.dropna(subset=["Predicted_Close"]).copy()
        if not chart_rows.empty:
            chart_rows = (
                chart_rows.sort_values("Prediction_Date")
                .groupby("Symbol", as_index=False)
                .tail(1)
                .sort_values("Symbol")
            )
            comparison_fig = go.Figure()
            comparison_fig.add_trace(go.Bar(
                x=chart_rows["Symbol"],
                y=chart_rows["Predicted_Close"],
                name="Predicted Close",
                marker_color="#F59E0B"
            ))
            comparison_fig.add_trace(go.Bar(
                x=chart_rows["Symbol"],
                y=chart_rows["Actual_Close"],
                name="Actual Close",
                marker_color="#36D6C2"
            ))
            comparison_fig.update_layout(
                barmode="group",
                xaxis_title="Stock",
                yaxis_title="Closing Price (₹)",
                legend=dict(orientation="h", y=1.12)
            )
            render_chart(comparison_fig, height=400)
            if chart_rows["Actual_Close"].isna().all():
                st.info(
                    "Predicted closing prices are shown. Actual closing-price bars "
                    "will appear automatically after the updater reconciles these predictions."
                )
        else:
            st.info("No predicted closing prices are available to plot yet.")

        if completed_count:
            valid_returns = completed.dropna(subset=["Predicted_Return", "Actual_Return"]).copy()
            if not valid_returns.empty:
                return_errors = valid_returns["Actual_Return"] - valid_returns["Predicted_Return"]
                mae_return = return_errors.abs().mean()
                rmse_return = np.sqrt((return_errors ** 2).mean())
                metric_left, metric_mid, metric_right = st.columns(3)
                metric_left.metric("Return MAE", f"{mae_return:.4f} pp")
                metric_mid.metric("Return RMSE", f"{rmse_return:.4f} pp")
                metric_right.metric("Evaluated Return Records", len(valid_returns))
                st.caption("Return MAE and RMSE are measured in percentage points (pp), comparing predicted and actual daily returns.")

            st.subheader("Predicted vs Actual Closing Price")
            price_data = completed.dropna(subset=["Predicted_Close", "Actual_Close"]).copy()
            if price_data.empty:
                st.info("Completed records do not yet contain both predicted and actual closing prices.")
            else:
                # Cross-stock comparison: latest completed prediction per stock.
                st.subheader("Actual vs Predicted Closing Price — All Stocks")
                latest_comparison = (
                    price_data.sort_values("Target_Date")
                    .groupby("Symbol", as_index=False)
                    .tail(1)
                    .sort_values("Symbol")
                )
                comparison_fig = go.Figure()
                comparison_fig.add_trace(go.Bar(
                    x=latest_comparison["Symbol"],
                    y=latest_comparison["Predicted_Close"],
                    name="Predicted Close",
                    marker_color="#F59E0B"
                ))
                comparison_fig.add_trace(go.Bar(
                    x=latest_comparison["Symbol"],
                    y=latest_comparison["Actual_Close"],
                    name="Actual Close",
                    marker_color="#36D6C2"
                ))
                comparison_fig.update_layout(
                    barmode="group",
                    xaxis_title="Stock",
                    yaxis_title="Closing Price (₹)",
                    legend=dict(orientation="h", y=1.12)
                )
                render_chart(comparison_fig, height=400)

                st.subheader("Historical Price Comparison — Selected Stock")
                available_symbols = sorted(price_data["Symbol"].unique())
                chart_symbol = st.selectbox(
                    "Select stock for price comparison",
                    available_symbols,
                    key="actual_prediction_stock"
                )
                chart_data = (
                    price_data[price_data["Symbol"].eq(chart_symbol)]
                    .sort_values("Target_Date")
                    .copy()
                )

                # Use date-only categorical labels. A datetime axis with a
                # single observation can otherwise expand into a misleading
                # millisecond-scale range around midnight.
                chart_data["Target_Date_Label"] = chart_data["Target_Date"].dt.strftime("%d %b %Y")
                chart_data["Prediction_Date_Label"] = chart_data["Prediction_Date"].dt.strftime("%d %b %Y")
                chart_data["Absolute_Price_Error"] = (
                    chart_data["Predicted_Close"] - chart_data["Actual_Close"]
                ).abs()
                chart_customdata = chart_data[[
                    "Prediction_Date_Label", "Predicted_Return", "Actual_Return",
                    "Actual_Close", "Absolute_Price_Error"
                ]].to_numpy()

                price_fig = go.Figure()
                price_fig.add_trace(go.Scatter(
                    x=chart_data["Target_Date_Label"],
                    y=chart_data["Predicted_Close"],
                    customdata=chart_customdata,
                    mode="lines+markers",
                    name="Predicted Close",
                    line=dict(color="#F59E0B", width=2.5),
                    marker=dict(size=9),
                    connectgaps=False,
                    hovertemplate=(
                        "<b>%{x}</b><br>Predicted close: ₹%{y:,.2f}<br>"
                        "Prediction made: %{customdata[0]}<br>"
                        "Predicted return: %{customdata[1]:+.4f}%<extra></extra>"
                    )
                ))
                price_fig.add_trace(go.Scatter(
                    x=chart_data["Target_Date_Label"],
                    y=chart_data["Actual_Close"],
                    customdata=chart_customdata,
                    mode="lines+markers",
                    name="Actual Close",
                    line=dict(color="#36D6C2", width=2.5),
                    marker=dict(size=9),
                    connectgaps=False,
                    hovertemplate=(
                        "<b>%{x}</b><br>Actual close: ₹%{y:,.2f}<br>"
                        "Prediction made: %{customdata[0]}<br>"
                        "Actual return: %{customdata[2]:+.4f}%<br>"
                        "Absolute price error: ₹%{customdata[4]:,.2f}<extra></extra>"
                    )
                ))
                price_fig.update_layout(
                    xaxis_title="Target Trading Date",
                    yaxis_title="Closing Price (₹)",
                    hovermode="x unified",
                    xaxis=dict(
                        type="category",
                        categoryorder="array",
                        categoryarray=chart_data["Target_Date_Label"].tolist(),
                        tickangle=-25
                    )
                )
                render_chart(price_fig, height=400)
                st.caption(
                    "Hover over either series to see the prediction date, daily return, "
                    "actual closing price and absolute price error. Actual values are "
                    "shown only after reconciliation."
                )

                price_data["Close_Error"] = price_data["Predicted_Close"] - price_data["Actual_Close"]
                price_data["Absolute_Close_Error"] = price_data["Close_Error"].abs()
                price_data["Absolute_Percentage_Error"] = (
                    price_data["Absolute_Close_Error"] / price_data["Actual_Close"].abs().replace(0, np.nan) * 100
                )
                st.subheader("Closing Price Error Summary")
                price_summary = price_data.groupby("Symbol").agg(
                    Evaluations=("Prediction_ID", "count"),
                    Price_MAE=("Absolute_Close_Error", "mean"),
                    Price_MAPE=("Absolute_Percentage_Error", "mean")
                ).reset_index()
                st.dataframe(
                    price_summary.style.format({"Price_MAE": "₹{:,.2f}", "Price_MAPE": "{:.3f}%"}),
                    hide_index=True, use_container_width=True
                )

                # Per-stock performance: calculate each stock independently rather
                # than combining all eight stocks into one headline metric.
                st.subheader("Individual Stock Performance — All 8 Stocks")
                stock_metrics_data = price_data.copy()
                stock_metrics_data["Close_Error"] = (
                    stock_metrics_data["Predicted_Close"] - stock_metrics_data["Actual_Close"]
                )
                stock_metrics_data["Absolute_Close_Error"] = stock_metrics_data["Close_Error"].abs()
                stock_metrics_data["Squared_Close_Error"] = stock_metrics_data["Close_Error"] ** 2
                stock_metrics_data["Absolute_Percentage_Error"] = (
                    stock_metrics_data["Absolute_Close_Error"]
                    / stock_metrics_data["Actual_Close"].abs().replace(0, np.nan) * 100
                )
                stock_metrics_data["Absolute_Return_Error"] = (
                    pd.to_numeric(stock_metrics_data["Actual_Return"], errors="coerce")
                    - pd.to_numeric(stock_metrics_data["Predicted_Return"], errors="coerce")
                ).abs()

                # Handle bool, 0/1 and common text representations safely.
                direction_values = stock_metrics_data["Direction_Correct"].astype(str).str.strip().str.lower()
                stock_metrics_data["Direction_Correct_Numeric"] = direction_values.map({
                    "true": 1.0, "1": 1.0, "yes": 1.0,
                    "false": 0.0, "0": 0.0, "no": 0.0
                })

                stock_performance = stock_metrics_data.groupby("Symbol").agg(
                    Evaluations=("Prediction_ID", "count"),
                    Price_MAE=("Absolute_Close_Error", "mean"),
                    Price_MSE=("Squared_Close_Error", "mean"),
                    Price_MAPE=("Absolute_Percentage_Error", "mean"),
                    Return_MAE=("Absolute_Return_Error", "mean"),
                    Directional_Accuracy=("Direction_Correct_Numeric", "mean")
                ).reset_index()
                stock_performance["Price_RMSE"] = np.sqrt(stock_performance["Price_MSE"])
                stock_performance["Directional_Accuracy"] *= 100
                stock_performance = stock_performance.drop(columns=["Price_MSE"]).sort_values("Price_MAE")

                perf_left, perf_right = st.columns(2)
                with perf_left:
                    st.markdown("**Closing-price MAE by stock**")
                    stock_mae_fig = go.Figure(go.Bar(
                        x=stock_performance["Symbol"],
                        y=stock_performance["Price_MAE"],
                        marker_color="#F59E0B",
                        customdata=stock_performance[["Evaluations", "Price_RMSE", "Price_MAPE"]].to_numpy(),
                        hovertemplate=(
                            "<b>%{x}</b><br>Price MAE: ₹%{y:,.2f}<br>"
                            "Price RMSE: ₹%{customdata[1]:,.2f}<br>"
                            "Price MAPE: %{customdata[2]:.3f}%<br>"
                            "Evaluations: %{customdata[0]}<extra></extra>"
                        )
                    ))
                    stock_mae_fig.update_layout(
                        xaxis_title="Stock", yaxis_title="Price MAE (₹)",
                        showlegend=False, xaxis=dict(type="category")
                    )
                    render_chart(stock_mae_fig, height=340)
                with perf_right:
                    st.markdown("**Directional accuracy by stock**")
                    direction_plot = stock_performance.dropna(subset=["Directional_Accuracy"])
                    if direction_plot.empty:
                        st.info("Directional accuracy will appear when completed records contain direction results.")
                    else:
                        direction_fig = go.Figure(go.Bar(
                            x=direction_plot["Symbol"],
                            y=direction_plot["Directional_Accuracy"],
                            marker_color="#36D6C2",
                            customdata=direction_plot[["Evaluations"]].to_numpy(),
                            hovertemplate=(
                                "<b>%{x}</b><br>Directional accuracy: %{y:.1f}%<br>"
                                "Evaluations: %{customdata[0]}<extra></extra>"
                            )
                        ))
                        direction_fig.update_layout(
                            xaxis_title="Stock", yaxis_title="Directional accuracy (%)",
                            yaxis=dict(range=[0, 100]), showlegend=False,
                            xaxis=dict(type="category")
                        )
                        render_chart(direction_fig, height=340)

                st.caption(
                    "Each stock is evaluated independently. Lower price MAE, RMSE and MAPE are better; "
                    "higher directional accuracy is better. Results are preliminary when a stock has "
                    "only a small number of completed evaluations."
                )
                st.dataframe(
                    stock_performance[[
                        "Symbol", "Evaluations", "Price_MAE", "Price_RMSE",
                        "Price_MAPE", "Return_MAE", "Directional_Accuracy"
                    ]].rename(columns={
                        "Price_MAE": "Price MAE (₹)",
                        "Price_RMSE": "Price RMSE (₹)",
                        "Price_MAPE": "Price MAPE (%)",
                        "Return_MAE": "Return MAE (pp)",
                        "Directional_Accuracy": "Directional Accuracy (%)"
                    }),
                    hide_index=True, use_container_width=True,
                    column_config={
                        "Price MAE (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                        "Price RMSE (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                        "Price MAPE (%)": st.column_config.NumberColumn(format="%.3f%%"),
                        "Return MAE (pp)": st.column_config.NumberColumn(format="%.4f"),
                        "Directional Accuracy (%)": st.column_config.NumberColumn(format="%.1f%%")
                    }
                )

                # Performance trend by target trading session. Each session aggregates
                # the completed stock predictions available for that date.
                st.subheader("Prediction Error Trend — Over Trading Sessions")
                trend_data = price_data.copy()
                trend_data["Target_Date_Only"] = trend_data["Target_Date"].dt.normalize()
                trend_data["Absolute_Return_Error"] = (
                    trend_data["Actual_Return"] - trend_data["Predicted_Return"]
                ).abs()
                trend_data["Squared_Price_Error"] = trend_data["Close_Error"] ** 2

                trend_summary = trend_data.groupby("Target_Date_Only").agg(
                    Evaluated_Predictions=("Prediction_ID", "count"),
                    Price_MAE=("Absolute_Close_Error", "mean"),
                    Price_Squared_Error_Mean=("Squared_Price_Error", "mean"),
                    Return_MAE=("Absolute_Return_Error", "mean")
                ).reset_index().sort_values("Target_Date_Only")
                trend_summary["Price_RMSE"] = np.sqrt(trend_summary["Price_Squared_Error_Mean"])
                trend_summary["Target_Date_Label"] = trend_summary["Target_Date_Only"].dt.strftime("%d %b %Y")

                trend_fig = go.Figure()
                trend_fig.add_trace(go.Scatter(
                    x=trend_summary["Target_Date_Label"],
                    y=trend_summary["Price_MAE"],
                    mode="lines+markers",
                    name="Closing-price MAE (₹)",
                    line=dict(color="#F59E0B", width=2.5),
                    marker=dict(size=8),
                    customdata=trend_summary[["Evaluated_Predictions", "Price_RMSE", "Return_MAE"]].to_numpy(),
                    hovertemplate=(
                        "<b>%{x}</b><br>Price MAE: ₹%{y:,.2f}<br>"
                        "Price RMSE: ₹%{customdata[1]:,.2f}<br>"
                        "Return MAE: %{customdata[2]:.4f} pp<br>"
                        "Evaluated predictions: %{customdata[0]}<extra></extra>"
                    )
                ))
                trend_fig.update_layout(
                    xaxis_title="Target Trading Date",
                    yaxis_title="Closing-price MAE (₹)",
                    hovermode="x unified",
                    xaxis=dict(type="category", tickangle=-25),
                    legend=dict(orientation="h", y=1.12)
                )
                render_chart(trend_fig, height=340)
                st.caption(
                    "Each point represents the average absolute closing-price error across all "
                    "completed stock predictions for that trading session. Lower MAE is better. "
                    "The trend becomes informative as more sessions are recorded; one session "
                    "produces only one point. Hover for price RMSE, return MAE and sample size."
                )
                st.dataframe(
                    trend_summary[["Target_Date_Label", "Evaluated_Predictions", "Price_MAE", "Price_RMSE", "Return_MAE"]]
                    .rename(columns={"Target_Date_Label": "Target Date", "Evaluated_Predictions": "Evaluations"}),
                    hide_index=True, use_container_width=True,
                    column_config={
                        "Price_MAE": st.column_config.NumberColumn("Price MAE (₹)", format="₹%.2f"),
                        "Price_RMSE": st.column_config.NumberColumn("Price RMSE (₹)", format="₹%.2f"),
                        "Return_MAE": st.column_config.NumberColumn("Return MAE (pp)", format="%.4f")
                    }
                )
        else:
            st.info("No predictions have been reconciled with actual market data yet. Your current pending predictions are shown below. The actual-vs-predicted comparison graph will appear automatically once at least one prediction has both predicted and actual closing prices. No actual values are fabricated for pending records.")

        st.divider()
        st.subheader("Prediction History")
        status_filter = st.selectbox(
            "Filter by status", ["All", "Pending", "Completed", "Unknown"],
            key="prediction_history_status_filter"
        )
        display_history = history.copy()
        if status_filter != "All":
            display_history = display_history[display_history["Status"].eq(status_filter)]
        display_columns = [
            "Prediction_Date", "Target_Date", "Symbol", "Previous_Close",
            "Predicted_Close", "Predicted_Return", "Predicted_Direction",
            "Actual_Close", "Actual_Return", "Actual_Direction",
            "Absolute_Error", "Direction_Correct", "Status"
        ]
        st.dataframe(
            display_history[display_columns].sort_values(["Prediction_Date", "Symbol"], ascending=[False, True]),
            hide_index=True, use_container_width=True
        )
        st.caption("MAPE is calculated only when actual closing prices are available and non-zero. Pending predictions are excluded from all accuracy and error metrics.")


# ==========================================
# MODEL EVALUATION
# ==========================================

elif page == "Model Evaluation":

    page_header(
        "Model Evaluation",
        "Compare the recorded holdout-test performance of classification and regression models",
        "MODEL PERFORMANCE"
    )

    st.warning(
        "These metrics are from the project's previously completed chronological holdout evaluation. "
        "They are not recalculated from live predictions."
    )

    classification_results = pd.DataFrame([
        {"Model": "Logistic Regression", "Accuracy": 51.25, "TN": 127, "FP": 14, "FN": 142, "TP": 37},
        {"Model": "Random Forest", "Accuracy": 50.63, "TN": 112, "FP": 29, "FN": 129, "TP": 50},
        {"Model": "Gradient Boosting", "Accuracy": 50.63, "TN": 112, "FP": 29, "FN": 129, "TP": 50},
        {"Model": "XGBoost", "Accuracy": 48.44, "TN": 115, "FP": 26, "FN": 139, "TP": 40},
        {"Model": "Tuned Random Forest", "Accuracy": 47.81, "TN": 106, "FP": 35, "FN": 132, "TP": 47},
        {"Model": "Dummy Classifier", "Accuracy": 44.06, "TN": 141, "FP": 0, "FN": 179, "TP": 0},
    ])

    def classification_scores(row):
        tp, tn = row["TP"], row["TN"]
        fp, fn = row["FP"], row["FN"]
        precision_up = tp / (tp + fp) if tp + fp else 0.0
        recall_up = tp / (tp + fn) if tp + fn else 0.0
        f1_up = (
            2 * precision_up * recall_up / (precision_up + recall_up)
            if precision_up + recall_up else 0.0
        )
        precision_down = tn / (tn + fn) if tn + fn else 0.0
        recall_down = tn / (tn + fp) if tn + fp else 0.0
        f1_down = (
            2 * precision_down * recall_down / (precision_down + recall_down)
            if precision_down + recall_down else 0.0
        )
        return pd.Series({
            "Precision (Up)": precision_up * 100,
            "Recall (Up)": recall_up * 100,
            "F1 (Up)": f1_up * 100,
            "Macro F1": (f1_up + f1_down) / 2 * 100,
        })

    classification_results = pd.concat(
        [classification_results, classification_results.apply(classification_scores, axis=1)],
        axis=1
    )

    st.subheader("Classification Performance")
    best_classifier = classification_results.loc[classification_results["Accuracy"].idxmax()]
    k1, k2, k3 = st.columns(3)
    k1.metric("Best Test Accuracy", f"{best_classifier['Accuracy']:.2f}%", best_classifier["Model"])
    k2.metric("Best Up Recall", f"{classification_results['Recall (Up)'].max():.2f}%")
    k3.metric("Test Observations", "320")

    accuracy_fig = go.Figure(go.Bar(
        x=classification_results["Model"],
        y=classification_results["Accuracy"],
        text=[f"{v:.2f}%" for v in classification_results["Accuracy"]],
        textposition="outside",
        marker_color="#3B82F6"
    ))
    accuracy_fig.update_layout(
        yaxis_title="Accuracy (%)",
        xaxis_title="Model",
        yaxis_range=[0, 65],
        height=380
    )
    render_chart(accuracy_fig)

    st.subheader("Classification Metrics")
    display_classification = classification_results[
        ["Model", "Accuracy", "Precision (Up)", "Recall (Up)", "F1 (Up)", "Macro F1"]
    ].copy()
    st.dataframe(
        display_classification.style.format({
            "Accuracy": "{:.2f}%",
            "Precision (Up)": "{:.2f}%",
            "Recall (Up)": "{:.2f}%",
            "F1 (Up)": "{:.2f}%",
            "Macro F1": "{:.2f}%"
        }),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Up is the positive class. Precision, recall and F1 are calculated from each model's "
        "recorded confusion matrix. Macro F1 averages the Up and Down class F1 scores."
    )

    st.divider()
    st.subheader("Regression Performance")

    regression_results = pd.DataFrame([
        {"Model": "Random Forest", "MAE": 1.356, "RMSE": 1.878, "R²": -0.132},
        {"Model": "Linear Regression", "MAE": 1.382, "RMSE": 1.910, "R²": -0.170},
        {"Model": "Gradient Boosting", "MAE": 1.400, "RMSE": 1.919, "R²": -0.181},
        {"Model": "XGBoost", "MAE": 1.393, "RMSE": 1.927, "R²": -0.191},
        {"Model": "Dummy Regressor", "MAE": 1.303, "RMSE": 1.810, "R²": -0.051},
    ])

    r1, r2, r3 = st.columns(3)
    best_mae = regression_results.loc[regression_results["MAE"].idxmin()]
    best_rmse = regression_results.loc[regression_results["RMSE"].idxmin()]
    best_r2 = regression_results.loc[regression_results["R²"].idxmax()]
    r1.metric("Lowest MAE", f"{best_mae['MAE']:.3f}", best_mae["Model"])
    r2.metric("Lowest RMSE", f"{best_rmse['RMSE']:.3f}", best_rmse["Model"])
    r3.metric("Highest R²", f"{best_r2['R²']:.3f}", best_r2["Model"])

    regression_fig = go.Figure()
    regression_fig.add_trace(go.Bar(
        x=regression_results["Model"],
        y=regression_results["MAE"],
        name="MAE"
    ))
    regression_fig.add_trace(go.Bar(
        x=regression_results["Model"],
        y=regression_results["RMSE"],
        name="RMSE"
    ))
    regression_fig.update_layout(
        barmode="group",
        yaxis_title="Error (percentage points)",
        xaxis_title="Model",
        height=380
    )
    render_chart(regression_fig)

    st.dataframe(regression_results, hide_index=True, use_container_width=True)

    st.error(
        "Important finding: the Dummy Regressor outperformed every trained regression model "
        "on this test set, and all regression R² values were negative. Regression model "
        "improvement is therefore still required."
    )

    st.info(
        "The best classification accuracy was 51.25%, only modestly above the 44.06% "
        "dummy-classifier result. These results indicate limited predictive performance; "
        "they should not be treated as trading signals."
    )

# ==========================================
# MARKET OVERVIEW
# ==========================================

elif page == "Market Overview":

    page_header("Market Overview", "Compare returns, volatility and relationships across your selected NSE stocks", "MARKET INTELLIGENCE")

    st.divider()

    # 1. MARKET KPI CARDS

    latest_date = df["Date"].max()
    best_stock = (
        ((1 + returns[stocks] / 100).prod() - 1) * 100
    ).idxmax()

    worst_stock = (
        ((1 + returns[stocks] / 100).prod() - 1) * 100
    ).idxmin()

    avg_market_return = df.groupby("Symbol")["Daily Return"].mean().mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Stocks Analysed", len(stocks))
    col2.metric("Latest Data", latest_date.strftime("%d %b %Y"))
    col3.metric("Best Performer", best_stock)
    col4.metric("Average Daily Return", f"{avg_market_return:.3f}%")

    st.divider()

    # 2. CUMULATIVE PERFORMANCE COMPARISON

    st.subheader("Cumulative Stock Performance")

    cumulative_stock = (
        (1 + returns[stocks] / 100).cumprod() - 1
    ) * 100

    fig = go.Figure()

    for stock in stocks:
        fig.add_trace(go.Scatter(
            x=cumulative_stock.index,
            y=cumulative_stock[stock],
            mode="lines",
            name=stock
        ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#081326",
        plot_bgcolor="#0B1930",
        height=450,
        xaxis_title="Date",
        yaxis_title="Cumulative Return (%)",
        legend=dict(orientation="h", y=1.12)
    )

    render_chart(fig)

    market_left, market_right = st.columns(2, gap="large")

    with market_left:
        with market_left:
        # 3. STOCK PERFORMANCE RANKING

            st.subheader("Stock Performance Ranking")

            performance = (
                (1 + returns[stocks] / 100).prod() - 1
            ) * 100

            performance = performance.sort_values(ascending=False)

            fig = go.Figure(go.Bar(
                x=performance.index,
                y=performance.values,
                marker_color=[
                    "#22C55E" if value >= 0 else "#EF4444"
                    for value in performance.values
                ],
                text=[f"{value:.2f}%" for value in performance.values],
                textposition="outside"
            ))

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#081326",
                plot_bgcolor="#0B1930",
                height=380,
                xaxis_title="Stock",
                yaxis_title="Cumulative Return (%)"
            )

            render_chart(fig)

    
    with market_right:
        # 4. ANNUALISED VOLATILITY COMPARISON

            st.subheader("Annualised Volatility Comparison")

            volatility = (
                df.groupby("Symbol")["Daily Return"].std() * np.sqrt(252)
            )

            volatility = volatility.sort_values(ascending=False)

            vol_fig = go.Figure(go.Bar(
                x=volatility.index,
                y=volatility.values,
                marker_color="#3B82F6",
                text=[f"{value:.2f}%" for value in volatility.values],
                textposition="outside"
            ))

            vol_fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#081326",
                plot_bgcolor="#0B1930",
                height=350,
                xaxis_title="Stock",
                yaxis_title="Annualised Volatility (%)"
            )

            render_chart(vol_fig)



    corr_left, corr_right = st.columns(2, gap="large")

    with corr_left:
        with corr_left:
        # 5. CORRELATION HEATMAP

            st.subheader("Stock Return Correlation")

            correlation = returns[stocks].corr()

            heatmap = go.Figure(go.Heatmap(
                z=correlation.values,
                x=correlation.columns,
                y=correlation.index,
                colorscale="RdBu",
                zmin=-1,
                zmax=1,
                text=np.round(correlation.values, 2),
                texttemplate="%{text}",
                colorbar=dict(title="Correlation")
            ))

            heatmap.update_layout(
                template="plotly_dark",
                paper_bgcolor="#081326",
                plot_bgcolor="#0B1930",
                height=500
            )

            render_chart(heatmap)

    
    with corr_right:
        # 6. MONTHLY PERFORMANCE HEATMAP

            st.subheader("Monthly Stock Returns")

            monthly_returns = (
                df.set_index("Date")
                .groupby("Symbol")["Daily Return"]
                .resample("ME")
                .apply(lambda x: ((1 + x.dropna() / 100).prod() - 1) * 100)
                .reset_index(name="Monthly Return")
            )

            monthly_pivot = monthly_returns.pivot(
                index="Date",
                columns="Symbol",
                values="Monthly Return"
            )

            monthly_pivot.index = monthly_pivot.index.strftime("%b %Y")

            monthly_fig = go.Figure(go.Heatmap(
                z=monthly_pivot.values,
                x=monthly_pivot.columns,
                y=monthly_pivot.index,
                colorscale="RdYlGn",
                zmid=0,
                text=np.round(monthly_pivot.values, 2),
                texttemplate="%{text}%",
                colorbar=dict(title="Return %")
            ))

            monthly_fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#081326",
                plot_bgcolor="#0B1930",
                height=500,
                xaxis_title="Stock",
                yaxis_title="Month"
            )

            render_chart(monthly_fig)



    st.caption(
        "Historical performance and volatility are based on available "
        "dataset observations. Annualised volatility uses 252 trading days."
    )


# ==========================================
# PORTFOLIO ANALYTICS
# ==========================================

elif page == "Portfolio":

    page_header("Portfolio Analytics", "Track hypothetical portfolio growth, allocation and benchmark-relative performance", "PORTFOLIO LAB")

    st.divider()

    # INITIAL INVESTMENT
    initial_investment = st.number_input(
        "Initial Investment (₹)",
        min_value=1000,
        max_value=10000000,
        value=100000,
        step=10000
    )

    # PORTFOLIO VALUE
    portfolio_value = (
        initial_investment *
        (1 + returns["Portfolio Return"] / 100).cumprod()
    )

    final_value = portfolio_value.iloc[-1]

    total_return = (
        (final_value / initial_investment) - 1
    ) * 100

    # RISK METRICS
    daily_returns = returns["Portfolio Return"]

    annual_volatility = daily_returns.std() * np.sqrt(252)

    sharpe_ratio = (
        daily_returns.mean() / daily_returns.std() * np.sqrt(252)
        if daily_returns.std() != 0 else np.nan
    )

    drawdown = (
        portfolio_value / portfolio_value.cummax() - 1
    ) * 100

    max_drawdown = drawdown.min()

    # KPI CARDS
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Initial Investment",
        f"₹{initial_investment:,.0f}"
    )

    col2.metric(
        "Current Value",
        f"₹{final_value:,.2f}",
        f"{total_return:.2f}%"
    )

    col3.metric(
        "Annualised Volatility",
        f"{annual_volatility:.2f}%"
    )

    col4.metric(
        "Maximum Drawdown",
        f"{max_drawdown:.2f}%"
    )

    st.divider()

    # PORTFOLIO GROWTH
    st.subheader("Portfolio Investment Growth")

    value_fig = go.Figure()

    value_fig.add_trace(go.Scatter(
        x=portfolio_value.index,
        y=portfolio_value.values,
        name="Portfolio Value",
        mode="lines",
        line=dict(color="#3B82F6", width=3),
        fill="tozeroy",
        fillcolor="rgba(59,130,246,0.10)"
    ))

    value_fig.add_hline(
        y=initial_investment,
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text="Initial Investment"
    )

    value_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#081326",
        plot_bgcolor="#0B1930",
        height=420,
        xaxis_title="Date",
        yaxis_title="Portfolio Value (₹)"
    )

    render_chart(value_fig)

    # PORTFOLIO VS NIFTY
    st.subheader("Portfolio vs NIFTY 50")

    comparison_fig = go.Figure()

    comparison_fig.add_trace(go.Scatter(
        x=comparison["Date"],
        y=comparison["Portfolio Cumulative"],
        name="StockSense Portfolio",
        line=dict(color="#3B82F6", width=3)
    ))

    comparison_fig.add_trace(go.Scatter(
        x=comparison["Date"],
        y=comparison["NIFTY Cumulative"],
        name="NIFTY 50",
        line=dict(color="#F59E0B", width=3)
    ))

    comparison_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#081326",
        plot_bgcolor="#0B1930",
        height=400,
        xaxis_title="Date",
        yaxis_title="Cumulative Return (%)"
    )

    render_chart(comparison_fig)

    portfolio_left, portfolio_right = st.columns(2, gap="large")

    with portfolio_left:
        with portfolio_left:
        # ASSET ALLOCATION
            st.subheader("Portfolio Allocation")

            allocation = pd.Series(
                100 / len(stocks),
                index=stocks
            )

            allocation_fig = go.Figure(go.Pie(
                labels=allocation.index,
                values=allocation.values,
                hole=0.55,
                textinfo="label+percent"
            ))

            allocation_fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#081326",
                height=400
            )

            render_chart(allocation_fig)

    
    with portfolio_right:
        # INDIVIDUAL STOCK PERFORMANCE
            st.subheader("Individual Stock Performance")

            stock_performance = (
                (1 + returns[stocks] / 100).prod() - 1
            ) * 100

            stock_performance = stock_performance.sort_values(
                ascending=False
            )

            stock_fig = go.Figure(go.Bar(
                x=stock_performance.index,
                y=stock_performance.values,
                marker_color=[
                    "#22C55E" if value >= 0 else "#EF4444"
                    for value in stock_performance.values
                ],
                text=[
                    f"{value:.2f}%"
                    for value in stock_performance.values
                ],
                textposition="outside"
            ))

            stock_fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#081326",
                plot_bgcolor="#0B1930",
                height=380,
                xaxis_title="Stock",
                yaxis_title="Cumulative Return (%)"
            )

            render_chart(stock_fig)



    # DRAWDOWN ANALYSIS
    st.subheader("Portfolio Drawdown")

    drawdown_fig = go.Figure(go.Scatter(
        x=drawdown.index,
        y=drawdown.values,
        name="Drawdown",
        fill="tozeroy",
        line=dict(color="#EF4444", width=2)
    ))

    drawdown_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#081326",
        plot_bgcolor="#0B1930",
        height=300,
        xaxis_title="Trading date",
        yaxis_title="Drawdown (%)",
        xaxis=dict(tickformat="%b %Y", tickangle=0)
    )

    render_chart(drawdown_fig)

    # SUMMARY
    st.subheader("Portfolio Statistics")

    summary = pd.DataFrame({
        "Metric": [
            "Initial Investment",
            "Final Portfolio Value",
            "Total Return",
            "Average Daily Return",
            "Annualised Volatility",
            "Annualised Sharpe Ratio",
            "Maximum Drawdown"
        ],
        "Value": [
            f"₹{initial_investment:,.2f}",
            f"₹{final_value:,.2f}",
            f"{total_return:.2f}%",
            f"{daily_returns.mean():.4f}%",
            f"{annual_volatility:.2f}%",
            f"{sharpe_ratio:.3f}",
            f"{max_drawdown:.2f}%"
        ]
    })

    st.dataframe(
        summary,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Equal-weight portfolio: each stock receives the same weight. "
        "Returns are historical, assume daily rebalancing, and exclude "
        "transaction costs, taxes and slippage. Sharpe ratio assumes "
        "a zero risk-free rate."
    )


# ==========================================
# RISK ANALYTICS
# ==========================================

elif page == "Risk Analytics":

    page_header("Risk Analytics", "Understand downside exposure, market sensitivity and historical portfolio risk", "RISK MONITOR")

    st.divider()

    # PREPARE RISK DATA
    risk_data = comparison.dropna(
        subset=["Portfolio Return", "NIFTY Daily Return"]
    ).copy()

    portfolio_returns = risk_data["Portfolio Return"]
    nifty_returns = risk_data["NIFTY Daily Return"]

    # 1. SHARPE RATIO
    risk_free_rate = 0.0

    daily_std = portfolio_returns.std()

    sharpe_ratio = (
        (portfolio_returns.mean() - risk_free_rate)
        / daily_std * np.sqrt(252)
        if daily_std != 0 else np.nan
    )

    # 2. SORTINO RATIO
    downside_returns = np.minimum(
        portfolio_returns - risk_free_rate, 0
    )

    downside_deviation = np.sqrt(
        np.mean(downside_returns ** 2)
    )

    sortino_ratio = (
        (portfolio_returns.mean() - risk_free_rate)
        / downside_deviation * np.sqrt(252)
        if downside_deviation != 0 else np.nan
    )

    # 3. HISTORICAL VALUE AT RISK
    var_95 = portfolio_returns.quantile(0.05)
    var_99 = portfolio_returns.quantile(0.01)

    # 4. BETA
    nifty_variance = nifty_returns.var()

    beta = (
        portfolio_returns.cov(nifty_returns) / nifty_variance
        if nifty_variance != 0 else np.nan
    )

    # 5. MAXIMUM DRAWDOWN
    wealth_index = (
        1 + portfolio_returns / 100
    ).cumprod()

    running_peak = wealth_index.cummax()

    drawdown = (
        (wealth_index / running_peak) - 1
    ) * 100

    max_drawdown = drawdown.min()

    # 6. ANNUALISED VOLATILITY
    annual_volatility = portfolio_returns.std() * np.sqrt(252)

    # KPI CARDS
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Sharpe Ratio",
        f"{sharpe_ratio:.3f}"
    )

    col2.metric(
        "Sortino Ratio",
        f"{sortino_ratio:.3f}"
    )

    col3.metric(
        "Portfolio Beta",
        f"{beta:.3f}"
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "VaR (95%)",
        f"{var_95:.2f}%"
    )

    col5.metric(
        "VaR (99%)",
        f"{var_99:.2f}%"
    )

    col6.metric(
        "Maximum Drawdown",
        f"{max_drawdown:.2f}%"
    )

    st.divider()

    risk_left, risk_right = st.columns(2, gap="large")

    with risk_left:
        with risk_left:
        # 7. PORTFOLIO DRAWDOWN
            st.subheader("Historical Portfolio Drawdown")
            st.markdown('<div class="section-note">Peak-to-trough decline across the matched portfolio history.</div>', unsafe_allow_html=True)

            drawdown_fig = go.Figure()

            drawdown_fig.add_trace(go.Scatter(
                x=risk_data["Date"],
                y=drawdown.values,
                name="Drawdown",
                fill="tozeroy",
                line=dict(color="#ff667a", width=2),
                fillcolor="rgba(255,102,122,0.13)"
            ))

            drawdown_fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#081326",
                plot_bgcolor="#0B1930",
                height=350,
                xaxis_title="Trading date",
                yaxis_title="Drawdown (%)",
                xaxis=dict(tickformat="%b %Y", tickangle=0)
            )

            render_chart(drawdown_fig)

    
    with risk_right:
        # 8. DAILY RETURN DISTRIBUTION
            st.subheader("Daily Return Distribution")
            st.markdown('<div class="section-note">Historical distribution of daily portfolio returns; vertical markers show the 95% and 99% loss quantiles.</div>', unsafe_allow_html=True)

            distribution_fig = go.Figure()

            distribution_fig.add_trace(go.Histogram(
                x=portfolio_returns,
                nbinsx=35,
                name="Daily Returns",
                marker_color="#3B82F6",
                opacity=0.85
            ))

            distribution_fig.add_vline(
                x=var_95,
                line_dash="dash",
                line_color="#F59E0B",
                annotation_text="95% VaR"
            )

            distribution_fig.add_vline(
                x=var_99,
                line_dash="dash",
                line_color="#EF4444",
                annotation_text="99% VaR"
            )

            distribution_fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#081326",
                plot_bgcolor="#0B1930",
                height=350,
                xaxis_title="Daily Return (%)",
                yaxis_title="Frequency"
            )

            render_chart(distribution_fig)



    # 9. ROLLING VOLATILITY
    st.subheader("20-Day Rolling Volatility")

    rolling_volatility = (
        portfolio_returns.rolling(20).std() * np.sqrt(252)
    )

    rolling_fig = go.Figure()

    rolling_fig.add_trace(go.Scatter(
        x=risk_data["Date"],
        y=rolling_volatility.values,
        name="20-Day Rolling Volatility",
        line=dict(color="#A78BFA", width=2)
    ))

    rolling_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#081326",
        plot_bgcolor="#0B1930",
        height=350,
        xaxis_title="Trading date",
        yaxis_title="Annualised Volatility (%)",
        xaxis=dict(tickformat="%b %Y", tickangle=0)
    )

    render_chart(rolling_fig)

    # 10. RISK SUMMARY TABLE
    st.subheader("Risk Metrics Summary")

    risk_summary = pd.DataFrame({
        "Metric": [
            "Sharpe Ratio",
            "Sortino Ratio",
            "Portfolio Beta",
            "Historical VaR (95%)",
            "Historical VaR (99%)",
            "Maximum Drawdown",
            "Annualised Volatility",
            "Observations"
        ],
        "Value": [
            f"{sharpe_ratio:.3f}",
            f"{sortino_ratio:.3f}",
            f"{beta:.3f}",
            f"{var_95:.3f}%",
            f"{var_99:.3f}%",
            f"{max_drawdown:.2f}%",
            f"{annual_volatility:.2f}%",
            len(risk_data)
        ]
    })

    st.dataframe(
        risk_summary,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Historical risk estimates use matched portfolio and NIFTY "
        "observations. VaR is the historical return quantile, shown "
        "as a signed return. Sharpe and Sortino assume a zero "
        "risk-free rate and use 252 trading days."
    )

# ==========================================
# DATA QUALITY MONITORING
# ==========================================

elif page == "Data Quality":

    page_header(
        "Data Quality Monitoring",
        "Monitor source files, stock coverage, missing values, duplicate records and benchmark freshness",
        "PIPELINE HEALTH"
    )

    st.caption(
        "Read-only checks: this page inspects existing CSV files and does not modify or repair your datasets."
    )

    dataset_dir = BASE_DIR / "Dataset"
    feature_path = FEATURES_PATH
    nifty_path = NIFTY_PATH

    def inspect_csv(path, date_candidates, close_candidates=None, duplicate_key_candidates=None):
        result = {
            "File": path.name,
            "Exists": path.exists(),
            "Rows": 0,
            "Latest date": pd.NaT,
            "Duplicate records": 0,
            "Missing dates": 0,
            "Missing close": 0,
            "Size (KB)": np.nan,
            "Modified": "N/A",
            "Error": ""
        }
        if not path.exists():
            result["Error"] = "File not found"
            return result, None
        try:
            raw = pd.read_csv(path)
            raw.columns = raw.columns.astype(str).str.strip()
            result["Rows"] = len(raw)
            result["Size (KB)"] = round(path.stat().st_size / 1024, 1)
            result["Modified"] = pd.Timestamp(path.stat().st_mtime, unit="s").strftime("%d %b %Y %H:%M")
            date_col = next((c for c in date_candidates if c in raw.columns), None)
            if date_col:
                dates = pd.to_datetime(raw[date_col], errors="coerce", dayfirst=True)
                result["Missing dates"] = int(dates.isna().sum())
                result["Latest date"] = dates.max()
                raw[date_col] = dates
                duplicate_keys = next(
                    (keys for keys in (duplicate_key_candidates or [[date_col]]) if all(key in raw.columns for key in keys)),
                    None
                )
                if duplicate_keys:
                    valid_key_rows = raw[duplicate_keys].notna().all(axis=1)
                    result["Duplicate records"] = int(raw.loc[valid_key_rows].duplicated(subset=duplicate_keys).sum())
            close_col = next((c for c in (close_candidates or []) if c in raw.columns), None)
            if close_col:
                close = pd.to_numeric(raw[close_col].astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")
                result["Missing close"] = int(close.isna().sum())
            return result, raw
        except Exception as error:
            result["Error"] = str(error)
            return result, None

    # Source file inventory
    raw_files = sorted(dataset_dir.glob("*.csv")) if dataset_dir.exists() else []
    raw_results = []
    for raw_file in raw_files:
        info, _ = inspect_csv(
            raw_file,
            ["Date", "DATE", "Trade Date", "TIMESTAMP"],
            ["Close Price", "CLOSE", "Close", "CLOSE_PRICE"]
        )
        raw_results.append(info)
    raw_inventory = pd.DataFrame(raw_results)

    feature_info, feature_raw = inspect_csv(
        feature_path, ["Date"], ["Close Price"], [["Symbol", "Date"]]
    )
    nifty_info, nifty_raw = inspect_csv(
        nifty_path, ["Date", "DATE"], ["Close", "CLOSE"], [["Date"], ["DATE"]]
    )

    # Feature-level checks from the exact file used by the dashboard.
    feature_checks = []
    symbol_summary = pd.DataFrame()
    missing_feature_columns = []
    latest_feature_missing = pd.DataFrame()
    if feature_raw is not None:
        feature_raw.columns = feature_raw.columns.astype(str).str.strip()
        required_base = ["Symbol", "Date", "Close Price"]
        missing_base = [column for column in required_base if column not in feature_raw.columns]
        missing_feature_columns = [column for column in ML_FEATURES if column not in feature_raw.columns]
        if "Date" in feature_raw.columns:
            feature_raw["Date"] = pd.to_datetime(feature_raw["Date"], errors="coerce", dayfirst=True)
        if "Close Price" in feature_raw.columns:
            feature_raw["Close Price"] = pd.to_numeric(
                feature_raw["Close Price"].astype(str).str.replace(",", "", regex=False), errors="coerce"
            )
        if "Symbol" in feature_raw.columns and "Date" in feature_raw.columns:
            duplicate_symbol_dates = int(feature_raw.duplicated(subset=["Symbol", "Date"]).sum())
            symbol_summary = feature_raw.groupby("Symbol", dropna=False).agg(
                Rows=("Date", "size"),
                First_Date=("Date", "min"),
                Latest_Date=("Date", "max"),
                Missing_Dates=("Date", lambda values: int(values.isna().sum())),
                Missing_Close=("Close Price", lambda values: int(values.isna().sum()))
            ).reset_index()
            if ML_FEATURES:
                present_features = [column for column in ML_FEATURES if column in feature_raw.columns]
                if present_features:
                    latest_feature_missing = (
                        feature_raw.sort_values("Date").groupby("Symbol", as_index=False).tail(1)
                        [["Symbol", "Date"] + present_features].copy()
                    )
                    latest_feature_missing["Missing ML Features"] = latest_feature_missing[present_features].isna().sum(axis=1)
                    latest_feature_missing = latest_feature_missing[["Symbol", "Date", "Missing ML Features"]]
            feature_checks.append(("Duplicate Symbol-Date records", duplicate_symbol_dates))
            feature_checks.append(("Missing required base columns", len(missing_base)))
            feature_checks.append(("Missing expected ML feature columns", len(missing_feature_columns)))
        else:
            feature_checks.append(("Missing required base columns", len(missing_base)))

    # KPI row
    total_raw_files = len(raw_files)
    available_symbols = int(feature_raw["Symbol"].nunique()) if feature_raw is not None and "Symbol" in feature_raw.columns else 0
    latest_stock_date = pd.NaT
    if feature_raw is not None and {"Symbol", "Date"}.issubset(feature_raw.columns):
        latest_stock_date = pd.to_datetime(feature_raw["Date"], errors="coerce").max()
    latest_nifty_date = nifty_info["Latest date"]
    date_gap = (latest_stock_date.normalize() - latest_nifty_date.normalize()).days if pd.notna(latest_stock_date) and pd.notna(latest_nifty_date) else None

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Raw stock CSV files", total_raw_files)
    k2.metric("Stocks in feature data", available_symbols)
    k3.metric("Latest stock date", latest_stock_date.strftime("%d %b %Y") if pd.notna(latest_stock_date) else "N/A")
    k4.metric("Latest NIFTY date", latest_nifty_date.strftime("%d %b %Y") if pd.notna(latest_nifty_date) else "N/A")

    st.divider()
    st.subheader("Source File Status")
    source_rows = [feature_info, nifty_info]
    source_table = pd.DataFrame(source_rows)
    source_table["Status"] = source_table.apply(
        lambda row: "Missing" if not row["Exists"] else ("Read error" if row["Error"] else "Available"), axis=1
    )
    st.dataframe(
        source_table[["File", "Status", "Rows", "Latest date", "Duplicate records", "Missing dates", "Missing close", "Size (KB)", "Modified", "Error"]],
        hide_index=True, use_container_width=True
    )

    st.subheader("Stock Coverage and Data Integrity")
    if not symbol_summary.empty:
        symbol_summary["First_Date"] = pd.to_datetime(symbol_summary["First_Date"]).dt.strftime("%d %b %Y")
        symbol_summary["Latest_Date"] = pd.to_datetime(symbol_summary["Latest_Date"]).dt.strftime("%d %b %Y")
        st.dataframe(symbol_summary, hide_index=True, use_container_width=True)
        st.caption(f"Duplicate Symbol-Date records in feature data: {duplicate_symbol_dates}")
    else:
        st.warning("Could not build per-stock coverage: feature data is missing or does not contain Symbol and Date columns.")

    if not raw_inventory.empty:
        with st.expander("Raw stock CSV inventory", expanded=False):
            st.dataframe(raw_inventory, hide_index=True, use_container_width=True)
    elif not dataset_dir.exists():
        st.warning(f"Dataset folder not found: {dataset_dir}")
    else:
        st.warning("No CSV files found in the Dataset folder.")

    st.subheader("ML Feature Readiness")
    if missing_feature_columns:
        st.warning(f"Missing {len(missing_feature_columns)} expected ML feature columns: {', '.join(missing_feature_columns)}")
    elif feature_raw is not None:
        st.success(f"All {len(ML_FEATURES)} expected ML feature columns are present in the feature dataset.")
    if not latest_feature_missing.empty:
        st.dataframe(latest_feature_missing, hide_index=True, use_container_width=True)
        total_latest_missing = int(latest_feature_missing["Missing ML Features"].sum())
        if total_latest_missing:
            st.warning(f"Latest stock rows contain {total_latest_missing} missing ML feature values in total. Check these before generating predictions.")
        else:
            st.success("All expected ML feature values are populated on the latest row for every stock.")

    st.subheader("Benchmark Freshness")
    if pd.notna(latest_stock_date) and pd.notna(latest_nifty_date):
        if latest_stock_date.normalize() == latest_nifty_date.normalize():
            st.success("NIFTY 50 and stock feature data share the same latest date.")
        else:
            st.warning(
                f"Latest stock feature date is {latest_stock_date:%d %b %Y}, while NIFTY 50 is {latest_nifty_date:%d %b %Y}. "
                "The dates differ; confirm whether the benchmark file has been updated before relying on benchmark-derived features."
            )
    else:
        st.warning("Could not compare benchmark freshness because one or both datasets have no valid dates.")

    st.caption("This monitor reports checks only. It does not edit, delete, append or repair any source data.")

# ==========================================
# REMAINING PAGE PLACEHOLDERS
# ==========================================

else:

    st.title(page)

    st.info(
        f"The {page} module will be integrated in the next development step."
    )

