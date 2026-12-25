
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
        --bg: #07111f;
        --panel: #101f33;
        --panel-2: #142840;
        --border: #233b56;
        --muted: #91a4ba;
        --text: #edf4ff;
        --blue: #4ea1ff;
        --green: #35c99a;
        --red: #ff667a;
    }

    .stApp {
        background:
            radial-gradient(circle at 85% 0%, rgba(44, 105, 173, .16), transparent 28%),
            linear-gradient(180deg, #07111f 0%, #091727 100%);
        color: var(--text);
    }

    [data-testid="stHeader"] { background: rgba(7,17,31,.88); }
    [data-testid="stMainBlockContainer"] {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0c1b2d 0%, #0a1727 100%);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] > div { padding-top: 1.5rem; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: .45rem .55rem;
        border-radius: 9px;
    }

    h1 {
        color: var(--text) !important;
        font-size: 2rem !important;
        font-weight: 750 !important;
        letter-spacing: -.035em;
        margin-bottom: .2rem !important;
    }
    h2, h3 { color: var(--text) !important; letter-spacing: -.02em; }
    h2 { font-size: 1.28rem !important; font-weight: 680 !important; }
    h3 { font-size: 1.05rem !important; font-weight: 650 !important; }
    p, label, .stCaption { color: var(--muted); }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #142943 0%, #102238 100%);
        border: 1px solid #294765;
        padding: 17px 19px;
        border-radius: 14px;
        min-height: 112px;
        box-shadow: 0 8px 24px rgba(0,0,0,.12);
    }
    [data-testid="stMetricLabel"] { color: #a9bdd3 !important; font-size: .82rem; }
    [data-testid="stMetricValue"] {
        color: #f2f7ff !important;
        font-weight: 720;
        font-size: 1.75rem !important;
    }
    [data-testid="stMetricDelta"] { font-size: .8rem; }

    [data-testid="stVerticalBlock"] { gap: 1rem; }
    [data-testid="stPlotlyChart"] {
        background: #0d1d30;
        border: 1px solid #203b57;
        border-radius: 14px;
        padding: 8px 8px 2px 8px;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid #233b56;
        border-radius: 12px;
        overflow: hidden;
    }
    [data-testid="stSelectbox"] > div > div,
    [data-testid="stNumberInput"] > div > div {
        background: #102238;
        border-color: #294765;
        border-radius: 10px;
    }
    [data-testid="stExpander"] {
        border: 1px solid #233b56;
        border-radius: 12px;
        background: rgba(16,31,51,.55);
    }
    hr { border-color: #233b56 !important; }
    .eyebrow {
        color: #66adff;
        text-transform: uppercase;
        letter-spacing: .13em;
        font-size: .70rem;
        font-weight: 750;
        margin-bottom: .35rem;
    }
    .page-subtitle {
        color: #91a4ba;
        font-size: .92rem;
        margin-top: -.15rem;
        margin-bottom: .9rem;
    }
    .section-note {
        color: #8298b0;
        font-size: .78rem;
        margin-top: -.55rem;
    }
    div.stButton > button {
        border-radius: 10px;
        border: 1px solid #35618a;
        background: #153657;
        color: #eaf4ff;
    }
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
        margin=dict(l=18, r=18, t=34, b=18),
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
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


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
    df = df.sort_values(["Symbol", "Date"])

    nifty = pd.read_csv(NIFTY_PATH)
    nifty.columns = nifty.columns.str.strip()

    nifty["Date"] = pd.to_datetime(
        nifty["Date"], format="%d-%b-%Y", errors="coerce"
    )

    nifty["Close"] = pd.to_numeric(
        nifty["Close"], errors="coerce"
    )

    nifty = nifty.dropna(subset=["Date", "Close"])
    nifty = nifty.sort_values("Date")

    nifty["NIFTY Daily Return"] = (
        nifty["Close"].pct_change() * 100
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
ML_FEATURES = [
    "Daily Return",
    "SMA_5", "SMA_20", "SMA_50",
    "EMA_5", "EMA_20", "EMA_50",
    "RSI_14",
    "MACD", "MACD_Signal", "MACD_Histogram",
    "Volatility_5", "Volatility_20",
    "BB_Width",
    "Return_Lag_1", "Return_Lag_2", "Return_Lag_3",
    "Return_Lag_4", "Return_Lag_5",
    "Volume_Change_%", "Volume_SMA_20", "Relative_Volume"
]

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

comparison = comparison.dropna().sort_values("Date")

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
    st.markdown('<div class="eyebrow">INDIAN EQUITY INTELLIGENCE</div>', unsafe_allow_html=True)
    st.caption("NSE · DATA SCIENCE PLATFORM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Stock Analysis",
            "ML Predictions",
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

    if st.button("Generate Prediction", type="primary", key="generate_ml_prediction"):
        feature_payload = {feature: float(latest_ml[feature]) for feature in ML_FEATURES}

        try:
            response = requests.post(
                f"{API_URL}/predict",
                json={"features": feature_payload},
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
            result2.metric("Predicted Next-Day Return", f"{predicted_return:.3f}%")

            if probabilities:
                st.subheader("Direction Probabilities")
                prob_left, prob_right = st.columns(2)
                prob_left.metric("Up", f"{float(probabilities.get('Up', 0.0)) * 100:.1f}%")
                prob_right.metric("Down", f"{float(probabilities.get('Down', 0.0)) * 100:.1f}%")
                st.progress(float(np.clip(probabilities.get(direction, 0.0), 0.0, 1.0)))

            st.caption(
                "The return estimate is expressed in percentage points, matching the dataset's Daily Return scale. "
                "Direction probabilities are model scores and may not be well calibrated."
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
# REMAINING PAGE PLACEHOLDERS
# ==========================================

else:

    st.title(page)

    st.info(
        f"The {page} module will be integrated in the next development step."
    )

