from pathlib import Path
import pandas as pd
import shutil
from datetime import datetime
# Project directories
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "Dataset"
NOTEBOOK_DIR = BASE_DIR / "Notebook"

# Stock files
STOCK_FILES = {
    "HDFCBANK": DATASET_DIR / "HDFC.csv",
    "ICICIBANK": DATASET_DIR / "ICICI.csv",
    "INFY": DATASET_DIR / "Infosys.csv",
    "ITC": DATASET_DIR / "ITC.csv",
    "LT": DATASET_DIR / "LT.csv",
    "RELIANCE": DATASET_DIR / "RELIANCE.csv",
    "SBIN": DATASET_DIR / "SBI.csv",
    "TCS": DATASET_DIR / "TCS.csv",
}

NIFTY_FILE = NOTEBOOK_DIR / "NIFTY 50.csv"


def check_existing_files():
    print("\nChecking StockSense AI datasets...\n")

    for symbol, file_path in STOCK_FILES.items():
        if file_path.exists():
            df = pd.read_csv(file_path)
            print(f"{symbol}: {len(df)} rows")
        else:
            print(f"{symbol}: FILE NOT FOUND")

    if NIFTY_FILE.exists():
        df = pd.read_csv(NIFTY_FILE)
        print(f"NIFTY 50: {len(df)} rows")
    else:
        print("NIFTY 50: FILE NOT FOUND")
def inspect_csv_formats():
    print("\n--- CSV FORMAT INSPECTION ---")

    for symbol, file_path in STOCK_FILES.items():
        df = pd.read_csv(file_path)

        # Remove leading and trailing spaces from column names
        df.columns = df.columns.str.strip()

        print(f"\n{symbol}")
        print("Columns:", df.columns.tolist())
        print("First date:", df["Date"].iloc[0])
        print("Last date:", df["Date"].iloc[-1])

    df = pd.read_csv(NIFTY_FILE)

    # Clean NIFTY column names too
    df.columns = df.columns.str.strip()

    print("\nNIFTY 50")
    print("Columns:", df.columns.tolist())
    print("First row:", df.iloc[0].to_dict())
def load_and_normalize_data():

    print("\n--- NORMALIZATION TEST ---")

    for symbol, file_path in STOCK_FILES.items():

        df = pd.read_csv(file_path)
        df.columns = df.columns.str.strip()

        # Parse stock dates
        df["Date"] = pd.to_datetime(
            df["Date"],
            format="%d-%b-%Y",
            errors="coerce"
        )

        # Convert numeric columns
        numeric_columns = [
            "Prev Close", "Open Price", "High Price",
            "Low Price", "Last Price", "Close Price",
            "Average Price", "Total Traded Quantity",
            "Turnover ₹", "No. of Trades", "Deliverable Qty",
            "% Dly Qt to Traded Qty"
        ]

        for col in numeric_columns:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(",", "", regex=False),
                errors="coerce"
            )

        df = df.dropna(subset=["Date", "Close Price"])
        df = df.sort_values("Date").reset_index(drop=True)

        print(
            f"{symbol}: {len(df)} rows | "
            f"{df['Date'].min().date()} to "
            f"{df['Date'].max().date()} | "
            f"Duplicates: {df['Date'].duplicated().sum()}"
        )

    # NIFTY
    nifty = pd.read_csv(NIFTY_FILE)
    nifty.columns = nifty.columns.str.strip()

    nifty["Date"] = pd.to_datetime(
        nifty["Date"],
        errors="coerce"
    )

    nifty["Close"] = pd.to_numeric(nifty["Close"], errors="coerce")

    nifty = nifty.dropna(subset=["Date", "Close"])
    nifty = nifty.sort_values("Date").reset_index(drop=True)

    print(
        f"NIFTY 50: {len(nifty)} rows | "
        f"{nifty['Date'].min().date()} to "
        f"{nifty['Date'].max().date()} | "
        f"Duplicates: {nifty['Date'].duplicated().sum()}"
    )

def build_features():

    print("\n--- BUILDING STOCK FEATURES ---")

    all_stocks = []

    # =====================================
    # 1. LOAD AND PREPARE STOCK DATA
    # =====================================

    for symbol, file_path in STOCK_FILES.items():

        df = pd.read_csv(file_path)
        df.columns = df.columns.str.strip()

        df["Date"] = pd.to_datetime(
            df["Date"],
            format="%d-%b-%Y",
            errors="coerce"
        )

        numeric_columns = [
            "Prev Close", "Open Price", "High Price",
            "Low Price", "Last Price", "Close Price",
            "Average Price", "Total Traded Quantity",
            "Turnover ₹", "No. of Trades", "Deliverable Qty",
            "% Dly Qt to Traded Qty"
        ]

        for col in numeric_columns:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(",", "", regex=False),
                errors="coerce"
            )

        df = df.dropna(
            subset=["Date", "Close Price"]
        )

        df = df.sort_values("Date").copy()

        # Daily return
        df["Daily Return"] = (
            df["Close Price"].pct_change() * 100
        )

        # SMA
        for window in [5, 20, 50]:
            df[f"SMA_{window}"] = (
                df["Close Price"].rolling(window).mean()
            )

        # EMA
        for span in [5, 20, 50]:
            df[f"EMA_{span}"] = (
                df["Close Price"].ewm(
                    span=span,
                    adjust=False
                ).mean()
            )

        # RSI
        delta = df["Close Price"].diff()

        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.ewm(
            alpha=1/14,
            min_periods=14,
            adjust=False
        ).mean()

        avg_loss = loss.ewm(
            alpha=1/14,
            min_periods=14,
            adjust=False
        ).mean()

        rs = avg_gain / avg_loss

        df["RSI_14"] = 100 - (100 / (1 + rs))

        df["RSI_14"] = df["RSI_14"].mask(
            (avg_loss == 0) & (avg_gain > 0), 100
        )

        df["RSI_14"] = df["RSI_14"].mask(
            (avg_gain == 0) & (avg_loss > 0), 0
        )

        # MACD
        ema_12 = df["Close Price"].ewm(
            span=12, adjust=False
        ).mean()

        ema_26 = df["Close Price"].ewm(
            span=26, adjust=False
        ).mean()

        df["MACD"] = ema_12 - ema_26

        df["MACD_Signal"] = df["MACD"].ewm(
            span=9, adjust=False
        ).mean()

        df["MACD_Histogram"] = (
            df["MACD"] - df["MACD_Signal"]
        )

        # Volatility
        for window in [5, 20]:
            df[f"Volatility_{window}"] = (
                df["Daily Return"].rolling(window).std()
            )

        # Volume features
        df["Volume_Change_%"] = (
            df["Total Traded Quantity"].pct_change() * 100
        )

        df["Volume_SMA_20"] = (
            df["Total Traded Quantity"].rolling(20).mean()
        )

        df["Relative_Volume"] = (
            df["Total Traded Quantity"] / df["Volume_SMA_20"]
        )

        # Bollinger Bands
        df["BB_Middle"] = (
            df["Close Price"].rolling(20).mean()
        )

        df["BB_Std"] = (
            df["Close Price"].rolling(20).std()
        )

        df["BB_Upper"] = df["BB_Middle"] + (2 * df["BB_Std"])
        df["BB_Lower"] = df["BB_Middle"] - (2 * df["BB_Std"])

        df["BB_Width"] = (
            (df["BB_Upper"] - df["BB_Lower"])
            / df["BB_Middle"]
        ) * 100

        # Return lags
        for lag in [1, 2, 3, 4, 5]:
            df[f"Return_Lag_{lag}"] = (
                df["Daily Return"].shift(lag)
            )

        all_stocks.append(df)

    df = pd.concat(all_stocks, ignore_index=True)
    df = df.sort_values(
        ["Symbol", "Date"]
    ).reset_index(drop=True)

    # =====================================
    # 2. NIFTY MARKET FEATURES
    # =====================================

    nifty = pd.read_csv(NIFTY_FILE)
    nifty.columns = nifty.columns.str.strip()

    nifty["Date"] = pd.to_datetime(
        nifty["Date"], errors="coerce"
    )

    nifty["Close"] = pd.to_numeric(
        nifty["Close"], errors="coerce"
    )

    nifty = (
        nifty.dropna(subset=["Date", "Close"])
        .drop_duplicates(subset="Date")
        .sort_values("Date")
        .reset_index(drop=True)
    )

    nifty["NIFTY Daily Return"] = (
        nifty["Close"].pct_change() * 100
    )

    nifty["NIFTY_Return_Lag_1"] = (
        nifty["NIFTY Daily Return"].shift(1)
    )

    nifty["NIFTY_Volatility_20"] = (
        nifty["NIFTY Daily Return"].rolling(
            window=20, min_periods=20
        ).std()
    )

    # Merge benchmark features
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

    # Excess return
    df["Excess_Return_vs_NIFTY"] = (
        df["Daily Return"] - df["NIFTY Daily Return"]
    )

    # Rolling beta
    df["Rolling_Beta_60"] = float("nan")

    for symbol, indices in df.groupby("Symbol").groups.items():

        stock_return = df.loc[indices, "Daily Return"]
        market_return = df.loc[indices, "NIFTY Daily Return"]

        rolling_covariance = stock_return.rolling(
            window=60, min_periods=30
        ).cov(market_return)

        rolling_variance = market_return.rolling(
            window=60, min_periods=30
        ).var()

        df.loc[indices, "Rolling_Beta_60"] = (
            rolling_covariance
            / rolling_variance.replace(0, float("nan"))
        )

    df = df.sort_values(
        ["Symbol", "Date"]
    ).reset_index(drop=True)

    # =====================================
    # 3. VALIDATION
    # =====================================

    required_features = [
        "Daily Return", "SMA_5", "SMA_20", "SMA_50",
        "EMA_5", "EMA_20", "EMA_50", "RSI_14",
        "MACD", "MACD_Signal", "MACD_Histogram",
        "Volatility_5", "Volatility_20", "BB_Width",
        "Return_Lag_1", "Return_Lag_2", "Return_Lag_3",
        "Return_Lag_4", "Return_Lag_5",
        "Volume_Change_%", "Volume_SMA_20", "Relative_Volume",
        "NIFTY Daily Return", "NIFTY_Return_Lag_1",
        "NIFTY_Volatility_20", "Excess_Return_vs_NIFTY",
        "Rolling_Beta_60"
    ]

    print("\nFinal dataset shape:", df.shape)
    print("Number of ML features:", len(required_features))

    print("\nMissing values in ML features:")
    print(df[required_features].isna().sum())

    print("\nLatest available date:", df["Date"].max())

    print("\nFeature generation completed successfully.")

    return df
def save_features_safely(features_df):

    output_path = BASE_DIR / "Notebook" / "stocksense_features.csv"

    # Validate required columns
    required_columns = [
        "Symbol",
        "Date",
        "Daily Return",
        "SMA_5",
        "SMA_20",
        "SMA_50",
        "EMA_5",
        "EMA_20",
        "EMA_50",
        "RSI_14",
        "MACD",
        "MACD_Signal",
        "MACD_Histogram",
        "Volatility_5",
        "Volatility_20",
        "BB_Width",
        "Return_Lag_1",
        "Return_Lag_2",
        "Return_Lag_3",
        "Return_Lag_4",
        "Return_Lag_5",
        "Volume_Change_%",
        "Volume_SMA_20",
        "Relative_Volume",
        "NIFTY Daily Return",
        "NIFTY_Return_Lag_1",
        "NIFTY_Volatility_20",
        "Excess_Return_vs_NIFTY",
        "Rolling_Beta_60"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in features_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Validate records
    if features_df.empty:
        raise ValueError("Feature dataset is empty.")

    if features_df.duplicated(["Symbol", "Date"]).any():
        raise ValueError("Duplicate stock-date records found.")

    # Create backup
    if output_path.exists():

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        backup_path = output_path.with_name(
            f"stocksense_features_backup_{timestamp}.csv"
        )

        shutil.copy2(output_path, backup_path)

        print(f"Backup created: {backup_path}")

    # Save new dataset
    features_df.to_csv(output_path, index=False)

    print("\nFeature dataset saved successfully!")
    print(f"Location: {output_path}")
    print(f"Shape: {features_df.shape}")
if __name__ == "__main__":
    check_existing_files()
    inspect_csv_formats()
    load_and_normalize_data()
    featured_df = build_features()  
    save_features_safely(featured_df)
featured_df.to_csv("features_preview.csv", index=False)

print("\nPreview CSV saved successfully.")
print("Unique stock-date records:",
      featured_df[["Symbol", "Date"]].drop_duplicates().shape[0])

print("Duplicate stock-date records:",
      featured_df.duplicated(["Symbol", "Date"]).sum())