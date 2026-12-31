from pathlib import Path
import os
import pandas as pd
import shutil
import numpy as np
from datetime import datetime, timedelta
import zipfile
import urllib.request
import urllib.error
import time
import re
import sys
from io import BytesIO
# Project directories
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "Dataset"
NOTEBOOK_DIR = BASE_DIR / "Notebook"

# Central stock universe.
# Add or remove symbols here; all daily-update and feature-building functions
# use this same mapping.
EXISTING_STOCK_FILES = {
    "HDFCBANK": DATASET_DIR / "HDFC.csv",
    "ICICIBANK": DATASET_DIR / "ICICI.csv",
    "INFY": DATASET_DIR / "Infosys.csv",
    "ITC": DATASET_DIR / "ITC.csv",
    "LT": DATASET_DIR / "LT.csv",
    "RELIANCE": DATASET_DIR / "RELIANCE.csv",
    "SBIN": DATASET_DIR / "SBI.csv",
    "TCS": DATASET_DIR / "TCS.csv",
}

NEW_STOCKS = [
    "AXISBANK",
    "KOTAKBANK",
    "BAJFINANCE",
    "HCLTECH",
    "WIPRO",
    "NTPC",
    "POWERGRID",
    "HINDUNILVR",
    "BEL",
    "MARUTI",
    "M&M",
    "BHARTIARTL",
]

STOCK_FILES = {
    **EXISTING_STOCK_FILES,
    **{symbol: DATASET_DIR / f"{symbol.replace('&', 'AND')}.csv"
       for symbol in NEW_STOCKS},
}

RAW_STOCK_COLUMNS = [
    "Symbol", "Series", "Date", "Prev Close", "Open Price", "High Price",
    "Low Price", "Last Price", "Close Price", "Average Price",
    "Total Traded Quantity", "Turnover ₹", "No. of Trades",
    "Deliverable Qty", "% Dly Qt to Traded Qty"
]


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
    output_path = NOTEBOOK_DIR / "stocksense_features.csv"

    required_columns = [
        "Symbol", "Date",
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

    missing_columns = [
        column for column in required_columns
        if column not in features_df.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if features_df.empty:
        raise ValueError("Feature dataset is empty.")

    if features_df.duplicated(["Symbol", "Date"]).any():
        raise ValueError("Duplicate stock-date records found.")

    # Write the proposed dataset to a temporary CSV first.
    temp_path = output_path.with_name("stocksense_features_temporary.csv")

    try:
        features_df.to_csv(temp_path, index=False)
        new_saved_df = pd.read_csv(temp_path)

        if len(new_saved_df) != len(features_df):
            raise ValueError("Feature dataset row-count validation failed.")

        if new_saved_df.duplicated(["Symbol", "Date"]).any():
            raise ValueError("Duplicate records found in temporary feature file.")

        # If the newly generated CSV is identical to the current CSV,
        # do not create a backup and do not rewrite the main file.
        if output_path.exists():
            current_df = pd.read_csv(output_path)

            if current_df.equals(new_saved_df):
                temp_path.unlink()
                print("Feature dataset unchanged — save and backup skipped.")
                return

            # Back up the current main file only if it differs from
            # the most recent backup. This prevents duplicate backups.
            backup_folder = NOTEBOOK_DIR / "backups"
            backup_folder.mkdir(parents=True, exist_ok=True)

            existing_backups = sorted(
                backup_folder.glob("stocksense_features_backup_*.csv"),
                key=lambda path: path.stat().st_mtime
            )

            create_backup = True

            if existing_backups:
                latest_backup_df = pd.read_csv(existing_backups[-1])

                if current_df.equals(latest_backup_df):
                    create_backup = False

            if create_backup:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_path = backup_folder / (
                    f"stocksense_features_backup_{timestamp}.csv"
                )
                shutil.copy2(output_path, backup_path)
                print(f"Backup created: {backup_path}")
            else:
                print("Backup skipped — previous version is already backed up.")

        # Replace the main dataset only after all validations pass.
        os.replace(temp_path, output_path)

    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise

    print("\\nFeature dataset saved successfully!")
    print(f"Location: {output_path}")
    print(f"Shape: {features_df.shape}")



def _normalize_historical_bhavcopy(raw_df, target_symbols):
    """Normalize legacy NSE and UDiFF bhavcopy columns to project CSV schema."""
    df = raw_df.copy()
    df.columns = df.columns.astype(str).str.strip()

    # UDiFF format (introduced July 2024).
    udiff_map = {
        "TckrSymb": "Symbol",
        "SctySrs": "Series",
        "TradDt": "Date",
        "PrvsClsgPric": "Prev Close",
        "OpnPric": "Open Price",
        "HghPric": "High Price",
        "LwPric": "Low Price",
        "LastPric": "Last Price",
        "ClsPric": "Close Price",
        "TtlTradgVol": "Total Traded Quantity",
        "TtlTrfVal": "Turnover ₹",
        "TtlNbOfTxsExctd": "No. of Trades",
    }

    # Legacy CM bhavcopy format (before July 2024).
    legacy_map = {
        "SYMBOL": "Symbol",
        "SERIES": "Series",
        "DATE1": "Date",
        "PREV_CLOSE": "Prev Close",
        "OPEN_PRICE": "Open Price",
        "HIGH_PRICE": "High Price",
        "LOW_PRICE": "Low Price",
        "LAST_PRICE": "Last Price",
        "CLOSE_PRICE": "Close Price",
        "AVG_PRICE": "Average Price",
        "TTL_TRD_QNTY": "Total Traded Quantity",
        "TURNOVER_LACS": "Turnover ₹",
        "NO_OF_TRADES": "No. of Trades",
        "DELIV_QTY": "Deliverable Qty",
        "DELIV_PER": "% Dly Qt to Traded Qty",
    }

    if "TckrSymb" in df.columns:
        missing = set(udiff_map) - set(df.columns)
        if missing:
            raise ValueError(f"UDiFF file missing columns: {sorted(missing)}")
        df = df.rename(columns=udiff_map)
        df = df[
            (df["Series"].astype(str).str.strip() == "EQ")
            & (df.get("Sgmt", pd.Series("CM", index=df.index)).astype(str).str.strip() == "CM")
        ].copy()
    else:
        # Legacy archives have historically appeared with uppercase headers.
        df.columns = [str(c).strip().upper() for c in df.columns]
        missing = set(legacy_map) - set(df.columns)
        if missing:
            raise ValueError(f"Legacy bhavcopy missing columns: {sorted(missing)}")
        df = df.rename(columns=legacy_map)
        df = df[df["Series"].astype(str).str.strip() == "EQ"].copy()
        # Legacy turnover is expressed in lakh rupees; project stores rupees.
        df["Turnover ₹"] = pd.to_numeric(
            df["Turnover ₹"], errors="coerce"
        ) * 100000

    df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
    df = df[df["Symbol"].isin(target_symbols)].copy()

    if "Average Price" not in df.columns:
        df["Average Price"] = (
            pd.to_numeric(df.get("Turnover ₹"), errors="coerce")
            / pd.to_numeric(
                df.get("Total Traded Quantity"), errors="coerce"
            ).replace(0, np.nan)
        )

    for column in RAW_STOCK_COLUMNS:
        if column not in df.columns:
            df[column] = np.nan

    df = df[RAW_STOCK_COLUMNS]
    date_sample = str(df["Date"].dropna().iloc[0]) if df["Date"].notna().any() else ""
    if re.match(r"^\d{4}-\d{2}-\d{2}", date_sample):
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce", format="%Y-%m-%d")
    else:
        df["Date"] = pd.to_datetime(
            df["Date"], errors="coerce", format="%d-%b-%Y"
        )

    numeric_columns = [
        "Prev Close", "Open Price", "High Price", "Low Price", "Last Price",
        "Close Price", "Average Price", "Total Traded Quantity", "Turnover ₹",
        "No. of Trades", "Deliverable Qty", "% Dly Qt to Traded Qty"
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column].astype(str).str.replace(",", "", regex=False),
            errors="coerce"
        )

    df = df.dropna(subset=["Symbol", "Date", "Close Price"])
    df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    if df.duplicated(["Symbol", "Date"]).any():
        raise ValueError("Duplicate Symbol-Date records in historical bhavcopy.")

    return df


def download_historical_stock_data(symbols=None, years=5, request_delay=0.35):
    """
    Backfill historical daily NSE cash-market data for new stocks.

    Downloads one market-wide bhavcopy per calendar date, filters the requested
    symbols, supports legacy archives and UDiFF, and creates new CSVs only.
    Existing CSVs are never overwritten by this function.
    """
    from datetime import date
    from io import BytesIO

    symbols = [str(x).strip().upper() for x in (symbols or NEW_STOCKS)]
    unknown = sorted(set(symbols) - set(STOCK_FILES))
    if unknown:
        raise ValueError(f"Symbols are not configured in STOCK_FILES: {unknown}")

    already_present = [symbol for symbol in symbols if STOCK_FILES[symbol].exists()]
    if already_present:
        raise FileExistsError(
            "Historical backfill will not overwrite existing files. "
            f"Already present: {already_present}. Remove them from the request "
            "or archive them explicitly before retrying."
        )

    end_date = date.today() - timedelta(days=1)
    start_date = end_date - timedelta(days=365 * years)
    cutover = date(2024, 7, 8)

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 Chrome/120.0 Safari/537.36",
        "Accept": "*/*",
        "Referer": "https://www.nseindia.com/all-reports"
    }

    print("\\n--- NSE HISTORICAL BACKFILL ---")
    print("Symbols:", symbols)
    print(f"Requested period: {start_date} to {end_date}")
    print("Source: NSE daily cash-market bhavcopy archives")

    collected = {symbol: [] for symbol in symbols}
    downloaded_days = 0
    unavailable_days = 0
    failed_dates = []

    current = start_date
    while current <= end_date:
        if current >= cutover:
            filename = (
                f"BhavCopy_NSE_CM_0_0_0_{current.strftime('%Y%m%d')}_F_0000.csv.zip"
            )
            url = f"https://nsearchives.nseindia.com/content/cm/{filename}"
        else:
            month = current.strftime("%b").upper()
            filename = f"cm{current.strftime('%d%b%Y').upper()}bhav.csv.zip"
            url = (
                "https://nsearchives.nseindia.com/content/historical/"
                f"EQUITIES/{current.year}/{month}/{filename}"
            )

        # NSE archives are not published on Saturdays or Sundays.
        if current.weekday() >= 5:
            current += timedelta(days=1)
            continue

        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=25) as response:
                payload = response.read()

            with zipfile.ZipFile(BytesIO(payload), "r") as archive:
                bad_member = archive.testzip()
                if bad_member is not None:
                    raise ValueError(f"Corrupt ZIP member: {bad_member}")
                csv_files = [
                    name for name in archive.namelist()
                    if name.lower().endswith(".csv")
                ]
                if len(csv_files) != 1:
                    raise ValueError(
                        f"Expected one CSV in {filename}; found {len(csv_files)}"
                    )
                with archive.open(csv_files[0]) as csv_file:
                    raw_df = pd.read_csv(csv_file)

            day_df = _normalize_historical_bhavcopy(raw_df, set(symbols))
            if not day_df.empty:
                parsed_days = day_df["Date"].dt.date.unique()
                if len(parsed_days) != 1 or parsed_days[0] != current:
                    raise ValueError(
                        f"Bhavcopy date mismatch for {current}: {parsed_days}"
                    )
                for symbol, group in day_df.groupby("Symbol"):
                    collected[symbol].append(group)
                downloaded_days += 1

        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                unavailable_days += 1  # Usually a weekend or exchange holiday.
            else:
                failed_dates.append((current.isoformat(), str(exc)))
                print(f"{current}: HTTP error {exc.code}")
        except (urllib.error.URLError, TimeoutError, zipfile.BadZipFile) as exc:
            failed_dates.append((current.isoformat(), str(exc)))
            print(f"{current}: download error: {exc}")
        except Exception as exc:
            failed_dates.append((current.isoformat(), str(exc)))
            print(f"{current}: validation error: {exc}")

        current += timedelta(days=1)
        time.sleep(request_delay)

    # Validate the entire requested batch before writing any stock file.
    prepared = {}
    for symbol in symbols:
        if not collected[symbol]:
            raise ValueError(
                f"No historical rows were downloaded for {symbol}; no files saved."
            )

        stock_df = pd.concat(collected[symbol], ignore_index=True)
        stock_df = stock_df.sort_values("Date").reset_index(drop=True)

        if stock_df.duplicated(["Symbol", "Date"]).any():
            raise ValueError(f"Duplicate records found for {symbol}.")

        if stock_df["Close Price"].isna().any():
            raise ValueError(f"Missing closing prices found for {symbol}.")

        # Match the established raw CSV date format.
        stock_df["Date"] = stock_df["Date"].dt.strftime("%d-%b-%Y")
        prepared[symbol] = stock_df[RAW_STOCK_COLUMNS]

    # Write temporary files and validate them before creating final CSVs.
    temp_paths = []
    try:
        for symbol, stock_df in prepared.items():
            output_path = STOCK_FILES[symbol]
            output_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = output_path.with_name(output_path.stem + "_backfill_temporary.csv")
            stock_df.to_csv(temp_path, index=False)

            check = pd.read_csv(temp_path)
            check_dates = pd.to_datetime(
                check["Date"], format="%d-%b-%Y", errors="coerce"
            )
            if check_dates.isna().any() or check.duplicated(["Symbol", "Date"]).any():
                raise ValueError(f"Saved-file validation failed for {symbol}.")
            if len(check) != len(stock_df):
                raise ValueError(f"Row-count validation failed for {symbol}.")
            temp_paths.append((temp_path, output_path))

        for temp_path, output_path in temp_paths:
            if output_path.exists():
                raise FileExistsError(
                    f"Refusing to overwrite file created during backfill: {output_path}"
                )
            os.replace(temp_path, output_path)

    except Exception:
        for temp_path, _ in temp_paths:
            if temp_path.exists():
                temp_path.unlink()
        raise

    print("\\n--- HISTORICAL BACKFILL SUMMARY ---")
    print("Successful market dates:", downloaded_days)
    print("Unavailable dates (typically holidays/weekends):", unavailable_days)
    print("Dates with download/validation errors:", len(failed_dates))
    for symbol, stock_df in prepared.items():
        parsed = pd.to_datetime(stock_df["Date"], format="%d-%b-%Y")
        print(
            f"{symbol}: {len(stock_df):,} rows | "
            f"{parsed.min().date()} to {parsed.max().date()}"
        )

    if failed_dates:
        print("\\nWARNING: Some dates failed and should be reviewed before relying "
              "on the historical coverage.")
        for failed_date, reason in failed_dates[:20]:
            print(f"{failed_date}: {reason}")

    print("\\nHistorical backfill completed. Existing stock files were not modified.")
    return prepared


def download_latest_nse_bhavcopy(max_lookback_days=10):
    """Download the newest available NSE CM-UDiFF Bhavcopy ZIP.

    Tries recent calendar dates because NSE reports are published only on
    trading days and may appear with a delay. A file is retained only after
    ZIP integrity, CSV schema, report date, and configured-stock coverage checks.
    """
    download_folder = BASE_DIR / "raw_downloads"
    download_folder.mkdir(parents=True, exist_ok=True)

    required_columns = {
        "TckrSymb", "SctySrs", "Sgmt", "TradDt", "ClsPric",
        "OpnPric", "HghPric", "LwPric", "TtlTradgVol"
    }
    target_stocks = set(STOCK_FILES)

    today = datetime.now().date()
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 Chrome/120.0 Safari/537.36",
        "Accept": "*/*",
        "Referer": "https://www.nseindia.com/all-reports"
    }

    print("\\n--- AUTOMATIC NSE BHAVCOPY DOWNLOAD ---")

    for offset in range(max_lookback_days + 1):
        report_date = today - timedelta(days=offset)
        date_text = report_date.strftime("%Y%m%d")
        filename = f"BhavCopy_NSE_CM_0_0_0_{date_text}_F_0000.csv.zip"
        url = f"https://nsearchives.nseindia.com/content/cm/{filename}"
        destination = download_folder / filename
        request = urllib.request.Request(url, headers=headers)

        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = response.read()

            # Validate the downloaded bytes before saving them.
            from io import BytesIO
            with zipfile.ZipFile(BytesIO(payload), "r") as archive:
                bad_member = archive.testzip()
                if bad_member is not None:
                    raise ValueError(f"Corrupt ZIP member: {bad_member}")

                csv_files = [
                    name for name in archive.namelist()
                    if name.lower().endswith(".csv")
                ]
                if len(csv_files) != 1:
                    raise ValueError(
                        f"Expected one CSV in ZIP, found {len(csv_files)}"
                    )
                with archive.open(csv_files[0]) as csv_file:
                    sample = pd.read_csv(csv_file)

            sample.columns = sample.columns.str.strip()
            missing = required_columns - set(sample.columns)
            if missing:
                raise ValueError(f"NSE schema missing columns: {sorted(missing)}")

            sample = sample[
                (sample["SctySrs"] == "EQ") &
                (sample["Sgmt"] == "CM") &
                (sample["TckrSymb"].isin(target_stocks))
            ]
            found = set(sample["TckrSymb"].dropna().unique())
            if found != target_stocks:
                raise ValueError(
                    f"Report does not contain the configured stock universe. "
                    f"Missing: {sorted(target_stocks - found)}"
                )

            parsed_dates = pd.to_datetime(sample["TradDt"], errors="coerce").dropna().dt.date.unique()
            if len(parsed_dates) != 1 or parsed_dates[0] != report_date:
                raise ValueError(
                    f"Report date mismatch. Expected {report_date}, got {parsed_dates}"
                )

            # Atomic save: incomplete downloads never become the active ZIP.
            temp_path = destination.with_suffix(destination.suffix + ".part")
            temp_path.write_bytes(payload)
            temp_path.replace(destination)

            print(f"Downloaded and validated: {filename}")
            print(f"Report date: {report_date} | Size: {len(payload):,} bytes")
            return destination

        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            print(f"{report_date}: report unavailable ({exc})")
        except Exception as exc:
            print(f"{report_date}: validation/download failed ({exc})")

    raise FileNotFoundError(
        f"No valid NSE Bhavcopy found in the last {max_lookback_days + 1} calendar days. "
        "No historical CSV files were modified."
    )



def cleanup_old_nse_bhavcopies(keep_path):
    """Keep the successfully processed Bhavcopy and remove older downloads."""
    download_folder = BASE_DIR / "raw_downloads"
    keep_path = Path(keep_path).resolve()

    removed = 0
    for old_path in download_folder.glob(
        "BhavCopy_NSE_CM_0_0_0_*_F_0000.csv.zip"
    ):
        if old_path.resolve() == keep_path:
            continue
        old_path.unlink()
        removed += 1

    print(f"Old NSE Bhavcopy files removed: {removed}")
    print(f"Retained NSE Bhavcopy: {keep_path.name}")



def parse_nse_bhavcopy(zip_path=None):

    if zip_path is None:
        download_folder = BASE_DIR / "raw_downloads"
        zip_files = sorted(
            download_folder.glob("BhavCopy_NSE_CM_0_0_0_*_F_0000.csv.zip"),
            key=lambda path: path.stat().st_mtime,
            reverse=True
        )
        if not zip_files:
            raise FileNotFoundError(
                "No NSE Bhavcopy ZIP supplied and no matching ZIP found in raw_downloads."
            )
        zip_path = zip_files[0]

    print("\n--- READING NSE BHAVCOPY ---")
    print(f"File: {zip_path.name}")

    # Read CSV directly from ZIP
    with zipfile.ZipFile(zip_path, "r") as archive:

        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if len(csv_files) != 1:
            raise ValueError(
                f"Expected one CSV inside ZIP, found {len(csv_files)}"
            )

        with archive.open(csv_files[0]) as file:
            df = pd.read_csv(file)

    print("Original NSE rows:", len(df))

    # Select all configured stocks and EQ series.
    target_stocks = set(STOCK_FILES)

    df = df[
        (df["TckrSymb"].isin(target_stocks)) &
        (df["SctySrs"] == "EQ") &
        (df["Sgmt"] == "CM")
    ].copy()

    found_stocks = set(df["TckrSymb"].dropna().unique())
    missing_stocks = target_stocks - found_stocks
    if missing_stocks:
        raise ValueError(
            f"Configured stocks missing from NSE report: {sorted(missing_stocks)}"
        )

    # Convert NSE columns to our existing column names
    df = df.rename(columns={
        "TckrSymb": "Symbol",
        "SctySrs": "Series",
        "TradDt": "Date",
        "PrvsClsgPric": "Prev Close",
        "OpnPric": "Open Price",
        "HghPric": "High Price",
        "LwPric": "Low Price",
        "LastPric": "Last Price",
        "ClsPric": "Close Price",
        "TtlTradgVol": "Total Traded Quantity",
        "TtlTrfVal": "Turnover ₹",
        "TtlNbOfTxsExctd": "No. of Trades"
    })

    # Convert date
    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    # Fields not supplied by this report
    df["Average Price"] = (
        df["Turnover ₹"] /
        df["Total Traded Quantity"].replace(0, np.nan)
    )

    df["Deliverable Qty"] = np.nan
    df["% Dly Qt to Traded Qty"] = np.nan

    # Keep the same raw-data column structure
    required_columns = [
        "Symbol",
        "Series",
        "Date",
        "Prev Close",
        "Open Price",
        "High Price",
        "Low Price",
        "Last Price",
        "Close Price",
        "Average Price",
        "Total Traded Quantity",
        "Turnover ₹",
        "No. of Trades",
        "Deliverable Qty",
        "% Dly Qt to Traded Qty"
    ]

    df = df[required_columns]

    df = df.sort_values("Symbol").reset_index(drop=True)

    # Basic validation
    if df["Date"].nunique() != 1:
        raise ValueError("Unexpected multiple dates in report.")

    if df.duplicated(["Symbol", "Date"]).any():
        raise ValueError("Duplicate stock-date records found.")

    print("\n--- FILTERED NSE DATA ---")
    print("Selected stocks:", df["Symbol"].nunique())
    print("Filtered rows:", len(df))
    print("Report date:", df["Date"].iloc[0].date())

    print("\nSelected stock records:")
    print(
        df[[
            "Symbol",
            "Date",
            "Open Price",
            "High Price",
            "Low Price",
            "Close Price",
            "Total Traded Quantity"
        ]].to_string(index=False)
    )

    return df


def update_stock_history(nse_df, dry_run=True):

    stock_files = STOCK_FILES

    report_date = pd.to_datetime(nse_df["Date"].iloc[0])

    update_plan = []

    print("\n--- STOCK HISTORY UPDATE ---")
    print("Dry run:", dry_run)

    # 1. Validate all configured stock files and prepare updates.
    for symbol, file_path in stock_files.items():

        if not file_path.exists():
            raise FileNotFoundError(f"Missing file: {file_path}")

        old_df = pd.read_csv(file_path)
        old_df.columns = old_df.columns.str.strip()

        if "Date" not in old_df.columns:
            raise ValueError(f"Date column missing in {file_path.name}")

        old_df["Date"] = pd.to_datetime(
            old_df["Date"],
            format="%d-%b-%Y",
            errors="coerce"
        )

        if old_df["Date"].isna().any():
            raise ValueError(f"Invalid dates in {file_path.name}")

        if old_df["Date"].duplicated().any():
            raise ValueError(f"Duplicate dates in {file_path.name}")

        new_row = nse_df[nse_df["Symbol"] == symbol].copy()

        if len(new_row) != 1:
            raise ValueError(f"Expected one record for {symbol}")

        if report_date in old_df["Date"].values:
            print(f"{symbol}: Already exists — skipped")
            continue

        # Match the existing CSV's column structure.
        missing_columns = set(old_df.columns) - set(new_row.columns)
        extra_columns = set(new_row.columns) - set(old_df.columns)

        if missing_columns or extra_columns:
            raise ValueError(
                f"Column mismatch for {symbol}. "
                f"Missing: {missing_columns}, Extra: {extra_columns}"
            )

        new_row = new_row[old_df.columns]

        combined_df = pd.concat(
            [old_df, new_row],
            ignore_index=True
        )

        combined_df["Date"] = pd.to_datetime(combined_df["Date"])

        combined_df = combined_df.sort_values(
            "Date",
            ascending=False
        ).reset_index(drop=True)

        if combined_df["Date"].duplicated().any():
            raise ValueError(f"Duplicate dates after update: {symbol}")

        # Preserve the original date format in CSV.
        combined_df["Date"] = combined_df["Date"].dt.strftime("%d-%b-%Y")

        update_plan.append({
            "symbol": symbol,
            "path": file_path,
            "old_rows": len(old_df),
            "new_rows": len(combined_df),
            "data": combined_df
        })

        print(f"{symbol}: {len(old_df)} -> {len(combined_df)} rows")

    print("\nRecords ready:", len(update_plan))

    if dry_run:
        print("DRY RUN COMPLETE — NO FILES MODIFIED.")
        return

    if not update_plan:
        print("No new records to append.")
        return

    # 2. Create timestamped backups before writing anything.
    backup_folder = BASE_DIR / "Dataset" / "backups"
    backup_folder.mkdir(parents=True, exist_ok=True)

    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

    for item in update_plan:
        backup_path = backup_folder / (
            f"{item['path'].stem}_backup_{timestamp}.csv"
        )
        shutil.copy2(item["path"], backup_path)
        print(f"Backup created: {backup_path.name}")

    # 3. Write temporary files and validate them.
    temp_files = []

    try:
        for item in update_plan:

            temp_path = item["path"].with_name(
                item["path"].stem + "_temporary.csv"
            )

            item["data"].to_csv(temp_path, index=False)

            check_df = pd.read_csv(temp_path)

            if len(check_df) != item["new_rows"]:
                raise ValueError(
                    f"Row validation failed for {item['symbol']}"
                )

            check_df["Date"] = pd.to_datetime(
                check_df["Date"],
                format="%d-%b-%Y",
                errors="coerce"
            )

            if check_df["Date"].isna().any():
                raise ValueError(
                    f"Date validation failed for {item['symbol']}"
                )

            if check_df["Date"].duplicated().any():
                raise ValueError(
                    f"Duplicate dates in temporary file: {item['symbol']}"
                )

            temp_files.append((temp_path, item["path"]))

        # 4. Replace original files only after all temporary files pass.
        for temp_path, original_path in temp_files:
            os.replace(temp_path, original_path)

    except Exception:
        for temp_path, _ in temp_files:
            if temp_path.exists():
                temp_path.unlink()
        raise

    print("\n--- UPDATE SUCCESSFUL ---")

    for item in update_plan:
        print(
            f"{item['symbol']}: "
            f"{item['old_rows']} -> {item['new_rows']} rows"
        )

    print("Backups stored in:", backup_folder)

def update_nifty_history(dry_run=True):

    nifty_path = BASE_DIR / "Notebook" / "NIFTY 50.csv"
    download_folder = BASE_DIR / "raw_downloads"

    downloaded_files = list(download_folder.glob("NIFTY*.csv"))

    if len(downloaded_files) != 1:
        raise ValueError(
            f"Expected exactly one NIFTY CSV, found {len(downloaded_files)}"
        )

    downloaded_path = downloaded_files[0]

    print("\n--- NIFTY HISTORY UPDATE ---")
    print("Dry run:", dry_run)
    print("Downloaded file:", downloaded_path.name)

    # Load existing historical data and normalize harmless header whitespace.
    old_df = pd.read_csv(nifty_path)
    old_df.columns = old_df.columns.astype(str).str.strip()

    # NSE's downloaded file uses DATE/OPEN/HIGH/LOW/CLOSE (with a trailing
    # space after CLOSE in this particular export) and has no Index Name field.
    new_df = pd.read_csv(downloaded_path)
    new_df.columns = new_df.columns.astype(str).str.strip()
    new_df = new_df.rename(columns={
        "DATE": "Date",
        "OPEN": "Open",
        "HIGH": "High",
        "LOW": "Low",
        "CLOSE": "Close",
    })

    if "Index Name" not in new_df.columns:
        new_df.insert(0, "Index Name", "NIFTY 50")

    required_columns = [
        "Index Name", "Date", "Open", "High", "Low", "Close"
    ]

    if old_df.columns.tolist() != required_columns:
        raise ValueError(
            "Existing NIFTY columns do not match expected schema. "
            f"Found: {old_df.columns.tolist()}"
        )

    if set(new_df.columns) != set(required_columns):
        raise ValueError(
            "Downloaded NIFTY columns could not be normalized to expected schema. "
            f"Found: {new_df.columns.tolist()}"
        )

    # Enforce the same column order as the existing project dataset.
    new_df = new_df[required_columns]

    # The NSE export uses dates such as 30-Dec-26. Let pandas parse the
    # two-digit year while rejecting invalid dates.
    old_df["Date"] = pd.to_datetime(old_df["Date"], errors="coerce")
    new_df["Date"] = pd.to_datetime(new_df["Date"], format="%d-%b-%y", errors="coerce")

    if old_df["Date"].isna().any() or new_df["Date"].isna().any():
        raise ValueError("Invalid dates found in NIFTY data.")

    old_df["Index Name"] = old_df["Index Name"].astype(str).str.strip()
    new_df["Index Name"] = new_df["Index Name"].astype(str).str.strip()

    if not (old_df["Index Name"] == "NIFTY 50").all():
        raise ValueError("Unexpected index name in existing data.")

    if not (new_df["Index Name"] == "NIFTY 50").all():
        raise ValueError("Downloaded file contains another index.")

    # Validate numeric OHLC values.
    for column in ["Open", "High", "Low", "Close"]:
        old_df[column] = pd.to_numeric(old_df[column], errors="coerce")
        new_df[column] = pd.to_numeric(new_df[column], errors="coerce")

    if old_df[["Open", "High", "Low", "Close"]].isna().any().any():
        raise ValueError("Invalid OHLC values in existing NIFTY data.")

    if new_df[["Open", "High", "Low", "Close"]].isna().any().any():
        raise ValueError("Invalid OHLC values in downloaded NIFTY data.")

    if old_df["Date"].duplicated().any():
        raise ValueError("Duplicate dates in existing NIFTY data.")

    if new_df["Date"].duplicated().any():
        raise ValueError("Duplicate dates in downloaded NIFTY data.")

    # Identify genuinely new dates; overlapping historical rows are skipped.
    existing_dates = set(old_df["Date"].dt.normalize())
    new_records = new_df[
        ~new_df["Date"].dt.normalize().isin(existing_dates)
    ].copy()

    print("Existing rows:", len(old_df))
    print("Downloaded rows:", len(new_df))
    print("New records:", len(new_records))

    if new_records.empty:
        print("No new NIFTY records to append.")
        return

    combined_df = pd.concat([old_df, new_records], ignore_index=True)
    combined_df = combined_df.sort_values("Date").reset_index(drop=True)

    if combined_df["Date"].duplicated().any():
        raise ValueError("Duplicate dates after combining NIFTY data.")

    print("\nNew records identified:")
    print(new_records.to_string(index=False))
    print("\nExpected final rows:", len(combined_df))
    print("Latest date:", combined_df["Date"].max().date())

    if dry_run:
        print("\nDRY RUN COMPLETE — NO FILES MODIFIED.")
        return

    # Back up existing NIFTY history before replacing it.
    backup_folder = BASE_DIR / "Notebook" / "backups"
    backup_folder.mkdir(parents=True, exist_ok=True)
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_folder / f"NIFTY_50_backup_{timestamp}.csv"
    shutil.copy2(nifty_path, backup_path)

    # Write and validate a temporary file before atomic replacement.
    temp_path = nifty_path.with_name("NIFTY_50_temporary.csv")

    try:
        combined_df.to_csv(temp_path, index=False, date_format="%Y-%m-%d")
        check_df = pd.read_csv(temp_path)
        check_df["Date"] = pd.to_datetime(check_df["Date"], errors="coerce")

        if len(check_df) != len(combined_df):
            raise ValueError("NIFTY row-count validation failed.")
        if check_df["Date"].isna().any():
            raise ValueError("NIFTY date validation failed after saving.")
        if check_df["Date"].duplicated().any():
            raise ValueError("NIFTY duplicate validation failed.")

        os.replace(temp_path, nifty_path)

    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise

    print("\nNIFTY HISTORY UPDATED SUCCESSFULLY!")
    print("Final rows:", len(combined_df))
    print("Latest date:", combined_df["Date"].max().date())
    print("Backup:", backup_path)


def reconcile_prediction_history():
    """
    Match pending prospective predictions to the next NIFTY trading session
    once that exact session's stock closing price is present in the local data.
    """
    history_path = (
        BASE_DIR / "backend" / "app" / "ml" / "artifacts"
        / "prediction_history.csv"
    )

    if not history_path.exists():
        print("\nPrediction history not found — reconciliation skipped.")
        return

    history = pd.read_csv(history_path)

    # CSV columns containing text/booleans may be inferred as float when
    # their existing values are blank. Set their intended dtype before updates.
    for column in ["Target_Date", "Actual_Direction", "Direction_Correct", "Status"]:
        if column in history.columns:
            history[column] = history[column].astype("object")

    required_history_columns = [
        "Prediction_Date", "Target_Date", "Symbol", "Previous_Close",
        "Predicted_Return", "Predicted_Direction", "Actual_Close",
        "Actual_Return", "Actual_Direction", "Absolute_Error",
        "Direction_Correct", "Status"
    ]
    missing_columns = [
        column for column in required_history_columns
        if column not in history.columns
    ]
    if missing_columns:
        raise ValueError(
            "Prediction history is missing required columns: "
            f"{missing_columns}"
        )

    pending_mask = history["Status"].astype(str).str.lower().eq("pending")
    pending_indices = history.index[pending_mask].tolist()

    if not pending_indices:
        print("\nNo pending predictions to reconcile.")
        return

    # NIFTY dates define actual market trading sessions.
    nifty = pd.read_csv(NIFTY_FILE)
    nifty["Date"] = pd.to_datetime(nifty["Date"], errors="coerce")
    trading_dates = sorted(nifty["Date"].dropna().dt.normalize().unique())

    completed = 0
    still_pending = 0

    for index in pending_indices:
        row = history.loc[index]
        prediction_date = pd.to_datetime(
            row["Prediction_Date"], errors="coerce"
        )
        if pd.isna(prediction_date):
            raise ValueError(
                f"Invalid Prediction_Date at prediction history row {index}."
            )

        prediction_day = prediction_date.normalize()
        next_sessions = [
            date for date in trading_dates if date > prediction_day
        ]
        if not next_sessions:
            still_pending += 1
            continue

        target_date = pd.Timestamp(next_sessions[0]).normalize()
        symbol = str(row["Symbol"]).strip().upper()

        if symbol not in STOCK_FILES:
            raise ValueError(
                f"Unknown symbol '{symbol}' in prediction history row {index}."
            )

        stock = pd.read_csv(STOCK_FILES[symbol])
        stock.columns = stock.columns.str.strip()
        stock["Date"] = pd.to_datetime(
            stock["Date"], format="%d-%b-%Y", errors="coerce"
        )
        stock["Close Price"] = pd.to_numeric(
            stock["Close Price"].astype(str).str.replace(",", "", regex=False),
            errors="coerce"
        )

        target_rows = stock[
            stock["Date"].dt.normalize().eq(target_date)
        ]
        if target_rows.empty:
            still_pending += 1
            continue
        if len(target_rows) != 1:
            raise ValueError(
                f"Expected one {symbol} record for {target_date.date()}, "
                f"found {len(target_rows)}."
            )

        previous_close = pd.to_numeric(
            pd.Series([row["Previous_Close"]]), errors="coerce"
        ).iloc[0]
        predicted_return = pd.to_numeric(
            pd.Series([row["Predicted_Return"]]), errors="coerce"
        ).iloc[0]
        actual_close = float(target_rows["Close Price"].iloc[0])

        if (
            pd.isna(previous_close) or previous_close <= 0
            or pd.isna(predicted_return)
            or pd.isna(actual_close) or actual_close <= 0
        ):
            raise ValueError(
                f"Invalid price/return values for {symbol} "
                f"on {target_date.date()}."
            )

        actual_return = (
            (actual_close - float(previous_close))
            / float(previous_close)
        ) * 100
        actual_direction = "Up" if actual_return > 0 else "Down"
        predicted_direction = str(row["Predicted_Direction"]).strip()

        history.at[index, "Target_Date"] = target_date.date().isoformat()
        history.at[index, "Actual_Close"] = actual_close
        history.at[index, "Actual_Return"] = actual_return
        history.at[index, "Actual_Direction"] = actual_direction
        history.at[index, "Absolute_Error"] = abs(
            actual_return - float(predicted_return)
        )
        history.at[index, "Direction_Correct"] = (
            predicted_direction.casefold() == actual_direction.casefold()
        )
        history.at[index, "Status"] = "Completed"
        completed += 1

    print("\n--- PREDICTION HISTORY RECONCILIATION ---")
    print("Pending predictions checked:", len(pending_indices))
    print("Newly completed:", completed)
    print("Still pending:", still_pending)

    if completed == 0:
        print("No prediction records changed.")
        return

    # Save atomically and retain a backup of the previous prediction history.
    backup_folder = history_path.parent / "backups"
    backup_folder.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_folder / f"prediction_history_backup_{timestamp}.csv"
    shutil.copy2(history_path, backup_path)

    temp_path = history_path.with_name("prediction_history_temporary.csv")
    try:
        history.to_csv(temp_path, index=False)
        check = pd.read_csv(temp_path)

        if len(check) != len(history):
            raise ValueError("Prediction history row-count validation failed.")
        if check["Prediction_ID"].duplicated().any():
            raise ValueError("Duplicate Prediction_ID values found.")

        os.replace(temp_path, history_path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise

    print("Prediction history updated:", history_path)
    print("Backup created:", backup_path)


if __name__ == "__main__":
    # Run historical onboarding separately from the normal daily updater:
    #     python data_updator.py backfill
    # The default command continues to perform the regular daily update.
    if len(sys.argv) > 1 and sys.argv[1].lower() == "backfill":
        download_historical_stock_data(years=5)
        sys.exit(0)

    print("\\n========== STOCKSENSE AI DAILY UPDATE ==========")
    print(f"Configured stocks ({len(STOCK_FILES)}): {', '.join(STOCK_FILES)}")

    missing_stock_files = [
        symbol for symbol, path in STOCK_FILES.items() if not path.exists()
    ]
    if missing_stock_files:
        raise FileNotFoundError(
            "Missing configured stock CSVs. Run download_historical_stock_data() "
            f"for these symbols first: {missing_stock_files}"
        )

    check_existing_files()
    inspect_csv_formats()

    # Download and validate the latest available NSE report automatically.
    nse_zip_path = download_latest_nse_bhavcopy()

    # Parse the exact ZIP returned by the downloader (ignore older ZIPs).
    nse_df = parse_nse_bhavcopy(nse_zip_path)
    update_stock_history(nse_df, dry_run=False)
    update_nifty_history(dry_run=False)

    # Match completed trading sessions to previously logged predictions.
    reconcile_prediction_history()

    # Clean old source ZIPs only after stock and NIFTY updates succeed.
    cleanup_old_nse_bhavcopies(nse_zip_path)

    # Rebuild features from the updated historical datasets.
    load_and_normalize_data()
    featured_df = build_features()

    # Validate the rebuilt feature dataset before saving.
    print("\\n========== FEATURE VALIDATION ==========")
    print("Dataset shape:", featured_df.shape)
    print("Latest date:", featured_df["Date"].max())

    latest_date = featured_df["Date"].max()
    latest_date_rows = featured_df[featured_df["Date"] == latest_date]
    print(f"Records for latest date ({latest_date.date()}):", len(latest_date_rows))

    print(
        "Unique stock-date records:",
        featured_df[["Symbol", "Date"]].drop_duplicates().shape[0]
    )
    print(
        "Duplicate stock-date records:",
        featured_df.duplicated(["Symbol", "Date"]).sum()
    )

    nifty_columns = [
        "NIFTY Daily Return",
        "NIFTY_Return_Lag_1",
        "NIFTY_Volatility_20",
        "Excess_Return_vs_NIFTY",
        "Rolling_Beta_60"
    ]
    print("\\nMissing values in NIFTY-related features:")
    print(featured_df[nifty_columns].isna().sum())

    # Save only after the validation output has been produced.
    save_features_safely(featured_df)

    print("\\n--- EXISTING NIFTY DATA CHECK ---")
    nifty_df = pd.read_csv(NIFTY_FILE)
    nifty_df.columns = nifty_df.columns.str.strip()
    nifty_df["Date"] = pd.to_datetime(nifty_df["Date"], errors="coerce")

    print("NIFTY shape:", nifty_df.shape)
    print("Latest NIFTY date:", nifty_df["Date"].max())
    print(
        "Last 5 NIFTY records:\\n",
        nifty_df.sort_values("Date").tail(5).to_string(index=False)
    )
