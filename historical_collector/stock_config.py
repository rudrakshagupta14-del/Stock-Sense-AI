
from pathlib import Path

# ==========================================
# STOCKSENSE AI - HISTORICAL COLLECTOR CONFIG
# ==========================================

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "Dataset"

RAW_DOWNLOAD_DIR = BASE_DIR / "historical_collector" / "raw_downloads"

LOG_DIR = BASE_DIR / "historical_collector" / "collector_logs"


# ==========================================
# STOCKS TO DOWNLOAD
# ==========================================

STOCKS_TO_COLLECT = [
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
    "BHARTIARTL"
]


# ==========================================
# HISTORICAL DOWNLOAD SETTINGS
# ==========================================

YEARS_OF_HISTORY = 5

# Start and end dates will be calculated
# automatically by the collector.

# Do not overwrite existing stock datasets.
OVERWRITE_EXISTING = False

# Download one stock at a time.
BATCH_SIZE = 1

# NSE request timeout
REQUEST_TIMEOUT = 30


# ==========================================
# EXPECTED DATASET SCHEMA
# ==========================================

EXPECTED_COLUMNS = [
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


# ==========================================
# CREATE REQUIRED DIRECTORIES
# ==========================================

DATASET_DIR.mkdir(parents=True, exist_ok=True)
RAW_DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


print("StockSense AI collector configuration loaded.")
print("Stocks configured:", len(STOCKS_TO_COLLECT))
print("Historical period:", YEARS_OF_HISTORY, "years")
