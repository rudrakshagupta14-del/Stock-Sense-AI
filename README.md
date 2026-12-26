# StockSense AI 📈

**StockSense AI is a stock market analysis project built using Python and machine learning.**

It helps users explore Indian stock market data, understand stock performance and risk, and see experimental predictions about the next trading day's direction.

> **Note:** This is an educational project. Its predictions are experimental and should not be used to make real investment decisions.

## What does it do?

- Shows an overview of selected Indian stocks.
- Compares stock performance with the NIFTY 50.
- Displays stock prices and indicators such as SMA, EMA, RSI, MACD and Bollinger Bands.
- Analyses a sample portfolio.
- Shows risk measures such as volatility, Sharpe ratio and maximum drawdown.
- Compares the machine-learning models we tested.
- Displays experimental next-day predictions through an API.

## Stocks included

HDFCBANK, ICICIBANK, INFY, ITC, LT, RELIANCE, SBIN and TCS.

NIFTY 50 is used as the market benchmark.

## Tools and technologies

- **Python** – main programming language
- **Pandas and NumPy** – data handling and calculations
- **Matplotlib, Seaborn and Plotly** – charts and visualisation
- **Scikit-learn and XGBoost** – machine-learning experiments
- **Streamlit** – interactive dashboard
- **FastAPI** – API used to get model predictions
- **CSV files** – data storage

## How it works

1. We collect historical stock data.
2. We clean and organise the data.
3. We study stock prices, returns and market behaviour.
4. We calculate technical indicators and prepare model features.
5. We train and compare machine-learning models.
6. We save the trained models.
7. FastAPI loads the models and provides predictions.
8. Streamlit displays the analysis and prediction results.

## Dashboard sections

| Section | What it shows |
|---|---|
| Dashboard | Overall market and portfolio view |
| Stock Analysis | Price charts and technical indicators |
| ML Predictions | Experimental next-day predictions |
| Model Evaluation | Results of the models we tested |
| Portfolio | Sample portfolio performance |
| Risk Analytics | Portfolio risk measurements |
| Market Overview | Comparison of the selected stocks |

## Running the project locally

### 1. Download the project

```bash
git clone https://github.com/rudrakshagupta14-del/Stock-Sense-AI.git
cd Stock-Sense-AI
```

### 2. Create a virtual environment (Windows PowerShell)

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install the packages

```powershell
python -m pip install -r requirements.txt
```

If the API packages are not included in the requirements file:

```powershell
python -m pip install fastapi "uvicorn[standard]" pydantic httpx
```

### 4. Start the API

Open a terminal in the `backend` folder:

```powershell
python -m uvicorn app.main:app --reload
```

API documentation: http://127.0.0.1:8000/docs

### 5. Start the dashboard

Open a second terminal, activate the same environment and run this from the `backend` folder:

```powershell
python -m streamlit run ..\frontend\app.py
```

Open the local Streamlit address shown in the terminal, usually http://localhost:8501.

Keep both terminals running to use the prediction feature.

## Current status and limitations

This project currently uses historical CSV files. Automatic daily data updates have not yet been added.

The first model experiments produced limited results. The classification models achieved around 48–51% accuracy, while the tested regression models did not outperform the simple baseline model. We plan to improve and test the models further.

## Disclaimer

StockSense AI is made for learning and experimentation. It does not give investment advice, guarantee returns or place trades. Always check market information independently.

## Author

**Rudraksha Gupta**
