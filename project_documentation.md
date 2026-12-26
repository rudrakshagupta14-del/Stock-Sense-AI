# StockSense AI – Simple Project Documentation

## 1. Introduction

StockSense AI is a project that studies the Indian stock market using Python, data analysis and machine learning.

The main aim is to understand how selected stocks have performed, compare them with the NIFTY 50 and experiment with predicting whether a stock may go up or down on the next trading day.

This is a learning project, not a tool for making actual trading decisions.

## 2. Stocks selected

We worked with eight stocks:

- HDFCBANK
- ICICIBANK
- INFY
- ITC
- LT
- RELIANCE
- SBIN
- TCS

We used NIFTY 50 as the benchmark to compare the selected stocks with the wider market.

## 3. Data collection

We collected historical daily stock data from NSE reports and historical NIFTY 50 data.

The stock dataset contains around 1,968 records across the eight stocks. The data used in the current dashboard covers 15 December 2025 to 11 December 2026.

The data is stored in CSV files. The dashboard currently reads these prepared files; it does not automatically download new market data each day.

## 4. Data cleaning and analysis

Before analysing the data, we:

- Checked missing values and duplicate records.
- Corrected date formats.
- Converted price and volume columns into numeric values.
- Sorted the data by stock and date.

We then studied price movement, daily returns, monthly performance, volatility, correlation and other market behaviour.

## 5. Technical indicators and features

We calculated indicators to help describe price trends and momentum.

Some examples:

- **SMA:** Average price over a selected number of days.
- **EMA:** Moving average that gives more importance to recent prices.
- **RSI:** An indicator used to study the strength of recent price movement.
- **MACD:** An indicator used to study trend and momentum.
- **Bollinger Bands:** Bands that show how far prices are moving around an average.
- **Volatility:** A measure of how much returns change.
- **Return Lags:** Previous days' returns used as model inputs.

These indicators became inputs for our machine-learning experiments.

## 6. Machine-learning task

We created two prediction tasks:

1. **Direction prediction:** Predict whether the next trading day's return will be positive (Up) or non-positive (Down).
2. **Return prediction:** Estimate the next trading day's percentage return.

We used historical data to train models and kept later dates for testing. This helps us test the models on dates they did not see during training.

## 7. Models tested

For direction prediction, we tested:

- Logistic Regression
- Random Forest
- Gradient Boosting
- XGBoost
- Dummy Classifier (a simple baseline for comparison)

For return prediction, we tested:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor
- Dummy Regressor (a simple baseline)

### What did we learn from the results?

The best recorded classification accuracy was 51.25% from Logistic Regression. The dummy classification baseline achieved 44.06%.

For return prediction, the dummy baseline performed better than all the trained regression models. The regression models also had negative R² scores.

This means our current models are not yet reliable predictors. Improving them and testing them on more unseen dates is an important next step.

## 8. Dashboard development

We used Streamlit to create the dashboard. It contains:

- Market dashboard
- Individual stock analysis
- ML predictions
- Model evaluation
- Portfolio analysis
- Risk analytics
- Market overview

The charts and metrics help users explore the historical data without needing to read the CSV files directly.

## 9. API integration

We used FastAPI to connect the saved machine-learning models to the dashboard.

In simple terms:

1. Streamlit selects a stock and prepares its latest feature values.
2. It sends those values to the FastAPI service.
3. FastAPI passes the values to the saved models.
4. The models return a predicted direction, estimated return and direction probabilities.
5. Streamlit displays the result.

The API also has endpoints to check whether it is running and to view the model's expected inputs.

## 10. Tools used

- Python
- Pandas and NumPy
- Matplotlib, Seaborn and Plotly
- Scikit-learn and XGBoost
- Jupyter Notebook
- Streamlit
- FastAPI
- CSV files

## 11. What can be improved next?

- Improve model performance.
- Test predictions across more stocks and dates.
- Compare predictions with actual next-day market results.
- Check whether prediction probabilities are meaningful.
- Automate the process of collecting and updating market data.
- Deploy the dashboard and API after further testing.

## 12. Conclusion

Building StockSense AI helped us practise the complete data-science workflow: collecting data, cleaning it, exploring it, creating features, training models, evaluating results and presenting the work in a dashboard.

One important learning was that training a machine-learning model does not guarantee good predictions. Testing it honestly and comparing it with a simple baseline is equally important.

## Disclaimer

StockSense AI is an educational project. Its predictions are experimental and are not investment advice or recommendations to buy or sell stocks.

## Author

**Rudraksha Gupta**
