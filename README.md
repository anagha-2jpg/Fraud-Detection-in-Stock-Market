# Fraud Detection in Stock Market

This mini project looks for suspicious, pump-and-dump style trading in historical NIFTY-50 stock data. It trains machine learning models on past data, then replays newer data one record at a time to test how a live system would behave.

**Team:** Harshada Dutare, Anagha Garode, Sejal Ghate
**Guide:** Prof. Merrin Solomon
**Institute:** Usha Mittal Institute of Technology, Mumbai
**Course:** B.Tech Data Science, 2026-27

## Project Structure

The notebooks are in the NOTEBOOK folder. Run them in the order listed below.

- 01_combine_stocks.ipynb: merges the raw stock CSV files into one table
- 01b_data_cleaning.ipynb: handles missing values and duplicates
- 03_anomaly_injection.ipynb: adds synthetic pump-and-dump events for labelling
- 02_feature_engineering.ipynb: creates the 7 features used by the models
- 04_eda.ipynb: exploratory data analysis and plots
- 05_anomaly_detection.ipynb: early experiment with Isolation Forest (not used in the final results)
- 06_ml_models.ipynb: compares Logistic Regression and Random Forest
- 07_real_time_simulation.ipynb: real-time replay, IQR outlier check, alerts, and evaluation
- models/secure_fraud_model.joblib: a saved Random Forest from the model comparison in notebook 06 (the real-time simulation in notebook 07 trains and saves its own model)

## Dataset

The dataset contains daily trading data for 10 NIFTY-50 stocks from 2007 to 2021, about 49,909 rows in total. It was downloaded from Kaggle.

Real fraud labels are not available, so we created synthetic ones. For each stock, we injected 3 pump-and-dump events, each lasting 7 days. The rows inside these events are labelled as fraud.

## The 7 Features

- Daily_Return: change in closing price from the previous day
- Volatility_5d, Volatility_10d, Volatility_20d: how much returns vary over the last 5, 10, and 20 days
- Volume_Spike_Ratio: today's volume compared with the 20-day average
- Delivery_Drop: fall in the delivery percentage compared with its 20-day average
- Price_Acceleration: change in 5-day momentum

## How It Works

1. The data is split by date at 24 September 2017. The older 80% is used for training, and the newer 20% is used as live data.
2. The Logistic Regression baseline and the Random Forest model are trained on the training data.
3. In the real-time simulation, each stock keeps its last 25 days of history. For every new record, the 7 features are calculated using only past data, so no future information is used.
4. The saved Random Forest gives a fraud probability. A record raises an alert when the probability is above 0.5.
5. IQR limits are calculated from the training data. Any live record with a feature outside its limits is logged as an outlier.

## Results

These results come from running notebook 07 on the 8,900 live records.

| Measure | Result |
|---|---|
| Live records replayed | 8,900 |
| Model alerts | 46, all real fraud (100% precision) |
| Fraud events detected | 7 out of 7 |
| Average detection delay | 0.14 days |
| IQR outliers flagged | 1,444 (3.39% were fraud) |

The IQR check catches every fraud row but also flags many normal records, so it is used as a support check rather than the main alert.

## Setup

Install the required libraries:

```
pip install pandas numpy scikit-learn matplotlib seaborn joblib jupyter
```

Create a data folder one level above the NOTEBOOK folder, with two subfolders:

- data/raw: put the original stock CSV files here, one per stock
- data/processed: created by the notebooks and used to save the outputs

## Running the Project

Run the notebooks in this order:

1. 01_combine_stocks.ipynb
2. 01b_data_cleaning.ipynb
3. 03_anomaly_injection.ipynb
4. 02_feature_engineering.ipynb
5. 04_eda.ipynb
6. 05_anomaly_detection.ipynb
7. 06_ml_models.ipynb
8. 07_real_time_simulation.ipynb

Notebook 07 saves the trained model as secure_rf_model.pkl and the IQR limits as iqr_limits.joblib, both in data/processed. Run it after the earlier notebooks.

## Limitations

- The fraud is synthetic, so the results may not match real market manipulation.
- The real-time part replays historical data. It is not connected to a live market.
- Delays are measured in trading days, because the data is daily.
- The IQR check flags many normal records, so it cannot be used alone.

## Future Scope

- Connect to a live market data feed
- Build an interactive dashboard
- Send email or SMS alerts
- Use separate IQR limits for each stock
- Try Gradient Boosting and XGBoost
