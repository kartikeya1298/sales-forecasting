# Store Item Sales Forecasting

Forecast daily sales for 10 stores × 50 items using LightGBM, with a Streamlit dashboard.

## Data
Kaggle "Store Item Demand Forecasting Challenge" (2013–2017, ~913k rows: date, store, item, sales).
Data files are not included. Download `train.csv` and `test.csv` from Kaggle and put them in `data/`.

## Steps
1. `step1_eda.py` – EDA: monthly trend, month and weekday seasonality, store totals (`plots/step1_eda.png`)
2. `step2_features.py` – date features: year, month, day of week (`data/features.csv`)
3. `step3_model.py` – time-based split (test = Oct–Dec 2017), baseline = same weekday last year, LightGBM with store and item as categorical features (`model.joblib`)
4. `step4_evaluate.py` – actual vs predicted, error by store, feature importance (`plots/step4_eval.png`)
5. `app.py` – Streamlit dashboard: pick a store and item, see history, test predictions and the Jan–Mar 2018 forecast

## Results (test: Oct–Dec 2017)
| Model | MAE |
|---|---|
| Baseline (same weekday last year) | 8.35 |
| LightGBM | **5.94** |

- Average daily sales per store-item: 54.68
- Error on daily totals: ~2.6%
- Most important features: item, month, day of week

## Run
```
pip install -r requirements.txt
python step2_features.py && python step3_model.py && python step4_evaluate.py
streamlit run app.py
```
