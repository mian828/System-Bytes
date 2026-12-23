# Week-02-House-Price-Prediction
System Bytes - AI & ML Internship - Week 02 Task 02

## Project explanation
A machine learning system that estimates a house price from its features. A regression
model learns the relationship between features (area, bedrooms, bathrooms, floors, parking,
amenities, furnishing) and sale price from 545 past records (`data/Housing.csv`).

## Folder structure
```
data/Housing.csv                 dataset (CSV, 545 records)
src/config.py                    paths, columns, valid ranges
src/data_utils.py                loading, cleaning, encoding, X/y split
src/eda.py                       data exploration + plots
src/train.py                     preprocessing, training, tuning, evaluation, saves model
src/predict.py                   command-line prediction system (input validation included)
src/test_scenarios.py            small/medium/large, bedrooms, invalid-input tests
app.py                           Streamlit interface (bonus)
House_Price_Prediction.ipynb     step-by-step notebook
models/house_price_model.joblib  trained model (saved with Joblib)
results/                         plots, model_comparison.csv, evaluation_report.txt, ...
screenshots/                     prediction test screenshot
```

## How to run
```bash
pip install -r requirements.txt
python src/train.py            # explore, preprocess, train, evaluate, save model
python src/predict.py          # interactive prediction
python src/test_scenarios.py   # testing requirements
streamlit run app.py           # web interface
jupyter notebook House_Price_Prediction.ipynb
```

## Pipeline
1. **Exploration** - sample rows, dtypes, missing values, price stats (avg/min/max), correlations.
2. **Preprocessing** - missing values (median/mode), duplicates, invalid values, extreme (3xIQR)
   outliers, one-hot encoding of categorical features, X/y separation.
3. **Models** - Linear Regression (baseline), Decision Tree, Random Forest, Gradient Boosting (bonus);
   hyper-parameters tuned with 5-fold CV on the training set only.
4. **Evaluation** - MAE, MSE, RMSE, R² on the held-out 20 % test set.
5. **Prediction** - saved pipeline (encoding + model) loads and predicts from raw inputs.

No data leakage: the train/test split is done first, encoders are fitted inside the pipeline on
training data only, and the "best model" is picked by cross-validation on training data, not the test set.

## Results (test set, 109 houses)
| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 886,411 | 1,236,540 | 0.668 |
| Decision Tree | 1,128,886 | 1,575,121 | 0.461 |
| Random Forest | 1,000,096 | 1,410,422 | 0.568 |
| Gradient Boosting | 976,548 | 1,411,801 | 0.567 |

* MAE/RMSE are in the same currency units as the dataset prices; R² is the share of price variation explained.
* Gradient Boosting has the lowest CV error so `train.py` saves it, but on the test set Linear Regression
  scored best - with only ~540 rows the differences are small and simple models do well.
* Re-running `train.py` regenerates all numbers; check `results/evaluation_report.txt` for yours.

## Dataset note
The dataset has no *property age* and no neighbourhood name. `prefarea` (preferred area) is used as
the location feature, `stories` as number of floors, `parking` as parking spaces.

## Limitations
Small dataset, one market/time period, no age or exact location, price outliers are hard to predict.
Predictions are **estimates, not guaranteed market prices**.
