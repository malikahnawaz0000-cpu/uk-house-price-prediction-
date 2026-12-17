# UK House Price Prediction

A Python project that predicts UK house prices from public property sales data, and tests how accurate the predictions are.

## Data
HM Land Registry Price Paid Data (2025), about 988,000 sales after cleaning. The data file is not included here because it is very large. Download it from gov.uk and save it as `prices.csv` in the project folder.

## What I did
1. Loaded and cleaned the data with pandas, removing sales under £20,000 or over £2,000,000.
2. Built features: property type, new build, tenure, postcode area, month and postcode district.
3. Split the data into 80% training and 20% testing, so models are judged on sales they have never seen.
4. Trained and compared Linear Regression and Random Forest models, predicting log of price.

## Results

| Model | R2 | Average error |
|---|---|---|
| Linear Regression | 0.437 | £108,709 |
| Random Forest | 0.316 | £127,526 |
| Linear Regression with district | 0.511 | £99,836 |
| Random Forest with district | 0.556 | £95,165 |

## Findings
- Adding a more detailed location feature (average price of the postcode district, calculated from training data only) improved both models.
- Location was the most important feature by far (about 63% of the importance in the best model).
- The Random Forest only beat Linear Regression once the district feature was added.
- The model is less accurate for expensive houses and tends to predict too low for them.

## Limitations
- The data has no house size, bedrooms or condition, which strongly affect price.
- Only one year of data was used.
- The best model still has an average error of about £95,000.

## How to run
```
python3 -m venv venv
source venv/bin/activate
pip install pandas numpy scikit-learn matplotlib
python model.py
```

![Predicted vs actual](predicted_vs_actual.png)