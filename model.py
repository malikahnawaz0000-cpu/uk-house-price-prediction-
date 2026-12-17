import pandas as pd
import numpy as np

cols = ["id", "price", "date", "postcode", "property_type", "new_build",
        "tenure", "paon", "saon", "street", "locality", "town",
        "district", "county", "ppd_category", "record_status"]

df = pd.read_csv("prices.csv", names=cols)

# Keep only what we need
df = df[["price", "date", "postcode", "property_type", "new_build", "tenure", "town", "county"]]

# Clean
df = df.dropna()
df["date"] = pd.to_datetime(df["date"])
df["month"] = df["date"].dt.month
df["postcode_area"] = df["postcode"].str.extract(r"^([A-Z]{1,2})")

# Remove extreme outliers
df = df[(df["price"] > 20000) & (df["price"] < 2000000)]

print(df.shape)
print(df.head())
import matplotlib.pyplot as plt

df["price"].hist(bins=50)
plt.title("Distribution of UK house prices")
plt.xlabel("Price (£)")
plt.show()

print(df.groupby("property_type")["price"].median())
features = ["property_type", "new_build", "tenure", "postcode_area", "month"]
X = pd.get_dummies(df[features], drop_first=True)
y = np.log(df["price"])

print(X.shape)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(X_train.shape)
print(X_test.shape)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

lr = LinearRegression()
lr.fit(X_train, y_train)

pred = np.exp(lr.predict(X_test))
actual = np.exp(y_test)

print("Linear Regression")
print("R2:", round(r2_score(actual, pred), 3))
print("Average error: £", round(mean_absolute_error(actual, pred)))
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(n_estimators=50, max_depth=15, n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)

pred_rf = np.exp(rf.predict(X_test))

print("Random Forest")
print("R2:", round(r2_score(actual, pred_rf), 3))
print("Average error: £", round(mean_absolute_error(actual, pred_rf)))
df["postcode_district"] = df["postcode"].str.split(" ").str[0]

train_prices = np.log(df.loc[X_train.index, "price"])
district_avg = train_prices.groupby(df.loc[X_train.index, "postcode_district"]).mean()
df["district_price"] = df["postcode_district"].map(district_avg).fillna(train_prices.mean())

X_train2 = X_train.copy()
X_test2 = X_test.copy()
X_train2["district_price"] = df.loc[X_train.index, "district_price"]
X_test2["district_price"] = df.loc[X_test.index, "district_price"]

lr2 = LinearRegression().fit(X_train2, y_train)
pred2 = np.exp(lr2.predict(X_test2))

print("Linear Regression with district")
print("R2:", round(r2_score(actual, pred2), 3))
print("Average error: £", round(mean_absolute_error(actual, pred2)))
rf2 = RandomForestRegressor(n_estimators=50, max_depth=15, n_jobs=-1, random_state=42)
rf2.fit(X_train2, y_train)

pred_rf2 = np.exp(rf2.predict(X_test2))

print("Random Forest with district")
print("R2:", round(r2_score(actual, pred_rf2), 3))
print("Average error: £", round(mean_absolute_error(actual, pred_rf2)))
importance = pd.Series(rf2.feature_importances_, index=X_train2.columns)
print("Most important features")
print(importance.sort_values(ascending=False).head(10))
plt.figure()
plt.scatter(actual[:3000], pred_rf2[:3000], alpha=0.3)
plt.plot([0, 1000000], [0, 1000000], color="red")
plt.xlim(0, 1000000)
plt.ylim(0, 1000000)
plt.xlabel("Actual price (£)")
plt.ylabel("Predicted price (£)")
plt.title("Predicted vs actual (Random Forest with district)")
plt.savefig("predicted_vs_actual.png")
plt.show()
