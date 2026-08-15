# House Price Prediction
# Machine Learning Project

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Load Dataset
data = pd.read_csv("house_data.csv")

print("Dataset loaded successfully!")
print("\nFirst 5 records:")
print(data.head())


# 2. Separate Features and Target
X = data[
    [
        "area_sqft",
        "bedrooms",
        "bathrooms",
        "age_years",
        "location_score"
    ]
]

y = data["price"]


# 3. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# 4. Create Model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)


# 5. Train Model
model.fit(X_train, y_train)

print("\nModel trained successfully!")


# 6. Make Predictions
y_pred = model.predict(X_test)


# 7. Evaluate Model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print(f"Mean Absolute Error: {mae:.2f}")
print(f"Mean Squared Error: {mse:.2f}")
print(f"R2 Score: {r2:.2f}")


# 8. Actual vs Predicted
results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred.round(2)
})

print("\nActual vs Predicted:")
print(results)


# 9. Predict New House Price
new_house = pd.DataFrame({
    "area_sqft": [1500],
    "bedrooms": [3],
    "bathrooms": [2],
    "age_years": [5],
    "location_score": [8]
})

predicted_price = model.predict(new_house)[0]

print("\nNew House Price Prediction:")
print("Area: 1500 sqft")
print("Bedrooms: 3")
print("Bathrooms: 2")
print("Age: 5 years")
print("Location Score: 8")
print(f"Predicted Price: ₹{predicted_price:.2f} Lakhs")


# 10. Visualization
plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Price (Lakhs)")
plt.ylabel("Predicted Price (Lakhs)")
plt.title("Actual vs Predicted House Prices")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.tight_layout()
plt.show()