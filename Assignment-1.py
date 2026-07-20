# ==========================================
# Medical Insurance Cost Prediction
# Multiple Linear Regression
# Assignment - 1
# ==========================================

# Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
# Load the Dataset
df = pd.read_csv("dataset/insurance.csv")

print("=" * 60)
print("Medical Insurance Dataset Loaded Successfully")
print("=" * 60)

# Display First Five Records
print("\nFirst Five Records:")
print(df.head())
# ==========================================
# Dataset Information
# ==========================================

print("\nDataset Information:")
print(df.info())
# ==========================================
# Dataset Shape
# ==========================================

print("\nDataset Shape:")
print(df.shape)
# ==========================================
# Statistical Summary
# ==========================================

print("\nStatistical Summary:")
print(df.describe())
# ==========================================
# Identify Features
# ==========================================

print("\nNumerical Features:")
numerical_features = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
print(numerical_features)

print("\nCategorical Features:")
categorical_features = df.select_dtypes(include=["object", "string"]).columns.tolist()
print(categorical_features)

print("\nTarget Variable:")
print("charges")
# ==========================================
# Missing Values
# ==========================================

print("\nMissing Values:")
print(df.isnull().sum())
# ==========================================
# Exploratory Data Analysis (EDA)
# ==========================================

# Set plot style
plt.style.use("ggplot")
sns.set_theme(style="whitegrid")

# Create images folder if it doesn't exist
import os
os.makedirs("images", exist_ok=True)
# ==========================================
# Histogram of Numerical Features
# ==========================================

df[numerical_features].hist(figsize=(12, 8), bins=20)

plt.suptitle("Distribution of Numerical Features", fontsize=16)
plt.tight_layout()

plt.savefig("images/histogram.png")
plt.show()
# ==========================================
# Correlation Heatmap
# ==========================================

plt.figure(figsize=(8, 6))

sns.heatmap(
    df[numerical_features].corr(),
    annot=True,
    cmap="coolwarm",
    linewidths=0.5
)

plt.title("Correlation Heatmap")

plt.savefig("images/heatmap.png")
plt.show()
# ==========================================
# Charges Distribution
# ==========================================

plt.figure(figsize=(8,5))

sns.histplot(df["charges"], bins=30, kde=True)

plt.title("Distribution of Insurance Charges")
plt.xlabel("Charges")
plt.ylabel("Frequency")

plt.savefig("images/charges_distribution.png")
plt.show()
# ==========================================
# Age vs Charges
# ==========================================

plt.figure(figsize=(8,5))

sns.scatterplot(
    x="age",
    y="charges",
    data=df
)

plt.title("Age vs Insurance Charges")

plt.savefig("images/age_vs_charges.png")
plt.show()
# ==========================================
# BMI vs Charges
# ==========================================

plt.figure(figsize=(8,5))

sns.scatterplot(
    x="bmi",
    y="charges",
    data=df
)

plt.title("BMI vs Insurance Charges")

plt.savefig("images/bmi_vs_charges.png")
plt.show()
# ==========================================
# Smoker vs Charges
# ==========================================

plt.figure(figsize=(8,5))

sns.boxplot(
    x="smoker",
    y="charges",
    data=df
)

plt.title("Smoker vs Insurance Charges")

plt.savefig("images/smoker_vs_charges.png")
plt.show()
# ==========================================
# Region vs Charges
# ==========================================

plt.figure(figsize=(8,5))

sns.boxplot(
    x="region",
    y="charges",
    data=df
)

plt.title("Region vs Insurance Charges")

plt.savefig("images/region_vs_charges.png")
plt.show()
# ==========================================
# Children vs Charges
# ==========================================

plt.figure(figsize=(8,5))

sns.boxplot(
    x="children",
    y="charges",
    data=df
)

plt.title("Children vs Insurance Charges")

plt.savefig("images/children_vs_charges.png")
plt.show()
# ==========================================
# Data Preprocessing
# ==========================================

print("\n" + "=" * 60)
print("Data Preprocessing")
print("=" * 60)

# One-Hot Encoding
df_encoded = pd.get_dummies(
    df,
    columns=["sex", "smoker", "region"],
    drop_first=True
)

print("\nEncoded Dataset (First 5 Rows):")
print(df_encoded.head())

# ==========================================
# Separate Features and Target
# ==========================================

X = df_encoded.drop("charges", axis=1)
y = df_encoded["charges"]

print("\nFeature Matrix Shape:", X.shape)
print("Target Vector Shape:", y.shape)

# ==========================================
# Train-Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data Shape")
print("X_train :", X_train.shape)
print("y_train :", y_train.shape)

print("\nTesting Data Shape")
print("X_test :", X_test.shape)
print("y_test :", y_test.shape)
# ==========================================
# Multiple Linear Regression Model
# ==========================================

print("\n" + "="*60)
print("Training Multiple Linear Regression Model")
print("="*60)

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# Model Coefficients
print("\nIntercept:")
print(model.intercept_)

print("\nCoefficients:")

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print(coefficients)
# ==========================================
# Predictions
# ==========================================

print("\n" + "="*60)
print("Making Predictions")
print("="*60)

# Predict on Test Data
y_pred = model.predict(X_test)

print("\nFirst 10 Predictions:")

prediction_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print(prediction_df.head(10))
# ==========================================
# Model Evaluation
# ==========================================

print("\n" + "=" * 60)
print("Model Evaluation")
print("=" * 60)

# Calculate Evaluation Metrics
mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

# Display Results
print(f"Mean Absolute Error (MAE): {mae:.2f}")

print(f"Mean Squared Error (MSE): {mse:.2f}")

print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")

print(f"R² Score: {r2:.4f}")
# ==========================================
# Actual vs Predicted Values
# ==========================================

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred, color="blue")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linewidth=2
)

plt.xlabel("Actual Charges")

plt.ylabel("Predicted Charges")

plt.title("Actual vs Predicted Insurance Charges")

plt.savefig("images/actual_vs_predicted.png")

plt.show()
# ==========================================
# Residual Plot
# ==========================================

residuals = y_test - y_pred

plt.figure(figsize=(8,6))

sns.scatterplot(
    x=y_pred,
    y=residuals
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.xlabel("Predicted Charges")

plt.ylabel("Residuals")

plt.title("Residual Plot")

plt.savefig("images/residual_plot.png")

plt.show()
# ==========================================
# Feature Importance
# ==========================================

plt.figure(figsize=(10,5))

coef_df = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

coef_df = coef_df.sort_values(by="Coefficient")

sns.barplot(
    data=coef_df,
    x="Coefficient",
    y="Feature",
    hue="Feature",
    palette="viridis",
    legend=False
)

plt.title("Feature Importance (Regression Coefficients)")

plt.savefig("images/feature_importance.png")

plt.show()
# ==========================================
# Conclusion
# ==========================================

print("\n" + "="*60)
print("PROJECT COMPLETED SUCCESSFULLY")
print("="*60)

print(f"R2 Score : {r2:.4f}")
print(f"MAE      : {mae:.2f}")
print(f"RMSE     : {rmse:.2f}")

print("\nThe Multiple Linear Regression model predicts")
print("medical insurance charges with good accuracy.")