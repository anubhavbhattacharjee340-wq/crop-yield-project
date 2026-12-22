
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error
)


# ==========================================
# 1. PROJECT SETUP
# ==========================================

project_folder = Path(__file__).resolve().parent

output_folder = project_folder / "output"
model_folder = project_folder / "models"

model_folder.mkdir(exist_ok=True)
output_folder.mkdir(exist_ok=True)

print("=" * 60)
print("CROP YIELD MACHINE LEARNING")
print("=" * 60)


# ==========================================
# 2. LOAD CLEANED DATA
# ==========================================

df = pd.read_csv(
    output_folder / "cleaned_crop_data.csv"
)

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)


# ==========================================
# 3. SELECT FEATURES AND TARGET
# ==========================================

features = [
    "crop",
    "year",
    "season",
    "state",
    "area",
    "fertilizer",
    "pesticide",
    "avg_temp_c",
    "total_rainfall_mm",
    "avg_humidity_percent",
    "N",
    "P",
    "K",
    "pH"
]

target = "yield"

X = df[features].copy()
y = df[target].copy()

print("\nFeatures selected:")
print(features)

print("\nTarget variable:", target)


# ==========================================
# 4. CHRONOLOGICAL TRAIN-TEST SPLIT
# ==========================================

# Use earlier years for training and later years
# for testing, to better simulate forecasting.

years = sorted(X["year"].unique())

if len(years) < 5:
    raise ValueError(
        "Not enough distinct years for chronological evaluation."
    )

split_position = int(len(years) * 0.80)

split_year = years[split_position]

train_mask = X["year"] < split_year
test_mask = X["year"] >= split_year

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("\nTraining years:", years[:split_position])
print("Testing years:", years[split_position:])

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 5. PREPROCESSING
# ==========================================

categorical_features = [
    "crop",
    "season",
    "state"
]

numerical_features = [
    "year",
    "area",
    "fertilizer",
    "pesticide",
    "avg_temp_c",
    "total_rainfall_mm",
    "avg_humidity_percent",
    "N",
    "P",
    "K",
    "pH"
]

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# ==========================================
# 6. DEFINE MACHINE LEARNING MODELS
# ==========================================

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        max_depth=20,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}


# ==========================================
# 7. TRAIN AND EVALUATE MODELS
# ==========================================

results = []
trained_models = {}

for name, algorithm in models.items():

    print("\n" + "=" * 60)
    print("TRAINING:", name)
    print("=" * 60)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", algorithm)
        ]
    )

    # Train on log-transformed yield.
    # Predictions are automatically converted back
    # to the original yield scale.
    model = TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(
        y_test, predictions
    )

    mse = mean_squared_error(
        y_test, predictions
    )

    rmse = root_mean_squared_error(
        y_test, predictions
    )

    r2 = r2_score(
        y_test, predictions
    )

    rmsle = np.sqrt(
        np.mean(
            (
                np.log1p(y_test) -
                np.log1p(predictions)
            ) ** 2
        )
    )

    print("MAE:", round(mae, 4))
    print("MSE:", round(mse, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))
    print("RMSLE:", round(rmsle, 4))

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2,
        "RMSLE": rmsle
    })

    trained_models[name] = model


# ==========================================
# 8. COMPARE MODEL PERFORMANCE
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="RMSLE",
    ascending=True
)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

results_df.to_csv(
    output_folder / "model_comparison.csv",
    index=False
)


# ==========================================
# 9. SAVE BEST MODEL
# ==========================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    model_folder / "best_crop_yield_model.pkl"
)

print("\nBest model:", best_model_name)

print("Best model saved successfully!")

print(
    model_folder / "best_crop_yield_model.pkl"
)


# ==========================================
# 10. SAVE PREDICTIONS
# ==========================================

best_predictions = best_model.predict(X_test)


# ==========================================
# 10. SAVE PREDICTIONS WITH DETAILS
# ==========================================

best_predictions = best_model.predict(X_test)

prediction_df = X_test.copy()

prediction_df["Actual_Yield"] = y_test.values

prediction_df["Predicted_Yield"] = np.maximum(
    best_predictions, 0
)

prediction_df["Absolute_Error"] = abs(
    prediction_df["Actual_Yield"] -
    prediction_df["Predicted_Yield"]
)

prediction_df.to_csv(
    output_folder / "model_predictions.csv",
    index=False
)

print("\nPredictions saved successfully!")



# ==========================================
# 11. IMPROVED CROP-WISE MODEL EVALUATION
# ==========================================

crop_results = []

for crop_name, crop_data in prediction_df.groupby("crop"):

    actual = crop_data["Actual_Yield"]
    predicted = crop_data["Predicted_Yield"]

    # Model errors
    mae = mean_absolute_error(actual, predicted)

    rmse = root_mean_squared_error(actual, predicted)

    # Baseline: predict the training-set median
    # for the same crop.
    train_crop_values = y_train[
        X_train["crop"] == crop_name
    ]

    if len(train_crop_values) > 0:
        baseline_value = train_crop_values.median()
    else:
        baseline_value = y_train.median()

    baseline_predictions = np.full(
        len(actual),
        baseline_value
    )

    baseline_mae = mean_absolute_error(
        actual,
        baseline_predictions
    )

    # Improvement over the baseline
    if baseline_mae > 0:
        improvement = (
            (baseline_mae - mae) / baseline_mae
        ) * 100
    else:
        improvement = np.nan

    # R2 score
    if len(actual) > 1 and actual.nunique() > 1:
        r2 = r2_score(actual, predicted)
    else:
        r2 = np.nan

    # Normalized MAE
    median_actual = actual.median()

    if median_actual > 0:
        normalized_mae = mae / median_actual
    else:
        normalized_mae = np.nan

    crop_results.append({
        "Crop": crop_name,
        "Records": len(actual),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Baseline_MAE": baseline_mae,
        "Improvement_Percent": improvement,
        "Normalized_MAE": normalized_mae
    })


crop_results_df = pd.DataFrame(crop_results)

crop_results_df = crop_results_df.sort_values(
    by="Improvement_Percent",
    ascending=False
)

crop_results_df.to_csv(
    output_folder / "improved_crop_performance.csv",
    index=False
)

print("\n" + "=" * 65)
print("IMPROVED CROP-WISE MODEL EVALUATION")
print("=" * 65)

print(
    crop_results_df.round(4).to_string(index=False)
)


# ==========================================
# 12. CHECK UNSEEN CROP-STATE COMBINATIONS
# ==========================================

train_combinations = set(
    zip(X_train["crop"], X_train["state"])
)

test_combinations = list(
    zip(X_test["crop"], X_test["state"])
)

unseen_count = sum(
    combination not in train_combinations
    for combination in test_combinations
)

print("\nUnseen crop-state combinations in test data:")
print(unseen_count)

print(
    "Percentage of test records with unseen combinations:",
    round(unseen_count / len(X_test) * 100, 2),
    "%"
)


# ==========================================
# 13. SAVE FINAL PREDICTIONS
# ==========================================

prediction_df.to_csv(
    output_folder / "model_predictions.csv",
    index=False
)

print("\nImproved model evaluation completed!")



# ==========================================
# ACTUAL VS PREDICTED YIELD GRAPH
# ==========================================

import matplotlib.pyplot as plt
import numpy as np

actual = prediction_df["Actual_Yield"]
predicted = prediction_df["Predicted_Yield"]

plt.figure(figsize=(10, 7))

plt.scatter(
    actual,
    predicted,
    alpha=0.4,
    label="Predictions"
)

# Reference line: perfect predictions
minimum = min(actual.min(), predicted.min())
maximum = max(actual.max(), predicted.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "r--",
    label="Perfect Prediction"
)

plt.xscale("symlog", linthresh=1)
plt.yscale("symlog", linthresh=1)

plt.xlabel("Actual Crop Yield")
plt.ylabel("Predicted Crop Yield")

plt.title(
    "Random Forest: Actual vs Predicted Yield"
)

plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    output_folder / "actual_vs_predicted_improved.png",
    dpi=300
)

plt.show()



print("\nMODEL VALIDATION COMPLETED!")


prediction_df.to_csv(
    output_folder / "model_predictions.csv",
    index=False
)

print("\nPredictions saved successfully!")

print("\nMACHINE LEARNING TRAINING COMPLETED!")
