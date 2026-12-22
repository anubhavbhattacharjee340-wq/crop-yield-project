
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT FOLDER SETUP
# ==========================================

project_folder = Path(__file__).resolve().parent

data_folder = project_folder / "data"
output_folder = project_folder / "output"

output_folder.mkdir(exist_ok=True)

print("=" * 60)
print("CROP YIELD PREDICTION PROJECT")
print("=" * 60)


# ==========================================
# 2. LOAD DATASETS
# ==========================================

crop_file = data_folder / "crop_yield.csv"
soil_file = data_folder / "state_soil_data.csv"
weather_file = data_folder / "state_weather_data_1997_2020.csv"

crop_df = pd.read_csv(crop_file)
soil_df = pd.read_csv(soil_file)
weather_df = pd.read_csv(weather_file)

print("\nAll datasets loaded successfully!")

print("\nOriginal dataset shapes:")
print("Crop:", crop_df.shape)
print("Soil:", soil_df.shape)
print("Weather:", weather_df.shape)


# ==========================================
# 3. CHECK REQUIRED COLUMNS
# ==========================================

required_crop = [
    "crop", "year", "season", "state",
    "area", "production", "fertilizer",
    "pesticide", "yield"
]

required_soil = ["state", "N", "P", "K", "pH"]

required_weather = [
    "state", "year", "avg_temp_c",
    "total_rainfall_mm", "avg_humidity_percent"
]

for name, df, required in [
    ("Crop", crop_df, required_crop),
    ("Soil", soil_df, required_soil),
    ("Weather", weather_df, required_weather)
]:
    missing_columns = set(required) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{name} dataset is missing columns: {missing_columns}"
        )


# ==========================================
# 4. CLEAN STATE NAMES
# ==========================================

for df in [crop_df, soil_df, weather_df]:
    df["state"] = (
        df["state"]
        .astype("string")
        .str.strip()
        .str.lower()
    )


# ==========================================
# 5. CONVERT NUMERIC COLUMNS
# ==========================================

numeric_columns = [
    "year", "area", "production", "fertilizer",
    "pesticide", "yield", "N", "P", "K", "pH",
    "avg_temp_c", "total_rainfall_mm",
    "avg_humidity_percent"
]

for df in [crop_df, soil_df, weather_df]:
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )


# ==========================================
# 6. CHECK DUPLICATE MERGE KEYS
# ==========================================

print("\nChecking duplicate records...")

soil_duplicates = soil_df.duplicated(
    subset=["state"]
).sum()

weather_duplicates = weather_df.duplicated(
    subset=["state", "year"]
).sum()

print("Duplicate soil state records:", soil_duplicates)
print("Duplicate weather state-year records:", weather_duplicates)

if soil_duplicates > 0:
    raise ValueError(
        "Soil dataset has duplicate state records. "
        "Please investigate them before merging."
    )

if weather_duplicates > 0:
    raise ValueError(
        "Weather dataset has duplicate state-year records. "
        "Please investigate them before merging."
    )


# ==========================================
# 7. MERGE CROP AND WEATHER DATA
# ==========================================

merged_df = pd.merge(
    crop_df,
    weather_df,
    on=["state", "year"],
    how="left",
    validate="many_to_one"
)

print("\nCrop and weather datasets merged!")


# ==========================================
# 8. MERGE SOIL DATA
# ==========================================

merged_df = pd.merge(
    merged_df,
    soil_df,
    on="state",
    how="left",
    validate="many_to_one"
)

print("Soil dataset merged!")


# ==========================================
# 9. REMOVE DUPLICATE ROWS
# ==========================================

before_duplicates = len(merged_df)

merged_df = merged_df.drop_duplicates().copy()

print("\nDuplicate rows removed:",
      before_duplicates - len(merged_df))


# ==========================================
# 10. BASIC TARGET CLEANING
# ==========================================

# Remove rows where target yield is missing
merged_df = merged_df.dropna(
    subset=["yield"]
).copy()

# Remove invalid or non-positive yield values
merged_df = merged_df[
    merged_df["yield"] > 0
].copy()

# Remove rows with missing crop/state/season
merged_df = merged_df.dropna(
    subset=["crop", "state", "season", "year"]
).copy()

# Remove rows with invalid or non-positive area
merged_df = merged_df[
    merged_df["area"] > 0
].copy()


# ==========================================
# 11. CHECK MISSING VALUES
# ==========================================

print("\nMissing values after basic cleaning:")
print(merged_df.isnull().sum())

print("\nRows without weather information:",
      merged_df["avg_temp_c"].isna().sum())

print("Rows without soil information:",
      merged_df["N"].isna().sum())


# ==========================================
# 12. SAVE MERGED DATASET
# ==========================================

combined_file = output_folder / "combined_crop_data.csv"

merged_df.to_csv(
    combined_file,
    index=False
)

print("\nCombined dataset saved:")
print(combined_file)


# ==========================================
# 13. SAVE CLEANED DATASET
# ==========================================

cleaned_file = output_folder / "cleaned_crop_data.csv"

merged_df.to_csv(
    cleaned_file,
    index=False
)

print("\nCleaned dataset saved:")
print(cleaned_file)


# ==========================================
# 14. FINAL DATASET SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("FINAL DATASET SUMMARY")
print("=" * 60)

print("Final shape:", merged_df.shape)

print("\nFinal columns:")
print(merged_df.columns.tolist())

print("\nFirst 5 records:")
print(merged_df.head().to_string(index=False))

print("\nCROP DATA PROCESSING COMPLETED!")
