
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# ==========================================
# 1. PROJECT SETUP
# ==========================================

project_folder = Path(__file__).resolve().parent
output_folder = project_folder / "output"

output_folder.mkdir(exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(
    output_folder / "cleaned_crop_data.csv"
)

sns.set_theme(style="whitegrid")

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nDataset shape:", df.shape)


# ==========================================
# 2. DATASET INFORMATION
# ==========================================

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())


# ==========================================
# 3. YIELD STATISTICS
# ==========================================

print("\nYIELD STATISTICS")

print(df["yield"].describe())

print("\nTop 15 crops by median yield:")

median_yield = (
    df.groupby("crop")["yield"]
    .median()
    .sort_values(ascending=False)
)

print(median_yield.head(15))


# ==========================================
# 4. HIGHEST YIELD RECORDS
# ==========================================

print("\nHIGHEST YIELD RECORDS")

print(
    df.nlargest(10, "yield")[
        ["crop", "state", "year", "yield"]
    ].to_string(index=False)
)


# ==========================================
# 5. TOP 10 CROPS BY MEDIAN YIELD
# ==========================================

crop_yield = (
    df.groupby("crop")["yield"]
    .median()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(11, 6))

crop_yield.plot(kind="bar")

plt.title("Top 10 Crops by Median Yield")
plt.xlabel("Crop")
plt.ylabel("Median Yield")

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    output_folder / "crop_yield_median.png",
    dpi=300
)

plt.show()


# ==========================================
# 6. YIELD DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="yield",
    bins=50
)

plt.xscale("log")

plt.title("Crop Yield Distribution (Log Scale)")
plt.xlabel("Yield (log scale)")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    output_folder / "yield_distribution.png",
    dpi=300
)

plt.show()


# ==========================================
# 7. RAINFALL VS CROP YIELD
# ==========================================

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="total_rainfall_mm",
    y="yield",
    alpha=0.4
)

plt.title("Rainfall vs Crop Yield")
plt.xlabel("Annual Rainfall (mm)")
plt.ylabel("Crop Yield")

plt.tight_layout()

plt.savefig(
    output_folder / "rainfall_yield.png",
    dpi=300
)

plt.show()


# ==========================================
# 8. TEMPERATURE VS CROP YIELD
# ==========================================

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="avg_temp_c",
    y="yield",
    alpha=0.4
)

plt.title("Temperature vs Crop Yield")
plt.xlabel("Average Temperature (C)")
plt.ylabel("Crop Yield")

plt.tight_layout()

plt.savefig(
    output_folder / "temperature_yield.png",
    dpi=300
)

plt.show()


# ==========================================
# 9. SOIL PH VS CROP YIELD
# ==========================================

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="pH",
    y="yield",
    alpha=0.4
)

plt.title("Soil pH vs Crop Yield")
plt.xlabel("Soil pH")
plt.ylabel("Crop Yield")

plt.tight_layout()

plt.savefig(
    output_folder / "soil_ph_yield.png",
    dpi=300
)

plt.show()


# ==========================================
# 10. CORRELATION HEATMAP
# ==========================================

numeric_df = df.select_dtypes(
    include="number"
)

# Production is excluded from this heatmap
# because it is closely related to yield.

heatmap_columns = [
    col for col in numeric_df.columns
    if col != "production"
]

plt.figure(figsize=(13, 9))

sns.heatmap(
    numeric_df[heatmap_columns].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Agricultural Dataset Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    output_folder / "correlation_heatmap.png",
    dpi=300
)

plt.show()


# ==========================================
# 11. CROP-WISE YIELD BOXPLOT
# ==========================================

top_crops = (
    df["crop"]
    .value_counts()
    .head(10)
    .index
)

boxplot_data = df[
    df["crop"].isin(top_crops)
]

plt.figure(figsize=(12, 7))

sns.boxplot(
    data=boxplot_data,
    x="crop",
    y="yield"
)

plt.title("Yield Distribution of 10 Frequently Recorded Crops")
plt.xlabel("Crop")
plt.ylabel("Crop Yield")

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    output_folder / "crop_yield_boxplot.png",
    dpi=300
)

plt.show()


# ==========================================
# 12. COMPLETION
# ==========================================

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nAll graphs saved inside:")
print(output_folder)
