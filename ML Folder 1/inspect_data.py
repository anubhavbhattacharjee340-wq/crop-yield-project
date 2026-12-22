
import pandas as pd
from pathlib import Path

# Automatically locate the data folder
project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"

print("PROJECT FOLDER:", project_folder)
print("DATA FOLDER:", data_folder)

files = [
    "crop_yield.csv",
    "state_soil_data.csv",
    "state_weather_data_1997_2020.csv"
]

for filename in files:

    file_path = data_folder / filename

    print("\n" + "=" * 50)
    print("FILE:", filename)

    if file_path.exists():

        df = pd.read_csv(file_path)

        print("Shape:", df.shape)
        print("Columns:", df.columns.tolist())
        print("\nFirst 5 rows:")
        print(df.head().to_string(index=False))

    else:
        print("ERROR: File not found!")
        
print("\nINSPECTION COMPLETED!")
