
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path


# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_crop_yield_model.pkl"

DATA_PATH = BASE_DIR / "output" / "cleaned_crop_data.csv"

SOIL_PATH = BASE_DIR / "data" / "state_soil_data.csv"

WEATHER_PATH = BASE_DIR / "data" / "state_weather_data_1997_2020.csv"

PERFORMANCE_PATH = BASE_DIR / "output" / "crop_wise_model_performance.csv"


# ==================================================
# 2. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Crop Yield Prediction Dashboard",
    page_icon="🌾",
    layout="wide"
)


# ==================================================
# 3. LOAD MODEL AND DATASETS
# ==================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_datasets():

    crop_df = pd.read_csv(DATA_PATH)

    soil_df = pd.read_csv(SOIL_PATH)

    weather_df = pd.read_csv(WEATHER_PATH)

    for data in [crop_df, soil_df, weather_df]:

        data["state"] = (
            data["state"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

    return crop_df, soil_df, weather_df


try:

    model = load_model()

    df, soil_df, weather_df = load_datasets()

except Exception as error:

    st.error(f"Error loading project files: {error}")
    st.stop()


# ==================================================
# 4. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("🌾 Crop Yield System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Crop Yield Prediction",
        "Soil & Weather Analysis",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.write("Machine Learning Based Agricultural Prediction")


# ==================================================
# 5. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.title("🌾 Crop Yield Prediction Dashboard")

    st.write(
        "Predict agricultural crop yield using soil properties "
        "and environmental conditions."
    )

    st.divider()

    # Dataset statistics

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    col2.metric(
        "Crop Types",
        df["crop"].nunique()
    )

    col3.metric(
        "Total States",
        df["state"].nunique()
    )

    col4.metric(
        "Available Years",
        df["year"].nunique()
    )

    st.divider()

    # Crop yield chart

    left, right = st.columns(2)

    with left:

        st.subheader("Top 10 Crops by Median Yield")

        crop_yield = (
            df.groupby("crop")["yield"]
            .median()
            .sort_values(ascending=False)
            .head(10)
            .sort_values()
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        crop_yield.plot(
            kind="barh",
            ax=ax
        )

        ax.set_xlabel("Median Yield")
        ax.set_ylabel("Crop")
        ax.set_title("Crop Yield Comparison")

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

    with right:

        st.subheader("Average Rainfall by Year")

        rainfall_year = (
            df.groupby("year")["total_rainfall_mm"]
            .mean()
        )

        st.line_chart(rainfall_year)

    st.divider()

    # COMPLETE DATASET FILTERS

    st.header("Explore Agricultural Dataset")

    st.write(
        "Select a state and year to explore the crop records. "
        "Choose All States and All Years to display the full dataset."
    )

    col1, col2 = st.columns(2)

    with col1:

        selected_state = st.selectbox(
            "Select State",
            ["All States"] + sorted(df["state"].unique().tolist())
        )

    with col2:

        selected_year = st.selectbox(
            "Select Year",
            ["All Years"] + sorted(df["year"].unique().tolist())
        )

    # Apply filters

    filtered_df = df.copy()

    if selected_state != "All States":

        filtered_df = filtered_df[
            filtered_df["state"] == selected_state
        ]

    if selected_year != "All Years":

        filtered_df = filtered_df[
            filtered_df["year"] == selected_year
        ]

    st.metric(
        "Records Found",
        f"{len(filtered_df):,}"
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        height=450
    )

    # Download filtered data

    csv_file = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Dataset",
        data=csv_file,
        file_name="filtered_crop_dataset.csv",
        mime="text/csv"
    )


# ==================================================
# 6. CROP YIELD PREDICTION
# ==================================================

elif page == "Crop Yield Prediction":

    st.title("🌱 Crop Yield Prediction")

    st.write(
        "Enter soil, weather and agricultural information "
        "to predict crop yield."
    )

    crops = sorted(df["crop"].dropna().unique().tolist())

    states = sorted(df["state"].dropna().unique().tolist())

    seasons = sorted(df["season"].dropna().unique().tolist())

    with st.form("prediction_form"):

        st.subheader("1. Agricultural Information")

        c1, c2, c3 = st.columns(3)

        with c1:

            selected_crop = st.selectbox(
                "Select Crop",
                crops
            )

        with c2:

            selected_state = st.selectbox(
                "Select State",
                states
            )

        with c3:

            selected_season = st.selectbox(
                "Select Season",
                seasons
            )

        # Soil inputs

        st.subheader("2. Soil Information")

        soil_record = soil_df[
            soil_df["state"] == selected_state
        ]

        if not soil_record.empty:

            soil_values = soil_record.iloc[0]

            default_n = float(soil_values["N"])
            default_p = float(soil_values["P"])
            default_k = float(soil_values["K"])
            default_ph = float(soil_values["pH"])

        else:

            default_n = 50.0
            default_p = 30.0
            default_k = 30.0
            default_ph = 6.5

        s1, s2, s3, s4 = st.columns(4)

        with s1:

            nitrogen = st.number_input(
                "Nitrogen (N)",
                min_value=0.0,
                value=default_n
            )

        with s2:

            phosphorus = st.number_input(
                "Phosphorus (P)",
                min_value=0.0,
                value=default_p
            )

        with s3:

            potassium = st.number_input(
                "Potassium (K)",
                min_value=0.0,
                value=default_k
            )

        with s4:

            ph = st.number_input(
                "Soil pH",
                min_value=0.0,
                max_value=14.0,
                value=default_ph
            )

        # Weather inputs

        st.subheader("3. Environmental Conditions")

        w1, w2, w3 = st.columns(3)

        with w1:

            temperature = st.number_input(
                "Temperature (°C)",
                min_value=-10.0,
                max_value=60.0,
                value=27.0
            )

        with w2:

            rainfall = st.number_input(
                "Rainfall (mm)",
                min_value=0.0,
                value=1000.0
            )

        with w3:

            humidity = st.number_input(
                "Humidity (%)",
                min_value=0.0,
                max_value=100.0,
                value=70.0
            )

        # Farm inputs

        st.subheader("4. Farm Information")

        f1, f2, f3 = st.columns(3)

        with f1:

            year = st.number_input(
                "Crop Year",
                min_value=1997,
                max_value=2035,
                value=2020
            )

        with f2:

            area = st.number_input(
                "Cultivated Area",
                min_value=0.01,
                value=1.0
            )

        with f3:

            fertilizer = st.number_input(
                "Fertilizer Usage",
                min_value=0.0,
                value=1000.0
            )

        pesticide = st.number_input(
            "Pesticide Usage",
            min_value=0.0,
            value=100.0
        )

        submitted = st.form_submit_button(
            "🌾 Predict Crop Yield",
            use_container_width=True
        )

    # Prediction

    if submitted:

        input_data = pd.DataFrame([{

            "crop": selected_crop,
            "year": int(year),
            "season": selected_season,
            "state": selected_state,
            "area": area,
            "fertilizer": fertilizer,
            "pesticide": pesticide,
            "avg_temp_c": temperature,
            "total_rainfall_mm": rainfall,
            "avg_humidity_percent": humidity,
            "N": nitrogen,
            "P": phosphorus,
            "K": potassium,
            "pH": ph

        }])

        try:

            prediction = float(model.predict(input_data)[0])

            if not np.isfinite(prediction):

                raise ValueError("Invalid prediction returned by model.")

            if prediction < 0:

                st.warning(
                    "The model returned a negative yield. "
                    "Please review the input values."
                )

            else:

                total_production = prediction * area

                st.success("Prediction completed successfully!")

                st.subheader("Prediction Results")

                r1, r2 = st.columns(2)

                r1.metric(
                    "Predicted Crop Yield",
                    f"{prediction:,.3f}"
                )

                r2.metric(
                    "Estimated Total Production",
                    f"{total_production:,.3f}"
                )

                st.info(
                    "Estimated total production is calculated "
                    "as predicted yield multiplied by area. "
                    "Check that both units are compatible."
                )

                if year > int(df["year"].max()):

                    st.warning(
                        "The selected year is outside the historical "
                        "training period. This prediction is an extrapolation."
                    )

                result = input_data.copy()

                result["predicted_yield"] = prediction

                result["estimated_total_production"] = total_production

                st.subheader("Prediction Details")

                st.dataframe(
                    result,
                    use_container_width=True
                )

                download_data = result.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Prediction Report",
                    data=download_data,
                    file_name="crop_yield_prediction.csv",
                    mime="text/csv"
                )

        except Exception as error:

            st.error(f"Prediction Error: {error}")


# ==================================================
# 7. SOIL AND WEATHER ANALYSIS
# ==================================================

elif page == "Soil & Weather Analysis":

    st.title("🌦 Soil and Weather Analysis")

    st.write(
        "Explore agricultural soil and historical weather conditions."
    )

    st.subheader("Soil Nutrient Analysis")

    soil_state = st.selectbox(
        "Select State for Soil Analysis",
        sorted(soil_df["state"].unique().tolist())
    )

    selected_soil = soil_df[
        soil_df["state"] == soil_state
    ].iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Nitrogen", selected_soil["N"])

    c2.metric("Phosphorus", selected_soil["P"])

    c3.metric("Potassium", selected_soil["K"])

    c4.metric("Soil pH", selected_soil["pH"])

    st.divider()

    st.subheader("Weather Analysis")

    weather_state = st.selectbox(
        "Select State for Weather Analysis",
        sorted(weather_df["state"].unique().tolist())
    )

    state_weather = weather_df[
        weather_df["state"] == weather_state
    ].sort_values("year")

    st.write("Temperature and Humidity Trends")

    st.line_chart(
        state_weather.set_index("year")[
            ["avg_temp_c", "avg_humidity_percent"]
        ]
    )

    st.write("Annual Rainfall")

    st.bar_chart(
        state_weather.set_index("year")[
            ["total_rainfall_mm"]
        ]
    )

    st.subheader("Weather Dataset Records")

    st.dataframe(
        state_weather,
        use_container_width=True
    )


# ==================================================
# 8. MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.title("📊 Machine Learning Model Performance")

    st.write(
        "Comparison of the three machine learning algorithms "
        "evaluated during training."
    )

    performance = pd.DataFrame({

        "Model": [
            "Linear Regression",
            "Random Forest",
            "Gradient Boosting"
        ],

        "MAE": [
            19.925957,
            10.295123,
            35.709721
        ],

        "RMSE": [
            253.791112,
            149.430460,
            420.499546
        ],

        "R2 Score": [
            0.911702,
            0.969389,
            0.757601
        ]

    })

    st.dataframe(
        performance,
        use_container_width=True
    )

    st.success(
        "Best overall model in the recorded experiment: Random Forest"
    )

    st.subheader("R² Score Comparison")

    st.bar_chart(
        performance.set_index("Model")[["R2 Score"]]
    )

    st.divider()

    st.subheader("Crop-wise Model Performance")

    if PERFORMANCE_PATH.exists():

        crop_performance = pd.read_csv(PERFORMANCE_PATH)

        st.dataframe(
            crop_performance,
            use_container_width=True
        )

        if "R2" in crop_performance.columns:

            chart_data = crop_performance.set_index("Crop")[["R2"]]

            st.bar_chart(chart_data)

    else:

        st.warning(
            "Crop-wise performance file not found in output folder."
        )


# ==================================================
# 9. ABOUT PROJECT
# ==================================================

elif page == "About Project":

    st.title("About Crop Yield Prediction Project")

    st.write(
        """
        This project predicts agricultural crop yield using
        machine learning techniques.

        The system combines three datasets:

        1. Crop yield dataset.
        2. State-level soil dataset.
        3. Historical weather dataset.

        Soil factors:

        - Nitrogen
        - Phosphorus
        - Potassium
        - Soil pH

        Environmental factors:

        - Temperature
        - Rainfall
        - Humidity

        Machine learning algorithms:

        - Linear Regression
        - Random Forest Regression
        - Gradient Boosting Regression

        Random Forest achieved the best overall performance
        in the recorded experiment.
        """
    )

    st.subheader("Project Limitations")

    st.write(
        """
        - Soil values are state-level values, not individual farm tests.
        - Weather values are historical annual averages.
        - Crop-wise model performance varies.
        - Predictions are estimates, not guaranteed harvest results.
        """
    )

    st.subheader("Technologies Used")

    st.write(
        "Python | Pandas | NumPy | Scikit-learn | "
        "Matplotlib | Streamlit | Joblib"
    )

    st.caption(
        "Crop Yield Prediction Using Machine Learning"
    )
