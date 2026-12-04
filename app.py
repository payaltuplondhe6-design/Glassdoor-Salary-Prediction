
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Glassdoor Salary Predictor",
    page_icon="💼",
    layout="wide"
)

st.title("💼 Glassdoor Job Salary Prediction")
st.write(
    "Predict estimated annual salaries based on company "
    "and job-related information."
)

# --------------------------------
# 2. Load Saved Models and Mappings
# --------------------------------

@st.cache_resource
def load_artifacts():
    model = joblib.load("best_salary_prediction_model.pkl")
    scaler = joblib.load("salary_prediction_scaler.pkl")
    mappings = joblib.load("preprocessing_mappings.pkl")
    return model, scaler, mappings

try:
    model, scaler, mappings = load_artifacts()
except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.stop()

# --------------------------------
# 3. Retrieve Preprocessing Data
# --------------------------------

size_mapping = mappings["size_mapping"]
revenue_mapping = mappings["revenue_mapping"]
industry_mapping = mappings["industry_mapping"]
sector_mapping = mappings["sector_mapping"]
location_mapping = mappings["location_mapping"]
headquarters_mapping = mappings["headquarters_mapping"]

feature_columns = mappings["feature_columns"]
scale_cols = mappings["scale_cols"]

rating_median = mappings["rating_median"]
founded_median = mappings["founded_median"]

ownership_options = [
    col.replace("Type of ownership_", "")
    for col in feature_columns
    if col.startswith("Type of ownership_")
]

job_role_options = [
    col.replace("Job Role_", "")
    for col in feature_columns
    if col.startswith("Job Role_")
]

# --------------------------------
# 4. User Input Form
# --------------------------------

st.subheader("Enter Company and Job Details")

with st.form("salary_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        job_role = st.selectbox(
            "Job Role",
            job_role_options
        )

        industry = st.selectbox(
            "Industry",
            sorted(industry_mapping.keys())
        )

        sector = st.selectbox(
            "Sector",
            sorted(sector_mapping.keys())
        )

        company_size = st.selectbox(
            "Company Size",
            list(size_mapping.keys())
        )

        revenue = st.selectbox(
            "Company Revenue",
            list(revenue_mapping.keys())
        )

    with col2:
        ownership = st.selectbox(
            "Type of Ownership",
            ownership_options
        )

        location = st.selectbox(
            "Job Location (State)",
            sorted(location_mapping.keys())
        )

        headquarters = st.selectbox(
            "Company Headquarters",
            sorted(headquarters_mapping.keys())
        )

        founded = st.number_input(
            "Company Founded Year",
            min_value=1744,
            max_value=2019,
            value=int(founded_median)
        )

        rating = st.number_input(
            "Company Rating",
            min_value=1.9,
            max_value=5.0,
            value=float(rating_median),
            step=0.1
        )

    submitted = st.form_submit_button(
        "Predict Salary",
        use_container_width=True
    )

# --------------------------------
# 5. Prediction
# --------------------------------

if submitted:

    input_data = {
        "Size": size_mapping[company_size],
        "Founded": founded,
        "Industry": industry_mapping[industry],
        "Sector": sector_mapping[sector],
        "Revenue": revenue_mapping[revenue],
        "Rating_cleaned": rating,
        "Location_State": location_mapping[location],
        "Headquarters_Region": headquarters_mapping[headquarters]
    }

    # Ownership one-hot encoding
    for category in ownership_options:
        column = "Type of ownership_" + category
        input_data[column] = 1 if ownership == category else 0

    # Job role one-hot encoding
    for category in job_role_options:
        column = "Job Role_" + category
        input_data[column] = 1 if job_role == category else 0

    # Create DataFrame in exact training feature order
    input_df = pd.DataFrame(
        [input_data],
        columns=feature_columns
    )

    # Apply the original trained scaler
    input_df.loc[:, scale_cols] = scaler.transform(
        input_df[scale_cols]
    )

    # Generate prediction
    prediction = model.predict(input_df)[0]

    # Display result
    st.success("Salary prediction completed!")

    st.subheader("Estimated Annual Salary")

    st.metric(
        label="Predicted Salary",
        value=f"${prediction:,.2f}K"
    )

    st.caption(
        f"Approximately ${prediction * 1000:,.2f} per year."
    )

    st.info(
        "Note: This is an educational machine learning project. "
        "The prediction is an estimate based on the available "
        "dataset and is not a guaranteed salary offer."
    )

# --------------------------------
# 6. Project Information
# --------------------------------

st.divider()

st.subheader("About This Project")

st.write(
    """
    This project uses machine learning to estimate salaries
    for data-related job roles using Glassdoor job data.

    **Best Model:** Ridge Regression

    **Model Features:** 24

    **Training Dataset:** 450 records

    **Evaluation R² Score:** Approximately 0.1951
    """
)

st.caption("Developed as a Data Science portfolio project.")
