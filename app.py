
import streamlit as st
import pandas as pd

from src.data_loader import load_data
from src.profiler import profile_data
from src.eda import perform_eda
from src.cleaner import clean_data
from src.pipeline import create_preprocessing_pipeline


# Page configuration
st.set_page_config(
    page_title="Automated Data Cleaner",
    page_icon="🧹",
    layout="wide"
)

st.title("🧹 Advanced Automated Data Cleaning System")

# Upload dataset
uploaded_file = st.file_uploader(
    "Upload CSV Dataset",
    type=["csv"]
)

if uploaded_file is not None:

    # 1. Load dataset
    df = load_data(uploaded_file)

    if df is not None:

        st.success("Dataset loaded successfully!")

        st.subheader("Original Dataset")
        st.dataframe(df.head(10), use_container_width=True)

        # 2. Data profiling
        with st.expander("Data Profile"):
            profile_data(df)

        # 3. EDA
        if st.button("Run EDA"):
            perform_eda(df)

        # 4. Automatic cleaning
        if st.button("Start Automatic Cleaning"):

            cleaned_df = clean_data(
                df,
                strategy="median",
                use_knn=False
            )

            st.success("Cleaning completed!")

            # Display cleaned dataset
            st.subheader("Cleaned Dataset")
            st.dataframe(cleaned_df, use_container_width=True)

            # 5. Preprocessing pipeline
            preprocessor = create_preprocessing_pipeline(
                cleaned_df
            )

            transformed_data = preprocessor.fit_transform(
                cleaned_df
            )

            if hasattr(transformed_data, "toarray"):
                transformed_data = transformed_data.toarray()

            processed_df = pd.DataFrame(
                transformed_data,
                columns=preprocessor.get_feature_names_out()
            )

            st.subheader("Processed Dataset")
            st.dataframe(
                processed_df.head(10),
                use_container_width=True
            )

            # 6. Download results
            st.download_button(
                "Download Cleaned Dataset",
                cleaned_df.to_csv(index=False),
                "cleaned_dataset.csv",
                "text/csv"
            )

            st.download_button(
                "Download Processed Dataset",
                processed_df.to_csv(index=False),
                "processed_dataset.csv",
                "text/csv"
            )

else:
    st.info("Upload a CSV file to begin.")
