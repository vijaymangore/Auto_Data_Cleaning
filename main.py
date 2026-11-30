
from src.data_loader import load_data
from src.profiler import profile_data
from src.eda import perform_eda
from src.cleaner import clean_data
from src.pipeline import create_preprocessing_pipeline

import pandas as pd


def main():

    # Load dataset
    df = load_data("data/raw/dataset.csv")

    if df is None:
        return

    # 1. Original dataset analysis
    print("\nORIGINAL DATASET")
    profile_data(df)

    # 2. Original EDA
    perform_eda(df)

    # 3. Automated cleaning
    cleaned_df = clean_data(
        df,
        strategy="median",
        use_knn=False
    )

    # 4. Save cleaned dataset
    cleaned_df.to_csv(
        "data/cleaned/cleaned_dataset.csv",
        index=False
    )

    print("\nCleaned dataset saved successfully!")

    # 5. Create preprocessing pipeline
    preprocessor = create_preprocessing_pipeline(cleaned_df)

    # 6. Fit and transform cleaned data
    transformed_data = preprocessor.fit_transform(cleaned_df)

    if hasattr(transformed_data, "toarray"):
        transformed_data = transformed_data.toarray()

    processed_df = pd.DataFrame(
        transformed_data,
        columns=preprocessor.get_feature_names_out()
    )

    # 7. Save processed dataset
    processed_df.to_csv(
        "data/cleaned/processed_dataset.csv",
        index=False
    )

    print("\nOriginal Dataset Shape:", df.shape)
    print("Cleaned Dataset Shape:", cleaned_df.shape)
    print("Processed Dataset Shape:", processed_df.shape)

    print("\nPipeline executed successfully!")


if __name__ == "__main__":
    main()
