
import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer, KNNImputer


def clean_data(df, strategy="median", use_knn=False):

    print("\n========== DATA CLEANING STARTED ==========")

    df = df.copy()

    # 1. Replace infinite values
    df = df.replace([np.inf, -np.inf], np.nan)

    # 2. Remove duplicate records
    duplicate_count = df.duplicated().sum()

    df = df.drop_duplicates()

    print("Duplicates removed:", duplicate_count)

    # 3. Identify numerical and categorical columns
    numerical_cols = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # 4. Handle numerical missing values
    if numerical_cols:

        if use_knn:
            imputer = KNNImputer(n_neighbors=3)

            df[numerical_cols] = imputer.fit_transform(
                df[numerical_cols]
            )

            print("Numerical values handled using KNN")

        else:
            imputer = SimpleImputer(strategy=strategy)

            df[numerical_cols] = imputer.fit_transform(
                df[numerical_cols]
            )

            print("Numerical values handled using:", strategy)

    # 5. Handle categorical missing values
    if categorical_cols:

        imputer_cat = SimpleImputer(
            strategy="most_frequent"
        )

        df[categorical_cols] = imputer_cat.fit_transform(
            df[categorical_cols]
        )

        print("Categorical missing values handled using mode")

    # 6. Final missing value check
    print("\nRemaining Missing Values:")
    print(df.isnull().sum())

    print("\n========== CLEANING COMPLETED ==========")

    return df
