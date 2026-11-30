
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def create_preprocessing_pipeline(df):

    # Identify numerical columns
    numerical_cols = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    # Identify categorical columns
    categorical_cols = df.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    print("Numerical Columns:", numerical_cols)
    print("Categorical Columns:", categorical_cols)

    # Numerical preprocessing
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine both pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_cols),
            ("cat", categorical_pipeline, categorical_cols)
        ]
    )

    return preprocessor
