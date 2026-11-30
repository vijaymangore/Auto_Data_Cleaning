
import matplotlib.pyplot as plt
import seaborn as sns

import numpy as np


def perform_eda(df):

    print("\nStarting Exploratory Data Analysis...")

    # Separate column types
    numerical_cols = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # 1. Numerical distributions
    for col in numerical_cols:

        plt.figure(figsize=(8, 4))

        sns.histplot(
            data=df,
            x=col,
            kde=True
        )

        plt.title(f"Distribution of {col}")

        plt.tight_layout()
        plt.show()

    # 2. Outlier visualization
    for col in numerical_cols:

        plt.figure(figsize=(8, 4))

        sns.boxplot(data=df, x=col)

        plt.title(f"Boxplot of {col}")

        plt.tight_layout()
        plt.show()

    # 3. Categorical distributions
    for col in categorical_cols:

        # Avoid overcrowded charts
        if df[col].nunique() > 30:
            continue

        plt.figure(figsize=(8, 4))

        sns.countplot(
            data=df,
            x=col,
            order=df[col].value_counts().index
        )

        plt.title(f"Distribution of {col}")

        plt.xticks(rotation=45)

        plt.tight_layout()
        plt.show()

    # 4. Correlation heatmap
    if len(numerical_cols) > 1:

        plt.figure(figsize=(10, 6))

        sns.heatmap(
            df[numerical_cols].corr(),
            annot=True,
            cmap="coolwarm",
            fmt=".2f"
        )

        plt.title("Correlation Heatmap")

        plt.tight_layout()
        plt.show()

    print("\nEDA Completed Successfully!")
