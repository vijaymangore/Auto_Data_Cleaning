import pandas as pd
def profile_data(df):
    print("\n======Data Profile======")

    print("Data shape: ",df.shape)
    print("Data type: ",df.dtypes)

    print("Missing Values: ",df.isnull().sum())

    print("Duplicate: ",df.duplicated().sum())

    print("Describe: ",df.describe(include="all"))

    print("Unique Value: ",df.nunique())

    print("\n==============================================")