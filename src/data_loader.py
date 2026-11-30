
import pandas as pd

def load_data(file_path):

    try:
        df = pd.read_csv(file_path)

        print("Dataset loaded successfully!")

        return df

    except FileNotFoundError:
        print("Error: File not found!")
        return None

    except Exception as e:
        print("Error loading dataset:", e)
        return None
