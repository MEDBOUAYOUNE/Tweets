import pandas as pd
from config import NEGATIVEFILE



def load_dataset(path: str):
    """Load_dataset: loading csv file to a DataFrame"""
    print(path)
    if not isinstance(path, str):
        raise TypeError("Path of dataset should be string")
    if not path.endswith('.csv'):
        raise ValueError("the file should be in a csv format")
    
    df = pd.read_csv(path)
    return df


if __name__ == "__main__":
    df = load_dataset(NEGATIVEFILE)
    print(df)