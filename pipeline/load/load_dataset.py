import pandas as pd
from pipeline.config import NEGATIVEFILE



def load_dataset(path: str, **read_kwargs) -> pd.DataFrame:
    """Load_dataset: loading csv file to a DataFrame; extra args go to pd.read_csv"""
    if not isinstance(path, str):
        raise TypeError("Path of dataset should be string")
    if not path.endswith('.csv'):
        raise ValueError("the file should be in a csv format")

    df = pd.read_csv(path, **read_kwargs)
    return df


if __name__ == "__main__":
    df = load_dataset(NEGATIVEFILE)
    print(df)