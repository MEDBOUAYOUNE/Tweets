import pandas as pd



def load_dataset(path: str):
    """Load_dataset: loading csv file to a DataFrame"""
    if not isinstance(path, str):
        raise TypeError("Path of dataset should be string")
    if not path.endswith('.csv'):
        raise ValueError("the file should be in a csv format")
    
    df = pd.read_csv(path)
    return df


if __name__ == "__main__":
    df = load_dataset('./data/processedPositive.csv')
    print(df)