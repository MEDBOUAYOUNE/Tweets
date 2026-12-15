import pandas as pd
from sklearn.model_selection import train_test_split
from pipeline.clean.clean_dataset import clean_dataset
from pipeline.concat.concat_dataset import concat_dataset
from pipeline.dedupe.remove_empty_duplicates import remove_empty_and_duplicates


def split_dataset(df: pd.DataFrame, random_state: int = 42):
    """Shuffle and split into 80% train / 20% test, stratified by target."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["tweets"],
        df["target"],
        test_size=0.2,
        shuffle=True,
        stratify=df["target"],
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    df = remove_empty_and_duplicates(clean_dataset(concat_dataset()))
    X_train, X_test, y_train, y_test = split_dataset(df)
    print(f"Train: {len(X_train)} rows")
    print(f"Test:  {len(X_test)} rows")
