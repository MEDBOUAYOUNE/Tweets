import pandas as pd
from pipeline.concat.concat_dataset import concat_dataset
from pipeline.config import URL_PATTERN, HTML_PATTERN, PUNCTUATION_PATTERN, EXTRA_SPACES_PATTERN, UNWANTED_PATTERN



def check_cleaning(tweets: pd.Series) -> pd.Series:
    """Count how many tweets each cleaning rule would change."""
    tweets = tweets.astype(str)
    return pd.Series(
        {
            "Lowercasing": int((tweets != tweets.str.lower()).sum()),
            "Remove URLs": int(tweets.str.contains(URL_PATTERN, regex=True).sum()),
            "Remove HTML": int(tweets.str.contains(HTML_PATTERN, regex=True).sum()),
            "Remove punctuation": int(tweets.str.contains(PUNCTUATION_PATTERN, regex=True).sum()),
            "Remove extra spaces": int(tweets.str.contains(EXTRA_SPACES_PATTERN, regex=True).sum()),
            "Remove unwanted characters": int(tweets.str.contains(UNWANTED_PATTERN, regex=True).sum()),
        }
    )



if __name__ == "__main__":
    df = concat_dataset()
    sums = check_cleaning(df["tweets"])
    print(f"Tweets checked: {len(df)}\n")
    print(sums.to_string())
