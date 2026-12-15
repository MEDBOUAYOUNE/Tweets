from sklearn.feature_extraction.text import TfidfVectorizer
from pipeline.clean.clean_dataset import clean_dataset
from pipeline.concat.concat_dataset import concat_dataset
from pipeline.dedupe.remove_empty_duplicates import remove_empty_and_duplicates
from pipeline.nlp.nlp_process import nlp_process
from pipeline.split.train_test_split import split_dataset


# TF-IDF Vectorizer
#    ├── Tokenization
#    ├── Vocabulary Creation
#    └── TF-IDF Calculation

def fit_tfidf(train_texts):
    """Fit a TF-IDF vectorizer on the training texts only and return (vectorizer, X_train)."""
    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(train_texts)
    return vectorizer, X_train


def transform_tfidf(vectorizer: TfidfVectorizer, texts):
    """Transform texts (e.g. the test split) with an already fitted vectorizer."""
    return vectorizer.transform(texts)


if __name__ == "__main__":

    df = remove_empty_and_duplicates(clean_dataset(concat_dataset()))
    df = nlp_process(df)

    X_train_text, X_test_text, y_train, y_test = split_dataset(df)

    vectorizer, X_train = fit_tfidf(X_train_text)
    X_test = transform_tfidf(vectorizer, X_test_text)

    print(f"Train matrix: {X_train.shape}")
    print(f"Test matrix:  {X_test.shape}")
    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
