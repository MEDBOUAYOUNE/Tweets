from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from pipeline.clean.clean_dataset import clean_dataset
from pipeline.concat.concat_dataset import concat_dataset
from pipeline.dedupe.remove_empty_duplicates import remove_empty_and_duplicates
from pipeline.nlp.nlp_process import nlp_process
from pipeline.split.train_test_split import split_dataset
from pipeline.vectorize.vectorization import fit_tfidf, transform_tfidf


def train_and_evaluate(random_state: int = 42) -> float:
    """Train a Logistic Regression model on the training split and return its test accuracy."""
    df = nlp_process(remove_empty_and_duplicates(clean_dataset(concat_dataset())))
    X_train_text, X_test_text, y_train, y_test = split_dataset(df)

    vectorizer, X_train = fit_tfidf(X_train_text)
    X_test = transform_tfidf(vectorizer, X_test_text)

    model = LogisticRegression(max_iter=1000, random_state=random_state)
    model.fit(X_train, y_train)
    return accuracy_score(y_test, model.predict(X_test))


if __name__ == "__main__":
    print(f"Logistic Regression test accuracy: {train_and_evaluate():.4f}")
