"""Train and evaluate a TF-IDF + Logistic Regression MasakhaNEWS baseline."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from data_loader import LABEL_NAMES, load_masakhanews
from preprocess import clean_text


def main():
    splits = load_masakhanews()
    train_df = splits["train"]
    validation_df = splits["validation"]
    test_df = splits["test"]

    print("MasakhaNEWS Somali split sizes")
    print(f"Train:      {len(train_df)}")
    print(f"Validation: {len(validation_df)}")
    print(f"Test:       {len(test_df)}")

    # Fit vocabulary on training text only; validation/test never influence it.
    X_train = train_df["text"].map(clean_text)
    X_validation = validation_df["text"].map(clean_text)
    X_test = test_df["text"].map(clean_text)
    y_train = train_df["label"]
    y_validation = validation_df["label"]
    y_test = test_df["label"]

    vectorizer = TfidfVectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_validation_tfidf = vectorizer.transform(X_validation)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_tfidf, y_train)

    validation_predictions = model.predict(X_validation_tfidf)
    test_predictions = model.predict(X_test_tfidf)

    print("\nValidation results")
    print(f"Accuracy: {accuracy_score(y_validation, validation_predictions):.4f}")
    print(classification_report(
        y_validation, validation_predictions,
        labels=list(LABEL_NAMES), target_names=list(LABEL_NAMES), zero_division=0
    ))

    print("\nTest results (held-out benchmark split)")
    print(f"Accuracy: {accuracy_score(y_test, test_predictions):.4f}")
    print(classification_report(
        y_test, test_predictions,
        labels=list(LABEL_NAMES), target_names=list(LABEL_NAMES), zero_division=0
    ))


if __name__ == "__main__":
    main()
