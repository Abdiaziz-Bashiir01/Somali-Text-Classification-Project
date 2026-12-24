"""Train and diagnose a TF-IDF + Logistic Regression MasakhaNEWS baseline.

By default, diagnostics use the validation split only. The held-out test split
is evaluated only when --final-test is explicitly supplied.
"""
import argparse

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from data_loader import LABEL_NAMES, load_masakhanews
from preprocess import clean_text


def print_class_distribution(title, labels):
    """Print counts and proportions for every documented category."""
    counts = labels.value_counts().reindex(LABEL_NAMES, fill_value=0)
    total = int(counts.sum())
    distribution = pd.DataFrame({
        "count": counts,
        "percentage": (counts / total * 100).round(2) if total else 0.0,
    })
    print(f"\n{title} (n={total})")
    print(distribution.to_string())


def report_split(split_name, actual, predicted):
    """Print classification metrics, class counts, and a labelled confusion matrix."""
    print(f"\n{split_name} results")
    print(f"Accuracy: {accuracy_score(actual, predicted):.4f}")
    print(classification_report(
        actual,
        predicted,
        labels=list(LABEL_NAMES),
        target_names=list(LABEL_NAMES),
        zero_division=0,
    ))

    print_class_distribution(f"{split_name} actual class distribution", actual)
    print_class_distribution(f"{split_name} predicted class distribution", pd.Series(predicted))

    matrix = confusion_matrix(actual, predicted, labels=list(LABEL_NAMES))
    matrix_frame = pd.DataFrame(
        matrix,
        index=[f"Actual: {name}" for name in LABEL_NAMES],
        columns=[f"Predicted: {name}" for name in LABEL_NAMES],
    )
    print(f"\n{split_name} confusion matrix (rows = actual, columns = predicted)")
    print(matrix_frame.to_string())


def main():
    parser = argparse.ArgumentParser(
        description="Train the MasakhaNEWS baseline and inspect validation errors."
    )
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="Also evaluate the held-out test split. Use only for final evaluation.",
    )
    args = parser.parse_args()

    splits = load_masakhanews()
    train_df = splits["train"]
    validation_df = splits["validation"]

    print("MasakhaNEWS Somali split sizes")
    print(f"Train:      {len(train_df)}")
    print(f"Validation: {len(validation_df)}")
    print(f"Test:       {len(splits['test'])} (held out; not evaluated by default)")

    print_class_distribution("Training class distribution", train_df["label"])
    print_class_distribution("Validation class distribution", validation_df["label"])

    # Fit vocabulary on training text only; validation/test never influence it.
    X_train = train_df["text"].map(clean_text)
    X_validation = validation_df["text"].map(clean_text)
    y_train = train_df["label"]
    y_validation = validation_df["label"]

    vectorizer = TfidfVectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_validation_tfidf = vectorizer.transform(X_validation)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_tfidf, y_train)

    validation_predictions = model.predict(X_validation_tfidf)
    report_split("Validation", y_validation, validation_predictions)

    if args.final_test:
        test_df = splits["test"]
        X_test = test_df["text"].map(clean_text)
        y_test = test_df["label"]
        X_test_tfidf = vectorizer.transform(X_test)
        test_predictions = model.predict(X_test_tfidf)
        report_split("Final held-out test", y_test, test_predictions)


if __name__ == "__main__":
    main()
