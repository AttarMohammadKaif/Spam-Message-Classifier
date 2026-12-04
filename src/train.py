"""Train Naive Bayes and Logistic Regression, compare them, save the best one.

Usage:
    python -m src.train --data data/SMSSpamCollection
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.preprocess import clean_text

RANDOM_STATE = 42


def load_data(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, encoding="latin-1").iloc[:, :2]
    else:
        df = pd.read_csv(path, sep="\t", header=None, encoding="latin-1")
    df.columns = ["label", "text"]

    df = df.dropna().drop_duplicates()
    df["label"] = df["label"].str.strip().str.lower().map({"ham": 0, "spam": 1})
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def build_pipeline(clf):
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def evaluate(name, pipe, X_test, y_test, out_dir):
    pred = pipe.predict(X_test)
    row = {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
    }

    print(f"\n=== {name} ===")
    print(classification_report(y_test, pred, target_names=["ham", "spam"], digits=4))
    print("confusion matrix [[TN FP] [FN TP]]:")
    print(confusion_matrix(y_test, pred))

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["ham", "spam"], cmap="Blues", ax=ax
    )
    ax.set_title(name)
    fig.tight_layout()
    fname = name.lower().replace(" ", "_") + "_confusion_matrix.png"
    fig.savefig(out_dir / fname, dpi=150)
    plt.close(fig)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to the SMS spam dataset")
    ap.add_argument("--model-out", default="models/spam_model.joblib")
    ap.add_argument("--reports-dir", default="reports")
    ap.add_argument("--test-size", type=float, default=0.2)
    args = ap.parse_args()

    reports = Path(args.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)

    df = load_data(args.data)
    print(f"{len(df)} messages after dropping duplicates")
    print(df["label"].map({0: "ham", 1: "spam"}).value_counts().to_string())

    df["clean"] = df["text"].apply(clean_text)
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"],
        df["label"],
        test_size=args.test_size,
        stratify=df["label"],
        random_state=RANDOM_STATE,
    )

    candidates = {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", C=10
        ),
    }

    fitted, rows = {}, []
    for name, clf in candidates.items():
        pipe = build_pipeline(clf).fit(X_train, y_train)
        fitted[name] = pipe
        rows.append(evaluate(name, pipe, X_test, y_test, reports))

    results = pd.DataFrame(rows).set_index("model").round(4)
    print("\nModel comparison")
    print(results.to_string())
    results.to_csv(reports / "metrics.csv")

    best = results["f1"].idxmax()
    joblib.dump(fitted[best], args.model_out)
    with open(reports / "best_model.json", "w") as f:
        json.dump({"best_model": best, **results.loc[best].to_dict()}, f, indent=2)
    print(f"\nSaved '{best}' to {args.model_out}")


if __name__ == "__main__":
    main()
