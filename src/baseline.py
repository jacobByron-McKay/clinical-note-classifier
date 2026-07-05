"""TF-IDF + linear classifier baseline.

A classic clinical-text classification pipeline: TF-IDF n-grams into a linear
model. Fast, cheap, interpretable, and the yardstick the LLM has to beat.
"""

from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

from src.data import load_splits

MODELS = Path(__file__).resolve().parents[1] / "models"


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=2000, C=10)),
        ]
    )


def main():
    train, test = load_splits()
    pipe = build_pipeline()
    pipe.fit(train["text"], train["label"])

    pred = pipe.predict(test["text"])
    acc = accuracy_score(test["label"], pred)
    macro_f1 = f1_score(test["label"], pred, average="macro")
    print(f"baseline accuracy: {acc:.3f}")
    print(f"baseline macro-F1: {macro_f1:.3f}")
    print(classification_report(test["label"], pred, zero_division=0))

    MODELS.mkdir(exist_ok=True)
    joblib.dump(pipe, MODELS / "baseline_tfidf_logreg.joblib")
    out = test.copy()
    out["pred"] = pred
    out.to_csv(MODELS / "baseline_predictions.csv", index=False)


if __name__ == "__main__":
    main()
