"""Compare the trained baseline against the local Llama.

Reads the saved predictions from baseline.py and llm.py and reports accuracy and
macro-F1 side by side, and writes a summary chart. The comparison is the point of
the project, not any single model.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


def _metrics(truth, pred):
    return accuracy_score(truth, pred), f1_score(truth, pred, average="macro")


def main():
    REPORTS.mkdir(exist_ok=True)
    base = pd.read_csv(MODELS / "baseline_predictions.csv")
    llm = pd.read_csv(MODELS / "llm_predictions.csv")

    rows = [
        ("TF-IDF + LogReg (trained)", *_metrics(base["label"], base["pred"])),
        ("Llama-8b few-shot", *_metrics(llm["label"], llm["pred_few_shot"])),
        ("Llama-8b zero-shot", *_metrics(llm["label"], llm["pred_zero_shot"])),
    ]
    table = pd.DataFrame(rows, columns=["approach", "accuracy", "macro_f1"])
    print(table.round(3).to_string(index=False))
    table.to_csv(REPORTS / "comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(table["approach"], table["accuracy"], color="#3b6fb0")
    for i, v in enumerate(table["accuracy"]):
        ax.text(v + 0.01, i, f"{v:.0%}", va="center")
    ax.set_xlim(0, 1)
    ax.set_xlabel("accuracy")
    ax.set_title("Diagnosis classification: trained model vs local Llama")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(REPORTS / "comparison.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
