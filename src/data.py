"""Load the symptom-to-diagnosis dataset into train/test text + label frames.

gretelai/symptom_to_diagnosis: free-text patient symptom descriptions, each
labelled with one of 22 clinical diagnoses. A public stand-in for classifying
free-text clinical notes into categories.
"""

import pandas as pd
from datasets import load_dataset

DATASET = "gretelai/symptom_to_diagnosis"


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    ds = load_dataset(DATASET)
    rename = {"input_text": "text", "output_text": "label"}
    train = ds["train"].to_pandas().rename(columns=rename)
    test = ds["test"].to_pandas().rename(columns=rename)
    return train, test


def labels() -> list[str]:
    train, _ = load_splits()
    return sorted(train["label"].unique())


if __name__ == "__main__":
    train, test = load_splits()
    print(f"train {len(train)}  test {len(test)}  classes {train['label'].nunique()}")
    print(train["label"].value_counts())
