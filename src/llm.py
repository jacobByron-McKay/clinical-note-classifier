"""Zero-shot and few-shot classification with a local Llama (via Ollama).

The contrast with the TF-IDF baseline is the whole point: the baseline learns
from 853 labelled examples; the LLM sees none (zero-shot) or one worked example
per class (few-shot). It runs entirely locally on the GPU - no API, no cost - but
the numbers show that flexibility costs accuracy and speed on a task where
labelled data and a fixed taxonomy already exist.
"""

import time
from pathlib import Path

import ollama
from sklearn.metrics import accuracy_score, f1_score

from src.data import labels, load_splits

MODEL = "llama3.1:8b"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

INSTRUCTION = "Classify the patient description into exactly one of these diagnoses:\n{labels}\n\n"
TASK = (
    "Reply with ONLY the diagnosis name, exactly as written above, and nothing else.\n\n"
    "Description:\n{text}\n\nDiagnosis:"
)


def _match(raw: str, label_list: list[str]) -> str:
    """Map the model's free-text reply back to one of the allowed labels."""
    raw = raw.strip().lower().rstrip(".")
    for lab in label_list:
        if lab.lower() == raw:
            return lab
    for lab in label_list:
        if lab.lower() in raw or raw in lab.lower():
            return lab
    return raw


def few_shot_examples(train, label_list) -> str:
    blocks = []
    for lab in label_list:
        text = train[train["label"] == lab]["text"].iloc[0]
        blocks.append(f"Description:\n{text}\nDiagnosis: {lab}")
    return "Worked examples:\n\n" + "\n\n".join(blocks) + "\n\n"


def classify(texts, label_list, examples="") -> list[str]:
    joined = "\n".join(label_list)
    preds = []
    for text in texts:
        prompt = INSTRUCTION.format(labels=joined) + examples + TASK.format(text=text)
        reply = ollama.generate(model=MODEL, prompt=prompt, options={"temperature": 0})
        preds.append(_match(reply["response"], label_list))
    return preds


def _run(name, texts, truth, label_list, examples=""):
    start = time.time()
    preds = classify(texts, label_list, examples)
    elapsed = time.time() - start
    acc = accuracy_score(truth, preds)
    macro_f1 = f1_score(truth, preds, average="macro")
    print(f"{name}: accuracy {acc:.3f}  macro-F1 {macro_f1:.3f}  ({elapsed:.0f}s)")
    return preds


def main():
    train, test = load_splits()
    label_list = labels()
    texts, truth = test["text"].tolist(), test["label"]

    zero = _run("zero-shot", texts, truth, label_list)
    few = _run("few-shot ", texts, truth, label_list, few_shot_examples(train, label_list))

    MODELS_DIR.mkdir(exist_ok=True)
    out = test.copy()
    out["pred_zero_shot"] = zero
    out["pred_few_shot"] = few
    out.to_csv(MODELS_DIR / "llm_predictions.csv", index=False)


if __name__ == "__main__":
    main()
