# Model card: clinical note classifier (classic ML vs local Llama)

## Summary

Classifies a free-text patient description into one of 22 clinical diagnoses. The
project compares a trained TF-IDF + logistic-regression model against a local
Llama (zero-shot and few-shot) to show *when a large language model is and isn't
the right tool*. It is a demonstration on public data, not a clinical tool.

## Intended use

- **Intended:** illustrating text-classification methodology and a fair,
  numbers-backed comparison between a trained classic model and an LLM.
- **Not intended:** any real diagnosis or triage. The dataset is small, clean and
  not representative of real clinical notes.

## Data

[gretelai/symptom_to_diagnosis](https://huggingface.co/datasets/gretelai/symptom_to_diagnosis):
853 training and 212 test free-text symptom descriptions, each labelled with one
of 22 diagnoses (pneumonia, bronchial asthma, diabetes, migraine, etc.). Public,
downloaded via the `datasets` library.

## Approaches

- **Baseline:** TF-IDF (1–2 grams) into a logistic-regression classifier — a
  classic clinical-text pipeline. Learns from the 853 labelled examples.
- **LLM:** Llama-3.1-8B via Ollama, run locally on an 8GB GPU, in two modes —
  zero-shot (label list only) and few-shot (one worked example per class). No
  training; the model relies on its pretrained knowledge.

## Results (held-out test set, 212 examples)

| Approach | Accuracy | Macro-F1 | Speed |
| --- | --- | --- | --- |
| TF-IDF + Logistic Regression | 0.95 | 0.95 | instant |
| Llama-3.1-8B, few-shot | 0.62 | 0.59 | ~0.4s/example |
| Llama-3.1-8B, zero-shot | 0.50 | 0.42 | ~0.4s/example |

The trained baseline wins decisively. Few-shot lifts the LLM substantially over
zero-shot (50% → 62%) but it still falls well short of the trained model. The
baseline's only notable confusion is dengue vs typhoid (overlapping tropical-fever
symptoms); the LLM tends to pick semantically adjacent diagnoses (e.g. peptic
ulcer vs gastroesophageal reflux disease).

## When each tool wins

- **Trained classic model** — you have labelled data and a fixed set of
  categories. Cheaper, faster, more accurate, and interpretable. This task.
- **LLM** — you lack labelled data (zero-shot), need open-ended or novel
  categories, or want free-text reasoning/extraction/summarisation. Not this
  task, but the common real-world case for unstructured clinical text.

## On model size

The LLM here is the 8B model, chosen because it fits a consumer 8GB GPU. A larger
model (e.g. 70B) would score higher — likely a lot on few-shot — but would be
slower and more expensive per prediction, and would not change the core
conclusion: for a well-defined classification task with training data, a trained
classic model is usually the better engineering choice. The 8B choice is
disclosed, not hidden.

## Limitations

- Small, clean dataset — easier than real clinical notes, so absolute numbers
  are optimistic for all approaches.
- The LLM comparison is bounded by the 8B model and simple prompts; heavier
  prompt engineering or a larger model would shift the LLM numbers up.
- A demonstration only; not validated for any clinical use.

## Reproducing

```
python -m src.baseline    # baseline
ollama pull llama3.1:8b && python -m src.llm   # local LLM
python -m src.compare     # comparison table + chart
```
