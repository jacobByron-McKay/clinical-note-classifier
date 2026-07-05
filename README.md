# Clinical note classifier — classic ML vs a local Llama

Classify free-text patient descriptions into one of 22 clinical diagnoses, and
answer a practical question along the way: on a real text-classification task,
does a large language model actually beat a simple trained model? Built entirely
on public data, with the LLM running locally on-GPU (no API, no cost).

*One of a set of portfolio projects that demonstrate, on public data, techniques
I apply in professional senior data-science work; work data is confidential, so
these examples use open datasets.*

## The result

| Approach | Accuracy | Macro-F1 |
| --- | --- | --- |
| **TF-IDF + Logistic Regression** (trained) | **0.95** | **0.95** |
| Llama-3.1-8B, few-shot | 0.62 | 0.59 |
| Llama-3.1-8B, zero-shot | 0.50 | 0.42 |

![comparison](reports/comparison.png)

On a task with labelled data (853 training examples) and a fixed set of
categories, a fast, cheap, interpretable TF-IDF model **decisively beats an 8B
LLM** — even with few-shot examples. The point isn't "LLMs are weak"; it's
**task-tool fit**: reach for an LLM when you lack labelled data or need
open-ended categories, and use a trained classic model when you have a
well-defined task with examples. Being able to show *which* is which — with
numbers — is the skill this project demonstrates.

## What it shows

- classic-ML text classification (TF-IDF n-grams + a linear model)
- running a local LLM (Llama 3.1 via Ollama) for **zero-shot and few-shot**
  classification, entirely on the GPU
- **evaluating** an LLM honestly against a baseline — accuracy, macro-F1, speed
- the engineering judgement to pick the right tool rather than the newest one

## Honest notes

- The LLM here is **Llama-3.1-8B** — the size that fits a consumer 8GB GPU. A
  larger model (70B) would score higher, but it would be far slower and pricier
  per prediction, and the accuracy/cost/latency conclusion holds. The 8B choice
  is disclosed rather than hidden.
- Speed: the baseline classifies instantly; the LLM takes ~0.4s per example.

## Layout

```
src/
  data.py       load the public symptom-to-diagnosis dataset
  baseline.py   TF-IDF + logistic-regression classifier
  llm.py        zero-shot and few-shot classification via a local Llama
  compare.py    side-by-side metrics + chart
tests/          unit tests (pure, no network)
reports/        comparison chart, model card
```

## Running it

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Linux/macOS: .venv/bin/pip
python -m src.baseline    # trains + evaluates the TF-IDF baseline
```

For the LLM part, install [Ollama](https://ollama.com) and pull the model, then:

```
ollama pull llama3.1:8b
python -m src.llm         # zero-shot + few-shot classification
python -m src.compare     # writes the comparison table and chart
pytest -q
```

## Data

[gretelai/symptom_to_diagnosis](https://huggingface.co/datasets/gretelai/symptom_to_diagnosis)
— 1,065 free-text patient descriptions labelled with one of 22 diagnoses,
downloaded automatically via `datasets`. Public data; a demonstration, not a
clinical tool.
