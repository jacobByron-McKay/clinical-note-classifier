# Walkthrough — how this project works, in plain English

A guided tour so you understand every part and can explain it without notes. The
project asks a simple, practical question — *does a large language model beat a
plain trained model at sorting clinical text into categories?* — and answers it
with numbers.

## The one-paragraph version

We take a public set of ~1,000 short patient descriptions, each labelled with one
of 22 diagnoses. We train a classic, cheap text classifier on 853 of them, and we
also ask a locally-run Llama to classify the same test cases with no training
(and then with a few examples). Then we compare. The trained model wins easily
(95% vs 50–62%), which is the real lesson: pick the tool that fits the task.

## The shape of it

```
data.py      load the public dataset (text + diagnosis label)
baseline.py  train a TF-IDF + logistic-regression classifier
llm.py       classify with a local Llama, zero-shot and few-shot
compare.py   put the numbers side by side + draw the chart
```

## 1. The data — `src/data.py`

Loads the public `symptom_to_diagnosis` dataset and renames its two columns to
`text` (the patient's description) and `label` (one of 22 diagnoses). 853 rows
to learn from, 212 held back to test on. That's it — the data is already clean,
which is worth remembering when reading the scores (real clinical notes are far
messier, so these numbers are optimistic for everyone).

## 2. The baseline — `src/baseline.py`

**What it does.** The classic text-classification recipe: turn each description
into **TF-IDF** features, then train a **logistic-regression** classifier.

**TF-IDF in plain terms.** It scores each word (and word-pair) by how much it
distinguishes one description from others — common words like "the" score low,
distinctive ones like "wheezing" score high. Each description becomes a vector of
these scores, which the linear model learns to map to a diagnosis.

**Why this first.** It's fast, free, interpretable, and it's the yardstick the
LLM has to beat. It learns the exact 22-label taxonomy and the dataset's writing
style directly from the 853 examples — a structural advantage the LLM doesn't
have.

**Result:** 95% accuracy. The only real confusion is dengue vs typhoid — two
tropical fevers with overlapping symptoms.

> **If asked:** "What's your baseline?" → "TF-IDF into a linear model — the
> standard cheap, interpretable text classifier. It sets the bar the LLM has to
> clear."

## 3. The Llama — `src/llm.py`

**What it does.** Sends each test description to a **local Llama-3.1-8B** (running
on the GPU via Ollama) with the list of allowed diagnoses, and asks it to pick
one. Two modes:

- **Zero-shot** — just the label list and the description. No examples.
- **Few-shot** — the same, plus one worked example per class, so the model sees
  the label style.

**The point of the contrast.** The baseline *learned* from 853 labelled examples;
the LLM gets none (zero-shot) or 22 (few-shot). This is the honest way to ask
"can a general model, with little or no task-specific data, match a trained one?"

**Two practical details.**
- *Local and free.* Ollama runs the model on your own GPU — no API, no cost. The
  8B model is the size that fits an 8GB card; a bigger model would score higher
  but cost more per call, and wouldn't change the conclusion.
- *Reading the reply.* The model sometimes answers "Pneumonia." or "acid reflux";
  a small matching function maps its free-text reply back to the closest allowed
  label so the comparison is fair.

**Result:** zero-shot 50%, few-shot 62%. Few-shot helps a lot, but it's still far
below the trained baseline.

> **If asked:** "Did the LLM beat the baseline?" → "No — 62% few-shot vs 95%. With
> labelled data and a fixed taxonomy, a trained model wins on accuracy, cost and
> speed. That's the point of the project: knowing when the LLM is the wrong tool."

## 4. The comparison — `src/compare.py`

Loads both sets of predictions, computes accuracy and macro-F1 for each approach,
prints the table and draws the bar chart. **Macro-F1** just means the average
per-class score, so a model can't look good by only nailing the common classes —
it has to do well across all 22.

## The lesson (and the story to tell)

*"I built a clinical-text classifier and used it to test a real question: does an
LLM beat a trained model? On a task with labelled data and fixed categories, a
cheap TF-IDF model beat a local Llama decisively — 95% vs 62% few-shot — for a
fraction of the cost and latency. The value isn't the classifier; it's showing
the judgement to pick the right tool, and the ability to evaluate an LLM honestly
rather than assume the newest thing is best. LLMs earn their place on the
open-ended tasks — summarising or extracting from free text — where there's no
trained baseline to beat."*

That covers classic ML, hands-on local-LLM use, evaluation, and engineering
judgement — the things these roles screen for.

## Mini-glossary

- **TF-IDF:** scores words by how distinctive they are, turning text into numbers.
- **Logistic regression:** a simple, interpretable linear classifier.
- **Zero-shot / few-shot:** asking a model to do a task with no / a handful of
  examples in the prompt.
- **Ollama:** a tool that runs open LLMs (like Llama) locally on your own machine.
- **Macro-F1:** the average per-class F1 score — rewards doing well across all
  classes, not just the common ones.
