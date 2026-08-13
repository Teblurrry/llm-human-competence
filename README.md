# Where embedding similarity and human-discriminable style diverge

A small pilot comparing paired human and LLM answers to software-engineering questions
on two independent views of the same text: semantic similarity via sentence embeddings,
and surface linguistic features.

**This is an exploratory pilot with N = `[fill in]` pairs, not a validated finding.**

---

## The question

Sentence embeddings are trained to capture semantic content while discarding surface
form. Human judges deciding whether a response came from a person or a model appear, at
least sometimes, to decide on surface form — the example dialogue in the COMIG paper
shows a judge identifying the LLM by its list-like punctuation.

If both are true, there should exist answer pairs that are near-identical in embedding
space but reliably separable by surface features. This pilot asks whether such pairs
exist and what characterises them.

The question was written before the data was collected.

## Motivation

Identification accuracy alone conflates two different things: recognising a machine, and
recognising incompetence. A judge who correctly identifies the LLM because of its
punctuation has not detected a gap in professional competence. Separating the two
requires looking at *why* a distinction is available, not only *whether* it is.

This pilot builds the smallest version of the machinery needed to study that separation.

## Data

- **Human answers:** accepted answers from Software Engineering Stack Exchange, score
  ≥ 10, 800–3000 characters, posted before June 2021. Query in
  [`data/stackexchange_query.sql`](data/stackexchange_query.sql).
- **LLM answers:** one response per question from `[model name]`, generated with the
  neutral prompt recorded in `[file]`. `max_tokens` calibrated to match the human length
  distribution.
- Raw Stack Exchange text is **not** committed. Content is CC BY-SA; the query and post
  IDs are included so the corpus can be reconstructed.

## Methods

**Semantic view.** `all-MiniLM-L6-v2` sentence embeddings, L2-normalised, compared by
cosine similarity. Sentence-transformer models are fine-tuned on sentence-pair
objectives, unlike raw BERT `[CLS]` vectors; cosine rather than Euclidean distance
because embedding magnitude carries length and frequency artifacts while direction
carries the semantics.

**Surface view.** Hand-built features capturing what embeddings discard: punctuation and
list structure, hedging density, concrete-experience markers, sentence-length variance,
type-token ratio, discourse markers, and specificity (named entities, numerals, proper
nouns). Hand-built rather than TF-IDF because the objective is to identify *which
stylistic properties* separate the classes, not to maximise accuracy.

**Separability.** Logistic regression on standardised features, evaluated with
`StratifiedGroupKFold` grouped on question ID so that matched human/LLM pairs never
straddle a train/test boundary. Significance assessed by permuting labels *within* pairs
and rerunning the full cross-validation, preserving the pairing structure under the null.
Length included as a separate control model.

## Results

| | |
|---|---|
| Pairs | `[N]` |
| AUC, surface features | `[x.xxx]` |
| AUC, length only | `[x.xxx]` |
| Permutation p | `[x.xxxx]` |
| Mean cosine similarity | `[x.xxx]` |
| Pairs in disagreement zone | `[n]` |

![disagreement zone](figures/disagreement_zone.png)
![coefficients](figures/coefficients.png)

**Qualitative observations.** `[Read five disagreement-zone pairs by hand and describe
what actually differs. This paragraph is the most valuable part of the repository —
write it properly.]`

## Limitations

- Small N; effect sizes are unstable at this scale.
- Answer score is a crude proxy for professional competence.
- **Training-data contamination:** Stack Exchange is in the training corpus of every
  major model. Restricting to pre-2021 posts mitigates but does not eliminate this. It
  is the most serious threat to validity here.
- Stack Exchange answers are written for a public audience over an unbounded time
  horizon — quite unlike a live COMIG dialogue.
- One LLM condition; no prompt calibration or retrieval augmentation.
- Judgements are simulated by a classifier, not made by practitioners. The pilot tests
  whether a *signal* exists, not whether humans use it.

## What this would become

With real practitioners as judges: three LLM conditions (baseline, calibrated prompt,
RAG over a domain corpus), confidence–accuracy calibration as a measured outcome rather
than classifier confidence as a stand-in, judges' free-text justifications coded by two
coders with agreement reported, and a pre-registered analysis plan.

## Running it

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python src/analyse.py --pairs data/pairs.csv --permutations 500
```

`data/pairs.csv` needs columns: `question_id`, `human_answer`, `llm_answer`.

## Licence

MIT for the code. Stack Exchange content is CC BY-SA 4.0 and is not redistributed here.
