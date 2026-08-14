# Where embedding similarity and human-discriminable style diverge

A small pilot comparing paired human and LLM answers to software-engineering questions
on two independent views of the same text: semantic similarity via sentence embeddings,
and surface linguistic features.

**Exploratory pilot, N = 107 pairs. A signal, not a validated finding.**

---

## The question

Sentence embeddings are trained to capture semantic content while discarding surface
form. Human judges deciding whether a response came from a person or a model appear, at
least sometimes, to decide on surface form — the example dialogue in the COMIG paper
shows a judge identifying the LLM by its list-like punctuation.

If both are true, there should exist answer pairs that are close in embedding space but
reliably separable by surface features. This pilot asks whether such pairs exist and
what characterises them.

The question was written before the data was collected.

## Motivation

Identification accuracy alone conflates two different things: recognising a machine, and
recognising incompetence. A judge who correctly identifies the LLM because of its
punctuation has not detected a gap in professional competence. Separating the two
requires looking at *why* a distinction is available, not only *whether* it is.

This pilot builds the smallest version of the machinery needed to study that separation.

## Data

**Human answers.** Accepted answers from Software Engineering Stack Exchange, score ≥ 10,
800–3000 characters, posted before June 2021. Query in
[`data/stackexchange_query.sql`](data/stackexchange_query.sql).

Two-stage filtering: 120 answers retrieved, 109 retained after removing 7 that were more
than 30% code by character count and 4 shorter than 120 words. Fenced code blocks were
stripped from all retained answers, since they would dominate the punctuation and
sentence-length features. Retained answers ran 120–459 words, median 228.

**LLM answers.** One response per question from **Gemini 3.5 Flash** (temperature 1.0,
internal reasoning disabled), accessed 14 August 2026. The exact prompt template is
recorded in [`data/prompt_used.txt`](data/prompt_used.txt). The model was given a
per-question word target drawn from that question's human answer rather than being
truncated by a token limit, which would have cut answers mid-sentence and created
artifacts the surface features would have learned. Resulting mean length ratio
(LLM/human): **0.98**.

107 of 109 generated successfully; 2 failed on transient server errors and were dropped.

Raw Stack Exchange text is **not** committed. Content is CC BY-SA; the query and post IDs
are included so the corpus can be reconstructed.

## Methods

**Semantic view.** `all-MiniLM-L6-v2` sentence embeddings, L2-normalised, compared by
cosine similarity. Sentence-transformer models are fine-tuned on sentence-pair
objectives, unlike raw BERT `[CLS]` vectors; cosine rather than Euclidean distance
because embedding magnitude carries length and frequency artifacts while direction
carries the semantics.

**Surface view.** 14 hand-built features capturing what embeddings discard: punctuation
and list structure, hedging density, concrete-experience markers, sentence-length mean
and variance, type-token ratio, discourse markers, and specificity (named entities,
numerals, proper nouns). Hand-built rather than TF-IDF because the objective is to
identify *which stylistic properties* separate the classes, not to maximise accuracy.

**Separability.** Logistic regression on standardised features, evaluated with
`StratifiedGroupKFold` grouped on question ID so that matched human/LLM pairs never
straddle a train/test boundary. Significance assessed by permuting labels *within* pairs
and rerunning the full cross-validation, preserving the pairing structure under the null.
Length included as a separate control model.

## Results

| | |
|---|---|
| Pairs | 107 |
| AUC, surface features | **0.898** |
| AUC, length only | 0.510 |
| Permutation p | ≈ 0.002 (0/500 permutations exceeded the observed AUC) |
| Mean cosine similarity | 0.625 (SD 0.117) |
| Pairs in disagreement zone | 15 |

Surface style alone separates the classes at ROC-AUC 0.898, while a length-only control
performs at chance. The permutation p-value is at the floor attainable with 500
permutations; it should be read as "no shuffled run matched this," not as a precise
estimate.

![disagreement zone](figures/disagreement_zone.png)
![coefficients](figures/coefficients.png)

**Standardised coefficients** (positive → LLM, negative → human; fitted on the full
sample for interpretation, not for performance estimation):

| Feature | Coefficient |
|---|---|
| Bullet / numbered lines | +1.53 |
| Type-token ratio | +1.05 |
| Semicolons per 100 tokens | +0.73 |
| Commas per sentence | +0.68 |
| Hedges per 100 tokens | −0.33 |
| Colons per sentence | −0.51 |
| Sentence-length SD | −0.68 |
| Sentence-length mean | −1.02 |

Two observations stand out. **List structure is the strongest single predictor** — an
independent echo of the cue the judge cited in the COMIG paper's own example dialogue.
And **human answers hedge more, not less**: practitioners write "it depends," "usually,"
"in most cases," marking where their claims stop holding, while the model is more
declarative. Human answers also use longer and more variable sentences, consistent with
the model's preference for enumerated fragments.

**Qualitative observations.** `[TODO — open results/disagreement_pairs.csv, take the five
pairs with highest separability, find those question_ids in data/pairs.csv, and read both
answers side by side. Write 4–6 sentences on what actually differs: does the human answer
reference a specific incident, name a tool or version, admit a limit, or refuse part of
the question? Does the LLM cover more ground but commit to less? This paragraph is the
most valuable part of the repository.]`

## Limitations

- N = 107. Effect sizes are unstable at this scale and the coefficient ranking should be
  treated as indicative rather than settled.
- Answer score is a crude proxy for professional competence.
- **Training-data contamination:** Stack Exchange is in the training corpus of every
  major model. Restricting to pre-2021 posts mitigates but does not eliminate this. It is
  the most serious threat to validity here.
- Stack Exchange answers are written for a public audience over an unbounded time horizon
  — quite unlike a live COMIG dialogue.
- One LLM condition, one model. A different or larger model would likely be less
  separable; the 0.898 figure is specific to Gemini 3.5 Flash under this prompt.
- Type-token ratio remains partly length-sensitive even with matched lengths.
- **Judgements are simulated by a classifier, not made by practitioners.** The pilot
  tests whether a signal *exists*, not whether human judges use it. This is the gap
  between the pilot and the study it is a pilot for.

## What this would become

With real practitioners as judges: three LLM conditions (baseline, calibrated prompt, RAG
over a domain corpus), confidence–accuracy calibration as a measured outcome rather than
classifier confidence as a stand-in, judges' free-text justifications coded by two coders
with agreement reported, and a pre-registered analysis plan.

## Reproducing

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 1. run data/stackexchange_query.sql at data.stackexchange.com,
#    export CSV to data/human_answers.csv
python src/prepare.py                       # -> data/questions.csv

# 2. generate matched LLM answers
export GEMINI_API_KEY=...
python src/generate.py --model gemini-3.5-flash --sleep 8   # -> data/pairs.csv

# 3. analyse
python src/analyse.py --pairs data/pairs.csv --permutations 500
```

`src/smoke_test.py` validates the environment on synthetic data before you spend API
calls. Random seed 20260813 throughout.

## Licence

MIT for the code. Stack Exchange content is CC BY-SA 4.0 and is not redistributed here.
