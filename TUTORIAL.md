# Pilot Tutorial: Where Embedding Similarity and Human-Discriminable Style Diverge

**What you are building.** A small, honest pilot that takes paired human and LLM answers
to the same software-engineering questions, measures (a) how semantically similar they
are and (b) how separable they are on surface linguistic features, and then looks at the
pairs where those two measures disagree.

**Why this and not something else.** This is the exact analytical move your motivation
letter proposes. Building it means you are no longer describing an approach you have
never run — you have run a small version of it and know where it breaks. That is the
difference between a proposal and a pilot, and it is what converts "computational
methods for text data" from absent to present on your CV.

**Time budget: one day.** Section 6 tells you what to cut if you fall behind.

**Two rules.** Everything you write must be defensible in an interview, and nothing may
be overstated. A clearly-labelled small pilot is a strength. A small pilot dressed up as
a finding is a liability.

---

## Step 0 — The scientific question, written down first

Write this in your README before you write any code:

> Sentence embeddings are trained to capture semantic content while discarding surface
> form. Human judges in COMIG appear, at least sometimes, to decide on surface form —
> the example dialogue in Segersven et al.'s paper shows a judge identifying the LLM by
> its list-like punctuation. If both are true, there should exist answer pairs that are
> near-identical in embedding space but reliably separable by surface features. This
> pilot asks whether such pairs exist and what characterises them.

**Why write it first.** With N around 100 you can find *something* if you go looking.
Committing to the question in advance is what separates a pilot from a fishing trip, and
"I wrote the hypothesis before I collected the data" is a good sentence to say out loud
in an interview.

---

## Step 1 — Get the human answers (2 hours)

Use the **Stack Exchange Data Explorer** at `data.stackexchange.com`. It runs SQL against
a live snapshot and exports CSV directly — no scraping, no API keys, no rate limits.

Run this against **Software Engineering Stack Exchange** (`softwareengineering`), which
is better suited than Stack Overflow because its questions are about judgement and
trade-offs rather than syntax:

```sql
SELECT TOP 120
    q.Id            AS question_id,
    q.Title         AS question_title,
    q.Body          AS question_body,
    a.Id            AS answer_id,
    a.Body          AS answer_body,
    a.Score         AS answer_score
FROM Posts q
JOIN Posts a ON a.ParentId = q.Id
WHERE q.PostTypeId = 1
  AND a.PostTypeId = 2
  AND a.Id = q.AcceptedAnswerId
  AND a.Score >= 10
  AND LEN(a.Body) BETWEEN 800 AND 3000
  AND q.CreationDate < '2021-06-01'
ORDER BY a.Score DESC;
```

**Why each constraint:**

- **Accepted answers with score ≥ 10.** You need answers a practitioner would call
  competent. Score is a crude proxy for that, but it is a defensible one and you can say
  so plainly.
- **Length 800–3000 characters.** Your surface features are length-sensitive. If human
  answers are systematically longer than LLM answers, your classifier learns "long =
  human" and tells you nothing. Bounding length at collection reduces that confound; you
  will control for it again at Step 3.
- **Created before June 2021.** This is the important one. Modern LLMs were trained on
  Stack Exchange. Older posts do not eliminate contamination, but restricting to
  pre-2021 content at least avoids the most recent material, and *naming the problem*
  matters more than solving it. Put this limitation in your README.
- **Software Engineering SE, not Stack Overflow.** Domain-matched to the study you
  propose in your letter. The continuity is the point.

Export as CSV to `data/human_answers.csv`. Strip the HTML — the bodies come as HTML, and
you want plain text.

**On licensing:** Stack Exchange content is CC BY-SA. Do not commit the raw answer text
to your repository. Commit the SQL query and the post IDs, and let the script fetch or
reload them. This costs you nothing and shows you thought about data provenance — which
is a live concern for a project running human-subjects studies under GDPR.

---

## Step 2 — Generate the LLM answers (1 hour)

For each question, generate one LLM answer using any API you have access to.

Two things matter here:

**Prompt neutrally.** Do not tell the model to sound human, and do not tell it to be
concise. Both bias the comparison in the direction you are trying to measure. Something
close to: *"You are answering a question on a software engineering forum. Answer the
question."* Save the exact prompt string in your repository.

**Match the length distribution.** Pass a `max_tokens` value calibrated so the LLM
answers land in roughly the same range as the human answers. Then verify, and report the
comparison. If the distributions still differ, you must control for length at Step 3
rather than pretend it does not matter.

**Why one LLM condition and not three.** Your letter proposes baseline / calibrated /
RAG. That is the doctoral study. For a one-day pilot, one condition is enough to test
whether the analytical machinery works, and claiming three conditions you ran carelessly
would be worse than claiming one you ran properly.

---

## Step 3 — Extract two independent views of the same text (3 hours)

This is the methodological core. You are deliberately building **two representations
that disagree by construction.**

### 3a. Semantic view: sentence embeddings

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")
emb = model.encode(texts, normalize_embeddings=True)
```

**Why sentence-transformers rather than raw BERT.** Vanilla BERT's `[CLS]` vector is not
trained for sentence-level similarity and performs badly at it. Sentence-BERT models are
fine-tuned on sentence-pair objectives so that cosine distance actually corresponds to
semantic relatedness. Using raw BERT here is a common and well-documented mistake.

**Why `all-MiniLM-L6-v2` specifically.** Six layers, 384 dimensions, runs on a CPU in
seconds, and benchmarks close to much larger models on semantic similarity tasks. For a
pilot, the ability to rerun the whole thing in under a minute is worth more than a
marginal quality gain. Say exactly this if asked why you did not use a larger model.

**Why cosine similarity rather than Euclidean distance.** Embedding magnitude carries
artifacts of length and token frequency; direction carries the semantic content. Cosine
normalises magnitude away. This is also why `normalize_embeddings=True` is set — once
normalised, cosine similarity is just a dot product.

**The known limitation, which you should state rather than hide:** these models were
trained on short sentences and degrade on long documents. Encode each answer both as a
whole and as a mean over its sentences, and report both. Where they disagree, that is
itself informative.

### 3b. Surface view: linguistic features

Extract features that embeddings are specifically designed to throw away:

| Feature | Why it is in the set |
|---|---|
| Commas per sentence; colon and bullet counts | Directly operationalises the "list-like punctuation" cue from the COMIG paper's own example dialogue. This is your anchor feature. |
| Hedging density (*might, could, generally, typically, in most cases*) | Calibrated uncertainty is a competence signal; LLM hedging is often uniform rather than contingent on actual difficulty. |
| Concrete-experience markers (*I've seen, we had, in my experience,* past-tense first person) | Your letter's hypothesis is that LLMs fail on *consequential* experience. This is that hypothesis made measurable. |
| Sentence length mean **and variance** | Variance matters more than mean. Human writing is rhythmically irregular; generated text tends toward uniformity. |
| Type-token ratio | Lexical diversity, normalised for length. |
| Named entities, numerals, proper nouns per 100 tokens | Specificity. Concrete references to tools, versions, and numbers are hard to fabricate convincingly. |
| Discourse markers (*however, moreover, furthermore, additionally*) | Generated text over-uses explicit connectives. |

**Why spaCy and not just regex.** Sentence segmentation, POS tagging and named entity
recognition need a parser; hedge and experience lexicons only need pattern matching. Use
each tool for what it is good at, and be able to say why.

**Why hand-built features rather than TF-IDF.** TF-IDF would probably classify better.
It would also tell you nothing, because the features would be topic words rather than
stylistic properties. You are not trying to maximise accuracy — you are trying to find
out *which stylistic properties* separate the classes. Interpretability is the objective
here, not performance. This is a real methodological choice and interviewers like it.

---

## Step 4 — Test separability, carefully (2 hours)

```python
from sklearn.model_selection import StratifiedGroupKFold
```

**Why logistic regression rather than XGBoost.** With around 100 samples and a dozen
features, a gradient-boosted model would overfit and its feature importances would be
unstable. Logistic regression on standardised features gives you signed coefficients you
can read directly: positive means "pushes toward LLM". You already know XGBoost — using
the simpler model *on purpose* and being able to explain why is a stronger signal than
using the fancier one.

**Why `StratifiedGroupKFold` grouped on question ID.** This is the mistake that would
invalidate the whole pilot. The human and LLM answers to question 47 are a matched pair.
If one lands in the training fold and the other in the test fold, the model can learn
topic-specific cues and your accuracy is inflated by leakage. Grouping by question forces
both members of a pair into the same fold. If an interviewer asks you one technical
question about this project, there is a good chance it is this one.

**Why a permutation test.** With N ≈ 100, an AUC of 0.70 might be real or might be noise.
Shuffle the human/LLM labels *within each pair*, rerun the whole cross-validation, repeat
200–1000 times, and see where your real AUC falls in that null distribution. Permuting
within pairs preserves the pairing structure, so the null is the right one. Report the
empirical p-value.

**Control for length.** Refit with answer length as the only predictor, then with your
features plus length. If length alone explains most of the separation, say so — a null
result honestly reported is a legitimate pilot outcome, and you already have practice
reporting one from your thesis.

---

## Step 5 — The actual point: the disagreement zone (1 hour)

For each pair, you now have two numbers: cosine similarity between the human and LLM
answer, and how confidently the surface-feature classifier separated them.

Plot one against the other. Four quadrants:

- **High similarity, high separability.** Semantically equivalent, stylistically
  distinct. *This is the zone your letter is about* — the automated measure says these
  answers are the same, and the surface signal says they are not. Read five of these
  by hand and describe what differs.
- **High similarity, low separability.** The genuinely hard cases for human judges.
- **Low similarity, high separability.** Different content and different style. Least
  interesting.
- **Low similarity, low separability.** Check these for data problems — a truncated
  answer, a failed generation.

**Why reading the extreme cases by hand matters.** Your qualitative training is a stated
strength and it is the half of this project that most CS applicants cannot do. A
paragraph of close reading of five disagreement-zone pairs is more distinctive than any
number you will produce. Put it in the README under "Qualitative observations."

---

## Step 6 — If you run out of time

Cut in this order, and cut *cleanly* rather than half-finishing:

1. Drop the permutation test; report cross-validated AUC with confidence intervals.
2. Drop the sentence-level embedding comparison; keep whole-document only.
3. Reduce to 60 pairs.
4. Drop the NER-based specificity features; keep punctuation, hedging, experience
   markers and sentence-length variance.

**Do not cut:** the grouped cross-validation, the length control, or the honest
limitations section. Those are what make it research rather than a demo.

---

## Step 7 — Publishing it (1 hour)

Repository name: `llm-human-competence-pilot`

README structure — and this is the part the panel will actually read:

1. **One-paragraph summary** of the question and what you found.
2. **Motivation**, linking it to COMIG explicitly.
3. **Data**: source, SQL query, selection criteria, and the contamination caveat.
4. **Methods**, with the reasoning above compressed to a few lines each.
5. **Results**: one figure, the AUC with its p-value, and the top coefficients.
6. **Limitations** — write this section generously. Small N. Score as a proxy for
   competence. Possible training-data contamination. Stack Exchange answers are written
   for an audience and time-scale unlike a COMIG dialogue. Single LLM condition.
7. **What this would become** in a doctoral project: the three-condition design, real
   practitioners as judges, confidence-calibration measures.

Add `requirements.txt` with pinned versions, an MIT licence, and a `figures/` directory.
Commit in several meaningful steps rather than one dump — commit history is read.

**How to describe it on your CV — precisely this, and no more:**

> **Independent Pilot — Human vs. LLM Response Discrimination in Software Engineering**
> (Aug 2026). Assembled N paired human/LLM answers to software-engineering questions;
> compared sentence-embedding similarity against surface linguistic features; tested
> separability using grouped cross-validation with a permutation test; identified pairs
> where semantic similarity is high but stylistic separability remains. Self-initiated
> pilot developed to test the analytical approach proposed in my motivation letter.

**How to describe it in the letter:** one clause, in the paragraph where you name your
gaps. Not a new section. The pilot's job is to make that paragraph credible, not to
become the centre of the application.

---

## The interview questions this project invites

Prepare answers now, while it is fresh:

1. *Why did you group your cross-validation folds by question?* — Leakage between matched
   pairs.
2. *Your embeddings and your features disagree on some pairs. Is that a finding or an
   artifact?* — With this N, it is a hypothesis worth testing properly, not a finding.
3. *Could an LLM detector have done this better?* — Almost certainly. It would not have
   told me which stylistic properties drive the difference, which was the question.
4. *What is the biggest threat to this pilot's validity?* — Training-data contamination.
   Stack Exchange is in the training corpus of every model you might have used.
5. *What would you do differently with a year?* — Real practitioners as judges, three LLM
   conditions, pre-registration, and confidence-calibration as an outcome rather than
   post-hoc classifier confidence as a stand-in.

Answer 4 honestly and without flinching. Knowing the weakest point of your own work and
saying it before anyone asks is the most reliable signal of a researcher there is — and
it is the same instinct that made you report a negative result in your thesis.
