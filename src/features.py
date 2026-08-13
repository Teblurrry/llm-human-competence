"""
Surface linguistic features.

Design note: these features deliberately capture what sentence embeddings discard.
Embeddings are trained to represent meaning while abstracting away from surface form;
this module measures surface form directly. The pilot's question lives in the gap
between the two views.

spaCy is used for sentence segmentation, POS tagging and NER (tasks that need a parser).
Lexicon features use regex (pattern matching does not need a parser). If spaCy is not
installed the module falls back to regex sentence splitting so the pipeline still runs,
but NER-based features are then reported as NaN rather than silently zeroed.
"""

import re
import numpy as np
import pandas as pd

try:
    import spacy
    _NLP = spacy.load("en_core_web_sm")
    _HAS_SPACY = True
except Exception:
    _NLP = None
    _HAS_SPACY = False

# --- lexicons -------------------------------------------------------------
# Kept small, transparent and editable. A short hand-built lexicon you can defend
# beats a large opaque one you cannot.

HEDGES = [
    "might", "may", "could", "possibly", "perhaps", "generally", "typically",
    "usually", "often", "sometimes", "in most cases", "tends to", "it depends",
    "arguably", "roughly", "approximately", "to some extent", "in general",
]

EXPERIENCE = [
    r"\bi(?:'ve| have) (?:seen|worked|found|used|dealt|had)\b",
    r"\bwe (?:had|used|ran|built|shipped|tried|hit)\b",
    r"\bin my experience\b",
    r"\bat my (?:job|company|previous)\b",
    r"\blast (?:year|month|week)\b",
    r"\bi once\b",
    r"\bworked on a project\b",
]

DISCOURSE = [
    "however", "moreover", "furthermore", "additionally", "consequently",
    "therefore", "nevertheless", "in addition", "on the other hand", "overall",
]


def _sentences(text):
    if _HAS_SPACY:
        return [s.text.strip() for s in _NLP(text).sents if s.text.strip()]
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _count_patterns(text_lower, patterns, regex=False):
    if regex:
        return sum(len(re.findall(p, text_lower)) for p in patterns)
    return sum(text_lower.count(p) for p in patterns)


def extract(text):
    """Return a dict of surface features for one answer, normalised per 100 tokens
    or per sentence so that length does not dominate."""
    text = (text or "").strip()
    lower = text.lower()
    tokens = re.findall(r"\b\w[\w'-]*\b", lower)
    n_tok = max(len(tokens), 1)
    sents = _sentences(text)
    n_sent = max(len(sents), 1)
    sent_lens = [len(re.findall(r"\b\w+\b", s)) for s in sents] or [0]

    f = {
        # -- punctuation / list structure -----------------------------------
        # Anchor feature: the COMIG paper's own example dialogue shows a judge
        # identifying the LLM by its list-like comma usage.
        "commas_per_sent": text.count(",") / n_sent,
        "colons_per_sent": text.count(":") / n_sent,
        "semicolons_per_100": 100 * text.count(";") / n_tok,
        "bullet_lines": len(re.findall(r"(?m)^\s*(?:[-*\u2022]|\d+\.)\s+", text)),

        # -- uncertainty ----------------------------------------------------
        "hedges_per_100": 100 * _count_patterns(lower, HEDGES) / n_tok,

        # -- concrete lived experience --------------------------------------
        # Operationalises the hypothesis that LLMs are weakest on consequential
        # and organisational experience.
        "experience_per_100": 100 * _count_patterns(lower, EXPERIENCE, regex=True) / n_tok,
        "first_person_per_100": 100 * len(re.findall(r"\b(?:i|we|my|our)\b", lower)) / n_tok,

        # -- rhythm ---------------------------------------------------------
        # Variance matters more than the mean: generated text tends to be uniform.
        "sent_len_mean": float(np.mean(sent_lens)),
        "sent_len_std": float(np.std(sent_lens)),

        # -- lexical --------------------------------------------------------
        "type_token_ratio": len(set(tokens)) / n_tok,
        "discourse_per_100": 100 * _count_patterns(lower, DISCOURSE) / n_tok,

        # -- housekeeping (used as a control, not as a feature) -------------
        "n_tokens": len(tokens),
    }

    # -- specificity: needs a parser ---------------------------------------
    if _HAS_SPACY:
        doc = _NLP(text)
        f["ents_per_100"] = 100 * len(doc.ents) / n_tok
        f["propn_per_100"] = 100 * sum(t.pos_ == "PROPN" for t in doc) / n_tok
        f["num_per_100"] = 100 * sum(t.like_num for t in doc) / n_tok
    else:
        f["ents_per_100"] = np.nan
        f["propn_per_100"] = np.nan
        f["num_per_100"] = 100 * len(re.findall(r"\b\d+\b", lower)) / n_tok

    return f


FEATURE_COLS = [
    "commas_per_sent", "colons_per_sent", "semicolons_per_100", "bullet_lines",
    "hedges_per_100", "experience_per_100", "first_person_per_100",
    "sent_len_mean", "sent_len_std", "type_token_ratio", "discourse_per_100",
    "ents_per_100", "propn_per_100", "num_per_100",
]


def extract_frame(texts):
    return pd.DataFrame([extract(t) for t in texts])


if __name__ == "__main__":
    demo = [
        "I've seen this fail in production twice. We had a Redis cluster that, under "
        "load, would silently drop writes. It depends on your consistency needs.",
        "There are several considerations. First, evaluate your consistency "
        "requirements. Second, assess your latency budget. Third, consider operational "
        "complexity. Additionally, you might want to review your monitoring strategy.",
    ]
    print(extract_frame(demo).T.round(3))
    print("\nspaCy available:", _HAS_SPACY)
