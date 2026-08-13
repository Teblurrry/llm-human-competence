"""
Pilot analysis: embedding similarity vs. surface separability.

Input : data/pairs.csv with columns [question_id, human_answer, llm_answer]
Output: figures/disagreement_zone.png, figures/coefficients.png, results/summary.json

Run:  python src/analyse.py --pairs data/pairs.csv --permutations 500
"""

import argparse, json, os, warnings
warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

from features import extract_frame, FEATURE_COLS

SEED = 20260813


def build_long(pairs):
    """One row per answer, keeping question_id as the grouping key.

    The grouping key is the whole reason this function exists: the human and LLM
    answers to the same question are a matched pair and must never be split across
    a train/test boundary, or the classifier can learn topic cues instead of style.
    """
    rows = []
    for _, p in pairs.iterrows():
        rows.append({"question_id": p.question_id, "label": 0, "text": p.human_answer})
        rows.append({"question_id": p.question_id, "label": 1, "text": p.llm_answer})
    return pd.DataFrame(rows)


def embed(texts):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return model.encode(list(texts), normalize_embeddings=True, show_progress_bar=True)


def fit_cv(X, y, groups, n_splits=5, seed=SEED):
    """Cross-validated probabilities using question-grouped folds.

    Logistic regression, not a boosted model: with ~100 samples the point is to read
    signed coefficients, not to maximise accuracy.
    """
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    clf = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=5000, C=1.0),
    )
    prob = cross_val_predict(clf, X, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
    return prob, clf


def permutation_p(X, y, groups, observed, n_perm, seed=SEED):
    """Shuffle labels WITHIN each matched pair, preserving the pairing structure."""
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        yp = y.copy()
        for q in np.unique(groups):
            m = groups == q
            yp[m] = rng.permutation(yp[m])
        try:
            p, _ = fit_cv(X, yp, groups)
            null.append(roc_auc_score(yp, p))
        except ValueError:
            continue
    null = np.array(null)
    return float((np.sum(null >= observed) + 1) / (len(null) + 1)), null


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/pairs.csv")
    ap.add_argument("--permutations", type=int, default=500)
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()

    os.makedirs(f"{args.outdir}/figures", exist_ok=True)
    os.makedirs(f"{args.outdir}/results", exist_ok=True)

    pairs = pd.read_csv(args.pairs)
    long = build_long(pairs)
    print(f"{len(pairs)} pairs / {len(long)} answers")

    # ---- surface features -------------------------------------------------
    feats = extract_frame(long.text)
    long = pd.concat([long.reset_index(drop=True), feats], axis=1)

    # Keep only features that actually have values. Without spaCy installed the
    # NER-based columns are all NaN; dropping them here keeps the coefficient
    # vector aligned with the column names instead of silently misreporting them.
    active = [c for c in FEATURE_COLS if long[c].notna().any()]
    dropped = sorted(set(FEATURE_COLS) - set(active))
    if dropped:
        print(f"note: no values for {dropped} (install spaCy + en_core_web_sm "
              f"to enable specificity features)")

    X = long[active].values
    y = long.label.values
    g = long.question_id.values

    # ---- separability -----------------------------------------------------
    prob, clf = fit_cv(X, y, g)
    auc = roc_auc_score(y, prob)
    print(f"AUC (surface features): {auc:.3f}")

    # length-only control: if length alone explains it, the features add nothing
    len_auc = roc_auc_score(y, cross_val_predict(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        long[["n_tokens"]].values, y,
        cv=StratifiedGroupKFold(5, shuffle=True, random_state=SEED),
        groups=g, method="predict_proba")[:, 1])
    print(f"AUC (length only):      {len_auc:.3f}")

    p_val, null = permutation_p(X, y, g, auc, args.permutations)
    print(f"Permutation p:          {p_val:.4f}  (n={len(null)})")

    # ---- coefficients -----------------------------------------------------
    clf.fit(X, y)
    coefs = pd.Series(clf[-1].coef_[0], index=active).sort_values()

    plt.figure(figsize=(7, 5))
    colors = ["#2E5E8E" if v < 0 else "#B4472A" for v in coefs.values]
    plt.barh(coefs.index, coefs.values, color=colors)
    plt.axvline(0, color="#333", lw=.8)
    plt.xlabel("← human            standardised coefficient            LLM →")
    plt.title("Which surface features separate the classes")
    plt.tight_layout()
    plt.savefig(f"{args.outdir}/figures/coefficients.png", dpi=160)
    plt.close()

    # ---- embeddings + disagreement zone -----------------------------------
    emb = embed(long.text)
    h = emb[long.label.values == 0]
    l = emb[long.label.values == 1]
    qids = long.loc[long.label == 0, "question_id"].values
    cos = np.sum(h * l, axis=1)

    conf = pd.DataFrame({"question_id": g, "label": y, "prob": prob})
    conf["sep"] = np.where(conf.label == 1, conf.prob, 1 - conf.prob)
    sep = conf.groupby("question_id").sep.mean()

    sep_df = sep.rename("separability").reset_index()
    pair_df = pd.DataFrame({"question_id": qids, "cosine": cos}).merge(
        sep_df, on="question_id")

    cos_hi = pair_df.cosine.quantile(.60)
    sep_hi = pair_df.separability.quantile(.60)
    zone = pair_df[(pair_df.cosine >= cos_hi) & (pair_df.separability >= sep_hi)]

    plt.figure(figsize=(6.5, 5.5))
    plt.scatter(pair_df.cosine, pair_df.separability, s=42, alpha=.75,
                c="#8899AA", edgecolor="white", linewidth=.8)
    plt.scatter(zone.cosine, zone.separability, s=52, c="#B4472A",
                edgecolor="whitecd", linewidth=.8, label="disagreement zone")
    plt.axvline(cos_hi, ls="--", lw=.8, c="#999")
    plt.axhline(sep_hi, ls="--", lw=.8, c="#999")
    plt.xlabel("embedding cosine similarity (human vs LLM answer)")
    plt.ylabel("surface-feature separability")
    plt.title("Semantically alike, stylistically distinct")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(f"{args.outdir}/figures/disagreement_zone.png", dpi=160)
    plt.close()

    zone.sort_values("separability", ascending=False).to_csv(
        f"{args.outdir}/results/disagreement_pairs.csv", index=False)

    summary = {
        "n_pairs": int(len(pairs)),
        "auc_surface_features": round(float(auc), 4),
        "auc_length_only": round(float(len_auc), 4),
        "permutation_p": round(p_val, 4),
        "n_permutations": int(len(null)),
        "cosine_mean": round(float(pair_df.cosine.mean()), 4),
        "cosine_sd": round(float(pair_df.cosine.std()), 4),
        "n_disagreement_zone": int(len(zone)),
        "top_llm_features": coefs.tail(4).round(3).to_dict(),
        "top_human_features": coefs.head(4).round(3).to_dict(),
        "seed": SEED,
    }
    with open(f"{args.outdir}/results/summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    print(json.dumps(summary, indent=2))
    print("\nNow read 5 rows of results/disagreement_pairs.csv by hand and write "
          "up what actually differs. That paragraph is the part most applicants "
          "cannot produce.")


if __name__ == "__main__":
    main()
