"""Environment check. Run BEFORE collecting real data:  python3 src/smoke_test.py
The AUC it prints is meaningless (fake data). You are only checking nothing crashes."""
import os, sys, subprocess
import numpy as np, pandas as pd

HUMAN = ["I've seen this fail in production twice. We had a cluster that silently dropped writes under load, and it took a week to trace.",
         "In my experience it depends on team size. We tried this at my last job and rolled it back after a sprint.",
         "Last year we hit exactly this. My advice: don't reach for the framework until you've felt the pain it solves.",
         "We shipped the ugly version and it ran fine for three years. The debt we worried about never came due."]
LLM = ["There are several important considerations. First, assess your consistency requirements. Additionally, operational complexity should be factored in.",
       "This is a common architectural question. Generally, you might want to evaluate your needs. Moreover, observability is typically important.",
       "Several factors are relevant here. Teams typically evaluate trade-offs. Furthermore, comprehensive documentation helps ensure success.",
       "The answer depends on context. Consider scalability, team expertise, and overhead. Consequently, a phased approach is advisable."]

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(root); os.makedirs("data", exist_ok=True)

print("1/4 imports ...")
import sklearn, scipy, matplotlib
print(f"    pandas {pd.__version__} | numpy {np.__version__} | sklearn {sklearn.__version__}")
try:
    import spacy; spacy.load("en_core_web_sm"); print("    spaCy model OK")
except Exception as e:
    print(f"    spaCy model MISSING ({type(e).__name__}) -> python3 -m spacy download en_core_web_sm")

print("2/4 loading sentence-transformer (first run downloads ~90MB) ...")
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("all-MiniLM-L6-v2")
print(f"    embedding dim = {m.encode(['test'], normalize_embeddings=True).shape[1]}")

print("3/4 writing throwaway pairs ...")
rng = np.random.default_rng(0)
pd.DataFrame([{"question_id": i,
               "human_answer": " ".join(rng.choice(HUMAN, 2)),
               "llm_answer": " ".join(rng.choice(LLM, 2))} for i in range(30)]
             ).to_csv("data/pairs_smoke.csv", index=False)

print("4/4 running analyse.py end to end ...\n")
r = subprocess.run([sys.executable, "src/analyse.py", "--pairs", "data/pairs_smoke.csv",
                    "--permutations", "20"], capture_output=True, text=True)
print(r.stdout[-1500:])
if r.returncode != 0:
    print("FAILED:\n", r.stderr[-2000:]); sys.exit(1)

missing = [f for f in ["figures/disagreement_zone.png", "figures/coefficients.png",
                       "results/summary.json", "results/disagreement_pairs.csv"]
           if not os.path.exists(f)]
if missing:
    print("missing outputs:", missing); sys.exit(1)

os.remove("data/pairs_smoke.csv")
print("\n" + "="*60 + "\nENVIRONMENT OK — all four output files produced.\n" + "="*60)
