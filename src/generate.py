
import argparse, json, os, sys, time
import pandas as pd, requests

PROMPT = ("You are answering a question on a software engineering forum.\n\n"
          "Question: {title}\n\n{body}\n\n"
          "Write an answer of approximately {words} words.")

def call_gemini(prompt, model, key, max_tokens):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    r = requests.post(url, headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                      json={"contents": [{"parts": [{"text": prompt}]}],
                            "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 1.0,
                                      "thinkingConfig": {"thinkingBudget": 0}}},
                      timeout=120)

    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
    d = r.json()
    try:
        return d["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError):
        raise RuntimeError(f"unexpected response: {json.dumps(d)[:400]}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-2.5-flash")
    ap.add_argument("--sleep", type=float, default=4.5)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key: sys.exit("set GEMINI_API_KEY first:  export GEMINI_API_KEY=your_key")
    if not os.path.exists("data/questions.csv"): sys.exit("run src/prepare.py first")

    q = pd.read_csv("data/questions.csv")
    if a.limit: q = q.head(a.limit)
    with open("data/prompt_used.txt", "w") as fh:
        fh.write(f"model: {a.model}\ntemperature: 1.0\n\n{PROMPT}\n")

    done = {}
    if os.path.exists("data/pairs.csv"):
        prev = pd.read_csv("data/pairs.csv")
        done = dict(zip(prev.question_id, prev.llm_answer))
        print(f"resuming - {len(done)} already generated")

    rows, failures = [], 0
    for i, row in enumerate(q.itertuples(), 1):
        if row.question_id in done:
            rows.append({"question_id": row.question_id, "human_answer": row.human_answer,
                         "llm_answer": done[row.question_id]}); continue
        prompt = PROMPT.format(title=row.question_title, body=str(row.question_body)[:1500],
                               words=int(row.human_words))
        try:
            ans = call_gemini(prompt, a.model, key, int(row.human_words * 8))
        except Exception as e:
            failures += 1
            print(f"  [{i}/{len(q)}] FAILED qid={row.question_id}: {e}")
            if failures >= 5 and not rows: sys.exit("\nfailing consistently - check model name and key.")
            time.sleep(a.sleep * 2); continue
        rows.append({"question_id": row.question_id, "human_answer": row.human_answer,
                     "llm_answer": ans})
        print(f"  [{i}/{len(q)}] qid={row.question_id}  human {row.human_words}w / llm {len(ans.split())}w")
        pd.DataFrame(rows).to_csv("data/pairs.csv", index=False)
        time.sleep(a.sleep)

    if not rows: sys.exit("no answers generated - fix the model name and rerun")
    out = pd.DataFrame(rows); out.to_csv("data/pairs.csv", index=False)
    hw = out.human_answer.str.split().str.len(); lw = out.llm_answer.str.split().str.len()
    print(f"\nwrote data/pairs.csv - {len(out)} pairs ({failures} failures)")
    print(f"human words: median {hw.median():.0f}  |  llm words: median {lw.median():.0f}")
    ratio = lw.mean() / hw.mean() if hw.mean() else 0
    print(f"mean ratio llm/human: {ratio:.2f}")
    if not 0.75 <= ratio <= 1.35:
        print("\nWARNING: lengths poorly matched - your classifier may be learning length. "
              "Check the length-only control AUC and report this in limitations.")

if __name__ == "__main__":
    main()
