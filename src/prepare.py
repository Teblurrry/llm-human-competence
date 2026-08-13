"""Step 1b: clean the Stack Exchange export.  python3 src/prepare.py
Reads  data/human_answers.csv  ->  writes data/questions.csv"""
import html, os, re, sys
from html.parser import HTMLParser
import pandas as pd

MIN_WORDS, MAX_WORDS, MAX_CODE_FRACTION = 120, 500, 0.30

class Stripper(HTMLParser):
    """Post HTML -> plain text, discarding fenced code blocks."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.code_chars, self._in_pre = [], 0, 0
    def handle_starttag(self, tag, attrs):
        if tag == "pre": self._in_pre += 1
        elif tag in ("p","br","li","div","blockquote"): self.parts.append("\n")
    def handle_endtag(self, tag):
        if tag == "pre":
            self._in_pre = max(0, self._in_pre - 1); self.parts.append("\n")
        elif tag in ("p","li","div","blockquote"): self.parts.append("\n")
    def handle_data(self, data):
        if self._in_pre: self.code_chars += len(data)
        else: self.parts.append(data)
    def text(self):
        t = html.unescape("".join(self.parts))
        t = re.sub(r"[ \t]+", " ", t)
        return re.sub(r"\n\s*\n+", "\n\n", t).strip()

def clean(body):
    s = Stripper()
    try:
        s.feed(body or ""); s.close()
    except Exception:
        return "", 1.0
    text = s.text(); total = len(text) + s.code_chars
    return text, (s.code_chars / total if total else 1.0)

def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    src = "data/human_answers.csv"
    if not os.path.exists(src):
        sys.exit(f"missing {src} - download the CSV from data.stackexchange.com first")
    df = pd.read_csv(src); print(f"loaded {len(df)} rows")

    records, reasons = [], {"code_heavy":0,"too_short":0,"too_long":0,"empty":0}
    for _, r in df.iterrows():
        answer, code_frac = clean(r.get("answer_body",""))
        title = html.unescape(str(r.get("question_title","")).strip())
        question, _ = clean(r.get("question_body",""))
        if not answer or not title: reasons["empty"] += 1; continue
        if code_frac > MAX_CODE_FRACTION: reasons["code_heavy"] += 1; continue
        n = len(answer.split())
        if n < MIN_WORDS: reasons["too_short"] += 1; continue
        if n > MAX_WORDS: reasons["too_long"] += 1; continue
        records.append({"question_id": r["question_id"], "question_title": title,
                        "question_body": question[:2000], "human_answer": answer,
                        "human_words": n, "answer_score": r.get("answer_score","")})

    out = pd.DataFrame(records)
    if out.empty:
        sys.exit(f"nothing survived filtering: {reasons}\n"
                 "loosen MIN_WORDS / MAX_CODE_FRACTION at the top of this file.")
    out.to_csv("data/questions.csv", index=False)
    print(f"kept {len(out)} / {len(df)}   dropped: {reasons}")
    print(f"human answer length (words): median {out.human_words.median():.0f}, "
          f"range {out.human_words.min()}-{out.human_words.max()}")
    print("\nwrote data/questions.csv\n\nSpot-check one before continuing:\n")
    print("-"*60); print(out.iloc[0].human_answer[:500]); print("-"*60)
    print("\nIf that looks like clean prose (no HTML tags, no code), you are good.")

if __name__ == "__main__":
    main()
