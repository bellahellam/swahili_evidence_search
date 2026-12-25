import csv, gzip, os, tempfile
from pathlib import Path
import numpy as np, gap
from splits import folds, train_rows
T = Path(tempfile.mkdtemp()); os.chdir(T); rng = np.random.default_rng(0)
topics = {"A": "climate change and farming", "B": "teacher training in schools", "C": "psychotherapy for depression"}
with gzip.open("d.csv.gz", "wt", newline="") as f:
    w = csv.writer(f); w.writerow("review openalex_id title abstract label_included".split())
    for k, t in topics.items():
        for i in range(60): w.writerow([k, f"{k}{i}", t if i % 6 == 0 else "steel bridges", f"a study of {t if i % 6 == 0 else 'concrete and steel ' + str(i)}", int(i % 6 == 0)])
def q(checked):
    with open("q.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("review main_test en sw_draft sw_checked notes".split())
        for k, t in topics.items(): w.writerow([k, "yes" if k != "C" else "no", t, "zzz", checked, ""])
q("")
try: gap.main("q.csv", "d.csv.gz"); raise AssertionError
except SystemExit as e: assert "sw_checked is empty for 3" in str(e); print("pass: refuses unfinished questions")
q("qqq"); M = {"minilm": dict(id="sentence-transformers/all-MiniLM-L6-v2", rev=None, pool="mean", q="", d="")}
gap.main("q.csv", "d.csv.gz", "o", models=M, translator=lambda x: list(topics.values()))
R = {(r["system"], r["review"], r["condition"]): float(r["r20"]) for r in csv.DictReader(open("o/per_review.csv"))}
assert len(R) == 24 and all(R[s, k, c] == 1 for s in ("bm25", "minilm") for k in topics for c in ("en", "sw_to_en")); print("pass: finds planted papers in English")
assert np.mean([R["bm25", k, "sw"] for k in topics]) < .6; print("pass: nonsense Swahili does not")
e = gap.Encoder(M["minilm"], batch=2); x = ["short", "a much longer sentence about schools and teachers", "mid length one"]
assert np.allclose(e(x, "d"), np.stack([e([a], "d")[0] for a in x]), atol=1e-4); print("pass: batching keeps order and values")
rows = [dict(review=k, openalex_id=i, title=t) for k, i, t in (("A", "1", "X"), ("B", "1", "other"), ("B", "2", "x!"), ("B", "3", "fine"), ("B", "4", ""))]
assert [r["openalex_id"] for r in train_rows(rows, {"A": 0, "B": 1}, 0)] == ["3", "4"]; print("pass: shared papers leave training")
f = folds(range(114), range(20)); assert [sum(f[i] == j for i in range(20)) for j in range(5)] == [4] * 5 and len(f) == 114; print("pass: folds balanced")
