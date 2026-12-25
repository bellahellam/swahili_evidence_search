"""Miniature end-to-end run on synthetic data with small local models. Pass --llm to include the LLM path."""
import csv, gzip, hashlib, io, json, os, random, sys, tempfile, contextlib
from pathlib import Path
import numpy as np
import screen
from evaluate import recall_at
T = Path(tempfile.mkdtemp()); os.chdir(T); rnd = random.Random(0); Path("g").mkdir()
W = "climate school depression energy teacher cancer farming reading traffic sleep eel cortisol wound frailty".split(); soc = [f"S{i}" for i in range(6)]; oth = [f"H{i}" for i in range(8)]; topic = dict(zip(soc + oth, W))
with gzip.open("d.csv.gz", "wt", newline="") as f:
    w = csv.writer(f); w.writerow("review openalex_id title abstract label_included".split())
    for k in soc + oth:
        o = [x for x in W if x != topic[k]]
        for i in range(40):
            y = i % 4 == 0; w.writerow([k, f"{k}-{i}", f"Paper {k} {i}", f"we study {topic[k] if y else rnd.choice(o)} using data", int(y)])
    w.writerow(["H0", "S0-0", "different title", "shared id", 0]); w.writerow(["H1", "zz", "paper s0  1!", "shared title", 0])
with open("q.csv", "w", newline="") as f: csv.writer(f).writerows([["review"], *[[k] for k in soc]])
json.dump({k: dict(main=i < 5, en=f"What is known about {topic[k]}?", sw=f"Je {topic[k]}?", sw_raw="", sw_to_en=f"About {topic[k]}?") for i, k in enumerate(soc)}, open("g/queries_used.json", "w"))
json.dump(dict(queries_sha256=hashlib.sha256(open("q.csv", "rb").read()).hexdigest()), open("g/run.json", "w"))
with open("tq.csv", "w", newline="") as f: csv.writer(f).writerows([["review", "en"], *[[k, f"What is known about {topic[k]}?"] for k in oth]])
np.savez("g/scores.npz", **{f"afrie5|{k}|{c}": np.random.default_rng(1).random(40) for k in soc for c in screen.LANGS})
cfg = dict(screen.CFG, model="sentence-transformers/all-MiniLM-L6-v2", rev=None, epochs=6, lr=3e-4, groups_per_batch=4, max_length=64, k=2, llm="HuggingFaceTB/SmolLM2-1.7B-Instruct", llm_rev=None, llm_excluded=12)
A = dict(data="d.csv.gz", queries="q.csv", train_queries="tq.csv", gap_dir="g", out="o"); tr = lambda x: [f"sw {t}" for t in x]
calls = []; real = screen.train
def spy(rows, q, c):
    calls.append(rows)
    if len(calls) == 2: raise KeyboardInterrupt
    return real(rows, q, c)
screen.train = spy
try: screen.main(**A, cfg=cfg, translator=tr); raise AssertionError
except KeyboardInterrupt: pass
b = io.StringIO()
with contextlib.redirect_stdout(b): screen.main(**A, cfg=cfg, translator=lambda x: 1 / 0)
out = b.getvalue(); print(out); assert "fold 0 already done" in out and len(calls) == 3; print("pass: resumes after interruption without redoing work")
for rows, f in ((calls[0], 0), (calls[2], 1)):
    test = set(soc) - {r["review"] for r in rows}; assert test and all(not (r["review"] == "H0" and r["openalex_id"] == "S0-0") and r["openalex_id"] != "zz" for r in rows) == ("S0" in test)
print("pass: test reviews and shared papers never reach training")
R = {(r["system"], r["review"], r["condition"]): float(r["r20"]) for r in csv.DictReader(open("o/per_review.csv")) if r["set"] == "full"}
m = lambda s: np.mean([R[s, k, "sw"] for k in soc]); print(f"zero {m('zero'):.2f} tuned {m('tuned'):.2f}"); assert m("tuned") > m("zero") + .2; print("pass: training helps on unseen topics")
y = np.array([1] * 5 + [0] * 45); s = np.random.default_rng(2).random(50); assert screen.weighted_recall(y, s, 1, .2) == recall_at(y, s, .2)
yy = np.random.default_rng(3).random(20000) < .03; ss = np.random.default_rng(4).normal(size=20000) + yy; rows = [dict(y=int(v)) for v in yy]; e = []
for i in range(40): idx, w = screen.sample(rows, dict(seed=i, llm_excluded=400), "k"); e.append(screen.weighted_recall(yy[idx], ss[idx], w, .2))
print(f"full recall {recall_at(yy, ss, .2):.3f}, sampled estimate {np.mean(e):.3f} (sd {np.std(e):.3f})"); assert abs(np.mean(e) - recall_at(yy, ss, .2)) < .01; print("pass: sampled recall is unbiased")
open("q.csv", "a").write("x\n")
try: screen.main(**A, cfg=cfg); raise AssertionError
except SystemExit as x: assert "differs" in str(x); print("pass: refuses edited questions")
if "--llm" in sys.argv:
    json.dump(dict(queries_sha256=hashlib.sha256(open("q.csv", "rb").read()).hexdigest()), open("g/run.json", "w")); b = io.StringIO()
    with contextlib.redirect_stdout(b): screen.run_llm(**A, cfg=cfg, batch=4)
    out = b.getvalue(); print(out[:400], out[out.index("LLM COMPARISON"):]); L = {r["review"]: float(r["r20"]) for r in csv.DictReader(open("o/per_review.csv")) if r["system"] == "llm" and r["condition"] == "en"}
    assert len(L) == 5 and np.mean(list(L.values())) > .4; print("pass: LLM scoring finds relevant papers", L)
