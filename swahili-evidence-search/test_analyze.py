"""Checks two_stage, then runs analyze.main on synthetic saved scores."""
import csv, gzip, hashlib, json, os, tempfile, zipfile
from pathlib import Path
import numpy as np
import analyze, screen
from analyze import two_stage
g = np.random.default_rng(0); y = (g.random(300) < .1).astype(int); a, b = g.normal(size=300) + y, g.normal(size=300) + 2 * y; W = screen.weighted_recall
for m in (.1, .2):
    assert W(y, two_stage(a, b, y, 7., 1.), 7., m) == W(y, b, 7., m); assert W(y, two_stage(a, b, y, 7., 0.), 7., m) == W(y, a, 7., m)
    assert abs(W(y, two_stage(a, b, y, 7., m), 7., m) - W(y, a, 7., m)) < 1e-12  # re-ordering inside the cut-off cannot change recall at the cut-off
s = two_stage([4, 3, 2, 1], [1, 2, 9, 9], [0, 0, 1, 0], 1., .5); assert list(np.argsort(-s)) == [1, 0, 2, 3]; print("pass: two-stage ordering")
os.chdir(tempfile.mkdtemp()); [Path(d).mkdir(parents=True) for d in ("g", "o/llm")]; ks = [f"S{i}" for i in range(6)]; Y = {k: [int(i % 10 == 0) for i in range(200)] for k in ks + ["H"]}
with gzip.open("d.gz", "wt", newline="") as f: csv.writer(f).writerows([["review", "openalex_id", "title", "abstract", "label_included"], *[[k, f"{k}{i}", "t", "a", v] for k in Y for i, v in enumerate(Y[k])]])
Path("q.csv").write_text("review\n"); Path("tq.csv").write_text("review,en\nH,h\n"); cfg = dict(k=2, seed=0, llm_excluded=50); json.dump(cfg, open("o/config.json", "w"))
json.dump({k: dict(main=k != "S5", en="e", sw="s", sw_to_en="t") for k in ks}, open("g/queries_used.json", "w")); json.dump(dict(queries_sha256=hashlib.sha256(Path("q.csv").read_bytes()).hexdigest()), open("g/run.json", "w"))
mk = lambda k, e: g.normal(size=200) + e * np.array(Y[k]); np.savez("g/scores.npz", **{f"afrie5|{k}|{c}": mk(k, .5) for k in ks for c in screen.LANGS})
for f in range(2): np.savez(f"o/fold{f}.npz", papers_per_second=500., loss=[1.], **{f"{k}|{c}": mk(k, 1.5) for k in ks[f::2] for c in screen.LANGS})
for k in ks[:5]: idx, _ = screen.sample([dict(y=v) for v in Y[k]], cfg, k); np.savez(f"o/llm/{k}.npz", idx=idx, papers_per_second=8., en=mk(k, 9.)[idx], sw=mk(k, 9.)[idx])
analyze.main("d.gz", "q.csv", "tq.csv", "g", "o"); assert "g/scores.npz" in zipfile.ZipFile("results.zip").namelist() and "o/llm/S0.npz" in zipfile.ZipFile("results.zip").namelist(); print("pass: full run and zip")
