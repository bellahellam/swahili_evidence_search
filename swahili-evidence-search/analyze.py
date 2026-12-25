"""Exploratory analysis of saved scores (no GPU). Chosen after seeing the main results; label everything here exploratory.

In molab:  import analyze; analyze.main()
"""
import json, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from evaluate import paired_bootstrap, recall_at
from screen import load, sample, weighted_recall

KEEP = (.3, .5)

def two_stage(first, second, y, w, keep):
    """Order by `first`, then re-order its top `keep` share of papers by `second`. Returns one score per paper."""
    size = np.where(np.asarray(y) == 1, 1., w); o = np.lexsort((np.random.default_rng(0).random(len(first)), -np.asarray(first, float)))
    top = np.zeros(len(o), bool); top[o] = np.cumsum(size[o]) <= np.ceil(keep * size.sum()) + 1e-9
    rank = lambda s: np.argsort(np.argsort(np.asarray(s, float), kind="stable"), kind="stable")
    return np.where(top, len(o) + rank(second), rank(first))

def main(data="synergy_data/all.csv.gz", queries="queries.csv", train_queries="train_queries.csv", gap_dir="gap_results", out="screen_results", zip_to="results.zip"):
    out, gap_dir = Path(out), Path(gap_dir); cfg = json.loads((out / "config.json").read_text()); Q, _, rows = load(data, queries, train_queries, gap_dir); by = defaultdict(list)
    for r in rows: by[r["review"]].append(r)
    A = np.load(gap_dir / "scores.npz"); T, speed = {}, []
    for f in range(cfg["k"]):
        z = np.load(out / f"fold{f}.npz"); speed.append(float(z["papers_per_second"])); T.update({a: z[a] for a in z.files if "|" in a})
    main_ = sorted(k for k in Q if Q[k]["main"]); show = lambda n, a, b: print("  %-50s %+.3f [%+.3f, %+.3f]" % (n, *paired_bootstrap(a, b)))
    print("EXPLORATORY. Recall at 20%, differences with 95% intervals\n\nFull data")
    for t, ks in ((f"main {len(main_)}", main_), (f"all {len(Q)}", sorted(Q))):
        ys = {k: [r["y"] for r in by[k]] for k in ks}
        show(f"{t}: tuned - afrie5, both translated", [recall_at(ys[k], T[f"{k}|sw_to_en"], .2) for k in ks], [recall_at(ys[k], A[f"afrie5|{k}|sw_to_en"], .2) for k in ks])
    R, v = defaultdict(list), []
    for k in main_:
        z = np.load(out / "llm" / f"{k}.npz"); idx, w = sample(by[k], cfg, k); assert (idx == z["idx"]).all(); y = [by[k][i]["y"] for i in idx]; v.append(float(z["papers_per_second"])); t = lambda c: T[f"{k}|{c}"][idx]
        S = {"llm en": z["en"], "llm sw": z["sw"], "tuned en": t("en"), "tuned sw": t("sw"), "tuned translated": t("sw_to_en")}
        for q in KEEP:
            p = f"{q:.0%}"; S[f"en: tuned, llm on top {p}"] = two_stage(t("en"), z["en"], y, w, q); S[f"sw: tuned, llm on top {p}"] = two_stage(t("sw"), z["sw"], y, w, q)
            S[f"sw: tuned translated, llm on top {p}"] = two_stage(t("sw_to_en"), z["sw"], y, w, q)
        for n, s in S.items():
            for m in (.1, .2): R[n, m].append(weighted_recall(y, s, w, m))
    print(f"\nLLM sample, {len(main_)} main reviews{'':11}top 10%  top 20%")
    for n in S: print(f"  {n:42}{np.mean(R[n, .1]):.3f}    {np.mean(R[n, .2]):.3f}")
    show("llm en - llm sw", R["llm en", .2], R["llm sw", .2]); show("llm sw - tuned translated", R["llm sw", .2], R["tuned translated", .2])
    for q in KEEP:
        p = f"{q:.0%}"; show(f"en: two-stage {p} - llm alone", R[f"en: tuned, llm on top {p}", .2], R["llm en", .2])
        show(f"sw: two-stage {p} - llm alone", R[f"sw: tuned, llm on top {p}", .2], R["llm sw", .2]); show(f"sw: two-stage translated {p} - llm alone", R[f"sw: tuned translated, llm on top {p}", .2], R["llm sw", .2])
    a, b = np.mean(speed), np.mean(v); print(f"\nseconds to screen 2,500 papers at the measured speeds: llm alone {2500/b:.0f}, tuned alone {2500/a:.0f}, " + ", ".join(f"two-stage {q:.0%} {2500/a + q*2500/b:.0f}" for q in KEEP))
    print("\nPer review, recall at 20% on the sample\n" + f"{'':26}{'llm en':>8}{'llm sw':>8}{'tuned en':>10}{'tuned sw':>10}{'translated':>12}")
    for i, k in enumerate(main_): print(f"{k:26}" + "".join(f"{R[n, .2][i]:>{c}.2f}" for n, c in (("llm en", 8), ("llm sw", 8), ("tuned en", 10), ("tuned sw", 10), ("tuned translated", 12))))
    with zipfile.ZipFile(zip_to, "w", zipfile.ZIP_DEFLATED) as f:
        for d in (gap_dir, out):
            for p in sorted(d.rglob("*")):
                if p.suffix in (".csv", ".json", ".npz"): f.write(p, f"{d.name}/{p.relative_to(d)}")
    print(f"\nsaved {zip_to}, {Path(zip_to).stat().st_size/1e6:.1f} MB")
