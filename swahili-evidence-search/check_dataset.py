"""Checks on synergy_data/all.csv.gz: paste into ONE new molab cell, or run with python. Standard library only."""
def _check(out="synergy_data"):
    import collections, csv, gzip, random, re, statistics
    from pathlib import Path
    p = Path(out) / "all.csv.gz"
    if not p.exists(): return print(f"{p} is missing: run the build cell again")
    dom = {r["review"]: r["domain"] for r in csv.DictReader(open(Path(out) / "reviews.csv", encoding="utf-8", newline=""))}
    with gzip.open(p, "rt", encoding="utf-8", newline="") as f:
        R = [dict(k=r["review"], id=r["openalex_id"], y=int(r["label_included"]), words=len(r["abstract"].split()), notitle=not r["title"].strip(),
                  t=re.sub(r"\W+", " ", r["title"].lower()).strip(), lang=r["language"], social=dom[r["review"]] == "Social Sciences") for r in csv.DictReader(f)]
    print(f"{len(R):,} records, {len({r['k'] for r in R})} reviews, {sum(r['y'] for r in R):,} included")
    def auc(rows, key):  # 0.5 = the feature says nothing about the label
        a, b = [key(r) for r in rows if r["y"]], [key(r) for r in rows if not r["y"]]
        rank, s, i = {}, sorted(a + b), 0
        while i < len(s):
            j = i
            while j < len(s) and s[j] == s[i]: j += 1
            rank[s[i]] = (i + j + 1) / 2; i = j
        return (sum(rank[v] for v in a) - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
    by = collections.defaultdict(list)
    for r in R: by[r["k"]].append(r)
    soc = [v for v in by.values() if v[0]["social"] and sum(r["y"] for r in v) >= 10]
    print(f"\nlabel leakage in the {len(soc)} main test reviews (want close to 0.50)")
    for n, f in (("abstract length", lambda r: r["words"]), ("missing title", lambda r: r["notitle"]), ("not English", lambda r: r["lang"] != "en")):
        a = [auc(v, f) for v in soc]; print(f"  {n:16} mean AUC {statistics.mean(a):.2f}, range {min(a):.2f} to {max(a):.2f}")
    pos = []
    for v in soc: pos += [i / (len(v) - 1) for i, r in enumerate(v) if r["y"]]
    print(f"  file order       included papers sit at mean position {statistics.mean(pos):.2f} (0.50 = no pattern)")
    for name, key in (("same ID", "id"), ("same title", "t")):
        g = collections.defaultdict(list)
        for r in R:
            if r[key]: g[r[key]].append(r)
        multi = [v for v in g.values() if len({r["k"] for r in v}) > 1]
        print(f"\n{name}: {len(multi):,} papers in more than one review; {sum(any(r['social'] for r in v) and any(not r['social'] for r in v) for v in multi):,} shared by social and other reviews;"
              f" {sum(len({r['y'] for r in v}) > 1 for v in multi):,} with different labels; {sum(len(v) > len({r['k'] for r in v}) for v in g.values()):,} repeated inside a review")
    print("\nlanguages:", collections.Counter(r["lang"] for r in R).most_common(8))
    w = sorted(r["words"] for r in R); print("abstract words: median", w[len(w)//2], "| 95th percentile", w[int(.95*len(w))], "| max", w[-1])

if __name__ == "__main__": _check()
