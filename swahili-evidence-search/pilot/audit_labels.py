"""Audit SYNERGY+ label files; write data/reviews.csv (one row per review)."""
import json, tomllib, urllib.parse, urllib.request
from pathlib import Path
import pandas as pd
D = Path(__file__).parent / "data"
raw = tomllib.loads((D / "datasets.toml").read_text())
meta = raw.get("datasets", raw)
meta = {m["key"]: m for m in meta} if isinstance(meta, list) else meta
frames = [pd.read_csv(f, dtype=str).assign(review=f.name.removesuffix("_ids.csv")) for f in sorted((D / "labels").glob("*.csv"))]
df = pd.concat(frames, ignore_index=True)
df["y"] = pd.to_numeric(df.label_included, errors="coerce")
print("reviews", df.review.nunique(), "rows", len(df), "| published 119 / 494,201")
print("included", int(df.y.sum()), "| published 10,723; bad labels", int((~df.y.isin([0, 1])).sum()))
print("missing openalex_id", int(df.openalex_id.isna().sum()), "| duplicate id within review", int(df[df.openalex_id.notna()].duplicated(["review", "openalex_id"]).sum()))
n = df.dropna(subset=["openalex_id"]).groupby("openalex_id").review.nunique()
print("papers appearing in >1 review", int((n > 1).sum()), "of", len(n))
print("names not in toml:", sorted(set(df.review) - set(meta)), "| not in labels:", sorted(set(meta) - set(df.review)))
doi = {k: m["publication"]["doi"].lower().removeprefix("https://doi.org/") for k, m in meta.items() if m["publication"].get("doi")}
cache = D / "review_works.json"
if not cache.exists():
    out, ds = [], sorted(set(doi.values()))
    for i in range(0, len(ds), 50):
        q = urllib.parse.urlencode({"filter": "doi:" + "|".join(ds[i:i+50]), "select": "doi,title,primary_topic", "per-page": 100})
        out += json.load(urllib.request.urlopen("https://api.openalex.org/works?" + q, timeout=30))["results"]
    cache.write_text(json.dumps(out))
w = {x["doi"].lower().removeprefix("https://doi.org/"): x for x in json.loads(cache.read_text())}
g = df.groupby("review").agg(records=("y", "size"), included=("y", "sum")).reset_index()
t = lambda k: (w.get(doi.get(k, "")) or {})
g["title"] = [t(k).get("title") for k in g.review]
g["domain"] = [((t(k).get("primary_topic") or {}).get("domain") or {}).get("display_name") for k in g.review]
g["criteria"] = [meta.get(k, {}).get("publication", {}).get("eligibility_criteria") for k in g.review]
g.to_csv(D / "reviews.csv", index=False)
print(g.groupby("domain", dropna=False)[["records", "included"]].agg(["count", "sum"]).to_string())
print("published: Health 54, Social 30, Physical 23, Life 12")
s = g[g.domain == "Social Sciences"]
print(s[["review", "records", "included", "title"]].to_string(index=False, max_colwidth=130))
print("no title:", g[g.title.isna()].review.tolist())
