"""Fetch title+abstract for the pilot reviews from OpenAlex. Resumable; stops cleanly at the daily limit.
Eight candidates were fetched; Endedijk_2021 (59% excluded) and Xu_2022 (79% included) then missed the
rule and are dropped in baselines.py. Rule: policy-relevant topic, identifiers for >=60% of
EXCLUDED rows and >=85% of INCLUDED rows. GitHub label files often have IDs only for included papers;
using those reviews would leak the label."""
import json, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
D = Path(__file__).parent / "data"; C = D / "openalex"; C.mkdir(exist_ok=True)
PILOT = ["Endedijk_2021", "Mejean_2024", "Roberts_2021", "Verdugo-Castro_2022", "Viguie_2020", "Wijnen_2024", "Xu_2022", "Zinsser_2022"]
norm = lambda s: s.lower().strip().removeprefix("https://doi.org/").removeprefix("http://dx.doi.org/")
def text(inv):
    return " ".join(w for _, w in sorted((p, w) for w, ps in (inv or {}).items() for p in ps))
def get(job):
    path, dois = job
    if path.exists(): return "cached"
    q = urllib.parse.urlencode({"filter": "doi:" + "|".join(dois), "select": "id,doi,title,abstract_inverted_index,language,open_access", "per-page": 100})
    for a in range(3):
        try:
            r = json.load(urllib.request.urlopen("https://api.openalex.org/works?" + q, timeout=40))["results"]
            path.write_text(json.dumps(r)); return "ok"
        except urllib.error.HTTPError as e:
            if e.code == 400: return f"bad request {path.name}"
            time.sleep(2 * (a + 1)); err = e.code
        except Exception as e: err = type(e).__name__; time.sleep(2)
    return f"failed {err}"
if __name__ == "__main__":
    L, jobs = [], []
    for k in PILOT:
        d = pd.read_csv(D / "labels" / f"{k}_ids.csv", dtype=str); d["review"] = k
        d["y"] = d.label_included.astype(float).astype(int); d["doi"] = d.doi.map(norm, na_action="ignore")
        for y, g in d.groupby("y"): print(f"{k:22} y={y} n={len(g):5} doi={g.doi.notna().mean():.2f}")
        L.append(d)
        ok = sorted({x for x in d.doi.dropna() if not set(x) & set("|,& ")})
        jobs += [(C / f"{k}_{i:04}.json", ok[i:i+100]) for i in range(0, len(ok), 100)]
    L = pd.concat(L); t = time.time()
    with ThreadPoolExecutor(4) as ex: res = pd.Series(list(ex.map(get, jobs)))
    print(res.value_counts().to_string(), f"\n{time.time()-t:.0f}s")
    W = {}
    for p, _ in jobs:
        if p.exists():
            for w in json.loads(p.read_text()):
                if w.get("doi"): W.setdefault(norm(w["doi"]), w)
    L["title"] = [(W.get(x) or {}).get("title") for x in L.doi]
    L["abstract"] = [text((W.get(x) or {}).get("abstract_inverted_index")) for x in L.doi]
    L["is_oa"] = [((W.get(x) or {}).get("open_access") or {}).get("is_oa") for x in L.doi]
    L["words"] = L.abstract.str.split().str.len()
    P = L[L.title.notna() & (L.words >= 20)].drop_duplicates(["review", "doi"])
    P[["review", "doi", "title", "abstract", "is_oa", "y"]].to_csv(D / "pilot.csv", index=False)
    s = L.groupby(["review", "y"]).size().unstack(); u = P.groupby(["review", "y"]).size().unstack(fill_value=0)
    o = pd.DataFrame({"excl": s[0], "excl_kept": u[0], "incl": s[1], "incl_kept": u[1]})
    o["excl_%"] = (100*o.excl_kept/o.excl).round(); o["incl_%"] = (100*o.incl_kept/o.incl).round(); print(o.to_string()); print(len(P))
