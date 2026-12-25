"""Build SYNERGY+ (CC0) as compact files on molab: paste into ONE marimo cell, or run with python.

Downloads ~1.5 GB from DataverseNL one review at a time, keeps title + abstract + label, discards the rest.
Same filter as the official package: open access, abstract >= 20 words or >= 100 characters.
Resumable: rerun after an interruption. Stops if the site refuses the connection.
"""
def _build(base="https://dataverse.nl", out="synergy_data"):
    import collections, csv, gzip, hashlib, io, json, os, time, urllib.request, zipfile
    from pathlib import Path
    out = Path(out); parts = out / "parts"; parts.mkdir(parents=True, exist_ok=True)
    def fetch(url):
        for a in range(3):
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    html = "text/html" in r.headers.get("Content-Type", ""); b = r.read()
                break
            except OSError as e:
                if a == 2: raise RuntimeError(f"Download failed, rerun to resume: {e}")
                time.sleep(5 * (a + 1))
        if html: raise RuntimeError("DataverseNL refused this connection. Stopping.")
        return b
    def get(d):
        b = fetch(f"{base}/api/access/datafile/{d['id']}"); c = d.get("checksum") or {}
        if c.get("type") == "SHA-1" and hashlib.sha1(b).hexdigest() != c["value"].lower():
            raise RuntimeError(f"Checksum mismatch: {d['filename']}. Rerun to retry.")
        return b
    text = lambda inv: " ".join(w for _, w in sorted(((p, w) for w, ps in (inv or {}).items() for p in ps), key=lambda x: x[0]))
    clean = lambda s: (s or "").replace("\n", " ").replace("\r", "")
    files = json.loads(fetch(f"{base}/api/datasets/:persistentId/versions/:latest?persistentId=doi:10.34894/DDCVCV"))["data"]["files"]
    by = collections.defaultdict(dict)
    for f in files:
        folder = f.get("directoryLabel", "").split("/")
        if len(folder) == 2 and folder[0] == "synergy-dataset-plus": by[folder[1]][f["dataFile"]["filename"]] = f["dataFile"]
    by = {k: v for k, v in by.items() if "labels.csv" in v}; t = time.time()
    for i, (k, fs) in enumerate(sorted(by.items()), 1):
        done = parts / f"{k}.json"
        if done.exists(): continue
        lab = {r["openalex_id"].lower(): r for r in csv.DictReader(io.StringIO(get(fs["labels.csv"]).decode("utf-8")))}
        pub = json.loads(get(fs["metadata_publication.json"])) if "metadata_publication.json" in fs else {}
        crit = (json.loads(get(fs["metadata.json"])).get("publication") or {}).get("eligibility_criteria") if "metadata.json" in fs else None
        rows = {}
        for n in sorted(fs):
            if not (n.startswith("works_") and n.endswith(".zip")): continue
            with zipfile.ZipFile(io.BytesIO(get(fs[n]))) as z:
                for m in z.namelist():
                    for w in json.loads(z.read(m)):
                        a = clean(text(w.get("abstract_inverted_index_cleaned")))
                        if not (w.get("open_access") or {}).get("is_oa") or not (len(a.split()) >= 20 or len(a) >= 100): continue
                        r = lab[w["id"].lower()]
                        rows[w["id"].lower()] = [k, w["id"].lower(), r.get("doi") or "", clean(w.get("title")), a, int(r["label_included"]), r.get("label_abstract_included") or "", w.get("language") or ""]
        with gzip.open(parts / f"{k}.csv.gz", "wt", encoding="utf-8", newline="") as g: csv.writer(g).writerows(rows.values())
        tmp = parts / f"{k}.tmp"  # the .json is written last, so an interrupted review is redone
        tmp.write_text(json.dumps(dict(review=k, title=pub.get("title"), domain=((pub.get("primary_topic") or {}).get("domain") or {}).get("display_name"),
            field=((pub.get("primary_topic") or {}).get("field") or {}).get("display_name"), criteria=crit, screened=len(lab), screened_incl=sum(int(r["label_included"]) for r in lab.values()),
            records=len(rows), included=sum(r[5] for r in rows.values()))))
        os.replace(tmp, done)
        if i % 10 == 0: print(f"{i}/{len(by)} reviews, {time.time()-t:.0f}s", flush=True)
    R = [json.loads((parts / f"{k}.json").read_text()) for k in sorted(by)]
    with open(out / "reviews.csv", "w", encoding="utf-8", newline="") as g:
        w = csv.DictWriter(g, list(R[0])); w.writeheader(); w.writerows(R)
    for name, keep in (("all.csv.gz", lambda r: True), ("social.csv.gz", lambda r: r["domain"] == "Social Sciences")):
        with gzip.open(out / name, "wt", encoding="utf-8", newline="") as g:
            csv.writer(g).writerow("review openalex_id doi title abstract label_included label_abstract_included language".split())
            for r in R:
                if keep(r) and r["included"] >= 3: g.write(gzip.open(parts / f"{r['review']}.csv.gz", "rt", encoding="utf-8", newline="").read())
    K = [r for r in R if r["included"] >= 3]; s = lambda x, c: sum(r[c] for r in x)
    print(f"screened {len(R)} reviews, {s(R,'screened'):,} records, {s(R,'screened_incl'):,} included (paper: 119 / 494,201 / 10,723)")
    print(f"usable   {len(K)} reviews, {s(K,'records'):,} records, {s(K,'included'):,} included (paper: 114 / 168,969 / 4,399)")
    for d, n in collections.Counter(r["domain"] for r in K).most_common(): print(f"  {n:3} {d}: {s([r for r in K if r['domain']==d],'included')} included")
    for p in ("reviews.csv", "social.csv.gz", "all.csv.gz"): print(f"  {out/p}  {(out/p).stat().st_size/1e6:.1f} MB")

if __name__ == "__main__": _build()
