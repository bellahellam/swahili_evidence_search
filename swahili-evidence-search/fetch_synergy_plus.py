"""List or fetch SYNERGY+ files from DataverseNL (CC0). Standard library only.

  python fetch_synergy_plus.py          list files and sizes, download nothing
  python fetch_synergy_plus.py --get    fetch only labels.csv / review_metadata.csv, then zip them

If the site refuses this connection the script stops: it does not retry or work around it.
"""
import collections, hashlib, json, os, sys, urllib.request, zipfile
from pathlib import Path
BASE = os.environ.get("DATAVERSE", "https://dataverse.nl")
WANT = {"labels.csv", "review_metadata.csv"}
OUT = Path("synergy_plus")

def fetch(url):
    with urllib.request.urlopen(url, timeout=90) as r:
        if "text/html" in r.headers.get("Content-Type", ""):
            sys.exit("DataverseNL refused this connection (HTML page instead of data). Stopping.")
        return r.read()

def main():
    files = json.loads(fetch(f"{BASE}/api/datasets/:persistentId/versions/:latest?persistentId=doi:10.34894/DDCVCV"))["data"]["files"]
    by = collections.defaultdict(lambda: [0, 0])
    for f in files:
        n = f["dataFile"]["filename"]; k = n if n in WANT else "other *" + Path(n).suffix
        by[k][0] += 1; by[k][1] += f["dataFile"].get("filesize", 0)
    for k, (c, s) in sorted(by.items(), key=lambda x: -x[1][1]): print(f"{c:6} files {s/1e6:10.1f} MB  {k}")
    print("examples:", [f"{f.get('directoryLabel', '')}/{f['dataFile']['filename']}" for f in files[:5]])
    todo = [f for f in files if f["dataFile"]["filename"] in WANT]
    if "--get" not in sys.argv: return print(f"\n--get would fetch {len(todo)} files")
    if not todo: sys.exit("No files with the expected names. Send the listing above back before fetching anything.")
    for i, f in enumerate(todo, 1):
        d = f["dataFile"]; p = OUT / f.get("directoryLabel", "") / d["filename"]
        if not p.resolve().is_relative_to(OUT.resolve()): sys.exit(f"Unsafe path: {p}")
        if p.exists(): continue
        b = fetch(f"{BASE}/api/access/datafile/{d['id']}"); c = d.get("checksum") or {}
        if c.get("type") == "SHA-1" and hashlib.sha1(b).hexdigest() != c["value"].lower(): sys.exit(f"Checksum mismatch: {p}")
        p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b)
        if i % 20 == 0: print(i, "of", len(todo))
    with zipfile.ZipFile("synergy_plus.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*.csv")): z.write(p)
    print(f"done: synergy_plus.zip, {Path('synergy_plus.zip').stat().st_size/1e6:.1f} MB")

if __name__ == "__main__": main()
