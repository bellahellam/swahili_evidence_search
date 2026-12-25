"""Checks build_dataset against the official package on synthetic files served locally."""
import csv, gzip, hashlib, http.server, io, json, os, random, threading, zipfile, tempfile
from pathlib import Path
os.environ["SYNERGY_SET"] = "synergy_plus"; T = Path(tempfile.mkdtemp()); HERE = Path(__file__).parent.resolve(); os.chdir(T)
import sys; sys.path.insert(0, str(HERE))
from build_dataset import _build
from synergy_dataset import iter_datasets
rnd = random.Random(0); F = {}; hits = []; bad = set()
def add(k, n, b):
    p = T / "src/synergy-dataset-plus" / k / n; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b); F[len(F) + 1] = (k, n, b)
for k, dom, nz in (("A_2020", "Social Sciences", 2), ("B_2021", "Health Sciences", 1), ("C_2022", "Social Sciences", 1)):
    W, lab = [], []
    for i in range(60):
        wid = f"https://openalex.org/W{k[0]}{i}"; n = rnd.choice([0, 3, 19, 20, 60]); inv = {}
        for p in range(n): inv.setdefault(rnd.choice(["afya", "schoöl", "a\nb", "x,y", 'q"r', "the"]), []).append(p)
        W.append(dict(id=wid, title=rnd.choice(["T,1", None, "line\nbreak"]), language="en", open_access={"is_oa": rnd.random() < .7}, abstract_inverted_index_cleaned=inv or None))
        lab.append([wid.lower(), "10.1/x", int(i < (2 if k[0] == "C" else 25))])  # C has too few inclusions
    s = io.StringIO(); w = csv.writer(s); w.writerow(["openalex_id", "doi", "label_included"]); w.writerows(lab); add(k, "labels.csv", s.getvalue().encode())
    add(k, "metadata.json", json.dumps({"publication": {"eligibility_criteria": "crit"}}).encode()); add(k, "metadata_publication.json", json.dumps({"title": k, "primary_topic": {"domain": {"display_name": dom}}}).encode())
    for z in range(nz):
        b = io.BytesIO(); zipfile.ZipFile(b, "w").close(); 
        with zipfile.ZipFile(b, "w") as q: q.writestr("w.json", json.dumps(W[z::nz]))
        add(k, f"works_{z}.zip", b.getvalue())
class H(http.server.BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def do_GET(s):
        if "/api/datasets" in s.path: b = json.dumps({"data": {"files": [{"directoryLabel": f"synergy-dataset-plus/{k}", "dataFile": {"id": i, "filename": n, "checksum": {"type": "SHA-1", "value": hashlib.sha1(b).hexdigest()}}} for i, (k, n, b) in F.items()]}}).encode()
        else: i = int(s.path.split("/")[-1]); hits.append(i); b = b"corrupt" if i in bad else F[i][2]
        s.send_response(200); s.send_header("Content-Type", "text/html" if s.path.startswith("/html") else "application/json"); s.end_headers(); s.wfile.write(b)
srv = http.server.HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start(); U = f"http://127.0.0.1:{srv.server_port}"
def fails(**k):
    try: _build(**k)
    except RuntimeError as e: return str(e)
assert "refused" in fails(base=U + "/html", out="o1"); print("pass: refusal stops")
last = max(F); bad.add(last); assert "Checksum" in fails(base=U, out="o"); bad.clear(); n = len(hits); _build(U, "o")
assert set(hits[n:]) == {i for i, f in F.items() if f[0] == "C_2022"}; print("pass: corrupt file rejected, resume refetches only the unfinished review")
got = {r["openalex_id"]: (r["review"], r["title"], r["abstract"], int(r["label_included"])) for r in csv.DictReader(gzip.open("o/all.csv.gz", "rt", encoding="utf-8", newline=""))}
want = {k: (d.name, r["title"] or "", r["abstract"], r["label_included"]) for d in iter_datasets(path=T / "src") for k, r in d.to_dict().items()}
assert got == want and len(got) > 30 and {v[0] for v in got.values()} == {"A_2020", "B_2021"}; print("pass: identical to official package,", len(got), "records")
soc = {r["review"] for r in csv.DictReader(gzip.open("o/social.csv.gz", "rt", encoding="utf-8", newline=""))}; assert soc == {"A_2020"}; print("pass: social subset")
