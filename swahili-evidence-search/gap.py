"""Experiment 1: how much recall is lost when the same question is asked in Swahili?

Needs queries.csv (every sw_checked filled in), evaluate.py and synergy_data/. In molab:
    import numpy, torch, transformers, sentencepiece
    import gap
    gap.main()
Documents are always English title + abstract, ranked within each review. Prefixes and pooling follow each
model card and were not tuned. Models are pinned to a revision.
"""
import csv, gzip, hashlib, json, re, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from evaluate import paired_bootstrap, recall_at, wss

MODELS = {
    "e5-large": dict(id="intfloat/multilingual-e5-large", rev="3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3", pool="mean", q="query: ", d="passage: "),
    "bge-m3": dict(id="BAAI/bge-m3", rev="5617a9f61b028005a4858fdac845db406aefb181", pool="cls", q="", d=""),
    "afrie5": dict(id="McGill-NLP/AfriE5-Large-instruct", rev="0d7a51373bacc776c5f41696116c6c9100dcde72", pool="mean",
                   q="Instruct: Retrieve sentences that are semantically consistent with the input.\nQuery: ", d=""),
}
NLLB = ("facebook/nllb-200-distilled-1.3B", "7be3e24664b38ce1cac29b8aeed6911aa0cf0576")
CONDITIONS = ["en", "sw", "sw_raw", "sw_to_en"]  # sw = checked by a speaker; sw_raw = uncorrected machine draft

def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

def load_queries(path):
    Q = list(csv.DictReader(open(path, encoding="utf-8-sig", newline="")))
    todo = [q["review"] for q in Q if not (q.get("sw_checked") or "").strip()]
    if todo: raise SystemExit(f"Fix the questions before seeing any result: sw_checked is empty for {len(todo)}: {', '.join(todo)}")
    return {q["review"]: dict(main=q["main_test"] == "yes", en=q["en"].strip(), sw=q["sw_checked"].strip(), sw_raw=q["sw_draft"].strip()) for q in Q}

def load_docs(path, keep):
    D = defaultdict(lambda: ([], []))
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["review"] in keep: D[r["review"]][0].append(f"{r['title']}. {r['abstract']}"); D[r["review"]][1].append(int(r["label_included"]))
    if set(D) != set(keep): raise SystemExit(f"No documents for: {sorted(set(keep) - set(D))}")
    return {k: (t, np.array(y)) for k, (t, y) in D.items()}

def translate(texts):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tk = AutoTokenizer.from_pretrained(NLLB[0], revision=NLLB[1], src_lang="swh_Latn")
    mo = AutoModelForSeq2SeqLM.from_pretrained(NLLB[0], revision=NLLB[1]).to(device()).eval()
    b = tk(texts, return_tensors="pt", padding=True).to(device())
    with torch.no_grad(): o = mo.generate(**b, forced_bos_token_id=tk.convert_tokens_to_ids("eng_Latn"), num_beams=5, max_new_tokens=128)
    return tk.batch_decode(o, skip_special_tokens=True)

def bm25(docs, queries, k1=1.2, b=.75):
    tok = lambda s: re.findall(r"\w+", s.lower())
    T = [Counter(tok(d)) for d in docs]; n = np.array([sum(t.values()) for t in T]); out = []
    for q in queries:
        s = np.zeros(len(T))
        for w in set(tok(q)):
            f = np.array([t[w] for t in T]); df = (f > 0).sum()
            s += np.log(1 + (len(T) - df + .5) / (df + .5)) * f * (k1 + 1) / (f + k1 * (1 - b + b * n / n.mean()))
        out.append(s)
    return out

class Encoder:
    def __init__(self, cfg, batch=128):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.c, self.batch, self.dev = cfg, batch, device()
        self.tk = AutoTokenizer.from_pretrained(cfg["id"], revision=cfg["rev"])
        self.mo = AutoModel.from_pretrained(cfg["id"], revision=cfg["rev"], dtype=torch.float16 if self.dev == "cuda" else torch.float32).to(self.dev).eval()
    def __call__(self, texts, kind):
        import torch
        x = [self.c[kind] + t for t in texts]; order = np.argsort([-len(t) for t in x]); out = [None] * len(x)
        with torch.no_grad():
            for i in range(0, len(x), self.batch):
                j = order[i:i + self.batch]
                b = self.tk([x[a] for a in j], padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.dev)
                h = self.mo(**b).last_hidden_state.float(); m = b["attention_mask"][..., None].float()
                v = h[:, 0] if self.c["pool"] == "cls" else (h * m).sum(1) / m.sum(1)
                for a, e in zip(j, torch.nn.functional.normalize(v, dim=1).cpu().numpy()): out[a] = e
        return np.stack(out)

def report(rows, main_only=True):
    R = [r for r in rows if r["main"] or not main_only]; n = len({r["review"] for r in R})
    print(f"\n{'MAIN TEST' if main_only else 'ALL REVIEWS'} ({n} reviews): mean recall in the top 10% / top 20% of papers")
    print(f"{'':10}" + "".join(f"{c:>16}" for c in CONDITIONS)); col = lambda s, c, m: [r[m] for r in sorted(R, key=lambda r: r["review"]) if r["system"] == s and r["condition"] == c]
    systems = list(dict.fromkeys(r["system"] for r in R))
    for s in systems: print(f"{s:10}" + "".join(f"{np.mean(col(s, c, 'r10')):>9.3f} /{np.mean(col(s, c, 'r20')):.3f}" for c in CONDITIONS))
    print("difference in recall at 20%, with 95% interval")
    for s in systems:
        print(f"{s:10}" + "   ".join("%s %+.3f [%+.3f, %+.3f]" % (f"{a} - {b}:", *paired_bootstrap(col(s, a, "r20"), col(s, b, "r20"))) for a, b in (("en", "sw"), ("sw_to_en", "sw"), ("en", "sw_to_en"))))

def main(queries="queries.csv", data="synergy_data/all.csv.gz", out="gap_results", models=MODELS, translator=translate):
    Q = load_queries(queries); D = load_docs(data, Q); out = Path(out); out.mkdir(exist_ok=True); t = time.time()
    keys = sorted(Q); back = translator([Q[k]["sw"] for k in keys])
    for k, b in zip(keys, back): Q[k]["sw_to_en"] = b
    (out / "queries_used.json").write_text(json.dumps(Q, ensure_ascii=False, indent=1)); print(f"translated back to English, {time.time()-t:.0f}s")
    rows, S = [], {}
    def score(name, f):
        for k in keys:
            y = D[k][1]
            for c, s in zip(CONDITIONS, f(D[k][0], [Q[k][c] for c in CONDITIONS])):
                S[f"{name}|{k}|{c}"] = np.asarray(s, np.float32)
                rows.append(dict(review=k, main=Q[k]["main"], n=len(y), included=int(y.sum()), system=name, condition=c, r10=recall_at(y, s, .1), r20=recall_at(y, s, .2), wss95=wss(y, s)))
        print(f"{name} done, {time.time()-t:.0f}s", flush=True)
    score("bm25", bm25)
    for name, cfg in models.items():
        enc = Encoder(cfg); score(name, lambda d, q: list(enc(q, "q") @ enc(d, "d").T)); del enc
    np.savez_compressed(out / "scores.npz", **S)
    with open(out / "per_review.csv", "w", newline="") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "run.json").write_text(json.dumps(dict(models=models, nllb=NLLB, queries_sha256=hashlib.sha256(Path(queries).read_bytes()).hexdigest()), indent=1))
    report(rows); report(rows, False); print(f"\nsaved in {out}/, {time.time()-t:.0f}s")
