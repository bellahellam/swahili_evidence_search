"""Pilot: BM25 and an English-centric dense model, English vs draft Swahili queries, ranked within each review."""
import re, sys, time
from collections import Counter
import numpy as np, pandas as pd
from evaluate import recall_at, wss, paired_bootstrap
tok = lambda s: re.findall(r"\w+", s.lower())
def bm25(docs, query, k1=1.2, b=.75):
    T = [Counter(tok(d)) for d in docs]; n = np.array([sum(t.values()) for t in T]); s = np.zeros(len(T))
    for w in set(tok(query)):
        f = np.array([t[w] for t in T]); df = (f > 0).sum()
        s += np.log(1 + (len(T) - df + .5) / (df + .5)) * f * (k1 + 1) / (f + k1 * (1 - b + b * n / n.mean()))
    return s
FAILS_RULE = ["Endedijk_2021", "Xu_2022"]  # ID coverage below the fetch_pilot.py cut-offs
P = pd.read_csv("data/pilot.csv"); P = P[~P.review.isin(FAILS_RULE)]; Q = pd.read_csv("queries_pilot.csv").set_index("review")
P["text"] = P.title + ". " + P.abstract
sys_ = {"bm25": lambda docs, qs: [bm25(docs, q) for q in qs]}
if "--dense" in sys.argv:
    import torch
    from transformers import AutoModel, AutoTokenizer
    n = "sentence-transformers/all-MiniLM-L6-v2"; dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tk = AutoTokenizer.from_pretrained(n, local_files_only=True); mo = AutoModel.from_pretrained(n, local_files_only=True).to(dev).eval()
    @torch.no_grad()
    def emb(x):
        out = []
        for i in range(0, len(x), 128):
            b = tk(x[i:i+128], padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
            h = mo(**b).last_hidden_state; m = b.attention_mask[..., None]; v = (h * m).sum(1) / m.sum(1)
            out.append(torch.nn.functional.normalize(v, dim=1).cpu())
        return torch.cat(out).numpy()
    def dense(docs, qs): D = emb(docs); return list((emb(qs) @ D.T))
    sys_["minilm"] = dense
rows = []; t = time.time()
for k, g in P.groupby("review"):
    for name, f in sys_.items():
        for lang, s in zip(("en", "sw"), f(g.text.tolist(), [Q.en[k], Q.sw_draft[k]])):
            rows.append(dict(review=k, n=len(g), incl=g.y.sum(), system=name, lang=lang, r10=recall_at(g.y, s, .1), r20=recall_at(g.y, s, .2), wss95=wss(g.y, s)))
R = pd.DataFrame(rows); R.to_csv("pilot_results.csv", index=False)
print(R.pivot_table(index=["review", "n", "incl"], columns=["system", "lang"], values="r20").round(2).to_string())
print(R.groupby(["system", "lang"])[["r10", "r20", "wss95"]].mean().round(3).to_string())
for name in sys_:
    p = R[R.system == name].pivot(index="review", columns="lang", values="r20")
    print(name, "en - sw recall@20%%: %.3f [%.3f, %.3f]" % paired_bootstrap(p.en, p.sw))
print(f"{time.time()-t:.0f}s")
