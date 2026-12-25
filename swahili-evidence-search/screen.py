"""Experiment 2: a small fine-tuned screener against translate-then-rank and an LLM. See ANALYSIS_PLAN_2.md.

In molab, next to gap.py, splits.py, evaluate.py, queries.csv, train_queries.csv, synergy_data/ and gap_results/:
    import screen
    screen.main()        # zero-shot, five folds, report
    screen.run_llm()     # then the LLM, then the full report
Every stage is saved in screen_results/ and skipped on a rerun.
"""
import csv, gc, gzip, hashlib, json, random, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import gap
from evaluate import paired_bootstrap, recall_at
from splits import folds, train_rows

CFG = dict(model="BAAI/bge-reranker-v2-m3", rev="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e", max_length=512, epochs=2, lr=1e-5, weight_decay=.01,
           warmup=.1, negatives=7, groups_per_batch=8, cap=64, k=5, seed=0, llm="Qwen/Qwen3.8-27B", llm_rev="37561816e66b5b9153b1b64c10968c18c1e6f4a0", llm_excluded=400)
LANGS = ["en", "sw", "sw_to_en"]
PROMPT = ("You are screening papers for a systematic review.\n\nReview question: {q}\n\nPaper: {d}\n\nBased on its title and abstract, "
          "is this paper relevant enough to the review question to keep for full-text reading? Answer only Yes or No.")

def load(data, queries, train_queries, gap_dir):
    Q = json.loads((Path(gap_dir) / "queries_used.json").read_text()); run = json.loads((Path(gap_dir) / "run.json").read_text())
    if hashlib.sha256(Path(queries).read_bytes()).hexdigest() != run["queries_sha256"]: raise SystemExit("queries.csv differs from the one used in Experiment 1")
    TQ = {r["review"]: r["en"] for r in csv.DictReader(open(train_queries, encoding="utf-8", newline=""))}
    with gzip.open(data, "rt", encoding="utf-8", newline="") as f:
        rows = [dict(review=r["review"], openalex_id=r["openalex_id"], title=r["title"], text=f"{r['title']}. {r['abstract']}", y=int(r["label_included"])) for r in csv.DictReader(f)]
    seen = {r["review"] for r in rows}
    if seen != set(Q) | set(TQ) or set(Q) & set(TQ): raise SystemExit(f"Questions and data do not match: {sorted(seen ^ (set(Q) | set(TQ)))}")
    return Q, TQ, rows

def to_swahili(texts):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tk = AutoTokenizer.from_pretrained(gap.NLLB[0], revision=gap.NLLB[1], src_lang="eng_Latn"); mo = AutoModelForSeq2SeqLM.from_pretrained(gap.NLLB[0], revision=gap.NLLB[1]).to(gap.device()).eval()
    b = tk(texts, return_tensors="pt", padding=True).to(gap.device())
    with torch.no_grad(): o = mo.generate(**b, forced_bos_token_id=tk.convert_tokens_to_ids("swh_Latn"), num_beams=5, max_new_tokens=128)
    return tk.batch_decode(o, skip_special_tokens=True)

def cast():
    import contextlib, torch
    return torch.autocast("cuda", dtype=torch.bfloat16) if gap.device() == "cuda" else contextlib.nullcontext()

def new_model(cfg):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(cfg["seed"])
    return AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["rev"]), AutoModelForSequenceClassification.from_pretrained(cfg["model"], revision=cfg["rev"], num_labels=1, dtype=torch.float32).to(gap.device())

def free():
    import torch
    gc.collect()
    if gap.device() == "cuda": torch.cuda.empty_cache()

def pair_scores(tk, mo, cfg, q, docs, batch=256):
    import torch
    mo.eval(); order = np.argsort([-len(d) for d in docs]); out = np.zeros(len(docs), np.float32)
    with torch.no_grad(), cast():
        for i in range(0, len(docs), batch):
            j = order[i:i + batch]; b = tk([q] * len(j), [docs[a] for a in j], padding=True, truncation="only_second", max_length=cfg["max_length"], return_tensors="pt").to(gap.device())
            out[j] = mo(**b).logits[:, 0].float().cpu().numpy()
    return out

def score_reviews(tk, mo, cfg, Q, by, keys):
    t, n, S = time.time(), 0, {}
    for k in keys:
        docs = [r["text"] for r in by[k]]
        for c in LANGS: S[f"{k}|{c}"] = pair_scores(tk, mo, cfg, Q[k][c], docs); n += len(docs)
    return S, n / (time.time() - t)

def make_groups(rows, questions, cfg, rng):
    """One included paper against several excluded papers from the same review, with the question in a random language."""
    by = defaultdict(lambda: ([], [])); G = []
    for r in rows: by[r["review"]][1 - r["y"]].append(r["text"])
    for k in sorted(by):
        pos, neg = by[k]
        if len(neg) < cfg["negatives"]: continue
        for p in rng.sample(pos, min(cfg["cap"], len(pos))): G.append((questions[k][rng.choice(["en", "sw"])], [p] + rng.sample(neg, cfg["negatives"])))
    rng.shuffle(G); return G

def train(rows, questions, cfg):
    import torch
    from transformers import get_linear_schedule_with_warmup
    tk, mo = new_model(cfg); rng = random.Random(cfg["seed"]); E = [make_groups(rows, questions, cfg, rng) for _ in range(cfg["epochs"])]; b = cfg["groups_per_batch"]
    steps = sum(-(-len(g) // b) for g in E); opt = torch.optim.AdamW(mo.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]); sch = get_linear_schedule_with_warmup(opt, int(cfg["warmup"] * steps), steps)
    mo.train(); L = []
    for G in E:
        for i in range(0, len(G), b):
            g = G[i:i + b]; x = tk([q for q, d in g for _ in d], [t for _, d in g for t in d], padding=True, truncation="only_second", max_length=cfg["max_length"], return_tensors="pt").to(gap.device())
            with cast(): s = mo(**x).logits[:, 0]
            loss = torch.nn.functional.cross_entropy(s.float().view(len(g), -1), torch.zeros(len(g), dtype=torch.long, device=s.device))
            if not torch.isfinite(loss): raise RuntimeError("Training loss is not finite")
            loss.backward(); torch.nn.utils.clip_grad_norm_(mo.parameters(), 1.); opt.step(); sch.step(); opt.zero_grad(); L.append(loss.item())
            if len(L) % 100 == 0: print(f"    step {len(L)}/{steps}, loss {np.mean(L[-100:]):.3f}", flush=True)
    return tk, mo, L

def main(data="synergy_data/all.csv.gz", queries="queries.csv", train_queries="train_queries.csv", gap_dir="gap_results", out="screen_results", cfg=CFG, translator=to_swahili):
    out = Path(out); out.mkdir(exist_ok=True); Q, TQ, rows = load(data, queries, train_queries, gap_dir); t = time.time()
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != cfg: raise SystemExit(f"{out}/ holds results from other settings; use a new folder")
    (out / "config.json").write_text(json.dumps(cfg)); p = out / "train_questions.json"
    if not p.exists(): ks = sorted(TQ); p.write_text(json.dumps({k: dict(en=TQ[k], sw=s) for k, s in zip(ks, translator([TQ[k] for k in ks]))}, ensure_ascii=False, indent=1)); free()
    questions = {**json.loads(p.read_text()), **{k: dict(en=v["en"], sw=v["sw"]) for k, v in Q.items()}}
    by = defaultdict(list)
    for r in rows:
        if r["review"] in Q: by[r["review"]].append(r)
    F = folds(Q, [k for k in Q if Q[k]["main"]], cfg["k"], cfg["seed"]); fold_of = {k: F.get(k, -1) for k in questions}
    if not (out / "zero.npz").exists():
        tk, mo = new_model(cfg); S, v = score_reviews(tk, mo, cfg, Q, by, sorted(Q)); np.savez_compressed(out / "zero.npz", papers_per_second=v, **S); del mo; free(); print(f"zero-shot done, {v:.0f} papers/s, {time.time()-t:.0f}s", flush=True)
    for f in range(cfg["k"]):
        if (out / f"fold{f}.npz").exists(): print(f"fold {f} already done"); continue
        T = train_rows(rows, fold_of, f); test = sorted(k for k in Q if F[k] == f); assert not {r["review"] for r in T} & set(test)
        print(f"fold {f}: {len({r['review'] for r in T})} training reviews, {len(T):,} papers, {sum(r['y'] for r in T):,} included; {sum(fold_of[r['review']] != f for r in rows) - len(T):,} shared papers removed", flush=True)
        tk, mo, L = train(T, questions, cfg); S, v = score_reviews(tk, mo, cfg, Q, by, test)
        np.savez_compressed(out / f"fold{f}.tmp.npz", papers_per_second=v, loss=L, **S); (out / f"fold{f}.tmp.npz").rename(out / f"fold{f}.npz")
        del mo; free(); print(f"fold {f} done, {time.time()-t:.0f}s", flush=True)
    report(data, queries, train_queries, gap_dir, out)

def sample(rows, cfg, k):
    """Indices of every included paper plus random excluded ones, and the weight that restores the true number excluded."""
    inc = [i for i, r in enumerate(rows) if r["y"]]; exc = [i for i, r in enumerate(rows) if not r["y"]]
    pick = random.Random(f"{cfg['seed']}|{k}").sample(exc, min(cfg["llm_excluded"], len(exc))); return np.array(sorted(inc + pick)), len(exc) / len(pick)

def weighted_recall(y, s, w, frac):
    """recall_at on a sample: each excluded paper stands for w papers."""
    y = np.asarray(y); o = np.lexsort((np.random.default_rng(0).random(len(s)), -np.asarray(s, float))); y = y[o]; c = np.cumsum(np.where(y == 1, 1., w))
    return y[c <= np.ceil(frac * c[-1]) + 1e-9].sum() / y.sum()

def run_llm(data="synergy_data/all.csv.gz", queries="queries.csv", train_queries="train_queries.csv", gap_dir="gap_results", out="screen_results", cfg=CFG, batch=16):
    import torch, transformers
    out = Path(out); Q, _, rows = load(data, queries, train_queries, gap_dir); by = defaultdict(list)
    for r in rows: by[r["review"]].append(r)
    tk = transformers.AutoTokenizer.from_pretrained(cfg["llm"], revision=cfg["llm_rev"]); tk.padding_side = "right"; tk.pad_token = tk.pad_token or tk.eos_token
    arch = transformers.AutoConfig.from_pretrained(cfg["llm"], revision=cfg["llm_rev"]).architectures[0]
    kind = transformers.AutoModelForImageTextToText if "ConditionalGeneration" in arch else transformers.AutoModelForCausalLM
    mo = kind.from_pretrained(cfg["llm"], revision=cfg["llm_rev"], dtype=torch.bfloat16).to(gap.device()).eval()
    ids = lambda ws: [i[0] for i in (tk(w, add_special_tokens=False).input_ids for w in ws) if len(i) == 1]; yes, no = ids(["Yes", "yes"]), ids(["No", "no"]); assert yes and no
    def scores(q, docs, b):
        # right padding + reading each prompt's own last token: padding cannot affect earlier positions, even with recurrent layers
        X = [tk.apply_chat_template([dict(role="user", content=PROMPT.format(q=q, d=" ".join(d.split()[:400])))], tokenize=False, add_generation_prompt=True, enable_thinking=False) for d in docs]
        order = np.argsort([-len(x) for x in X]); res = np.zeros(len(X), np.float32)
        with torch.no_grad():
            for i in range(0, len(X), b):
                j = order[i:i + b]; e = tk([X[a] for a in j], padding=True, add_special_tokens=False, return_tensors="pt").to(mo.device)
                h = mo.model(**e, use_cache=False).last_hidden_state[torch.arange(len(j)), e["attention_mask"].sum(1) - 1]; z = mo.get_output_embeddings()(h).float()
                res[j] = (z[:, yes].logsumexp(1) - z[:, no].logsumexp(1)).cpu().numpy()
        return res
    keys = sorted(k for k in Q if Q[k]["main"]); d = [r["text"] for r in by[keys[0]][:6]]; gapmax = np.abs(scores(Q[keys[0]]["en"], d, 6) - scores(Q[keys[0]]["en"], d, 1)).max()
    print(f"LLM loaded ({arch}); batching changes scores by at most {gapmax:.2f}", flush=True)
    if gapmax > 1.5: raise SystemExit("Batching changes the LLM's answers too much; send this message back.")
    (out / "llm").mkdir(exist_ok=True); t, n = time.time(), 0
    for i, k in enumerate(keys, 1):
        p = out / "llm" / f"{k}.npz"
        if p.exists(): continue
        idx, _ = sample(by[k], cfg, k); docs = [by[k][a]["text"] for a in idx]; t0 = time.time(); S = {c: scores(Q[k][c], docs, batch) for c in ("en", "sw")}; n += 2 * len(docs)
        np.savez_compressed(p, idx=idx, papers_per_second=2 * len(docs) / (time.time() - t0), **S); print(f"LLM {i}/{len(keys)} {k}, {n/(time.time()-t):.1f} papers/s, {time.time()-t:.0f}s", flush=True)
    del mo; free(); report(data, queries, train_queries, gap_dir, out)

def report(data="synergy_data/all.csv.gz", queries="queries.csv", train_queries="train_queries.csv", gap_dir="gap_results", out="screen_results"):
    out = Path(out); cfg = json.loads((out / "config.json").read_text()); Q, _, rows = load(data, queries, train_queries, gap_dir); by = defaultdict(list)
    for r in rows: by[r["review"]].append(r)
    A = np.load(Path(gap_dir) / "scores.npz"); Z = np.load(out / "zero.npz"); T, speed = {}, []
    for f in range(cfg["k"]):
        z = np.load(out / f"fold{f}.npz"); speed.append(float(z["papers_per_second"])); T.update({a: z[a] for a in z.files if "|" in a})
    get = dict(afrie5=lambda k, c: A[f"afrie5|{k}|{c}"], zero=lambda k, c: Z[f"{k}|{c}"], tuned=lambda k, c: T[f"{k}|{c}"]); R, rec = {}, []
    for k in sorted(Q):
        y = [r["y"] for r in by[k]]
        for s, g in get.items():
            for c in LANGS:
                v = g(k, c); assert len(v) == len(y)
                for m in (.1, .2): R[s, k, c, m] = recall_at(y, v, m)
                rec.append(dict(set="full", review=k, main=Q[k]["main"], system=s, condition=c, r10=R[s, k, c, .1], r20=R[s, k, c, .2]))
    main_ = sorted(k for k in Q if Q[k]["main"]); vec = lambda s, c, m, ks: [R[s, k, c, m] for k in ks]
    diff = lambda name, a, b, ks, m=.2: print("  %-46s %+.3f [%+.3f, %+.3f]" % (name, *paired_bootstrap(vec(*a, m, ks), vec(*b, m, ks))))
    for title, ks in ((f"MAIN TEST ({len(main_)} reviews)", main_), (f"ALL REVIEWS ({len(Q)})", sorted(Q))):
        print(f"\n{title}: mean recall in the top 10% / top 20% of papers\n{'':10}" + "".join(f"{c:>16}" for c in LANGS))
        for s in get: print(f"{s:10}" + "".join(f"{np.mean(vec(s, c, .1, ks)):>9.3f} /{np.mean(vec(s, c, .2, ks)):.3f}" for c in LANGS))
        print("differences in recall at 20%, with 95% interval"); diff("PRIMARY tuned sw - afrie5 sw_to_en", ("tuned", "sw"), ("afrie5", "sw_to_en"), ks); diff("tuned en - afrie5 en", ("tuned", "en"), ("afrie5", "en"), ks)
        diff("tuned sw - zero sw", ("tuned", "sw"), ("zero", "sw"), ks); diff("tuned en - zero en", ("tuned", "en"), ("zero", "en"), ks); diff("tuned en - tuned sw", ("tuned", "en"), ("tuned", "sw"), ks); diff("tuned sw - tuned sw_to_en", ("tuned", "sw"), ("tuned", "sw_to_en"), ks)
    print(f"\nspeed: tuned screener {np.mean(speed):.0f} papers/s")
    files = {k: out / "llm" / f"{k}.npz" for k in main_}
    if all(p.exists() for p in files.values()):
        W, v = {}, []
        for k, p in files.items():
            z = np.load(p); idx, w = sample(by[k], cfg, k); assert (idx == z["idx"]).all(); y = [by[k][i]["y"] for i in idx]; v.append(float(z["papers_per_second"]))
            for c in ("en", "sw"):
                for s, x in dict({s: g(k, c)[idx] for s, g in get.items()}, llm=z[c]).items():
                    W[s, k, c] = weighted_recall(y, x, w, .2); rec.append(dict(set="llm_sample", review=k, main=True, system=s, condition=c, r10=weighted_recall(y, x, w, .1), r20=W[s, k, c]))
        print(f"\nLLM COMPARISON on the shared sample ({len(main_)} reviews): mean recall at 20%"); u = lambda s, c: [W[s, k, c] for k in main_]
        for s in (*get, "llm"): print(f"{s:10}" + "".join(f"{c:>6} {np.mean(u(s, c)):.3f}" for c in ("en", "sw")))
        for c in ("en", "sw"): print("  tuned %s - llm %s  %+.3f [%+.3f, %+.3f]" % (c, c, *paired_bootstrap(u("tuned", c), u("llm", c))))
        print(f"speed: LLM {np.mean(v):.1f} papers/s, tuned screener {np.mean(speed):.0f} papers/s")
    with open(out / "per_review.csv", "w", newline="") as f: w = csv.DictWriter(f, list(rec[0])); w.writeheader(); w.writerows(rec)
    print(f"saved {out}/per_review.csv")
