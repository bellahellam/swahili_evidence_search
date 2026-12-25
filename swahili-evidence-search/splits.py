"""Five folds grouped by review, with papers shared with the test reviews removed from training."""
import random, re
norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()
def folds(reviews, main, k=5, seed=0):
    """Spread main test reviews, then the rest, evenly across k folds. Returns {review: fold}."""
    r = random.Random(seed); a, b = sorted(set(main)), sorted(set(reviews) - set(main)); r.shuffle(a); r.shuffle(b)
    return {x: i % k for i, x in enumerate(a + b)}
def train_rows(rows, fold_of, fold):
    """rows: dicts with review, openalex_id, title. Drops any paper whose ID or title is in a test review."""
    test = [r for r in rows if fold_of[r["review"]] == fold]; ids = {r["openalex_id"] for r in test}; ts = {norm(r["title"]) for r in test} - {""}
    return [r for r in rows if fold_of[r["review"]] != fold and r["openalex_id"] not in ids and norm(r["title"]) not in ts]
