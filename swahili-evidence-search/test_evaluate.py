import numpy as np
from evaluate import *
def test_recall():
    y = [1, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    assert recall_at(y, [9, 1, 1, 8, 0, 0, 0, 0, 0, 0], .2) == 1
    assert recall_at(y, [9, 8, 1, 0, 1, 1, 1, 1, 1, 1], .2) == .5
def test_ties_do_not_leak_file_order():
    y = [1] * 50 + [0] * 950
    m = np.mean([recall_at(y, np.zeros(1000), .1, s) for s in range(300)]); assert abs(m - .1) < .01
def test_wss():
    y = [1] * 20 + [0] * 80; assert abs(wss(y, -np.arange(100)) - (.81 - .05)) < 1e-9
def test_bootstrap():
    m, lo, hi = paired_bootstrap([.5, .6, .7], [.4, .5, .6]); assert abs(m - .1) < 1e-9 and lo <= m + 1e-9 and hi >= m - 1e-9
if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("pass", k)
