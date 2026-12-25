# Experiment 1: the Swahili gap (run on molab, 24 December 2026)

Verified 25 December 2026: every mean and interval recomputed from `gap_results/per_review.csv`; the questions match the locked file.
Main test: 20 reviews. Mean recall in the top 20% of papers; differences have 95% paired bootstrap intervals over reviews.

| System | English | Swahili | Swahili translated to English | English - Swahili | Translated - Swahili | English - Translated |
|---|---|---|---|---|---|---|
| BM25 | 0.453 | 0.187 | 0.361 | +0.266 [+0.167, +0.374] | +0.174 [+0.096, +0.251] | +0.092 [+0.003, +0.192] |
| e5-large | 0.708 | 0.628 | 0.687 | +0.080 [+0.049, +0.114] | +0.059 [+0.029, +0.092] | +0.021 [-0.005, +0.048] |
| BGE-M3 | 0.677 | 0.622 | 0.664 | +0.056 [+0.016, +0.097] | +0.042 [+0.003, +0.082] | +0.014 [-0.013, +0.041] |
| AfriE5 | 0.734 | 0.681 | 0.714 | +0.053 [+0.013, +0.092] | +0.033 [-0.007, +0.074] | +0.020 [-0.012, +0.052] |

Sensitivity (all 30 reviews), English - Swahili: BM25 +0.283, e5-large +0.078, BGE-M3 +0.054, AfriE5 +0.068; all intervals exclude zero.

Limits: 20 reviews; intervals not adjusted for multiple comparisons; Swahili was AI-drafted and speaker-checked, which may
make it easier to translate back than natural speech; an interval that includes zero does not show translation equals English.

# Experiment 2: the fine-tuned screener (run on molab, reported 25 December 2026)

Verified 25 December 2026: every mean and interval recomputed from `screen_results/per_review.csv`; the settings match `screen.py`.
Rules: `ANALYSIS_PLAN_2.md`. The LLM comparison is at the end of this file.

**Primary test: no win.** tuned on Swahili minus AfriE5 on translated Swahili, recall@20%, 20 main reviews:
**+0.003 [-0.064, +0.062]**. This does not show the two are equal: the interval allows about 6 points either way.

Main test, mean recall in the top 10% / top 20% of papers:

| System | English | Swahili | Swahili translated to English |
|---|---|---|---|
| AfriE5 | 0.521 / 0.734 | 0.493 / 0.681 | 0.509 / 0.714 |
| Reranker, untrained by us (zero) | 0.497 / 0.691 | 0.400 / 0.611 | 0.441 / 0.655 |
| Reranker, tuned | 0.583 / 0.796 | 0.520 / 0.716 | 0.558 / 0.779 |

| Difference in recall@20% | Main 20 | All 30 | Status |
|---|---|---|---|
| tuned sw - AfriE5 translated | +0.003 [-0.064, +0.062] | +0.015 [-0.063, +0.096] | PRIMARY |
| tuned sw - zero sw | +0.105 [+0.032, +0.178] | +0.105 [+0.034, +0.179] | secondary |
| tuned en - zero en | +0.105 [+0.041, +0.173] | +0.098 [+0.038, +0.158] | secondary |
| tuned en - tuned sw | +0.080 [+0.040, +0.134] | +0.062 [+0.021, +0.107] | secondary |
| zero en - zero sw | +0.080 [+0.023, +0.133] | +0.068 [+0.023, +0.114] | added afterwards for comparison |
| tuned en - AfriE5 en | +0.063 [+0.001, +0.119] | +0.067 [+0.005, +0.129] | in the code before the run, not named in the plan |
| tuned sw - tuned translated | -0.063 [-0.123, -0.014] | -0.040 [-0.100, +0.016] | in the code before the run, not named in the plan |

Tuned translated minus AfriE5 translated is +0.065 (0.779 - 0.714). This comparison was chosen AFTER seeing the results, so it is
exploratory; its interval is in the last section.

Speed: the tuned screener scored 549 papers/s on an RTX Pro 6000. Do not set this against the 77 s/query in the World Bank paper
as a like-for-like speed-up: the model, hardware and setup differ.

Limits: one seed; 20 reviews; secondary intervals not adjusted for multiple comparisons; training Swahili was machine
translated and unchecked, which may be one reason direct Swahili lags; the reranker may have seen these reviews in pretraining.

## LLM comparison (secondary)

Qwen3.8-27B, no training, thinking off, on the shared sample: all included papers plus up to 400 excluded per review, weighted
back to full size. 20 main reviews, mean recall@20%:

| System | English | Swahili |
|---|---|---|
| AfriE5 | 0.739 | 0.686 |
| Reranker, untrained by us (zero) | 0.697 | 0.615 |
| Reranker, tuned | 0.800 | 0.713 |
| LLM | 0.870 | 0.778 |

- tuned - LLM, English: -0.070 [-0.126, -0.014]. The LLM finds more.
- tuned - LLM, Swahili: -0.065 [-0.154, +0.023]. The LLM is ahead on average, but the interval includes zero.
- Speed on the same GPU: LLM 7.6 papers/s, tuned screener 549 papers/s (about 72 times faster). This flatters the screener: the LLM
  ran with slow fallback code (`causal_conv1d` and `flash-linear-attention` were not installed) and was not tuned for speed.

The LLM was not run on translated questions, so we cannot say whether translation would also help it.

## Exploratory analysis (`analyze.py`)

Chosen on 25 December 2026, AFTER seeing the results above but before running it. Everything it prints is exploratory.
Two-stage screening: the tuned screener ranks all papers, the LLM re-orders only the top 30% or 50%. Both cut-offs are reported.

Run on molab, 25 December 2026, and rechecked on another computer from the scores in `results.zip`. The zip holds no include/exclude
labels, so they were worked out from how the sample was drawn and accepted only if they reproduced every recorded value. This gave
one exact answer for 19 of the 20 reviews. For Rinne_2021 no labelling was found in the time allowed, so its two-stage values were inferred
from the printed averages. On that basis every two-stage mean difference and interval below agrees to within 0.001. The speeds match the saved files.

| Recall@20% difference | Mean and 95% interval |
|---|---|
| tuned - AfriE5, both on translated questions, main 20 | +0.065 [+0.014, +0.116] |
| same, all 30 | +0.055 [-0.003, +0.115] |
| LLM English - LLM Swahili | +0.092 [+0.025, +0.175] |
| LLM on Swahili - tuned on translated | -0.007 [-0.084, +0.065] |

| Two-stage (screener first, LLM on its top share) | Top 10% | Top 20% | Minus LLM alone, top 20% |
|---|---|---|---|
| English, 30% | 0.679 | 0.855 | -0.014 [-0.051, +0.021] |
| English, 50% | 0.684 | 0.876 | +0.007 [-0.007, +0.022] |
| Swahili, 30% | 0.582 | 0.795 | +0.017 [-0.043, +0.082] |
| Swahili, 50% | 0.589 | 0.798 | +0.021 [+0.002, +0.041] |
| Swahili (screener reads the translation), 30% | 0.589 | 0.812 | +0.035 [-0.013, +0.087] |
| Swahili (screener reads the translation), 50% | 0.590 | 0.796 | +0.018 [-0.000, +0.037] |
| LLM alone, English / Swahili | 0.682 / 0.580 | 0.870 / 0.778 | |

Estimated time for 2,500 papers at the measured speeds: LLM alone 327 s, two-stage 30% 103 s, two-stage 50% 168 s, screener alone 5 s.
These are calculated from papers per second, not timed end to end, and the LLM ran with slow fallback code.

- Two-stage at 30% took about a third of the time with no detectable loss. "No detectable loss" is not "no loss": in English the
  interval allows a drop of about 5 points. The cut-offs were not chosen on separate data.
- The LLM's Swahili drop is concentrated. Moran_2020 (0.92 to 0.31), van_Dis_2019 (0.85 to 0.40) and Seghers_2022 (1.00 to 0.62)
  make up about 78% of the average gap. The Swahili question scored the same or higher in 9 of 20 reviews (to two decimals).
- For the tuned screener the largest single drop is Menon_2022 (0.89 to 0.37); translating the question restores it to 0.89.
