# Does evidence search lose studies when you ask in Swahili?

Status: pilot running (see swahili-evidence-search/). Full dataset built on molab, 24 December 2026: usable counts match the paper exactly. Target finish: 6 January 2027.

## Questions
1. **Gap:** how much recall is lost when the same evidence question is asked in Swahili instead of English?
2. **Fix:** does a small fine-tuned multilingual screener recover it?
3. **Cost:** how do its recall, latency and cost compare with a prompted LLM?

## Why this fits the team
Their retrieval paper (arXiv 2610.36910) gets high recall from embedding retrieval plus LLM screening, but takes about 77 s per query at K=2,500. It names smaller, faster screeners as future work.

**Novelty, stated carefully:** Swahili queries over English documents have been studied before (e.g. arXiv 2109.02789), as have small LLMs for screening (PMC12873614). An initial search found no work combining the two. Do a fuller literature check before claiming that.

## Data: SYNERGY+
- 119 systematic reviews with expert include/exclude decisions, CC0 licence.
- Usable here: 114 reviews with open abstracts (168,969 records, 4,399 included).
- **Main test set:** the 20 social science reviews with at least 10 included studies (773 included). Rule fixed on 24 December 2026 from counts alone, before any run on this dataset; below 10, one paper moves recall by more than 10 points.
- **Sensitivity check:** all 30 social science reviews with usable data (36,037 records, 830 included).
- Every review has written eligibility criteria (median 137 words), used to write the queries.

## Design
> Updated 24 December 2026 after Experiment 1: the screener and LLM comparison now follow `swahili-evidence-search/ANALYSIS_PLAN_2.md`, which replaces the screening and LLM lines below (reranker bge-reranker-v2-m3, LLM Qwen3.8-27B).

**Queries.** For each review, one short English question based on its criteria.

| Condition | Purpose |
|---|---|
| English | Baseline |
| Swahili, checked by a fluent speaker (30 test reviews) | Main comparison |
| Swahili, raw machine translation | Effect of translation quality |
| Swahili machine-translated back to English | The cheap fix any new model must beat |

Training queries for the other reviews use machine-translated Swahili.

**Systems**
- Retrieval: BM25, multilingual-e5, BGE-M3, AfriE5
- Screening: fine-tuned multilingual cross-encoder (mmBERT or XLM-R)
- LLM baseline: Gemini 2.5 Flash, the screener used in their paper

**Splits.** Five folds grouped by review, so no review is in both training and test. Check for papers shared between reviews and remove them from training.

**Metrics**
- Primary: recall at a fixed screening budget (top 10% and 20% of records), averaged over reviews
- Secondary: work saved at 95% recall, latency, cost per query
- Paired bootstrap over reviews for 95% confidence intervals
- Fix the metrics, the minimum number of included studies per review and all thresholds before looking at test results

## Known weaknesses to report
- Labels are full-text decisions, so some "wrong" inclusions are reasonable from the abstract. Precision will look worse than it is.
- Only 20 main test reviews, so intervals may be wide.
- Only open-access abstracts are included.
- LLMs may have seen the published reviews.
- Results are for education and social science reviews, not the ImpactAI database.

## Schedule
| Dates | Work | Owner |
|---|---|---|
| 25-26 Dec | Confirm GPU, download and audit data, write queries | Both |
| 27-28 Dec | Check 30 Swahili queries | You |
| 28-29 Dec | Retrieval baselines, measure the gap | Claude writes, you review |
| **29 Dec** | **Decision point** | You |
| 30 Dec-2 Jan | Fine-tune five folds, run LLM baseline | You run on molab |
| 3-4 Jan | Statistics and error analysis | Both |
| 5-6 Jan | Two-page write-up, clean repo | You write, Claude edits |

**Decision point.** Clear gap: continue as planned. Little or no gap: report that, and focus on whether a small screener matches the LLM at lower cost.

**If time runs short,** drop in this order: AfriE5, raw machine translation, the health and science reviews. Keep the back-translation baseline and the confidence intervals.

## Running on molab
- GPU access is granted to verified academic users, and to others case by case. This account is offered an RTX Pro 6000 (Blackwell); no quota is stated.
- Sessions last up to 12 hours and stop after 90 idle minutes. Non-interactive jobs may be terminated, so save a checkpoint after every fold.
- Notebooks are public but unlisted by default. Never put API keys in them.

## Done means
- One command reproduces the results table from saved predictions
- Every number in the write-up traces to a file in the repo
- You can explain and defend every design choice without notes
