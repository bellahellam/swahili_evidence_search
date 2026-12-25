# Does evidence search lose studies when you ask in Swahili?

**Bellah Ellam** · 25 December 2026 · [github.com/bellahellam/swahili_evidence_search](https://github.com/bellahellam/swahili_evidence_search)

## Summary

Tools that search for research evidence are judged by how many relevant studies they find, but they are mostly tested with English questions. I asked 30 real review questions in English and in Swahili over the same English-language papers, and measured how many relevant studies each system ranked near the top.

- **On average, every system found fewer studies in Swahili.** The loss was 5 to 9 points for modern multilingual models and the large language model (LLM), and 27 points for keyword search.
- **My planned main test was not a win.** A small screener I fine-tuned, given Swahili questions, did no better than translating the question into English and ranking with an off-the-shelf model (+0.003, 95% interval −0.064 to +0.062).
- **Combining the small screener with an LLM looks promising.** When the screener ranked every paper and the LLM read only the top 30%, I could not detect a loss in recall compared with the LLM reading everything, at about a third of the estimated time. This result is exploratory and needs testing on new reviews.

## 1. Why this matters

A policy officer may think and ask in Swahili while most of the evidence is written in English. If the search misses a study because of the language of the question, nothing on the screen shows it. That is why this project measures recall: the share of relevant studies that are found.

Speed matters too. Martinelli et al. [1] raised the share of relevant studies found from 45% to 85% by combining embedding search with LLM screening, but a typical question took 77 seconds. They name "screening with smaller, faster models" as one way to cut that cost. This leads to two questions:

1. How many relevant studies are lost when the same question is asked in Swahili?
2. Can a small model take over some of the LLM's screening work?

## 2. Related studies

**Searching across languages.** Goworek et al. [2] survey the move from translation to multilingual embeddings and LLMs. Huang et al. [3] tested Swahili questions over English news articles. Adeyemi et al. [4] studied the reverse direction, English questions over passages in Swahili and three other African languages, and found LLM reranking worked best when everything was translated into English. Uemura et al. [5] built AfriE5, an embedding model adapted to African languages, which is one of the systems tested here.

**Screening papers with language models.** Jaumann et al. [6] had an LLM score papers first and a smaller model order the ties. Liu et al. [7] used a cheap LLM first and sent uncertain papers to a stronger one. The two-stage design in this report follows the same cost-saving idea, with a small fine-tuned model going first.

These studies cover the parts separately. My literature search was short, so I do not claim that combining them is new.

## 3. Data and method

**Data.** SYNERGY+ [8] contains 119 systematic reviews in which experts decided which papers to include. I used the 114 with open abstracts: 168,969 records, of which 4,399 were included. The main test uses the 20 social science reviews with at least 10 included studies (773 in total), a rule set from the counts alone. All 30 social science reviews serve as a check.

**Questions.** Each test review has one short question based on its eligibility criteria, in English and Swahili. An AI model drafted both versions. I speak Swahili fluently, and I checked and corrected the Swahili. The questions were locked before any system was run on this dataset.

**Systems.** All rank papers by title and abstract.

- *Search:* BM25 keyword search, multilingual-e5-large [9], BGE-M3 [10] and AfriE5 [5].
- *Translation:* NLLB-200 (1.3B) [11] turns the Swahili question back into English.
- *Small screener:* bge-reranker-v2-m3 [10, 12], about 0.6 billion parameters, before and after my fine-tuning.
- *LLM:* Qwen3.8-27B [13], not fine-tuned, scored by how strongly it answers Yes rather than No when asked whether a paper is relevant enough to keep.

**Training.** I used five folds grouped by review, so no review was in both training and test. Papers that also appeared in a test review were removed from training. Settings were chosen in advance and not tuned.

**Measure.** The main measure is recall in the top 20% of ranked papers, averaged over reviews. Square brackets show 95% intervals from a paired bootstrap over reviews. The screener's main test was written down [before training](swahili-evidence-search/ANALYSIS_PLAN_2.md): I would claim a win only if the whole interval was above zero.

## 4. Results

### 4.1 Every system loses studies in Swahili

**Table 1.** Recall in the top 20% of papers, 20 main reviews.

| System | English | Swahili | Swahili, translated to English | Lost in Swahili |
|:--|--:|--:|--:|--:|
| BM25 | 0.453 | 0.187 | 0.361 | 0.266 [0.167, 0.374] |
| e5-large | 0.708 | 0.628 | 0.687 | 0.080 [0.049, 0.114] |
| BGE-M3 | 0.677 | 0.622 | 0.664 | 0.056 [0.016, 0.097] |
| AfriE5 | 0.734 | 0.681 | 0.714 | 0.053 [0.013, 0.092] |
| Small screener, before training | 0.691 | 0.611 | 0.655 | 0.080 [0.023, 0.133] |
| **Small screener, after training** | **0.796** | **0.716** | **0.779** | 0.080 [0.040, 0.134] |

Translating the question first raised the average for every system. It did not clearly match asking in English: for the three embedding models, the intervals still allow a loss of about 5 points.

### 4.2 Training helps, but the language gap stays

**The planned test showed no win.** The trained screener on Swahili questions scored 0.716, against 0.714 for AfriE5 on translated questions: a difference of +0.003 [−0.064, 0.062]. This does not show that the two are equal, since the interval allows about 6 points either way.

Training did raise recall by 0.105 in both Swahili [0.032, 0.178] and English [0.041, 0.173]. Because both rose together, Swahili still trails English by 0.080.

In an exploratory comparison, the trained screener beat AfriE5 when both were given the translated question: +0.065 [0.014, 0.116]. Over all 30 reviews the result was less certain: +0.055 [−0.003, 0.115].

### 4.3 A small screener can take on much of the LLM's work

The LLM alone found the most studies in English, beating the trained screener by 0.070 [0.014, 0.126]. In Swahili its lead was similar but uncertain: 0.065 [−0.023, 0.154]. I then tested a two-stage design: the small screener ranks every paper, and the LLM re-orders only the top 30% or 50%.

**Table 2.** Exploratory. Recall in the top 20% of papers, 20 main reviews.

| Setup | English | Swahili | Estimated time for 2,500 papers |
|:--|--:|--:|--:|
| Small screener alone | 0.800 | 0.713 | 5 s |
| LLM alone | 0.870 | 0.778 | 327 s |
| **Screener, then LLM on the top 30%** | **0.855** | **0.795** | **103 s** |
| Screener, then LLM on the top 50% | 0.876 | 0.798 | 168 s |

*The LLM scored all included papers and up to 400 excluded papers per review, weighted back to full size, so values differ slightly from Table 1. Times are calculated from measured speeds on one RTX Pro 6000 GPU.*

With the LLM reading only the top 30%, recall changed by −0.014 [−0.051, 0.021] in English and +0.017 [−0.043, 0.082] in Swahili compared with the LLM alone. So I detected no loss, but in English a drop of up to about 5 points remains possible.

### 4.4 The LLM's Swahili failures are concentrated

The LLM lost 0.092 [0.025, 0.175] in Swahili on average, but three reviews account for about 78% of that loss (Figure 1). In 9 of the 20 reviews, it did as well or better in Swahili. For the question "Does poor nutrition make animals take more risks?", recall fell from 0.92 to 0.31. An average hides this kind of failure, and a user would have no sign of it.

![Figure 1](report/figure1.svg)

**Figure 1.** LLM recall for each main review, with the largest Swahili losses at the top. Overlapping marks mean equal recall.

## 5. Limits

- **Small test.** There are 20 main reviews and one training seed. Apart from the planned main test, the intervals are not adjusted for the number of comparisons.
- **Exploratory results.** I chose the two-stage and translated-screener comparisons after seeing earlier results. The 30% and 50% cut-offs have not been tested on new reviews.
- **Estimated times.** The LLM ran on slow fallback code, so a tuned setup would narrow the speed gap. My times are not comparable with the 77 seconds in [1], which uses different models, data and hardware.
- **Swahili.** Questions drafted by AI may be easier for machines than the way people really ask. The Swahili used in training was machine translated and not checked.
- **Possible exposure.** The models may have seen these published reviews during their original training.

## 6. Next steps

1. Test the two-stage design on new reviews, with the cut-off fixed in advance and a well-tuned LLM setup.
2. Collect questions from Swahili-speaking policy staff in their own words.
3. Test whether disagreement between the English and Swahili rankings can warn users that a search may be missing studies.

## How AI was used

I used Claude, an AI assistant, as a coding and writing partner. It helped design the study, drafted the questions, wrote the code and drafted this report. I directed the project, checked and corrected the Swahili questions, and ran the experiments.

## References

1. Martinelli, G., Martinez Lorenzo, A. C., Garg, S., Wang, L., Orlando, R., Piriyatamwong, P., & Fraiberger, S. P. (2026). Nothing Left Behind: Embedding Retrieval and Language Model Screening for High Recall Evidence Search. [arXiv:2610.36910](https://arxiv.org/abs/2610.36910).
2. Goworek, R., Macmillan-Scott, O., & Özyiğit, E. B. (2025). Bridging Language Gaps: Advances in Cross-Lingual Information Retrieval with Multilingual LLMs. [arXiv:2510.00908](https://arxiv.org/abs/2510.00908).
3. Huang, Z., Bonab, H., Sarwar, S. M., Rahimi, R., & Allan, J. (2021). Mixed Attention Transformer for Leveraging Word-Level Knowledge to Neural Cross-Lingual Information Retrieval. CIKM 2021. [arXiv:2109.02789](https://arxiv.org/abs/2109.02789).
4. Adeyemi, M., Oladipo, A., Pradeep, R., & Lin, J. (2024). Zero-Shot Cross-Lingual Reranking with Large Language Models for Low-Resource Languages. ACL 2024 (Short Papers), 650–656. [Paper](https://aclanthology.org/2024.acl-short.59).
5. Uemura, K., Zhang, M., & Adelani, D. I. (2026). AfriMTEB and AfriE5: Benchmarking and Adapting Text Embedding Models for African Languages. EACL 2026. [arXiv:2510.23896](https://arxiv.org/abs/2510.23896).
6. Jaumann, C., et al. (2025). LGAR: Zero-Shot LLM-Guided Neural Ranking for Abstract Screening in Systematic Literature Reviews. Findings of ACL 2025. [arXiv:2505.24757](https://arxiv.org/abs/2505.24757).
7. Liu, Y.-C., Yang, R., Liew, J. C. K., Yin, Z., Foote, H., Lindsell, C. J., & Hong, C. (2025). Leveraging LLMs for Title and Abstract Screening for Systematic Review: A Cost-Effective Dynamic Few-Shot Learning Approach. [arXiv:2512.11261](https://arxiv.org/abs/2512.11261).
8. van der Kuil, T., Westerbeek, E., de Bruin, J., Fang, Q., & van de Schoot, R. (2026). SYNERGY+: A Large-Scale, Curated Benchmark Dataset of Expert Screening Decisions for Systematic Reviews. Zenodo. [doi:10.5281/zenodo.23687208](https://doi.org/10.5281/zenodo.23687208).
9. Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., & Wei, F. (2024). Multilingual E5 Text Embeddings: A Technical Report. [arXiv:2402.05672](https://arxiv.org/abs/2402.05672).
10. Chen, J., Xiao, S., Zhang, P., Luo, K., Lian, D., & Liu, Z. (2024). M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation. [arXiv:2402.03216](https://arxiv.org/abs/2402.03216).
11. NLLB Team, et al. (2022). No Language Left Behind: Scaling Human-Centered Machine Translation. [arXiv:2207.04672](https://arxiv.org/abs/2207.04672).
12. Li, C., Liu, Z., Xiao, S., & Shao, Y. (2023). Making Large Language Models A Better Foundation For Dense Retrieval. [arXiv:2312.15503](https://arxiv.org/abs/2312.15503).
13. Qwen Team (2026). Qwen3.8-27B. [Model page](https://huggingface.co/Qwen/Qwen3.8-27B).

<!-- repo-only: everything below is left out of the PDF -->

## Repository guide

A [PDF of this report](report/Bellah_Ellam_Swahili_Evidence_Search.pdf) is in `report/`. All code is in `swahili-evidence-search/`.

| File | What it is |
|:--|:--|
| `RESULTS.md` | Every result, including those not in this report, and how each was checked |
| `ANALYSIS_PLAN_2.md`, `QUERIES_LOCKED.md` | The analysis plan and the record of the locked questions |
| `queries.csv`, `train_queries.csv` | Test and training questions |
| `build_dataset.py`, `check_dataset.py` | Build and check the SYNERGY+ files |
| `gap.py` | Experiment 1: search in English, Swahili and translated Swahili |
| `screen.py` | Experiment 2: train the screener, then run the LLM |
| `analyze.py` | Exploratory analysis, including the two-stage design |
| `figure.py`, `make_pdf.py` | Figure 1 and the PDF |
| `gap_results/`, `screen_results/` | Recall per review and the exact settings used |
| `results.zip` | All saved scores (no paper text) |
| `pilot/` | Early trial on six reviews, replaced by the work above |

**To reproduce.** The experiments ran in a molab notebook with an RTX Pro 6000 GPU. Put the code and question files in one folder, install PyTorch, Transformers, SentencePiece, NumPy and pandas, then run:

```python
import runpy
runpy.run_path("build_dataset.py", run_name="__main__")

import gap, screen, analyze
gap.main()          # Experiment 1
screen.main()       # train and test the screener
screen.run_llm()    # LLM comparison (about 56 GB download)
analyze.main()      # exploratory analysis, no GPU needed
```

Each stage saves its results, so an interrupted run can be restarted. The trained models themselves were not saved.
