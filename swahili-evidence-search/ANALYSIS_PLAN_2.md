# Experiment 2: analysis plan, fixed before any model was trained

Written 24 December 2026, after Experiment 1 and before running `screen.py` on real data.

**Question.** Can one small fine-tuned screener find more relevant studies, in English and Swahili, than the cheap
alternative (translate the question, then rank with AfriE5), and how does it compare with a much larger LLM?

**Systems**
| Name | What it is |
|---|---|
| afrie5 | Embedding ranking from Experiment 1 |
| zero | bge-reranker-v2-m3 (about 0.57B parameters), no training by us |
| tuned | The same model after our training. zero vs tuned isolates what the training adds |
| llm | Qwen3.8-27B, not fine-tuned, thinking off, scored by Yes vs No probability |

**Primary test.** tuned on Swahili minus afrie5 on Swahili translated to English: recall in the top 20% of papers,
20 main reviews, 95% paired bootstrap over reviews. We claim a win only if the whole interval is above zero.

**Secondary (reported whatever the result, not adjusted for multiple comparisons).** tuned vs zero in each language;
tuned English minus tuned Swahili; tuned vs llm; recall at 10%; all 30 reviews; papers scored per second.

**Training.** Five folds over the 30 social science reviews; the 84 other reviews are always training data. Any paper whose
ID or title appears in a test review is removed from that fold's training data. Settings were chosen in advance and not
tuned: 2 epochs, learning rate 1e-5, 1 included vs 7 excluded papers per group, at most 64 included papers per review per
epoch, question in English or Swahili at random. Training Swahili for the 84 reviews is machine translated and unchecked.
Their English questions were written by an AI model from titles and criteria. One random seed.

**LLM sample.** Scoring every paper is slow, so the LLM sees all included papers plus up to 400 random excluded papers per
main review. Every system is compared with it on that same sample, with excluded papers weighted up to their true number.

**Known limits.** The LLM and the reranker may have seen these published reviews. The LLM gets no worked examples and is not
the model used in the World Bank paper (Gemini 2.5 Flash), so this does not reproduce their setup. AfriE5 was picked as the
comparison because it scored highest in Experiment 1 on these same reviews, which slightly favours it.
