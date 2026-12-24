# Predictions, written before the benchmark was run

Committed before `npm run bench` was run for the first time. Until now only the corrected setup (`own_pad`) had been run to choose
the training schedule, on development seed 901. One small test compares `pad_is_eos` with `own_pad` on seed 900 for a base model
that has never seen an end token; its outcome (0% against over 80% stopping) was known when this was written.

Setting: 5 seeds, two kinds of base model (one that saw end-of-sequence tokens in pretraining, one that never did), four ways to
build the labels. "Stops" = emits the end token within 14 new tokens on held-out prompts for the new instruction.

1. Base never saw the end token: `pad_is_eos` stops on 0% of prompts in all 5 seeds; `own_pad` stops on at least 95% on average.
2. Base did see it: `pad_is_eos` starts near 100% and falls below 50% on average by the end of fine-tuning. Real base models are
   this case, so the bug should look like forgetting, not like something never learned.
3. The final training loss does not give the bug away: with the end-token base it is no higher for `pad_is_eos` than for `own_pad`
   by more than 0.05 (it is averaged over fewer, different tokens).
4. `no_mask` stops at least 95% of the time in both cases: training on padding is wasteful here, not harmful.
5. `own_pad_cut` stops on fewer than 50% of the prompts that were long enough to be cut in training: fixing the pad token is not
   enough if truncation removes the end token.
