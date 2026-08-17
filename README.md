# Sequential Recommendation on MovieLens-25M — and Why the Standard Evaluation Protocol Is Misleading

**TL;DR** — I implemented SASRec (Kang & McAuley, ICDM 2018) from scratch and benchmarked it against popularity and item-kNN baselines on MovieLens-25M. On an identical 1,000-user sample, the field-standard 100-sampled-negative protocol inflates HR@10 by **7–10×** and, more damagingly, **destroys discriminative power**: SASRec and item-kNN are statistically indistinguishable under it (+0.0130, 95% CI [−0.0010, +0.0260], p≈0.08), while full-catalog evaluation separates them cleanly in favour of the **simple baseline** (+0.0370, CI [+0.0140, +0.0610], p=0.002). Every number is reproduced by `validate_all.py` (31 checks incl. a causal-mask leakage test) and `paired_test.py`.

---

## The question

Sequential recommenders are usually evaluated by ranking the true next item against 100 randomly sampled negatives. I set out to reproduce SASRec's reported gains over simple baselines — and found that the evaluation protocol itself was inflating apparent performance.

---

## Data & preprocessing

MovieLens-25M: 25,000,095 ratings, 162,541 users, 59,047 movies.

All preprocessing in **DuckDB SQL** (window functions, CTEs, semi-joins) rather than pandas — chosen because the workload is analytical scans over a 678MB file, not transactional access.

| Step | Result |
|---|---|
| Raw | 25,000,095 ratings · 162,541 users · 59,047 movies |
| 5-core filtering | 24,945,870 ratings · 162,541 users · 32,720 movies |
| Capped to 202 most recent per user | 15,568,304 interactions |
| Split | Leave-one-out (last item = test, second-last = validation) |

### Preprocessing choices, tested rather than assumed

I ran the k-core filter at multiple thresholds before committing to k=5:

| Threshold | Users kept | Movies kept | Ratings kept |
|---|---|---|---|
| 3 | 100.0% | 69.6% | 99.9% |
| **5** | **100.0%** | **55.4%** | **99.8%** |
| 10 | 100.0% | 41.2% | 99.6% |
| 20 | 99.9% | 31.2% | 99.2% |

**5-core removes 44.6% of distinct titles but only 0.2% of interactions** — the discarded titles average under 5 ratings each. This trades long-tail catalog coverage for training-signal density. Worth flagging because it likely understates the challenge in markets like Indian regional OTT, where per-title engagement is far lower than in Western catalogs.

---

## Models

**Popularity** — global interaction counts. The floor.

**Item-kNN** — co-occurrence within a 5-item window over each user's 50 most recent interactions, cosine-normalised, scoring from the last 10 items. **51,886,236 co-occurrence pairs** over the full dataset. Deliberately simple.

**SASRec** — implemented from the paper in PyTorch: item embeddings + learned positional embeddings, 2 blocks of causally-masked multi-head self-attention with residual connections and layer norm, pointwise feed-forward, binary cross-entropy over (positive, sampled-negative) pairs.

Hyperparameters `n_blocks=2`, `n_heads=1`, `dropout=0.2`, `lr=1e-3`, `maxlen=200` follow the original paper's MovieLens-1M setting. **`d=64` does not** — the paper sweeps d ∈ {10…50} and settles on 50; I used 64 (a rounder power-of-two) without ablating it, which is a deviation, not a paper-matched choice. Batch size 256 rather than the paper's 128. Trained 5 epochs — see Limitations.

---

## Results

All numbers below are from validated runs. **Provenance matters here, so:**

- The **same-user comparison** and every paired-bootstrap figure come from `paired_test.py`, which evaluates both protocols and both models on **one identical 1,000-user sample**. These are the numbers to trust for any model-vs-model claim.
- `Project_1.ipynb` and `validate_all.py` run the sampled protocol at its conventional **5,000 users** and full-catalog at 1,000. So the notebook prints SASRec 0.9664 / item-kNN 0.9394 sampled, against 0.9580 / 0.9450 below. **Same code, different user sample — not a discrepancy**, but the same-user figures are the defensible ones for comparisons, which is why they lead.

### Same-user comparison (n = 1,000, identical sample throughout) — `paired_test.py`

Both protocols and both models evaluated on one identical user sample, so every comparison below is apples-to-apples.

| Model | Sampled HR@10 | Full-catalog HR@10 | Inflation |
|---|---|---|---|
| SASRec | 0.9580 | 0.0920 | **10.4×** |
| Item-kNN | 0.9450 | 0.1290 | **7.3×** |

Both models are inflated 7–10×, and *unequally* — SASRec is flattered more.

### The protocol destroys discriminative power

Both models score the same users, so the correct comparison is a paired bootstrap on the per-user difference, not a check on whether marginal intervals overlap. 2,000 resamples:

| Protocol | Difference | 95% CI | p | Verdict |
|---|---|---|---|---|
| Sampled (100 neg) | SASRec − kNN = **+0.0130** | [−0.0010, +0.0260] | ≈0.08 | **indistinguishable** |
| Full catalog | kNN − SASRec = **+0.0370** | [+0.0140, +0.0610] | 0.002 | **separated** |

**This is the finding.** Under the field-standard protocol these two models cannot be told apart — a transformer and a co-occurrence heuristic land within noise of each other, and 951 of 1,000 users are exact ties. Switch to full-catalog evaluation on the *same users* and they separate cleanly, with the **simple baseline ahead**. The point estimate also flips sign (SASRec numerically ahead under sampled, behind under full), though that flip is only statistically established on the full-catalog side.

So the sampled protocol doesn't merely inflate scores — it compresses genuine model differences into noise, which is the more damaging failure. A benchmark that cannot distinguish a transformer from a lookup table cannot be used to choose between them.

NDCG@10 tells the same story full-catalog: kNN − SASRec = **+0.0156**, 95% CI [+0.0018, +0.0288], p=0.028 — significant, though marginal.

### Marginal intervals, for reference (n = 1,000, 200 resamples)

| Model | HR@10 | 95% CI | NDCG@10 | 95% CI |
|---|---|---|---|---|
| **Item-kNN** | **0.1290** | [0.1100, 0.1531] | **0.0641** | [0.0536, 0.0764] |
| SASRec | 0.0920 | [0.0750, 0.1061] | 0.0486 | [0.0394, 0.0595] |

These overlap on NDCG while the paired test on the same data is significant — a clean illustration of why comparing marginal intervals discards the pairing and is needlessly conservative.

On the conventional 5,000-user sample (the notebook's baseline cells):

| Model | HR@10 | NDCG@10 |
|---|---|---|
| Popularity | **0.8496** | 0.5662 |
| Item-kNN | 0.9394 | 0.7590 |
| SASRec | 0.9664 | 0.7654 |

Popularity's number is robust to tie-breaking: pessimistic tie handling (counting all ties against the target) gives 0.8492, a gap of 0.0004 — worth checking because integer popularity counts produce many ties and optimistic tie-breaking would flatter this baseline most. **Recommending globally popular items while ignoring the user entirely puts the correct answer in the top 10 about 85% of the time** — the clearest single sign the sampled protocol isn't measuring what it claims to.

This reproduces the central argument of Krichene & Rendle (KDD 2020) independently, on a different setup.

---

## Limitations

Stated plainly, because they bound what these numbers mean.

**Evaluation uses 1,000 users.** The paired bootstrap establishes the full-catalog ordering on both metrics, but NDCG is marginal (CI lower bound +0.0018, p=0.028) and the HR@10 effect rests on 139 of 1,000 users, the rest being ties where both models miss. More users would tighten both.

**I do not claim a statistically established rank reversal.** The point estimates do flip (SASRec ahead under sampled, behind under full-catalog), but the sampled-protocol difference is not significant (p≈0.08, CI spans zero). The defensible claim is the one stated above: indistinguishable under sampled, separated under full-catalog. Establishing the flip itself would need more users.

**SASRec's training objective matches the protocol it is evaluated under — this is a genuine confound.** SASRec is trained with **one uniformly-sampled negative per position** under binary cross-entropy (the original paper's objective). That is *the same task* as the 100-sampled-negative evaluation: discriminate the true item from randomly drawn items, which are overwhelmingly obscure. It is never trained to discriminate against *hard* negatives — the popular items it must beat under full-catalog ranking. Item-kNN has no training objective at all and so is unaffected.

So there is an alternative explanation for SASRec's full-catalog weakness that has nothing to do with the architecture: **negative-sampling training induces a bias that specifically hurts full-catalog ranking.** I did not test this. Training with many more negatives, or a full softmax over the catalog, would separate the two explanations and is the single most informative next experiment. Until then the honest reading is that the *sampled-negative paradigm as a whole* — training and evaluation together — is what produces the result, which is arguably a broader point than a claim about one model.

**The confidence intervals capture user-sampling variance only, not training variance.** One model, one seed (42), one training run. The paired bootstrap resamples *users* while treating the trained network as fixed, so it says nothing about how much the +0.0370 would move if SASRec were retrained with a different seed. On a comparable setup elsewhere in this portfolio, run-to-run variance from GPU nondeterminism alone was ~0.9 points; the effect here is 3.7 points, so it likely survives, but that is an expectation rather than a measurement. Seed replication is the correct fix.

**The two models get different amounts of history.** SASRec sees up to 200 past items; item-kNN scores from the last 10, over a co-occurrence matrix built with a 5-item window on each user's 50 most recent interactions. Those baseline hyperparameters were not ablated either. This asymmetry runs *against* the finding rather than for it — the simpler model wins on full-catalog ranking while using far less context — but it should be stated rather than left for a reader to notice.

**SASRec was undertrained.** 5 epochs; training loss was still declining (0.4732 → 0.2514) and had not converged. A fully-trained SASRec may well beat item-kNN under full-catalog evaluation. The honest claim is *not* "transformers lose to co-occurrence" — it is **"under this compute budget, a simple baseline outperformed the deep model, and the standard protocol hid that entirely."**

**Hyperparameters were inherited, not tuned** — and not perfectly inherited. Block count, head count, dropout, learning rate and `maxlen` follow the paper's ML-1M configuration; `d=64` and `batch_size=256` are my own unablated choices (the paper uses 50 and 128). `epochs` was a compute-budget decision; early stopping on validation NDCG would be correct and is not implemented.

**Leave-one-out splitting leaks time.** Each user's final interaction is held out regardless of when it occurred, so the model can train on interactions that happened *after* another user's test item. A global temporal split is more realistic.

**MovieLens is explicit ratings, not watch behaviour.** A rating is not a view, and the platform dynamics of an OTT service differ substantially.

---

## What I'd do next

1. **Retrain with many negatives per positive (or a full softmax) and re-run the comparison.** This is the highest-value experiment: it separates "the architecture underperforms" from "negative-sampling training biases the model toward the sampled task", which the current design cannot distinguish
2. Replicate across seeds so the intervals cover training variance, not just user sampling
3. Raise evaluation past 1,000 users — settles whether the sampled-protocol difference is truly null or merely underpowered, and tightens the marginal NDCG result
4. Train to convergence with early stopping on validation NDCG
3. Train to convergence with early stopping on validation NDCG
4. Ablate `maxlen` (50 vs 200) and `n_blocks` (1 vs 2)
5. Global temporal split instead of leave-one-out
6. Session-based reframing — segment histories by inactivity gap and evaluate cross-session continuity

---

## Reproducing

```bash
pip install duckdb torch numpy scipy
```

Open `Project_1.ipynb` and run top to bottom — it downloads MovieLens-25M itself, builds sequences, trains both baselines and SASRec, and reproduces every number in this README except the missing SASRec sampled-negative metric noted above.

Peak memory for sequence building measured at **2.9, 3.9 and 5.0 GB across three Colab machines** running identical code — it depends on the allocator and the machine, so `validate_all.py` asserts only that it stays under 6GB rather than a point value. An earlier Python-list-based builder was OOM-killed on a 12GB machine; no measured peak exists for it, since an OOM kill produces no output.

---

## References

- Kang & McAuley, *Self-Attentive Sequential Recommendation*, ICDM 2018
- Krichene & Rendle, *On Sampled Metrics for Item Recommendation*, KDD 2020
