"""
Closes the two statistical caveats left open by validate_all.py.

Self-contained: rebuilds sequences, loads the checkpoint (or trains and saves
one), then runs both tests. Run it exactly like validate_all.py.

  TEST A -- same-user inflation ratios
      validate_all.py measured the sampled protocol on 5,000 users and the
      full-catalog protocol on 1,000, so the inflation ratios compared
      different user samples. An evaluation specialist will spot that. This
      measures both protocols on the *identical* 1,000 users.

  TEST B -- paired bootstrap under BOTH protocols
      Both models score the same users, so checking whether two marginal CIs
      overlap discards the pairing and is badly conservative. This resamples
      users and recomputes the per-user difference, giving a CI on the
      difference itself -- under the sampled protocol AND under full-catalog
      evaluation. The comparison of those two verdicts is the actual finding:
      the sampled protocol cannot separate the models; full-catalog can.

Runtime ~15 min with a checkpoint, ~50 min if it has to train.
"""

import os
import sys

import numpy as np
import torch

# Works whether this is run as a script or pasted into a notebook cell.
for _p in (os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else None,
           os.getcwd(), "/content"):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from validate_all import (
        SASRec, MAXLEN, DEVICE, CKPT_PATH,
        build_sequences, itemknn_baseline, train_sasrec,
    )
except ModuleNotFoundError:
    raise SystemExit(
        "Could not import validate_all.py.\n"
        "It must sit in the same directory. In Colab, upload BOTH files to /content,\n"
        "then run:  !python paired_test.py"
    )




# =============================================================================
# shared scoring machinery
# =============================================================================

def full_catalog_ranks(score_fn, uids, train, valid, test, n_items):
    """Per-user hit@10 and ndcg@10 under exhaustive ranking."""
    all_items = np.arange(1, n_items + 1)
    hits, ndcgs = [], []
    for uid in uids:
        seq = np.concatenate([train[uid], [valid[uid]]])
        seen = set(seq.tolist())
        target = test[uid]
        cands = all_items[~np.isin(all_items, list(seen - {target}))]
        ti = int(np.where(cands == target)[0][0])
        s = score_fn(seq, cands)
        rank = int((s > s[ti]).sum())
        hits.append(1.0 if rank < 10 else 0.0)
        ndcgs.append(1.0 / np.log2(rank + 2) if rank < 10 else 0.0)
    return np.array(hits), np.array(ndcgs)


def sampled_ranks(score_fn, uids, train, valid, test, n_items, n_neg=100, seed=42):
    """Per-user hit@10 and ndcg@10 under the 100-sampled-negative protocol."""
    rng = np.random.default_rng(seed)
    hits, ndcgs = [], []
    for uid in uids:
        seq = np.concatenate([train[uid], [valid[uid]]])
        seen = set(seq.tolist())
        target = test[uid]
        negs = []
        while len(negs) < n_neg:
            c = int(rng.integers(1, n_items + 1))
            if c not in seen:
                negs.append(c)
        cands = np.array([target] + negs)
        s = score_fn(seq, cands)
        rank = int((s > s[0]).sum())
        hits.append(1.0 if rank < 10 else 0.0)
        ndcgs.append(1.0 / np.log2(rank + 2) if rank < 10 else 0.0)
    return np.array(hits), np.array(ndcgs)


def paired_report(a, b, name, label_a, label_b, rng, n_boot=2000):
    """Bootstrap the mean per-user difference b - a."""
    d = b - a
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())

    print(f"\n  {name}")
    print(f"    {label_a:9} {a.mean():.4f}")
    print(f"    {label_b:9} {b.mean():.4f}")
    print(f"    difference ({label_b} - {label_a}): {d.mean():+.4f}  "
          f"95% CI [{lo:+.4f}, {hi:+.4f}]")
    print(f"    bootstrap p ~ {p:.4f}")
    if lo > 0:
        print(f"    => {label_b} better, CI excludes zero. Claim it.")
    elif hi < 0:
        print(f"    => {label_a} better, CI excludes zero. Claim it.")
    else:
        print(f"    => NOT separable at 95%. Do NOT claim one beats the other.")
    wb, wa = int((d > 0).sum()), int((d < 0).sum())
    print(f"    per-user: {label_b} wins {wb}, {label_a} wins {wa}, tied {len(d)-wa-wb}")
    return d.mean(), lo, hi


# =============================================================================

if __name__ == "__main__":
    print("=" * 68)
    print("PAIRED TESTS -- closing the two open statistical caveats")
    print("=" * 68)

    train, valid, test, n_items = build_sequences()
    knn = itemknn_baseline(train, n_items)

    model = SASRec(n_items).to(DEVICE)
    ckpt = CKPT_PATH if os.path.exists(CKPT_PATH) else (
        "sasrec_5ep.pt" if os.path.exists("sasrec_5ep.pt") else None)
    if ckpt:
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        print(f"\nloaded checkpoint {ckpt}")
    else:
        print("\nno checkpoint, training 5 epochs")
        model, _ = train_sasrec(train, n_items, epochs=5, bs=256)
        torch.save(model.state_dict(), "sasrec_5ep.pt")
        print("saved sasrec_5ep.pt")
    model.eval()

    def sasrec_score(seq, cands):
        s = torch.zeros(MAXLEN, dtype=torch.long)
        seq = seq[-MAXLEN:]
        s[-len(seq):] = torch.tensor(np.asarray(seq))
        with torch.no_grad():
            return model.score_candidates(
                s.unsqueeze(0).to(DEVICE),
                torch.tensor(cands, dtype=torch.long, device=DEVICE)
            ).cpu().numpy()

    # One user sample, used for BOTH protocols and BOTH models.
    rng = np.random.default_rng(42)
    pool = [u for u in test if len(train.get(u, [])) > 0]
    uids = rng.choice(pool, size=min(1000, len(pool)), replace=False)
    print(f"\nevaluating {len(uids)} users -- identical sample throughout")

    print("\nscoring (4 passes: 2 models x 2 protocols)...")
    sas_s_h, sas_s_n = sampled_ranks(sasrec_score, uids, train, valid, test, n_items)
    knn_s_h, knn_s_n = sampled_ranks(knn, uids, train, valid, test, n_items)
    sas_f_h, sas_f_n = full_catalog_ranks(sasrec_score, uids, train, valid, test, n_items)
    knn_f_h, knn_f_n = full_catalog_ranks(knn, uids, train, valid, test, n_items)

    # ---------------- TEST A ----------------
    print("\n" + "-" * 68)
    print("TEST A -- inflation ratios on identical users")
    print("-" * 68)
    print(f"  {'model':10} {'sampled':>9} {'full':>9} {'inflation':>11}")
    for nm, sh, fh in (("SASRec", sas_s_h, sas_f_h), ("Item-kNN", knn_s_h, knn_f_h)):
        infl = sh.mean() / fh.mean() if fh.mean() > 0 else float("nan")
        print(f"  {nm:10} {sh.mean():9.4f} {fh.mean():9.4f} {infl:10.1f}x")
    flip = (sas_s_h.mean() > knn_s_h.mean()) and (sas_f_h.mean() < knn_f_h.mean())
    print(f"\n  point estimates flip direction: {'yes' if flip else 'no'}")
    print("  NOTE: a flip in point estimates is NOT a rank reversal. Whether each")
    print("  side is separable is tested below -- read that before claiming anything.")

    # ---------------- TEST B ----------------
    print("\n" + "-" * 68)
    print("TEST B -- paired bootstrap on the per-user difference")
    print("-" * 68)
    print("\n  --- SAMPLED protocol: can it tell the models apart at all? ---")
    paired_report(knn_s_h, sas_s_h, "HR@10 (sampled)", "Item-kNN", "SASRec", rng)
    print("\n  --- FULL CATALOG ---")
    paired_report(sas_f_h, knn_f_h, "HR@10 (full)", "SASRec", "Item-kNN", rng)
    paired_report(sas_f_n, knn_f_n, "NDCG@10 (full)", "SASRec", "Item-kNN", rng)

    print("\n" + "=" * 68)
    print("A CI on the difference that excludes zero is the claim to report,")
    print("in preference to any statement about marginal intervals overlapping.")
    print("=" * 68)
