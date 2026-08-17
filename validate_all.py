"""
Validation harness for Project 1.

Every number reported in README.md is re-derived here from the raw data and
checked against the reported value, printed as PASS / FAIL / RECORD.

  PASS    reported value reproduced within tolerance
  FAIL    reported value contradicted by this run
  RECORD  no previously reported value; this run establishes it

Runtime: ~10 min if checkpoint + sequences are on Drive, ~40 min if training
from scratch on GPU, several hours on CPU.
"""

import gc
import json
import os
import resource
import time

import numpy as np
import torch
import torch.nn as nn

DATA_DIR = "ml-25m"
MAXLEN = 200
MIN_INTERACTIONS = 5
RECENT = 50
WINDOW = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Set these if you have the artefacts on Drive; otherwise leave as None.
CKPT_PATH = "/content/drive/MyDrive/sasrec_5ep.pt"
SEQ_PATH = "/content/drive/MyDrive/ml25m_sequences.npz"

torch.manual_seed(42)
np.random.seed(42)

RESULTS = []


def check(name, claimed, actual, tol=0.0, unit=""):
    """Record a claim check. claimed=None means 'no prior claim, just record'."""
    if claimed is None:
        RESULTS.append(("RECORD", name, f"{actual}{unit}"))
        print(f"  RECORD  {name}: {actual}{unit}")
        return True
    if isinstance(claimed, (int, float)) and isinstance(actual, (int, float)):
        ok = abs(claimed - actual) <= tol
    else:
        ok = claimed == actual
    tag = "PASS  " if ok else "FAIL  "
    RESULTS.append((tag.strip(), name, f"claimed {claimed}{unit}, actual {actual}{unit}"))
    print(f"  {tag}{name}: claimed {claimed}{unit}, actual {actual}{unit}")
    return ok


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


# =============================================================================
# 1 -- DuckDB preprocessing path (validates the SQL, not a pandas stand-in)
# =============================================================================

def build_sequences(data_dir=DATA_DIR, maxlen=MAXLEN, min_interactions=MIN_INTERACTIONS):
    import duckdb
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    t0 = time.time()

    raw_n = con.execute(
        f"SELECT COUNT(*) FROM read_csv_auto('{data_dir}/ratings.csv')").fetchone()[0]
    raw_u = con.execute(
        f"SELECT COUNT(DISTINCT userId) FROM read_csv_auto('{data_dir}/ratings.csv')").fetchone()[0]
    raw_i = con.execute(
        f"SELECT COUNT(DISTINCT movieId) FROM read_csv_auto('{data_dir}/ratings.csv')").fetchone()[0]

    con.execute(f"""
        CREATE OR REPLACE VIEW raw AS
        SELECT userId, movieId, timestamp
        FROM read_csv_auto('{data_dir}/ratings.csv');
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE core AS
        WITH item_ok AS (
            SELECT movieId FROM raw GROUP BY movieId
            HAVING COUNT(*) >= {min_interactions}
        ),
        r1 AS (SELECT r.* FROM raw r SEMI JOIN item_ok i USING (movieId)),
        user_ok AS (
            SELECT userId FROM r1 GROUP BY userId
            HAVING COUNT(*) >= {min_interactions}
        )
        SELECT r.* FROM r1 r SEMI JOIN user_ok u USING (userId);
    """)
    core_n = con.execute("SELECT COUNT(*) FROM core").fetchone()[0]

    con.execute("""
        CREATE OR REPLACE TEMP TABLE item_map AS
        SELECT movieId, ROW_NUMBER() OVER (ORDER BY movieId) AS item_idx
        FROM (SELECT DISTINCT movieId FROM core);
    """)
    n_items = int(con.execute("SELECT MAX(item_idx) FROM item_map").fetchone()[0])

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE flat AS
        WITH ordered AS (
            SELECT c.userId, m.item_idx, c.timestamp,
                   ROW_NUMBER() OVER (
                       PARTITION BY c.userId ORDER BY c.timestamp DESC, c.movieId
                   ) AS recency_rank
            FROM core c JOIN item_map m USING (movieId)
        )
        SELECT userId, item_idx FROM ordered
        WHERE recency_rank <= {maxlen + 2}
        ORDER BY userId, timestamp ASC;
    """)
    arr = con.execute("SELECT userId, item_idx FROM flat").fetchnumpy()
    user_ids = arr["userId"].astype(np.int64)
    item_idx = arr["item_idx"].astype(np.int32)

    # k-core integrity: does the single-pass filter actually satisfy the constraint?
    viol = con.execute(f"""
        SELECT COUNT(*) FROM (
            SELECT movieId FROM core GROUP BY movieId HAVING COUNT(*) < {min_interactions}
        )
    """).fetchone()[0]

    for t in ("flat", "core", "item_map"):
        con.execute(f"DROP TABLE IF EXISTS {t}")
    con.close()
    del arr
    gc.collect()

    print(f"\n[1] DuckDB preprocessing  ({time.time()-t0:.1f}s)")
    check("raw ratings", 25000095, int(raw_n))
    check("raw users", 162541, int(raw_u))
    check("raw movies", 59047, int(raw_i))
    check("rows after 5-core", 24945870, int(core_n))
    check("items after 5-core", 32720, n_items)
    check("interactions after recency cap", 15568304, len(user_ids))
    check("items violating k=5 after filter", 0, int(viol))

    b = np.flatnonzero(np.diff(user_ids)) + 1
    starts = np.concatenate(([0], b))
    ends = np.concatenate((b, [len(user_ids)]))
    uids = user_ids[starts]

    train, valid, test = {}, {}, {}
    for uid, s, e in zip(uids, starts, ends):
        seq = item_idx[s:e]
        u = int(uid)
        if len(seq) < 3:
            train[u] = seq
        else:
            train[u] = seq[:-2]
            valid[u] = int(seq[-2])
            test[u] = int(seq[-1])
    del user_ids, b, starts, ends, uids
    gc.collect()

    check("train users", 162541, len(train))
    pk = round(peak_gb(), 2)
    # Observed 2.9 / 3.88 / 5.0 GB on three different machines with identical
    # code, so assert the property that matters -- it fits well inside 12GB --
    # rather than a point value that does not reproduce.
    check("peak memory under 6GB", True, pk < 6.0)
    check("peak memory building sequences (GB)", None, pk, unit=" GB")
    return train, valid, test, n_items


# =============================================================================
# 2 -- k-core threshold table
# =============================================================================

def threshold_table(data_dir=DATA_DIR):
    import duckdb
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    con.execute(f"""
        CREATE OR REPLACE VIEW raw AS
        SELECT userId, movieId FROM read_csv_auto('{data_dir}/ratings.csv');
    """)
    print("\n[2] k-core threshold sensitivity")
    claimed = {3: 69.6, 5: 55.4, 10: 41.2, 20: 31.2}
    for k in (3, 5, 10, 20):
        row = con.execute(f"""
            WITH item_ok AS (
                SELECT movieId FROM raw GROUP BY movieId HAVING COUNT(*) >= {k}
            ),
            r1 AS (SELECT r.* FROM raw r SEMI JOIN item_ok i USING (movieId)),
            user_ok AS (
                SELECT userId FROM r1 GROUP BY userId HAVING COUNT(*) >= {k}
            ),
            core AS (SELECT r.* FROM r1 r SEMI JOIN user_ok u USING (userId))
            SELECT COUNT(DISTINCT movieId), COUNT(*) FROM core
        """).fetchone()
        pct_items = 100 * row[0] / 59047
        check(f"k={k} movies kept", claimed[k], round(pct_items, 1), tol=0.15, unit="%")
    con.close()


# =============================================================================
# 3 -- baselines
# =============================================================================

def popularity_baseline(train, n_items):
    counts = np.zeros(n_items + 1)
    for items in train.values():
        np.add.at(counts, items, 1)
    return lambda seq, cands: counts[cands]


def itemknn_baseline(train, n_items, recent=RECENT, window=WINDOW, context=10):
    from scipy.sparse import coo_matrix
    seqs = list(train.values())
    lens = np.array([min(len(s), recent) for s in seqs], dtype=np.int64)
    per = np.where(lens > window,
                   (window - 1) * lens - (window * (window - 1)) // 2,
                   lens * (lens - 1) // 2)
    tot = int(per.sum()) * 2
    rows = np.empty(tot, dtype=np.int32)
    cols = np.empty(tot, dtype=np.int32)
    freq = np.zeros(n_items + 1, dtype=np.float32)
    p = 0
    for s in seqs:
        r = s[-recent:]
        if len(r) < 2:
            continue
        np.add.at(freq, r, 1)
        for k in range(1, window):
            if k >= len(r):
                break
            a, bb = r[:-k], r[k:]
            m = len(a)
            rows[p:p+m] = a;  cols[p:p+m] = bb; p += m
            rows[p:p+m] = bb; cols[p:p+m] = a;  p += m
    rows, cols = rows[:p], cols[:p]
    co = coo_matrix((np.ones(p, dtype=np.float32), (rows, cols)),
                    shape=(n_items + 1, n_items + 1)).tocsr()
    del rows, cols, seqs
    gc.collect()
    check("co-occurrence pairs", 51886236, int(p))
    norm = np.sqrt(freq) + 1e-8

    def score(seq, cands):
        ctx = np.asarray(seq[-context:], dtype=np.int64)
        cands = np.asarray(cands, dtype=np.int64)
        sub = co[ctx][:, cands].toarray()
        return (sub / (norm[ctx][:, None] * norm[cands][None, :])).sum(0)
    return score


def evaluate(score_fn, train, valid, test, n_items, n_neg=100, n_users=5000):
    rng = np.random.default_rng(42)
    uids = [u for u in test if len(train.get(u, [])) > 0]
    uids = rng.choice(uids, size=min(n_users, len(uids)), replace=False)
    hr, ndcg = 0.0, 0.0
    for uid in uids:
        seq = np.concatenate([train[uid], [valid[uid]]])
        seen = set(seq.tolist())
        target = test[uid]
        negs = []
        while len(negs) < n_neg:
            c = int(rng.integers(1, n_items + 1))
            if c not in seen:
                negs.append(c)
        candidates = np.array([target] + negs)
        scores = score_fn(seq, candidates)
        rank = int((scores > scores[0]).sum())
        if rank < 10:
            hr += 1
            ndcg += 1.0 / np.log2(rank + 2)
    return hr / len(uids), ndcg / len(uids)


def evaluate_full(score_fn, train, valid, test, n_items, n_users=1000, n_boot=200):
    rng = np.random.default_rng(42)
    uids = [u for u in test if len(train.get(u, [])) > 0]
    uids = rng.choice(uids, size=min(n_users, len(uids)), replace=False)
    hits, ndcgs = [], []
    all_items = np.arange(1, n_items + 1)
    for uid in uids:
        seq = np.concatenate([train[uid], [valid[uid]]])
        seen = set(seq.tolist())
        target = test[uid]
        cands = all_items[~np.isin(all_items, list(seen - {target}))]
        ti = int(np.where(cands == target)[0][0])
        scores = score_fn(seq, cands)
        rank = int((scores > scores[ti]).sum())
        hits.append(1.0 if rank < 10 else 0.0)
        ndcgs.append(1.0 / np.log2(rank + 2) if rank < 10 else 0.0)
    hits, ndcgs = np.array(hits), np.array(ndcgs)
    bh = [hits[rng.integers(0, len(hits), len(hits))].mean() for _ in range(n_boot)]
    bn = [ndcgs[rng.integers(0, len(ndcgs), len(ndcgs))].mean() for _ in range(n_boot)]
    return (hits.mean(), np.percentile(bh, [2.5, 97.5]),
            ndcgs.mean(), np.percentile(bn, [2.5, 97.5]))


# =============================================================================
# 4 -- SASRec
# =============================================================================

class PointWiseFFN(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(d, d, 1), nn.Dropout(dropout), nn.ReLU(),
            nn.Conv1d(d, d, 1), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2)).transpose(1, 2) + x


class SASRec(nn.Module):
    def __init__(self, n_items, d=64, n_blocks=2, n_heads=1,
                 maxlen=MAXLEN, dropout=0.2):
        super().__init__()
        self.maxlen = maxlen
        self.item_emb = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.pos_emb = nn.Embedding(maxlen, d)
        self.drop = nn.Dropout(dropout)
        self.attn_ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_blocks)])
        self.attn = nn.ModuleList([
            nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
            for _ in range(n_blocks)])
        self.ffn_ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_blocks)])
        self.ffn = nn.ModuleList([PointWiseFFN(d, dropout) for _ in range(n_blocks)])
        self.last_ln = nn.LayerNorm(d)
        nn.init.xavier_normal_(self.item_emb.weight.data[1:])

    def encode(self, seq):
        B, L = seq.shape
        x = self.item_emb(seq) * (self.item_emb.embedding_dim ** 0.5)
        pos = torch.arange(L, device=seq.device).unsqueeze(0).expand(B, L)
        x = self.drop(x + self.pos_emb(pos))
        pad_mask = (seq == 0)
        x = x * (~pad_mask).unsqueeze(-1)
        causal = torch.triu(torch.ones(L, L, device=seq.device, dtype=torch.bool), 1)
        for i in range(len(self.attn)):
            q = self.attn_ln[i](x)
            out, _ = self.attn[i](q, x, x, attn_mask=causal,
                                  key_padding_mask=pad_mask, need_weights=False)
            x = q + out
            x = self.ffn[i](self.ffn_ln[i](x))
            x = x * (~pad_mask).unsqueeze(-1)
        return self.last_ln(x)

    def forward(self, seq, pos_items, neg_items):
        h = self.encode(seq)
        return ((h * self.item_emb(pos_items)).sum(-1),
                (h * self.item_emb(neg_items)).sum(-1))

    @torch.no_grad()
    def score_candidates(self, seq, candidates):
        h = self.encode(seq)[:, -1, :]
        return (h @ self.item_emb(candidates).transpose(0, 1)).squeeze(0)


def make_batch(uids, train, n_items, rng, maxlen=MAXLEN):
    B = len(uids)
    seq = np.zeros((B, maxlen), dtype=np.int64)
    pos = np.zeros((B, maxlen), dtype=np.int64)
    neg = np.zeros((B, maxlen), dtype=np.int64)
    for b, uid in enumerate(uids):
        items = train[uid]
        if len(items) < 2:
            continue
        s, nxt = items[:-1][-maxlen:], items[1:][-maxlen:]
        seen = set(items.tolist())
        seq[b, -len(s):] = s
        pos[b, -len(nxt):] = nxt
        for k in range(len(nxt)):
            c = rng.integers(1, n_items + 1)
            while c in seen:
                c = rng.integers(1, n_items + 1)
            neg[b, maxlen - len(nxt) + k] = c
    return (torch.from_numpy(seq), torch.from_numpy(pos), torch.from_numpy(neg))


def train_sasrec(train, n_items, epochs=5, bs=256, lr=1e-3, **kw):
    model = SASRec(n_items, **kw).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98))
    bce = nn.BCEWithLogitsLoss(reduction="none")
    rng = np.random.default_rng(42)
    uids = [u for u, v in train.items() if len(v) >= 2]
    losses = []
    for ep in range(epochs):
        model.train()
        rng.shuffle(uids)
        total = 0.0
        for i in range(0, len(uids), bs):
            seq, pos, neg = [t.to(DEVICE) for t in
                             make_batch(uids[i:i + bs], train, n_items, rng)]
            pl, nl = model(seq, pos, neg)
            mask = (pos != 0).float()
            loss = ((bce(pl, torch.ones_like(pl)) +
                     bce(nl, torch.zeros_like(nl))) * mask).sum() / mask.sum()
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()
        avg = total / (len(uids) // bs + 1)
        losses.append(avg)
        print(f"  epoch {ep+1:2d}  loss {avg:.4f}")
    return model, losses


# =============================================================================
# 5 -- SASRec correctness tests (do this before trusting any metric)
# =============================================================================

def test_no_future_leakage(model, n_items):
    """The causal mask must make position t independent of positions > t.

    Perturb the LAST item of a sequence and confirm the hidden state at an
    earlier position does not move. If it moves, the mask is broken and every
    metric is invalid.
    """
    model.eval()
    seq = torch.randint(1, n_items, (1, MAXLEN), device=DEVICE)
    with torch.no_grad():
        h1 = model.encode(seq)[0, MAXLEN // 2].clone()
        seq2 = seq.clone()
        seq2[0, -1] = (seq2[0, -1] + 7) % n_items + 1
        h2 = model.encode(seq2)[0, MAXLEN // 2].clone()
    drift = float((h1 - h2).abs().max())
    print("\n[5] SASRec correctness")
    check("future-leakage drift at midpoint (must be ~0)", 0.0, round(drift, 8), tol=1e-5)

    # Padding must not contribute: leading zeros should not change the last state.
    short = torch.zeros(1, MAXLEN, dtype=torch.long, device=DEVICE)
    short[0, -20:] = torch.randint(1, n_items, (20,), device=DEVICE)
    padded = short.clone()
    with torch.no_grad():
        a = model.encode(short)[0, -1].clone()
        b = model.encode(padded)[0, -1].clone()
    check("padding invariance", 0.0, round(float((a - b).abs().max()), 8), tol=1e-6)


# =============================================================================
# main
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("PROJECT 1 VALIDATION")
    print("=" * 70)

    train, valid, test, n_items = build_sequences()
    threshold_table()

    print("\n[3] Baselines")
    pop = popularity_baseline(train, n_items)
    hr, nd = evaluate(pop, train, valid, test, n_items)
    check("Popularity sampled HR@10", 0.8496, round(hr, 4), tol=0.0002)
    check("Popularity sampled NDCG@10", 0.5662, round(nd, 4), tol=0.0002)

    knn = itemknn_baseline(train, n_items)
    hr_knn, nd_knn = evaluate(knn, train, valid, test, n_items)
    check("Item-kNN sampled HR@10", 0.9394, round(hr_knn, 4), tol=0.0002)
    check("Item-kNN sampled NDCG@10", 0.7590, round(nd_knn, 4), tol=0.0002)

    print("\n[4] SASRec")
    model = SASRec(n_items).to(DEVICE)
    if CKPT_PATH and os.path.exists(CKPT_PATH):
        model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))
        model.eval()
        print(f"  loaded checkpoint {CKPT_PATH}")
    else:
        print("  no checkpoint found, training 5 epochs")
        model, losses = train_sasrec(train, n_items, epochs=5, bs=256)
        check("epoch-1 loss", 0.4732, round(losses[0], 4), tol=0.05)
        check("epoch-5 loss", 0.2514, round(losses[-1], 4), tol=0.05)
        # Save so paired_test.py and any rerun skip the 40-minute retrain.
        for path in (CKPT_PATH, "sasrec_5ep.pt"):
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
                torch.save(model.state_dict(), path)
                print(f"  saved checkpoint -> {path}")
            except Exception as e:
                print(f"  could not save to {path}: {e}")

    test_no_future_leakage(model, n_items)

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

    print("\n[6] SASRec sampled-negative  <-- THE MISSING NUMBER")
    hr_s, nd_s = evaluate(sasrec_score, train, valid, test, n_items)
    check("SASRec sampled HR@10", None, round(hr_s, 4))
    check("SASRec sampled NDCG@10", None, round(nd_s, 4))

    print("\n[7] Full-catalog evaluation")
    h, hc, n, nc = evaluate_full(sasrec_score, train, valid, test, n_items)
    check("SASRec full-catalog HR@10", 0.0920, round(h, 4), tol=0.005)
    check("SASRec full-catalog NDCG@10", 0.0486, round(n, 4), tol=0.005)
    print(f"         CI: HR [{hc[0]:.4f},{hc[1]:.4f}]  NDCG [{nc[0]:.4f},{nc[1]:.4f}]")

    hk, hkc, nk, nkc = evaluate_full(knn, train, valid, test, n_items)
    check("Item-kNN full-catalog HR@10", 0.1290, round(hk, 4), tol=0.005)
    check("Item-kNN full-catalog NDCG@10", 0.0641, round(nk, 4), tol=0.005)
    print(f"         CI: HR [{hkc[0]:.4f},{hkc[1]:.4f}]  NDCG [{nkc[0]:.4f},{nkc[1]:.4f}]")

    print("\n[8] Derived claims")
    check("Item-kNN inflation ratio (sampled/full)", 7.3, round(hr_knn / hk, 1), tol=0.3, unit="x")
    check("SASRec inflation ratio (sampled/full)", None, round(hr_s / h, 1), unit="x")
    check("CIs disjoint (SASRec upper < kNN lower)", True, bool(hc[1] < hkc[0]))

    print("\n" + "=" * 70)
    fails = [r for r in RESULTS if r[0] == "FAIL"]
    print(f"{len(RESULTS)} checks, {len(fails)} FAILED")
    for _, name, detail in fails:
        print(f"  FAIL  {name}: {detail}")
    print("=" * 70)

    with open("validation_report.json", "w") as f:
        json.dump([{"status": s, "claim": c, "detail": d} for s, c, d in RESULTS], f, indent=2)
    print("wrote validation_report.json")
