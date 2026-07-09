"""Training and evaluation for temporal KG embedding models.

Implements:
  * Random-uniform negative sampling (replace head or tail), paper Section 3.2.3
  * Margin-based triplet loss (paper eq 9) with Adam optimizer
  * Filtered temporal link prediction evaluation: MRR, Hit@1/3/10, MR (paper 3.2.4)

Evaluation is memory-efficient: queries are grouped by timestamp so the
all-entity embedding matrix z_all (n_ent x d) is computed once per timestamp
(for DE/Tero) or once total (for TA, static entity embeddings).
"""
from __future__ import annotations
import sys, os, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from models import (build_model, normalize_timestamps, precompute_time_tokens,
                    model_kind)
from data_gen import START_DATE, END_DATE

TOTAL_DAYS = (END_DATE - START_DATE).astype(int)


# ---------------------------------------------------------------------------
# Prepare signal tensors for a split
# ---------------------------------------------------------------------------
def make_signals(quads, start_date=START_DATE):
    """Return the temporal signal tensor needed by each model kind for a split."""
    ts = quads[:, 3].astype(np.int64)
    return {
        "de_norm": torch.tensor(normalize_timestamps(ts, TOTAL_DAYS), dtype=torch.float32),
        "ta_tokens": torch.tensor(precompute_time_tokens(ts, start_date), dtype=torch.long),
        "tero_idx": torch.tensor(ts, dtype=torch.long),
    }


def signal_for(model, signals, idx):
    k = model.kind
    if k == "de":
        return signals["de_norm"][idx]
    if k == "ta":
        return signals["ta_tokens"][idx]
    return signals["tero_idx"][idx]


# ---------------------------------------------------------------------------
# Filter index for filtered ranking (paper: filter against train ∪ val)
# ---------------------------------------------------------------------------
def build_filter_index(quads_train, quads_val):
    """tail_filter[(h,r,ts)] = set of valid tails; head_filter[(r,t,ts)] = set of valid heads."""
    tail_filter = {}
    head_filter = {}
    for quads in (quads_train, quads_val):
        for h, r, t, ts in quads:
            k1 = (int(h), int(r), int(ts))
            s = tail_filter.get(k1)
            if s is None:
                s = set(); tail_filter[k1] = s
            s.add(int(t))
            k2 = (int(r), int(t), int(ts))
            s2 = head_filter.get(k2)
            if s2 is None:
                s2 = set(); head_filter[k2] = s2
            s2.add(int(h))
    return tail_filter, head_filter


# ---------------------------------------------------------------------------
# Negative sampling
# ---------------------------------------------------------------------------
def sample_negatives(h, r, t, n_ent, n_neg, rng, device="cpu"):
    """Random-uniform: replace head or tail of each positive with n_neg random entities."""
    B = h.shape[0]
    # choose which to corrupt (Bernoulli per positive, broadcast across n_neg)
    replace_head = torch.from_numpy(rng.random(B) < 0.5).to(device)         # (B,) bool
    neg_ent = torch.from_numpy(rng.integers(0, n_ent, size=(B, n_neg), dtype=np.int64)).to(device)
    return replace_head, neg_ent


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------
def train_epoch(model, optimizer, quads, signals, n_ent, n_neg, margin,
                batch_size, rng, device="cpu", verbose=False,
                neg_chunk=8000):
    """Train one epoch with margin triplet loss and chunked negative scoring.

    neg_chunk: max negatives scored in one model.score() call (prevents OOM
    on TA models where the LSTM allocates proportionally to batch*n_neg).
    """
    model.train()
    h_all = torch.from_numpy(quads[:, 0].astype(np.int64))
    r_all = torch.from_numpy(quads[:, 1].astype(np.int64))
    t_all = torch.from_numpy(quads[:, 2].astype(np.int64))
    n = quads.shape[0]
    perm = torch.from_numpy(rng.permutation(n))
    total_loss = 0.0
    nb = 0
    bsz = batch_size
    for i in range(0, n, bsz):
        idx = perm[i:i + bsz]
        h = h_all[idx].to(device)
        r = r_all[idx].to(device)
        t = t_all[idx].to(device)
        sig = signal_for(model, signals, idx.numpy()).to(device)
        B = h.shape[0]

        # positive scores
        pos = model.score(h, r, t, sig)

        # negatives: replace head or tail
        replace_head, neg_ent = sample_negatives(h, r, t, n_ent, n_neg, rng, device=device)
        neg_ent = neg_ent.to(device)                       # (B, n_neg)

        # repeat positive indices across n_neg
        h_rep = h.unsqueeze(1).repeat(1, n_neg)            # (B, n_neg)
        r_rep = r.unsqueeze(1).repeat(1, n_neg)
        t_rep = t.unsqueeze(1).repeat(1, n_neg)
        sig_rep = sig.unsqueeze(1).repeat(1, n_neg) if sig.dim() == 1 else \
                  sig.unsqueeze(1).repeat(1, n_neg, 1)
        # apply replacement
        rh = torch.where(replace_head.unsqueeze(1), neg_ent, h_rep)
        rt = torch.where(replace_head.unsqueeze(1), t_rep, neg_ent)
        # flatten to score in chunks (prevents OOM for LSTM-based TA models)
        B2 = B * n_neg
        if sig.dim() == 1:
            rh_f = rh.reshape(B2); r_f = r_rep.reshape(B2)
            rt_f = rt.reshape(B2); sig_f = sig_rep.reshape(B2)
        else:
            rh_f = rh.reshape(B2); r_f = r_rep.reshape(B2)
            rt_f = rt.reshape(B2); sig_f = sig_rep.reshape(B2, sig.shape[-1])
        if B2 <= neg_chunk:
            neg = model.score(rh_f, r_f, rt_f, sig_f)
        else:
            neg_parts = []
            for ci in range(0, B2, neg_chunk):
                ce = min(ci + neg_chunk, B2)
                neg_parts.append(model.score(rh_f[ci:ce], r_f[ci:ce],
                                             rt_f[ci:ce], sig_f[ci:ce]))
            neg = torch.cat(neg_parts)
        neg = neg.view(B, n_neg)

        # margin triplet loss (paper eq 9): max(0, margin - f(pos) + f(neg))
        loss = torch.clamp(margin - pos.unsqueeze(1) + neg, min=0.0).mean()
        optimizer.zero_grad()
        loss.backward()
        # 工程添加：梯度裁剪防止 LSTM 梯度爆炸，论文未提及
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += loss.item()
        nb += 1
    return total_loss / max(1, nb)


# ---------------------------------------------------------------------------
# Evaluation: filtered MRR / Hit@k / MR
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, quads_test, signals, tail_filter, head_filter, n_ent,
             max_eval=20000, device="cpu", verbose=True):
    """Filtered temporal link prediction. Returns dict with MRR, Hit@1/3/10, MR."""
    model.eval()
    kind = model.kind
    n = quads_test.shape[0]
    if n > max_eval:
        rng = np.random.default_rng(123)
        sel = rng.choice(n, size=max_eval, replace=False)
        quads_test = quads_test[sel]
        # rebuild signals for selected subset
        signals = make_signals(quads_test)
        n = max_eval
    if verbose:
        print(f"  [eval] evaluating on {n} quads, model={model.name} ({kind})")

    h_all = torch.from_numpy(quads_test[:, 0].astype(np.int64))
    r_all = torch.from_numpy(quads_test[:, 1].astype(np.int64))
    t_all = torch.from_numpy(quads_test[:, 2].astype(np.int64))
    ts_raw = quads_test[:, 3].astype(np.int64)

    ranks = []
    t0 = time.time()

    # group queries by timestamp for efficiency (DE/Tero compute z_all once per ts)
    unique_ts, ts_inv = np.unique(ts_raw, return_inverse=True)
    ts_inv = ts_inv.astype(np.int64)

    # for TA models entity emb is static -> precompute once
    ta_all_ent = None
    if kind == "ta":
        ta_all_ent = model.ent.weight.detach()      # (n_ent, d)

    for ti, ts_val in enumerate(unique_ts):
        mask = ts_inv == ti
        if not mask.any():
            continue
        idx = np.where(mask)[0]
        h_b = h_all[idx].to(device)
        r_b = r_all[idx].to(device)
        t_b = t_all[idx].to(device)
        Bq = h_b.shape[0]

        # ---- tail prediction: (h, r, ?, ts) ----
        if kind == "de":
            ts_norm = torch.full((Bq,), float(normalize_timestamps(np.array([ts_val]), TOTAL_DAYS)[0]),
                                 device=device)
            zall = model.all_entity_emb_at_ts(ts_norm[0])           # (n_ent, d)
            zh = model.entity_emb_at_ts(h_b, ts_norm)                # (Bq, d)
            r = model.rel(r_b)                                       # (Bq, d)
            if model.name == "DE-TransE":
                scores = -((zh + r).unsqueeze(1) - zall).norm(p=2, dim=-1)   # (Bq, n_ent)
            else:  # DE-DistMult
                scores = (zh.unsqueeze(1) * (r.unsqueeze(1) * zall)).sum(-1)
        elif kind == "ta":
            tokens = signal_for(model, signals, idx).to(device)      # (Bq, 8)
            r = model.relation_emb(r_b, tokens)                      # (Bq, d)
            h = model.ent(h_b)                                       # (Bq, d)
            if model.name == "TA-TransE":
                scores = -((h + r).unsqueeze(1) - ta_all_ent).norm(p=2, dim=-1)
            else:  # TA-DistMult
                scores = (h.unsqueeze(1) * (r.unsqueeze(1) * ta_all_ent)).sum(-1)
        else:  # tero
            ts_t = torch.full((Bq,), int(ts_val), device=device, dtype=torch.long)
            zt_re, zt_im = model.all_entity_emb_at_ts(torch.tensor(int(ts_val), device=device))
            zh_re, zh_im = model.entity_emb_at_ts(h_b, ts_t)
            r_re = model.rel_re(r_b); r_im = model.rel_im(r_b)
            diff_re = zh_re.unsqueeze(1) + r_re.unsqueeze(1) - zt_re
            diff_im = zh_im.unsqueeze(1) + r_im.unsqueeze(1) + zt_im
            scores = -((diff_re ** 2 + diff_im ** 2).sum(-1).sqrt())

        # filtered tail ranking
        for bi in range(Bq):
            sc = scores[bi].clone()
            true_t = int(t_b[bi])
            key = (int(h_b[bi]), int(r_b[bi]), int(ts_val))
            filt = tail_filter.get(key)
            if filt:
                for e in filt:
                    if e != true_t:
                        sc[e] = -1e18
            # rank
            true_sc = sc[true_t]
            rank = int((sc > true_sc).sum().item()) + 1
            ranks.append(rank)

        # ---- head prediction: (?, r, t, ts) ----
        if kind == "de":
            ts_norm = torch.full((Bq,), float(normalize_timestamps(np.array([ts_val]), TOTAL_DAYS)[0]),
                                 device=device)
            zall = model.all_entity_emb_at_ts(ts_norm[0])
            zt = model.entity_emb_at_ts(t_b, ts_norm)
            r = model.rel(r_b)
            if model.name == "DE-TransE":
                scores = -(zall + r.unsqueeze(1) - zt.unsqueeze(1)).norm(p=2, dim=-1)
            else:
                scores = (zall * (r.unsqueeze(1) * zt.unsqueeze(1))).sum(-1)
        elif kind == "ta":
            tokens = signal_for(model, signals, idx).to(device)
            r = model.relation_emb(r_b, tokens)
            t = model.ent(t_b)
            if model.name == "TA-TransE":
                scores = -(ta_all_ent + r.unsqueeze(1) - t.unsqueeze(1)).norm(p=2, dim=-1)
            else:
                scores = (ta_all_ent * (r.unsqueeze(1) * t.unsqueeze(1))).sum(-1)
        else:  # tero
            ts_t = torch.full((Bq,), int(ts_val), device=device, dtype=torch.long)
            zh_re, zh_im = model.all_entity_emb_at_ts(torch.tensor(int(ts_val), device=device))
            zt_re, zt_im = model.entity_emb_at_ts(t_b, ts_t)
            r_re = model.rel_re(r_b); r_im = model.rel_im(r_b)
            diff_re = zh_re + r_re.unsqueeze(1) - zt_re.unsqueeze(1)
            diff_im = zh_im + r_im.unsqueeze(1) + zt_im.unsqueeze(1)
            scores = -((diff_re ** 2 + diff_im ** 2).sum(-1).sqrt())

        for bi in range(Bq):
            sc = scores[bi].clone()
            true_h = int(h_b[bi])
            key = (int(r_b[bi]), int(t_b[bi]), int(ts_val))
            filt = head_filter.get(key)
            if filt:
                for e in filt:
                    if e != true_h:
                        sc[e] = -1e18
            true_sc = sc[true_h]
            rank = int((sc > true_sc).sum().item()) + 1
            ranks.append(rank)

        if verbose and ti % 100 == 0 and ti > 0:
            done = len(ranks) // 2
            print(f"    ts {ti}/{len(unique_ts)}  evaluated~{done} queries  "
                  f"({time.time()-t0:.0f}s)")

    ranks = np.array(ranks)
    mrr = (1.0 / ranks).mean()
    hit1 = (ranks <= 1).mean()
    hit3 = (ranks <= 3).mean()
    hit10 = (ranks <= 10).mean()
    mr = ranks.mean()
    if verbose:
        print(f"  [eval] done {len(ranks)//2} queries in {time.time()-t0:.0f}s")
    return {
        "model": model.name, "MRR": mrr, "Hit@1": hit1, "Hit@3": hit3,
        "Hit@10": hit10, "MR": mr, "n_eval": len(ranks) // 2,
    }
