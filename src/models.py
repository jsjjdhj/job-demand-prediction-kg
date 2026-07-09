"""Temporal Knowledge Graph embedding models.

Faithful implementation of the 5 scoring functions from
Fettach et al. (Skill Demand Forecasting Using TKG Embeddings), Section 3.2:

    DE-TransE   (eq 4):  f = -|| z_h^t + r - z_t^t ||_2          (diachronic entity emb.)
    DE-DistMult (eq 5):  f =  (z_h^t) . (r * z_t^t)              (diachronic entity emb.)
    TA-TransE   (eq 6):  f = -|| h + r_seq - t ||_2              (LSTM relation emb.)
    TA-DistMult (eq 7):  f =   h . (r_seq * t)                   (LSTM relation emb.)
    Tero        (eq 8):  f = -|| z_h^t + r - conj(z_t^t) ||_2    (complex rotation)

All scores are *plausibility* scores: higher = more likely. The triplet loss
(paper eq 9) is  L = sum max(0, margin - f(pos) + f(neg)).

Diachronic embedding (Goel et al. 2020):
    z_e^t[n] = a_e[n] * sigma(w_e[n]*t + b_e[n])   for n in [0, gamma*d)   (temporal)
             = a_e[n]                                for n in [gamma*d, d)   (static)

TA embedding (Garcia-Duran et al. 2018):
    r_seq = (r, T1y..T4y, T1m..T2m, T1d..T2d)  -- 9 tokens
    each token -> d-dim embedding -> LSTM -> last hidden state = r_seq emb.

Tero (Xu et al. 2020b): complex vectors; z_h^t = h (hadamard) t, where t is a
learnable complex temporal embedding per timestamp.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------
def normalize_timestamps(ts_idx, n_total_days):
    """Normalize day-indices to ~[-1, 1] for the diachronic temporal signal."""
    ts = np.asarray(ts_idx, dtype=np.float32)
    return (ts / max(1, n_total_days)) * 2.0 - 1.0


def precompute_time_tokens(ts_idx, start_date):
    """For TA models: convert day-index -> 8 digit tokens (4 year, 2 month, 2 day).
    Returns int array of shape (N, 8) with values in 0..9.
    """
    ts_idx = np.asarray(ts_idx)
    dates = start_date + ts_idx.astype("timedelta64[D]")
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    ymd = dates.astype("datetime64[M]")
    months = (ymd.astype("datetime64[M]").astype(int) % 12) + 1
    days = (dates - ymd + 1).astype(int)

    def digits(x, n):
        x = np.asarray(x).astype(str)
        out = np.zeros((len(x), n), dtype=np.int64)
        for i, s in enumerate(x):
            s = str(s).zfill(n)[-n:]
            for j, c in enumerate(s):
                out[i, j] = int(c)
        return out

    yd = digits(years, 4)
    md = digits(months, 2)
    dd = digits(days, 2)
    return np.concatenate([yd, md, dd], axis=1)  # (N, 8)


# ---------------------------------------------------------------------------
# Base interface
# ---------------------------------------------------------------------------
class TKGModel(nn.Module):
    name = "base"
    # which temporal representation: 'de' (diachronic entity), 'ta' (LSTM relation),
    # 'tero' (complex rotation)
    kind = "none"

    def __init__(self, n_ent, n_rel, n_time, emb_dim, gamma_ratio=0.1, device="cpu"):
        super().__init__()
        self.n_ent = n_ent
        self.n_rel = n_rel
        self.n_time = n_time
        self.emb_dim = emb_dim
        self.gamma_ratio = gamma_ratio

    def score(self, h_idx, r_idx, t_idx, ts_signal):
        """Plausibility score for a batch of quadruples.

        ts_signal: for DE models -> normalized timestamp tensor (B,1) or (B,)
                   for TA models -> time-token tensor (B,8) long
                   for Tero      -> raw timestamp index tensor (B,) long
        """
        raise NotImplementedError


# ---------------------------------------------------------------------------
# DE models (diachronic entity embedding)
# ---------------------------------------------------------------------------
class DEBase(TKGModel):
    kind = "de"

    def __init__(self, n_ent, n_rel, n_time, emb_dim, gamma_ratio=0.1, device="cpu"):
        super().__init__(n_ent, n_rel, n_time, emb_dim, gamma_ratio, device)
        d = emb_dim
        self.t_dim = max(1, int(round(gamma_ratio * d)))
        self.s_dim = d - self.t_dim
        self.ent_a = nn.Embedding(n_ent, d)          # a_e
        self.ent_w = nn.Embedding(n_ent, self.t_dim)
        self.ent_b = nn.Embedding(n_ent, self.t_dim)
        self.rel = nn.Embedding(n_rel, d)
        self._init()

    def _init(self):
        nn.init.xavier_uniform_(self.ent_a.weight)
        nn.init.xavier_uniform_(self.ent_w.weight)
        nn.init.zeros_(self.ent_b.weight)
        nn.init.xavier_uniform_(self.rel.weight)

    def entity_emb_at_ts(self, ent_idx, ts_norm):
        """z_e^t of shape (..., d). ts_norm shape (...,1)."""
        a = self.ent_a(ent_idx)
        w = self.ent_w(ent_idx)
        b = self.ent_b(ent_idx)
        if ts_norm.dim() == 1:
            ts_norm = ts_norm.unsqueeze(-1)
        # broadcast ts over leading dims
        ts = ts_norm.expand(*a.shape[:-1], 1)
        temporal = a[..., :self.t_dim] * torch.tanh(w * ts + b)
        static = a[..., self.t_dim:]
        return torch.cat([temporal, static], dim=-1)

    def all_entity_emb_at_ts(self, ts_norm):
        """(n_ent, d) embeddings for all entities at a single (scalar) timestamp.

        评估时使用：按时间戳分组计算 z_all 矩阵，训练时不需要（训练只计算 batch 内分数）。
        """
        all_idx = torch.arange(self.n_ent, device=next(self.parameters()).device)
        ts = ts_norm.view(1, 1).expand(self.n_ent, 1) if ts_norm.dim() <= 1 else ts_norm
        return self.entity_emb_at_ts(all_idx, ts)


class DETransE(DEBase):
    name = "DE-TransE"

    def score(self, h_idx, r_idx, t_idx, ts_norm):
        zh = self.entity_emb_at_ts(h_idx, ts_norm)
        zt = self.entity_emb_at_ts(t_idx, ts_norm)
        r = self.rel(r_idx)
        return -((zh + r - zt).norm(p=2, dim=-1))


class DEDistMult(DEBase):
    name = "DE-DistMult"

    def score(self, h_idx, r_idx, t_idx, ts_norm):
        zh = self.entity_emb_at_ts(h_idx, ts_norm)
        zt = self.entity_emb_at_ts(t_idx, ts_norm)
        r = self.rel(r_idx)
        return (zh * (r * zt)).sum(dim=-1)


# ---------------------------------------------------------------------------
# TA models (LSTM time-aware relation embedding)
# ---------------------------------------------------------------------------
class TABase(TKGModel):
    kind = "ta"

    def __init__(self, n_ent, n_rel, n_time, emb_dim, gamma_ratio=0.1, device="cpu",
                 n_digits=10):
        super().__init__(n_ent, n_rel, n_time, emb_dim, gamma_ratio, device)
        self.ent = nn.Embedding(n_ent, emb_dim)
        # n_digits=10: 数字词汇表大小(0-9)，用于时间戳的年月日数字 token
        self.tok = nn.Embedding(n_rel + n_digits, emb_dim)
        self.lstm = nn.LSTM(input_size=emb_dim, hidden_size=emb_dim, batch_first=True)
        self._init()

    def _init(self):
        nn.init.xavier_uniform_(self.ent.weight)
        nn.init.xavier_uniform_(self.tok.weight)
        for p in self.lstm.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def relation_emb(self, r_idx, time_tokens):
        """r_seq embedding: (B, d)."""
        digit_tok = time_tokens + self.n_rel              # offset digits by n_rel
        seq = torch.cat([r_idx.unsqueeze(1), digit_tok], dim=1)   # (B, 9)
        emb = self.tok(seq)                              # (B, 9, d)
        out, _ = self.lstm(emb)
        return out[:, -1, :]


class TATransE(TABase):
    name = "TA-TransE"

    def score(self, h_idx, r_idx, t_idx, time_tokens):
        h = self.ent(h_idx); t = self.ent(t_idx)
        r = self.relation_emb(r_idx, time_tokens)
        return -((h + r - t).norm(p=2, dim=-1))


class TADistMult(TABase):
    name = "TA-DistMult"

    def score(self, h_idx, r_idx, t_idx, time_tokens):
        h = self.ent(h_idx); t = self.ent(t_idx)
        r = self.relation_emb(r_idx, time_tokens)
        return (h * (r * t)).sum(dim=-1)


# ---------------------------------------------------------------------------
# Tero (complex space, temporal rotation)
# ---------------------------------------------------------------------------
class Tero(TKGModel):
    kind = "tero"

    def __init__(self, n_ent, n_rel, n_time, emb_dim, gamma_ratio=0.1, device="cpu"):
        super().__init__(n_ent, n_rel, n_time, emb_dim, gamma_ratio, device)
        self.ent_re = nn.Embedding(n_ent, emb_dim)
        self.ent_im = nn.Embedding(n_ent, emb_dim)
        self.rel_re = nn.Embedding(n_rel, emb_dim)
        self.rel_im = nn.Embedding(n_rel, emb_dim)
        self.time_re = nn.Embedding(n_time, emb_dim)
        self.time_im = nn.Embedding(n_time, emb_dim)
        self._init()

    def _init(self):
        for emb in [self.ent_re, self.ent_im, self.rel_re, self.rel_im]:
            nn.init.xavier_uniform_(emb.weight)
        nn.init.uniform_(self.time_re.weight, -0.01, 0.01)
        nn.init.uniform_(self.time_im.weight, -0.01, 0.01)

    @staticmethod
    def _hadamard(a_re, a_im, b_re, b_im):
        re = a_re * b_re - a_im * b_im
        im = a_re * b_im + a_im * b_re
        return re, im

    def entity_emb_at_ts(self, ent_idx, ts_idx):
        """z_e^t = e (hadamard) t, complex. Returns (re, im) each (..., d)."""
        h_re = self.ent_re(ent_idx); h_im = self.ent_im(ent_idx)
        t_re = self.time_re(ts_idx); t_im = self.time_im(ts_idx)
        if t_re.dim() == 1:
            t_re = t_re.unsqueeze(0).expand(h_re.shape[0], -1)
            t_im = t_im.unsqueeze(0).expand(h_im.shape[0], -1)
        return self._hadamard(h_re, h_im, t_re, t_im)

    def all_entity_emb_at_ts(self, ts_idx):
        """(re, im) each (n_ent, d) for all entities at a scalar timestamp.

        评估时使用：按时间戳分组计算 z_all 矩阵，训练时不需要。
        """
        all_idx = torch.arange(self.n_ent, device=next(self.parameters()).device)
        ts = ts_idx.view(1) if ts_idx.dim() == 0 else ts_idx
        return self.entity_emb_at_ts(all_idx, ts)

    def score(self, h_idx, r_idx, t_idx, ts_idx):
        zh_re, zh_im = self.entity_emb_at_ts(h_idx, ts_idx)
        zt_re, zt_im = self.entity_emb_at_ts(t_idx, ts_idx)
        r_re = self.rel_re(r_idx); r_im = self.rel_im(r_idx)
        # f = -|| z_h + r - conj(z_t) || ;  conj(z_t) = (zt_re, -zt_im)
        diff_re = zh_re + r_re - zt_re
        diff_im = zh_im + r_im + zt_im
        return -((diff_re ** 2 + diff_im ** 2).sum(dim=-1).sqrt())


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
MODEL_CLASSES = {
    "DE-TransE": DETransE,
    "DE-DistMult": DEDistMult,
    "TA-TransE": TATransE,
    "TA-DistMult": TADistMult,
    "Tero": Tero,
}


def build_model(name, n_ent, n_rel, n_time, emb_dim, gamma_ratio=0.1, device="cpu"):
    cls = MODEL_CLASSES[name]
    return cls(n_ent, n_rel, n_time, emb_dim, gamma_ratio, device).to(device)


def model_kind(name):
    return MODEL_CLASSES[name].kind
