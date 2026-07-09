"""Quick smoke test for the 5 TKG models."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
import torch
from models import build_model, normalize_timestamps, precompute_time_tokens, MODEL_CLASSES
from data_gen import START_DATE, END_DATE

N_ENT, N_REL, N_TIME = 100, 3, 50
TOTAL_DAYS = (END_DATE - START_DATE).astype(int)
B = 32
torch.manual_seed(0)
np.random.seed(0)

# fake batch
h = torch.randint(0, N_ENT, (B,))
r = torch.randint(0, N_REL, (B,))
t = torch.randint(0, N_ENT, (B,))
ts = np.random.randint(0, TOTAL_DAYS, B)
ts_norm = torch.tensor(normalize_timestamps(ts, TOTAL_DAYS), dtype=torch.float32)
ts_tokens = torch.tensor(precompute_time_tokens(ts, START_DATE), dtype=torch.long)
ts_idx = torch.tensor(ts, dtype=torch.long)

for name in MODEL_CLASSES:
    m = build_model(name, N_ENT, N_REL, TOTAL_DAYS + 1, emb_dim=50, gamma_ratio=0.1, device="cpu")
    sig = ts_norm if m.kind == "de" else (ts_tokens if m.kind == "ta" else ts_idx)
    s = m.score(h, r, t, sig)
    assert s.shape == (B,), f"{name}: bad shape {s.shape}"
    assert torch.isfinite(s).all(), f"{name}: non-finite scores"
    # backward
    loss = -s.mean() + 0.0
    loss.backward()
    n_grad = sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)
    print(f"{name:12s} score mean={s.mean().item():+.4f}  grad_sum={n_grad:.2f}  params={sum(p.numel() for p in m.parameters()):,}")
print("ALL MODELS OK")
