import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
import torch

torch.set_num_threads(max(1, torch.get_num_threads()))
from data_gen import load_or_generate, time_split, START_DATE, END_DATE
from models import build_model
from training import make_signals, train_epoch

TOTAL_DAYS = (END_DATE - START_DATE).astype(int)

quads, etypes, tranges, rel2id, id2rel, meta = load_or_generate(seed=42, verbose=False)
train, val, test = time_split(quads, etypes)
n_ent = len(etypes); n_rel = len(id2rel)
print(f"train={len(train)} n_ent={n_ent} n_rel={n_rel}")

CONFIGS = [
    ("DE-DistMult", dict(lr=0.001,   emb_dim=100, margin=1,  n_neg=10, gamma_ratio=0.1)),
    ("TA-DistMult",  dict(lr=0.001,  emb_dim=50,  margin=1,  n_neg=10, gamma_ratio=0.1)),
    ("Tero",        dict(lr=0.001,  emb_dim=200, margin=10, n_neg=40, gamma_ratio=0.1)),
]

devices = ["cpu"]
if torch.cuda.is_available():
    devices.append("cuda")

for dev in devices:
    print(f"\n===== {dev} =====")
    for name, p in CONFIGS:
        torch.manual_seed(0); np.random.seed(0)
        rng = np.random.default_rng(0)
        sig = make_signals(train)
        model = build_model(name, n_ent, n_rel, TOTAL_DAYS+1,
                            emb_dim=p["emb_dim"], gamma_ratio=p["gamma_ratio"], device=dev)
        opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
        # warmup on GPU
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        loss = train_epoch(model, opt, train, sig, n_ent, p["n_neg"], p["margin"],
                           2000, rng, device=dev)
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        print(f"  {name:14s} 1 epoch: {dt:6.1f}s  loss={loss:.4f}", flush=True)
