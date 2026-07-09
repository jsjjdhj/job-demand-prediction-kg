"""Integration test: load KG, subset, train TA-DistMult 2 epochs, eval. Verify pipeline."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
import torch
from data_gen import load_or_generate, time_split, START_DATE, END_DATE
from models import build_model
from training import make_signals, build_filter_index, train_epoch, evaluate

torch.manual_seed(0)
t0 = time.time()
quads, etypes, tranges, rel2id, id2rel, meta = load_or_generate(seed=42, verbose=True)
print(f"loaded in {time.time()-t0:.0f}s")

train, val, test = time_split(quads, etypes)
print(f"train={len(train)} val={len(val)} test={len(test)}")

# Use a small subset to test the pipeline quickly
rng = np.random.default_rng(0)
n_tr, n_va, n_te = 20000, 4000, 2000
train = train[rng.choice(len(train), n_tr, replace=False)]
val = val[rng.choice(len(val), n_va, replace=False)]
test = test[rng.choice(len(test), n_te, replace=False)]
n_ent = len(etypes)
n_rel = len(id2rel)
TOTAL_DAYS = (END_DATE - START_DATE).astype(int)
print(f"subset: train={len(train)} val={len(val)} test={len(test)} n_ent={n_ent}")

tr_sig = make_signals(train)
te_sig = make_signals(test)
print("building filter index...")
tf, hf = build_filter_index(train, val)
print(f"filter keys: tail={len(tf)} head={len(hf)}")

# train TA-DistMult 2 epochs
device = "cpu"
model = build_model("TA-DistMult", n_ent, n_rel, TOTAL_DAYS + 1, emb_dim=50,
                    gamma_ratio=0.1, device=device)
opt = torch.optim.Adam(model.parameters(), lr=0.001)
trng = np.random.default_rng(1)
print("training 2 epochs...")
for ep in range(2):
    t1 = time.time()
    loss = train_epoch(model, opt, train, tr_sig, n_ent, n_neg=10, margin=1,
                       batch_size=2000, rng=trng, device=device)
    print(f"  epoch {ep}: loss={loss:.4f} ({time.time()-t1:.0f}s)")

print("evaluating...")
res = evaluate(model, test, te_sig, tf, hf, n_ent, max_eval=1000,
               device=device)
print("RESULT:", res)
print("PIPELINE OK")
