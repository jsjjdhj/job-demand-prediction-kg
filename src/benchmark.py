"""Benchmark: 1 full epoch on real 877K train set for DE-DistMult + TA-DistMult + Tero.

与 pipeline_test.py 的区别：
  - benchmark.py: 全量训练集 1 epoch，测量各模型训练耗时（性能基准）
  - pipeline_test.py: 20K 子集 2 epoch + 评估，验证端到端流程正确性

两者目的不同，不宜合并。
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np, torch
from data_gen import load_or_generate, time_split, START_DATE, END_DATE
from models import build_model
from training import make_signals, train_epoch

torch.manual_seed(0); np.random.seed(0)
quads, etypes, tranges, rel2id, id2rel, meta = load_or_generate(seed=42, verbose=False)
train, val, test = time_split(quads, etypes)
n_ent = len(etypes); n_rel = len(id2rel)
TD = (END_DATE - START_DATE).astype(int)
tr_sig = make_signals(train)
rng = np.random.default_rng(1)

for name, d, nneg in [("DE-DistMult", 100, 10), ("TA-DistMult", 50, 10), ("Tero", 200, 100)]:
    m = build_model(name, n_ent, n_rel, TD + 1, d, 0.1, "cpu")
    opt = torch.optim.Adam(m.parameters(), lr=0.001)
    t0 = time.time()
    loss = train_epoch(m, opt, train, tr_sig, n_ent, n_neg=nneg, margin=1,
                       batch_size=2000, rng=rng, device="cpu")
    print(f"{name:12s} d={d} n_neg={nneg}: 1 epoch = {time.time()-t0:.0f}s  loss={loss:.4f}")
