"""Hyperparameter analysis reproducing paper Figures 8, 9, 10.

Plots the average filtered MRR of the 4 real-space models under varying:
  Fig 8: number of negative examples (n_neg in {10, 30, 40})
  Fig 9: batch size ({2000, 4000})
  Fig 10: embedding dimension ({50, 100, 150, 200})

To keep the study tractable on CPU, each config is trained on a fixed subset of
the training data for a small number of epochs. The *relative* trends (the
quantity the figures illustrate) are preserved.
"""
from __future__ import annotations
import sys, os, time, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_gen import load_or_generate, time_split, START_DATE, END_DATE
from models import build_model
from training import make_signals, build_filter_index, train_epoch, evaluate
from utils import get_device

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# Table 3 best params (baseline for each model)
BASE = {
    "TA-TransE":   dict(lr=0.001,  emb_dim=50,  margin=20, n_neg=30),
    "TA-DistMult":  dict(lr=0.001,  emb_dim=50,  margin=1,  n_neg=10),
    "DE-TransE":   dict(lr=0.0001, emb_dim=100, margin=1,  n_neg=40),
    "DE-DistMult": dict(lr=0.001,  emb_dim=100, margin=1,  n_neg=10),
}
GAMMA = 0.1

# axes
N_NEGS = [10, 30, 40]
B_SIZES = [1000, 2000, 4000, 8000]
EMB_DIMS = [50, 100, 150, 200]
MODEL_ORDER = ["TA-TransE", "TA-DistMult", "DE-TransE", "DE-DistMult"]
COLORS = {"TA-TransE": "#e41a1c", "TA-DistMult": "#377eb8",
          "DE-TransE": "#4daf4a", "DE-DistMult": "#984ea3"}


def train_config(model_name, train, val, n_ent, n_rel, total_days, filter_index,
                 overrides, epochs, subset_size, seed=0, device="cpu"):
    p = dict(BASE[model_name]); p.update(overrides)
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    # subset for tractability
    if subset_size and len(train) > subset_size:
        sel = rng.choice(len(train), subset_size, replace=False)
        tr = train[sel]
    else:
        tr = train
    tr_sig = make_signals(tr)
    va_sig = make_signals(val[:5000])
    model = build_model(model_name, n_ent, n_rel, total_days + 1,
                        emb_dim=p["emb_dim"], gamma_ratio=GAMMA, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
    for _ in range(epochs):
        train_epoch(model, opt, tr, tr_sig, n_ent, p["n_neg"], p["margin"],
                    p.get("batch_size", 2000), rng, device=device)
    tf, hf = filter_index
    res = evaluate(model, val, va_sig, tf, hf, n_ent, max_eval=3000,
                   device=device, verbose=False)
    return float(res["MRR"])


def run_axis(axis_name, models, overrides_fn, epochs, subset_size, filter_index,
             train, val, n_ent, n_rel, total_days, device="cpu"):
    cache = os.path.join(RESULTS_DIR, f"hyperparam_{axis_name}.json")
    if os.path.exists(cache):
        print(f"[{axis_name}] loading cached results", flush=True)
        with open(cache) as f:
            return json.load(f)
    results = {m: [] for m in models}
    for m in models:
        for ov in overrides_fn(m):
            t0 = time.time()
            mrr = train_config(m, train, val, n_ent, n_rel, total_days, filter_index,
                               ov, epochs, subset_size, device=device)
            print(f"  [{axis_name}] {m:12s} {ov} -> MRR={mrr:.4f}  ({time.time()-t0:.0f}s)",
                  flush=True)
            results[m].append({"override": ov, "MRR": mrr})
    with open(cache, "w") as f:
        json.dump(results, f, indent=2)
    return results


def plot_axis(axis_name, results, xvals, xlabel, fname):
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in MODEL_ORDER:
        if m not in results:
            continue
        ys = [r["MRR"] for r in results[m]]
        ax.plot(xvals, ys, marker="o", linewidth=2, label=m, color=COLORS[m])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Average filtered MRR")
    ax.set_title(f"Effect of {xlabel} on model performance (Fig reproduction: {axis_name})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    p = os.path.join(FIG_DIR, fname)
    plt.savefig(p, dpi=120)
    print(f"saved {p}", flush=True)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--subset", type=int, default=150000)
    ap.add_argument("--device", type=str, default=None,
                    help="cpu | cuda | auto (default: auto, prefer GPU)")
    args = ap.parse_args()

    device = args.device if args.device and args.device.lower() != "auto" else get_device()
    print(f"[main] device = {device}", flush=True)

    quads, etypes, tranges, rel2id, id2rel, meta = load_or_generate(seed=42, verbose=False)
    train, val, test = time_split(quads, etypes)
    n_ent = len(etypes); n_rel = len(id2rel)
    td = (END_DATE - START_DATE).astype(int)
    print("building filter index...", flush=True)
    fi = build_filter_index(train, val)

    print("\n=== Fig 8: number of negative examples ===", flush=True)
    r8 = run_axis("n_neg", MODEL_ORDER, lambda m: [{"n_neg": n} for n in N_NEGS],
                  args.epochs, args.subset, fi, train, val, n_ent, n_rel, td, device=device)
    plot_axis("n_neg", r8, N_NEGS, "number of negatives (n_neg)", "fig8_n_neg.png")

    print("\n=== Fig 9: batch size ===", flush=True)
    r9 = run_axis("batch_size", MODEL_ORDER,
                  lambda m: [{"batch_size": b, "n_neg": BASE[m]["n_neg"]} for b in B_SIZES],
                  args.epochs, args.subset, fi, train, val, n_ent, n_rel, td, device=device)
    plot_axis("batch_size", r9, B_SIZES, "batch size", "fig9_batch_size.png")

    print("\n=== Fig 10: embedding dimension ===", flush=True)
    r10 = run_axis("emb_dim", MODEL_ORDER,
                   lambda m: [{"emb_dim": d} for d in EMB_DIMS],
                   args.epochs, args.subset, fi, train, val, n_ent, n_rel, td, device=device)
    plot_axis("emb_dim", r10, EMB_DIMS, "embedding dimension", "fig10_emb_dim.png")
    print("\nhyperparameter analysis done ->", FIG_DIR)


if __name__ == "__main__":
    main()
