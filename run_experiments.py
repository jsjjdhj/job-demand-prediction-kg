"""Main experiment runner: reproduces Table 2 (5 models, best hyperparameters).

Trains each of the 5 temporal KG embedding models with the optimal hyperparameters
reported in the paper (Table 3), on the (synthetic) T-JobEdKG, and evaluates
filtered temporal link prediction (Table 2 metrics).

Each model's result is checkpointed to results/ as soon as it finishes, so the
run is resilient to interruption.
"""
from __future__ import annotations
import sys, os, time, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
import torch

torch.set_num_threads(max(1, torch.get_num_threads()))

from data_gen import load_or_generate, time_split, START_DATE, END_DATE
from models import build_model
from training import make_signals, build_filter_index, train_epoch, evaluate
from utils import get_device

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

# Paper Table 3 best hyperparameters (lr, emb_dim, margin, n_neg, s_rep_ratio)
BEST_PARAMS = {
    "DE-DistMult": dict(lr=0.001,   emb_dim=100, margin=1,  n_neg=10, gamma_ratio=0.1),
    "DE-TransE":   dict(lr=0.0001, emb_dim=100, margin=1,  n_neg=40, gamma_ratio=0.1),
    "TA-DistMult":  dict(lr=0.001,  emb_dim=50,  margin=1,  n_neg=10, gamma_ratio=0.1),
    "TA-TransE":   dict(lr=0.001,  emb_dim=50,  margin=20, n_neg=30, gamma_ratio=0.1),
    "Tero":        dict(lr=0.001,  emb_dim=200, margin=10, n_neg=40, gamma_ratio=0.1),  # n_neg reduced from 100 for CPU tractability
}

# Epoch budget per model (CPU-only). Synthetic data has strong learnable signal,
# so a modest number of epochs suffices to reveal the comparative trends.
DEFAULT_EPOCHS = {
    "DE-DistMult": 6, "DE-TransE": 6,
    "TA-DistMult": 6, "TA-TransE": 6,
    "Tero": 4,
}


def run_model(name, train, val, test, n_ent, n_rel, total_days, epochs=None,
              max_eval=15000, device="cpu", seed=0, verbose=True, filter_index=None):
    """Train + evaluate a single model. Returns metrics dict."""
    params = BEST_PARAMS[name]
    epochs = epochs or DEFAULT_EPOCHS[name]
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)

    tr_sig = make_signals(train)
    va_sig = make_signals(val)
    te_sig = make_signals(test)
    print(f"\n{'='*70}\n[{name}] params={params} epochs={epochs}\n{'='*70}", flush=True)

    model = build_model(name, n_ent, n_rel, total_days + 1,
                        emb_dim=params["emb_dim"], gamma_ratio=params["gamma_ratio"],
                        device=device)
    opt = torch.optim.Adam(model.parameters(), lr=params["lr"])
    margin = params["margin"]; n_neg = params["n_neg"]; bsz = 2000

    if filter_index is None:
        print("building filter index (train+val)...", flush=True)
        t0 = time.time()
        tf, hf = build_filter_index(train, val)
        print(f"  filter index built in {time.time()-t0:.0f}s  (tail keys={len(tf)})", flush=True)
    else:
        tf, hf = filter_index

    best_val_mrr = -1.0
    history = []
    val_every = 2  # eval val every N epochs to save time
    for ep in range(epochs):
        t0 = time.time()
        loss = train_epoch(model, opt, train, tr_sig, n_ent, n_neg, margin, bsz,
                           rng, device=device)
        dt = time.time() - t0
        do_val = ((ep + 1) % val_every == 0) or (ep == epochs - 1)
        if do_val:
            vres = evaluate(model, val, va_sig, tf, hf, n_ent, max_eval=3000,
                            device=device, verbose=False)
            print(f"  epoch {ep+1:2d}/{epochs}: loss={loss:.4f}  val_MRR={vres['MRR']:.4f}  "
                  f"val_H@10={vres['Hit@10']:.4f}  ({dt:.0f}s)", flush=True)
            history.append({"epoch": ep+1, "loss": loss, "val_MRR": float(vres["MRR"]),
                             "val_Hit10": float(vres["Hit@10"])})
            if vres["MRR"] > best_val_mrr:
                best_val_mrr = vres["MRR"]
                torch.save({"model": name, "state_dict": model.state_dict(),
                            "params": params, "epoch": ep+1},
                           os.path.join(CKPT_DIR, f"{name.replace('-','_')}.pt"))
        else:
            print(f"  epoch {ep+1:2d}/{epochs}: loss={loss:.4f}  ({dt:.0f}s)", flush=True)
            history.append({"epoch": ep+1, "loss": loss})

    # final test eval with best checkpoint (or last if no val was done)
    ckpt_path = os.path.join(CKPT_DIR, f"{name.replace('-','_')}.pt")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        best_epoch = ckpt["epoch"]
    else:
        best_epoch = epochs
    print(f"[{name}] evaluating on test (best epoch {best_epoch})...", flush=True)
    res = evaluate(model, test, te_sig, tf, hf, n_ent, max_eval=max_eval,
                   device=device, verbose=True)
    # also save final model state for case study (use best)
    torch.save({"model": name, "state_dict": model.state_dict(), "params": params},
               os.path.join(CKPT_DIR, f"{name.replace('-','_')}_final.pt"))
    res["params"] = params
    res["epochs_trained"] = epochs
    res["best_epoch"] = best_epoch
    res["history"] = history
    res["best_val_MRR"] = float(best_val_mrr)
    res = json.loads(json.dumps(res, default=lambda o: float(o) if hasattr(o, "item") else str(o)))
    with open(os.path.join(RESULTS_DIR, f"{name.replace('-','_')}.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"[{name}] DONE -> MRR={res['MRR']:.4f} H@1={res['Hit@1']:.4f} "
          f"H@10={res['Hit@10']:.4f} MR={res['MR']:.1f}", flush=True)
    return res


def build_table2(results):
    """Build the reproduction of paper Table 2."""
    order = ["DE-DistMult", "DE-TransE", "TA-TransE", "Tero", "TA-DistMult"]
    rows = []
    for name in order:
        if name in results:
            r = results[name]
            rows.append({
                "Model": name,
                "Hit@1": round(r["Hit@1"] * 100, 2),
                "Hit@3": round(r["Hit@3"] * 100, 2),
                "Hit@10": round(r["Hit@10"] * 100, 2),
                "MRR": round(r["MRR"] * 100, 2),
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(BEST_PARAMS.keys()))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-eval", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default=None,
                    help="cpu | cuda | auto (default: auto, prefer GPU)")
    args = ap.parse_args()

    device = args.device if args.device and args.device.lower() != "auto" else get_device()
    print(f"[main] device = {device}", flush=True)

    t0 = time.time()
    quads, etypes, tranges, rel2id, id2rel, meta = load_or_generate(seed=42, verbose=True)
    train, val, test = time_split(quads, etypes)
    n_ent = len(etypes); n_rel = len(id2rel)
    total_days = (END_DATE - START_DATE).astype(int)
    print(f"train={len(train)} val={len(val)} test={len(test)} n_ent={n_ent} n_rel={n_rel}")

    # build filter index ONCE (shared across all models/evals) -- saves ~1min/model
    print("building filter index (train+val, shared)...", flush=True)
    t0 = time.time()
    filter_index = build_filter_index(train, val)
    print(f"  filter index built in {time.time()-t0:.0f}s  "
          f"(tail keys={len(filter_index[0])})", flush=True)

    results = {}
    for name in args.models:
        res_path = os.path.join(RESULTS_DIR, f"{name.replace('-','_')}.json")
        if os.path.exists(res_path):
            with open(res_path) as f:
                results[name] = json.load(f)
            print(f"[{name}] found existing result, skipping (delete {res_path} to retrain)",
                  flush=True)
            continue
        epochs = args.epochs
        if epochs is None:
            epochs = DEFAULT_EPOCHS.get(name, 6)
        res = run_model(name, train, val, test, n_ent, n_rel, total_days,
                        epochs=epochs, max_eval=args.max_eval, seed=args.seed,
                        filter_index=filter_index, device=device)
        results[name] = res

    # build Table 2 reproduction
    rows = build_table2(results)
    print("\n" + "=" * 60)
    print("TABLE 2 REPRODUCTION (filtered temporal link prediction, %)")
    print("=" * 60)
    print(f"{'Model':<14}{'Hit@1':>8}{'Hit@3':>8}{'Hit@10':>8}{'MRR':>8}")
    for r in rows:
        print(f"{r['Model']:<14}{r['Hit@1']:>8.2f}{r['Hit@3']:>8.2f}"
              f"{r['Hit@10']:>8.2f}{r['MRR']:>8.2f}")
    print("-" * 46)
    print("\nPaper Table 2 (reference):")
    print("DE-DistMult    54.82  70.54  91.37  65.79")
    print("DE-TransE      48.49  58.30  71.40  56.07")
    print("TA-TransE      61.26  79.56  90.08  71.65")
    print("Tero           48.15  49.53  50.82  49.17")
    print("TA-DistMult    61.77  84.53  95.08  74.20")
    print(f"\nTotal runtime: {time.time()-t0:.0f}s")

    with open(os.path.join(RESULTS_DIR, "table2_reproduction.json"), "w") as f:
        json.dump({"reproduction": rows, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
