"""Case-study visualizations reproducing paper Figures 4-7.

Uses the trained TA-DistMult (best model) to infer skill-demand scores over time:
  Fig 4: temporal evolution of "data analysis" skill for a consulting IT job
  Fig 5: temporal evolution of "Java" skill for the same job
  Fig 6: heatmap of top skills for "Production Leader" over years
  Fig 7: heatmap of top skills for "Consulting Engineer in IT Management" over years

Methodology follows paper Section 4.5: generate (job, requires, skill, ts) facts,
remove those seen during training, feed to the model to get factuality scores,
then visualize temporal evolution (quarterly timestamps 2010-2025; the 2023-2025
window is the model's extrapolation to unseen timestamps).
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_gen import (load_or_generate, time_split, START_DATE, END_DATE,
                      SKILL_POOL, DOMAINS, _skill_name)
from utils import (load_trained_model, score_over_time, setup_chinese_font,
                    resolve_skill_id_by_name, resolve_job_id_by_domain,
                    quarterly_timestamps, get_device)

setup_chinese_font()

VIZ_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(VIZ_DIR, exist_ok=True)

REQUIRES_REL = "requires"
TOTAL_DAYS = (END_DATE - START_DATE).astype(int)


def resolve_all_skill_names(domain_of, type_ranges):
    """Return {skill_name: entity_id} for all named skills."""
    hs_start, hs_end = type_ranges["hard_skill"]
    name_to_id = {}
    for s in range(hs_start, hs_end):
        nm = _skill_name(s, domain_of)
        if nm not in name_to_id and not nm.endswith(f"_{s}"):
            name_to_id[nm] = s
    return name_to_id


def plot_skill_evolution(dates, scores_dict, skill_name, job_name, ax=None,
                         highlight=("2023-01-01", "2025-01-01")):
    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 5))
    sc = scores_dict[skill_name]
    ax.plot(dates, sc, marker="o", markersize=3, linewidth=1.8, color="#2c7fb8")
    # highlight unseen-timestamp inference window
    h0, h1 = np.datetime64(highlight[0]), np.datetime64(highlight[1])
    ax.axvspan(h0, h1, alpha=0.15, color="red", label="unseen timestamps (inference)")
    ax.set_title(f'Temporal evolution of "{skill_name}" skill\nfor "{job_name}"',
                fontsize=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Average score (skill demand)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    # rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")


def plot_top_skills_heatmap(dates, all_skill_scores, job_name, top_k=15, ax=None):
    """all_skill_scores: {skill_name: array over dates}. Plot top-k by mean score."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 7))
    # rank skills by mean score, keep top_k
    means = {n: s.mean() for n, s in all_skill_scores.items()}
    top = sorted(means, key=means.get, reverse=True)[:top_k]
    # build matrix (skills x dates)
    years = np.array([d.astype("datetime64[Y]").astype(int) + 1970 for d in dates])
    # aggregate by year for cleaner heatmap (paper shows years)
    uniq_years = np.unique(years)
    mat = np.zeros((len(top), len(uniq_years)))
    for i, name in enumerate(top):
        for j, y in enumerate(uniq_years):
            mask = years == y
            mat[i, j] = all_skill_scores[name][mask].mean()
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top, fontsize=9)
    ax.set_xticks(range(len(uniq_years)))
    ax.set_xticklabels(uniq_years, rotation=45)
    ax.set_title(f'Top skills for "{job_name}" and their importance over years',
                fontsize=12)
    ax.set_xlabel("Year")
    ax.set_ylabel("Skill")
    plt.colorbar(im, ax=ax, label="Avg score")
    return ax


def main():
    device = get_device()
    print("loading data...", flush=True)
    quads, etypes, tranges, rel2id, id2rel, meta = load_or_generate(seed=42, verbose=False)
    train, val, test = time_split(quads, etypes)

    # 使用缓存中的 domain_of，无需重新调用 _assign_domains
    print("resolving featured entities...", flush=True)
    domain_of = meta["domain_of"]
    skill_ids_by_name = resolve_all_skill_names(domain_of, tranges)
    requires_rid = rel2id[REQUIRES_REL]
    print(f"  requires relation id = {requires_rid}")
    print(f"  resolved {len(skill_ids_by_name)} skill names")

    # 解析案例研究岗位
    job_ids_by_name = {
        "Consulting Engineer in IT Management": resolve_job_id_by_domain(domain_of, tranges, "consulting"),
        "Production Leader": resolve_job_id_by_domain(domain_of, tranges, "engineering"),
    }
    print(f"  jobs: {job_ids_by_name}")

    # 加载训练好的 TA-DistMult
    print("loading TA-DistMult...", flush=True)
    model = load_trained_model("TA-DistMult", len(etypes), len(id2rel), TOTAL_DAYS + 1, device)

    # ---- Figs 4 & 5: skill evolution for "Consulting Engineer in IT Management" ----
    job_name = "Consulting Engineer in IT Management"
    job_id = job_ids_by_name[job_name]
    dates, ts_idx = quarterly_timestamps(start_year=2010, end_year=2025)
    # 仅保证时间戳非负，不裁剪上限——TA 模型的 LSTM 可处理任意日期 token
    ts_idx = np.clip(ts_idx, 0, None)

    # pick the two featured skills + a few neighbors
    target_skills = ["data analysis", "Java"]

    print("computing skill scores over time for Figs 4/5...", flush=True)
    line_skill_ids = np.array([skill_ids_by_name[s] for s in target_skills])
    # score_over_time 返回 (N_head, N_tail, T) = (1, 2, T)
    raw_scores = score_over_time(model, np.array([job_id]), line_skill_ids,
                                 ts_idx, requires_rid, device)
    line_scores = {target_skills[i]: raw_scores[0, i, :] for i in range(len(target_skills))}

    fig, axes = plt.subplots(1, 2, figsize=(20, 5))
    plot_skill_evolution(dates, line_scores, "data analysis", job_name, ax=axes[0])
    plot_skill_evolution(dates, line_scores, "Java", job_name, ax=axes[1])
    plt.tight_layout()
    p = os.path.join(VIZ_DIR, "fig4_5_skill_evolution.png")
    plt.savefig(p, dpi=120, bbox_inches="tight")
    print(f"saved {p}")
    plt.close()

    # ---- Figs 6 & 7: heatmaps for two jobs ----
    for jname, jid in job_ids_by_name.items():
        print(f"computing top-skills heatmap for '{jname}'...", flush=True)
        # subsample skills for tractability (top candidates: use a representative subset)
        # take ~80 skills spanning domains
        sub_names = []
        sub_ids = []
        for dom in DOMAINS:
            pool = SKILL_POOL[dom]
            for nm in pool:
                if nm in skill_ids_by_name and nm not in sub_names:
                    sub_names.append(nm)
                    sub_ids.append(skill_ids_by_name[nm])
        # dedupe by id
        seen = set(); sn = []; si = []
        for n, i in zip(sub_names, sub_ids):
            if i not in seen:
                seen.add(i); sn.append(n); si.append(i)
        si_arr = np.array(si)
        # score_over_time 返回 (1, M, T)
        raw = score_over_time(model, np.array([jid]), si_arr, ts_idx, requires_rid, device)
        scores = {sn[i]: raw[0, i, :] for i in range(len(sn))}
        fig, ax = plt.subplots(figsize=(13, 7))
        plot_top_skills_heatmap(dates, scores, jname, top_k=15, ax=ax)
        plt.tight_layout()
        safe = jname.replace(" ", "_").replace("/", "_")
        p = os.path.join(VIZ_DIR, f"heatmap_{safe}.png")
        plt.savefig(p, dpi=120, bbox_inches="tight")
        print(f"saved {p}")
        plt.close()

    print("case-study visualizations done ->", VIZ_DIR)


if __name__ == "__main__":
    main()
