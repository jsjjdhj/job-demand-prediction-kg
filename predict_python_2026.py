"""预测指定年份最需要Python技能的岗位（默认2026，支持2025等多年度）。

基于已训练的时序知识图谱嵌入模型（TA-DistMult + DE-DistMult 集成），
对所有岗位实体计算 (job, requires, Python, target_year_timestamp) 的合理性分数，
按分数排序得到目标年份Python需求最高的岗位。

方法学（与论文 Section 4.5 案例研究一致）：
  - 构造查询四元组 (job, requires, Python, ts_target_year)
  - 用模型对四元组打分，分数越高表示该岗位在时间 ts 越可能要求 Python
  - 目标年份超出训练时间范围(2005-2022)，属于模型外推预测

模型选择说明：
  - TA-DistMult: 案例研究主用模型，时间通过LSTM处理8位数字token，可自然外推到目标年份
  - DE-DistMult: 时间通过sigmoid函数建模，可外推；作为集成补充
  - Tero: 时间嵌入为按时间戳查表(n_time=TOTAL_DAYS+1)，超出范围，不使用

用法:
  python predict_python_2026.py              # 默认预测 2026
  python predict_python_2026.py --year 2025  # 预测 2025
  python predict_python_2026.py --year 2026  # 预测 2026
"""
from __future__ import annotations
import sys, os, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_gen import (load_or_generate, START_DATE, END_DATE,
                      SKILL_POOL, DOMAINS)
from utils import (load_trained_model, score_over_time, resolve_skill_id_by_name,
                   resolve_featured_jobs, setup_chinese_font, get_device)

setup_chinese_font()

CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
VIZ_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(VIZ_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

TOTAL_DAYS = (END_DATE - START_DATE).astype(int)
REQUIRES_REL = "requires"

# 参与集成的模型（可处理2026外推时间戳的模型）
ENSEMBLE_MODELS = ["TA-DistMult", "DE-DistMult"]


def zscore(x):
    """按列(时间)z-score归一化，便于不同模型间集成。"""
    mu = x.mean(axis=0, keepdims=True)
    sigma = x.std(axis=0, keepdims=True) + 1e-8
    return (x - mu) / sigma


def main():
    ap = argparse.ArgumentParser(description="预测指定年份最需要Python技能的岗位")
    ap.add_argument("--year", type=int, default=2026,
                    help="预测年份，默认2026（支持2025等多年度外推预测）")
    args = ap.parse_args()
    target_year = args.year

    device = get_device()

    # ---- 加载数据 ----
    print("=" * 70)
    print(f"{target_year}年Python技能岗位需求预测")
    print("=" * 70)
    print("\n[1/5] 加载合成 T-JobEdKG 数据...")
    quads, etypes, tranges, rel2id, id2rel, meta = load_or_generate(seed=42, verbose=False)

    domain_of = meta["domain_of"]

    requires_rid = rel2id[REQUIRES_REL]
    print(f"  requires 关系 id = {requires_rid}")
    print(f"  数据时间范围: {START_DATE} ~ {END_DATE} (训练数据止于 2022-09)")

    # ---- 解析 Python 技能实体 ----
    print("\n[2/5] 解析 Python 技能实体...")
    python_id = resolve_skill_id_by_name(domain_of, tranges, "Python")
    print(f"  Python 技能实体 id = {python_id}")

    # ---- 解析代表性岗位 ----
    featured_jobs = resolve_featured_jobs(domain_of, tranges)
    print(f"  代表性岗位: {featured_jobs}")

    # ---- 构造目标年份时间戳（季度） ----
    # 目标年份四个季度的时间戳（day-index）
    quarters = [f"{target_year}-01-01", f"{target_year}-04-01",
                f"{target_year}-07-01", f"{target_year}-10-01"]
    ts_target = np.array([
        (np.datetime64(d) - START_DATE).astype(np.int64) for d in quarters
    ], dtype=np.int64)
    print(f"  {target_year} 季度时间戳: {ts_target}")
    print(f"  注: {target_year} 超出训练范围({TOTAL_DAYS}天)，属于模型外推预测")

    # ---- 加载模型并计算分数 ----
    print("\n[3/5] 加载模型并计算所有岗位的 Python 需求分数...")
    jt_start, jt_end = tranges["job_title"]
    all_jobs = np.arange(jt_start, jt_end, dtype=np.int64)
    print(f"  候选岗位总数: {len(all_jobs)}")

    ensemble_scores = []
    loaded_models = []
    loaded_models_dict = {}
    for mname in ENSEMBLE_MODELS:
        print(f"  加载 {mname}...")
        model = load_trained_model(mname, len(etypes), len(id2rel), TOTAL_DAYS + 1, device)
        scores = score_over_time(model, all_jobs, np.array([python_id]), ts_target,
                                 requires_rid, device)
        # score_over_time 返回 (N, 1, T)，取 [:, 0, :] 得到 (N, T)
        # 4个季度取平均 -> 每个岗位一个分数
        avg_scores = scores[:, 0, :].mean(axis=1)
        ensemble_scores.append(zscore(avg_scores.reshape(-1, 1)).flatten())
        loaded_models.append(mname)
        loaded_models_dict[mname] = model

    # 集成：多个模型 z-score 归一化后取平均
    final_scores = np.mean(ensemble_scores, axis=0)
    print(f"  集成完成 (模型: {loaded_models})")

    # ---- 排序 ----
    print("\n[4/5] 对岗位按 Python 需求分数排序...")
    order = np.argsort(final_scores)[::-1]  # 降序

    # 域级聚合：每个 domain 的平均分数
    domain_scores = {dom: [] for dom in DOMAINS}
    for i, jid in enumerate(all_jobs):
        dom = domain_of.get(int(jid), "unknown")
        domain_scores.setdefault(dom, []).append(final_scores[i])
    domain_mean = {dom: float(np.mean(v)) for dom, v in domain_scores.items() if len(v) > 0}
    domain_rank = sorted(domain_mean.items(), key=lambda x: x[1], reverse=True)

    # ---- 输出结果 ----
    print("\n[5/5] 预测结果")
    print("-" * 70)

    print(f"\n【{target_year}年 Python 需求最高的岗位领域 Top 12】")
    print(f"{'排名':<6}{'领域(domain)':<28}{'平均分数':<12}{'岗位数':<8}")
    for rank, (dom, sc) in enumerate(domain_rank, 1):
        n = len(domain_scores[dom])
        print(f"{rank:<6}{dom:<28}{sc:<+12.4f}{n:<8}")

    print(f"\n【代表性岗位 {target_year} Python 需求分数】")
    featured_results = []
    for jname, jid in featured_jobs.items():
        idx = np.where(all_jobs == jid)[0][0]
        sc = final_scores[idx]
        dom = domain_of.get(int(jid), "?")
        featured_results.append((jname, sc, dom))
    featured_results.sort(key=lambda x: x[1], reverse=True)
    print(f"{'岗位名称':<42}{'领域':<16}{'分数':<10}{'排名':<8}")
    for jname, sc, dom in featured_results:
        idx = np.where(all_jobs == featured_jobs[jname])[0][0]
        rank = int(np.where(order == idx)[0][0]) + 1
        print(f"{jname:<42}{dom:<16}{sc:<+10.4f}{rank:<8}")

    print(f"\n【{target_year}年 Python 需求分数最高的 Top 20 岗位实体】")
    print(f"{'排名':<6}{'岗位id':<12}{'领域':<22}{'分数':<10}")
    for rank, i in enumerate(order[:20], 1):
        jid = int(all_jobs[i])
        dom = domain_of.get(jid, "?")
        print(f"{rank:<6}{jid:<12}{dom:<22}{final_scores[i]:<+10.4f}")

    # ---- 保存结果到 JSON ----
    result_json = {
        "task": f"预测{target_year}年最需要Python技能的岗位",
        "target_year": target_year,
        "target_skill": "Python",
        "target_skill_id": int(python_id),
        "models_used": loaded_models,
        "timestamps_quarters": quarters,
        "n_jobs_evaluated": int(len(all_jobs)),
        "domain_ranking": [
            {"rank": i + 1, "domain": dom, "avg_score": sc,
             "n_jobs": len(domain_scores[dom])}
            for i, (dom, sc) in enumerate(domain_rank)
        ],
        "featured_jobs_ranking": [
            {"job": jname, "domain": dom, "score": float(sc), "global_rank": int(np.where(order == np.where(all_jobs == featured_jobs[jname])[0][0])[0][0]) + 1}
            for jname, sc, dom in featured_results
        ],
        "top20_jobs": [
            {"rank": i + 1, "job_id": int(all_jobs[idx]),
             "domain": domain_of.get(int(all_jobs[idx]), "?"),
             "score": float(final_scores[idx])}
            for i, idx in enumerate(order[:20])
        ],
        "note": f"{target_year}超出训练数据时间范围(2005-2022)，分数为模型外推预测，用于趋势判断",
    }
    out_json = os.path.join(RESULTS_DIR, f"predict_python_{target_year}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out_json}")

    # ---- 可视化 ----
    print("\n生成可视化图表...")
    plot_domain_bar(domain_rank, loaded_models, target_year)
    plot_featured_trend(loaded_models_dict, python_id, requires_rid, featured_jobs,
                        domain_of, device, target_year)
    plot_top20_bar(order, all_jobs, final_scores, domain_of, target_year)
    print(f"图表已保存到: {VIZ_DIR}")
    print(f"\n{target_year}年预测完成。")


# ---------------------------------------------------------------------------
# 可视化函数
# ---------------------------------------------------------------------------
def plot_domain_bar(domain_rank, model_names, target_year=2026):
    """条形图: 目标年份各领域 Python 需求平均分。"""
    fig, ax = plt.subplots(figsize=(12, 6))
    doms = [d for d, _ in domain_rank]
    scs = [s for _, s in domain_rank]
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(doms)))
    bars = ax.barh(doms, scs, color=colors, edgecolor="black", linewidth=0.5)
    ax.invert_yaxis()
    ax.set_xlabel("Python 需求分数 (z-score, 集成平均)", fontsize=11)
    ax.set_title(f"{target_year}年各岗位领域对 Python 技能的需求预测\n(集成模型: {', '.join(model_names)})",
                fontsize=13)
    ax.grid(True, axis="x", alpha=0.3)
    ax.axvline(0, color="black", linewidth=0.8)
    for bar, sc in zip(bars, scs):
        ax.text(bar.get_width() + (0.02 if sc >= 0 else -0.02),
                bar.get_y() + bar.get_height() / 2,
                f"{sc:+.3f}", va="center", ha="left" if sc >= 0 else "right",
                fontsize=9)
    plt.tight_layout()
    p = os.path.join(VIZ_DIR, f"predict{target_year}_python_by_domain.png")
    plt.savefig(p, dpi=130, bbox_inches="tight")
    plt.close()


def plot_featured_trend(models_dict, python_id, requires_rid, featured_jobs,
                        domain_of, device, target_year=2026):
    """趋势线: 代表性岗位 Python 需求随时间(2010-目标年份)的演变。"""
    # 季度时间戳 2010-目标年份
    dates = []
    y, m = 2010, 1
    while (y, m) <= (target_year, 10):
        dates.append(np.datetime64(f"{y:04d}-{m:02d}-01"))
        m += 3
        if m > 12:
            m -= 12; y += 1
    dates = np.array(dates, dtype="datetime64[D]")
    ts_idx = (dates - START_DATE).astype(np.int64)
    ts_idx = np.clip(ts_idx, 0, None)

    # 集成计算（复用 main() 中已加载的模型，避免重复 IO）
    job_ids = np.array(list(featured_jobs.values()), dtype=np.int64)
    job_names = list(featured_jobs.keys())
    ensemble_trend = []
    for mname, model in models_dict.items():
        scores = score_over_time(model, job_ids, np.array([python_id]), ts_idx,
                                 requires_rid, device)  # (N_jobs, 1, T)
        scores = scores[:, 0, :]  # squeeze -> (N_jobs, T)
        # 沿岗位维度归一化
        ensemble_trend.append(zscore(scores))
    trend = np.mean(ensemble_trend, axis=0)  # (N_jobs, T)

    fig, ax = plt.subplots(figsize=(14, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, len(job_names)))
    for i, jname in enumerate(job_names):
        ax.plot(dates, trend[i], marker="o", markersize=3, linewidth=2,
                label=jname, color=colors[i])
    # 高亮外推区间
    ax.axvspan(np.datetime64("2022-10-01"), np.datetime64(f"{target_year}-10-01"),
               alpha=0.12, color="red", label=f"外推预测区间(2023-{target_year})")
    ax.axvline(np.datetime64("2022-09-30"), color="gray", linestyle="--",
               alpha=0.6, label="训练数据截止")
    ax.set_xlabel("时间", fontsize=11)
    ax.set_ylabel("Python 需求分数 (z-score, 集成平均)", fontsize=11)
    ax.set_title(f"代表性岗位 Python 技能需求随时间演变 (2010-{target_year} 预测)", fontsize=13)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    plt.tight_layout()
    p = os.path.join(VIZ_DIR, f"predict{target_year}_python_trend.png")
    plt.savefig(p, dpi=130, bbox_inches="tight")
    plt.close()


def plot_top20_bar(order, all_jobs, final_scores, domain_of, target_year=2026):
    """条形图: 目标年份 Python 需求 Top 20 岗位(按领域着色)。"""
    top_idx = order[:20]
    top_ids = all_jobs[top_idx]
    top_sc = final_scores[top_idx]
    top_doms = [domain_of.get(int(j), "?") for j in top_ids]

    fig, ax = plt.subplots(figsize=(13, 7))
    dom_palette = plt.cm.tab20(np.linspace(0, 1, len(DOMAINS)))
    dom_color = {d: dom_palette[i] for i, d in enumerate(DOMAINS)}
    colors = [dom_color.get(d, (0.5, 0.5, 0.5, 1)) for d in top_doms]

    labels = [f"job#{int(j)} ({d})" for j, d in zip(top_ids, top_doms)]
    bars = ax.barh(range(20), top_sc, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(range(20))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Python 需求分数 (z-score, 集成平均)", fontsize=11)
    ax.set_title(f"{target_year}年 Python 需求预测 Top 20 岗位", fontsize=13)
    ax.grid(True, axis="x", alpha=0.3)
    for bar, sc in zip(bars, top_sc):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{sc:+.3f}", va="center", fontsize=8)
    # 领域图例
    from matplotlib.patches import Patch
    seen = []
    handles = []
    for d in top_doms:
        if d not in seen:
            seen.append(d)
            handles.append(Patch(facecolor=dom_color.get(d, (0.5, 0.5, 0.5, 1)),
                                 edgecolor="black", label=d))
    ax.legend(handles=handles, loc="lower right", fontsize=8, title="领域")
    plt.tight_layout()
    p = os.path.join(VIZ_DIR, f"predict{target_year}_python_top20_jobs.png")
    plt.savefig(p, dpi=130, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
