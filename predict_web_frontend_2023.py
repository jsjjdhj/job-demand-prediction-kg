"""预测2023年 web_frontend 领域岗位的需求 Top20。

基于已训练的时序知识图谱嵌入模型（TA-DistMult + DE-DistMult 集成），
对属于 web_frontend 领域的所有岗位实体计算其在2023年的"技能需求强度"分数。

需求强度定义：
  对每个 web_frontend 岗位 j，计算其在 2023 年四个季度对所有 hard_skill 技能
  的 (j, requires, skill, ts_2023) 分数总和（取季度平均）。
  分数越高表示该岗位在2023年对技能的需求越强（要求掌握的技能越多/越核心）。

方法学（与论文 Section 4.5 案例研究一致）：
  - 构造查询四元组 (job, requires, skill, ts_2023)
  - 用模型对四元组打分，分数越高表示该岗位在时间 ts 越可能要求该技能
  - 对所有技能求和得到岗位的"综合需求强度"
  - 2023年超出训练时间范围(2005-2022)，属于模型外推预测

模型选择说明：
  - TA-DistMult: 时间通过LSTM处理8位数字token，可自然外推到2023
  - DE-DistMult: 时间通过sigmoid函数建模，可外推；作为集成补充
  - Tero: 时间嵌入为按时间戳查表(n_time=TOTAL_DAYS+1)，2023超出范围，不使用

用法:
  python predict_web_frontend_2023.py
"""
from __future__ import annotations
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_gen import (load_or_generate, START_DATE, END_DATE,
                      SKILL_POOL, DOMAINS, _skill_name, _NAMED_SKILL_MAP)
from utils import (load_trained_model, score_over_time,
                   setup_chinese_font, get_device, resolve_featured_jobs,
                   FEATURED_JOBS)


def score_over_time_batched(model, head_ids, tail_ids, timestamps, rel_id,
                            device, pair_batch=2000):
    """分批计算 (head, rel, tail, ts) 分数，避免 GPU OOM。

    对 (head, tail) 笛卡尔积分批，每批处理 pair_batch 个对。
    内部手动处理不同模型的时间信号格式（DE/TA/Tero）。

    Args:
        model: 已训练的 TKG 模型
        head_ids: (N,) 头实体 id
        tail_ids: (M,) 尾实体 id
        timestamps: (T,) day-index 数组
        rel_id: 关系 id
        device: "cpu" 或 "cuda"
        pair_batch: 每批处理的 (head, tail) 对数

    Returns:
        np.ndarray (N, M, T)
    """
    from utils import normalize_timestamps, precompute_time_tokens, TOTAL_DAYS as _TD
    from data_gen import START_DATE as _SD
    model.eval()
    head_ids = np.atleast_1d(np.asarray(head_ids, dtype=np.int64))
    tail_ids = np.atleast_1d(np.asarray(tail_ids, dtype=np.int64))
    timestamps = np.atleast_1d(np.asarray(timestamps, dtype=np.int64))
    N, M, T = len(head_ids), len(tail_ids), len(timestamps)
    scores = np.zeros((N, M, T), dtype=np.float32)

    with torch.no_grad():
        for ti, ts in enumerate(timestamps):
            # 预计算该时间戳的时间信号
            if model.kind == "de":
                ts_sig = float(normalize_timestamps(np.array([ts]), _TD)[0])
            elif model.kind == "ta":
                ts_tok = torch.tensor(precompute_time_tokens(np.array([ts]), _SD),
                                      dtype=torch.long, device=device)  # (8,)
            else:  # tero
                ts_clipped = min(int(ts), model.n_time - 1)

            total_pairs = N * M
            for start in range(0, total_pairs, pair_batch):
                end = min(start + pair_batch, total_pairs)
                head_idx = np.arange(start, end) // M
                tail_idx = np.arange(start, end) % M
                B = end - start
                h = torch.tensor(head_ids[head_idx], dtype=torch.long, device=device)
                r = torch.full((B,), rel_id, dtype=torch.long, device=device)
                t = torch.tensor(tail_ids[tail_idx], dtype=torch.long, device=device)

                if model.kind == "de":
                    sig = torch.full((B,), ts_sig, device=device)
                elif model.kind == "ta":
                    sig = ts_tok.repeat(B, 1)  # (B, 8)
                else:
                    sig = torch.full((B,), ts_clipped, dtype=torch.long, device=device)

                sc = model.score(h, r, t, sig)
                scores[head_idx, tail_idx, ti] = sc.cpu().numpy()
                del h, r, t, sig, sc
                if device == "cuda":
                    torch.cuda.empty_cache()
    return scores

setup_chinese_font()

CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
VIZ_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(VIZ_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

TOTAL_DAYS = (END_DATE - START_DATE).astype(int)
REQUIRES_REL = "requires"
TARGET_DOMAIN = "web_frontend"
TARGET_YEAR = 2023

# 参与集成的模型（可处理2023外推时间戳的模型）
ENSEMBLE_MODELS = ["TA-DistMult", "DE-DistMult"]


def zscore(x):
    """按列(时间)z-score归一化，便于不同模型间集成。"""
    mu = x.mean(axis=0, keepdims=True)
    sigma = x.std(axis=0, keepdims=True) + 1e-8
    return (x - mu) / sigma


def build_job_profiles(quads, rel2id, domain_of, tranges, top_k=5):
    """从训练四元组中提取每个岗位实际关联的技能，构建岗位技能画像。

    Args:
        quads: (N, 4) 训练四元组 [head, relation, tail, ts]
        rel2id: 关系名->id 映射
        domain_of: 实体id->领域 映射
        tranges: 类型范围
        top_k: 每个岗位保留的 Top 技能数

    Returns:
        dict: {job_id: [(skill_name, count), ...]}
    """
    requires_rid = rel2id["requires"]
    hs_start, hs_end = tranges["hard_skill"]
    jt_start, jt_end = tranges["job_title"]

    # 统计每个岗位 requires 的技能频次
    job_skills = {}  # {job_id: {skill_id: count}}
    for h, r, t, ts in quads:
        if r == requires_rid and jt_start <= h < jt_end and hs_start <= t < hs_end:
            job_skills.setdefault(int(h), {})
            job_skills[int(h)][int(t)] = job_skills[int(h)].get(int(t), 0) + 1

    # 转换为 Top-K 技能名称
    profiles = {}
    for jid, skill_counts in job_skills.items():
        sorted_skills = sorted(skill_counts.items(), key=lambda x: -x[1])[:top_k]
        profiles[jid] = [(_skill_name(sid, domain_of), cnt) for sid, cnt in sorted_skills]
    return profiles


def get_job_label(job_id, domain_of, job_profiles, featured_jobs):
    """获取岗位的可读标签。

    优先级:
      1. FEATURED_JOBS 命名岗位
      2. job_title_{id} + Top 技能画像
    """
    # 检查是否是命名岗位
    for jname, jid in featured_jobs.items():
        if jid == job_id:
            return jname
    # 否则用 id + 技能画像
    profile = job_profiles.get(job_id, [])
    dom = domain_of.get(int(job_id), "?")
    if profile:
        skill_str = ", ".join([s for s, _ in profile[:3]])
        return f"job#{job_id} [{dom}] ({skill_str})"
    return f"job#{job_id} [{dom}]"


def main():
    device = get_device()

    # ---- 加载数据 ----
    print("=" * 70)
    print(f"{TARGET_YEAR}年 {TARGET_DOMAIN} 领域岗位需求预测 Top20")
    print("=" * 70)
    print("\n[1/5] 加载合成 T-JobEdKG 数据...")
    quads, etypes, tranges, rel2id, id2rel, meta = load_or_generate(seed=42, verbose=False)

    domain_of = meta["domain_of"]
    requires_rid = rel2id[REQUIRES_REL]
    print(f"  requires 关系 id = {requires_rid}")
    print(f"  数据时间范围: {START_DATE} ~ {END_DATE} (训练数据止于 2022-09)")

    # ---- 筛选 web_frontend 领域的岗位 ----
    print(f"\n[2/5] 筛选 {TARGET_DOMAIN} 领域岗位...")
    jt_start, jt_end = tranges["job_title"]
    all_jobs = np.arange(jt_start, jt_end, dtype=np.int64)
    # 筛选属于 web_frontend 的岗位
    wf_jobs = np.array([j for j in all_jobs if domain_of.get(int(j), "") == TARGET_DOMAIN],
                       dtype=np.int64)
    print(f"  {TARGET_DOMAIN} 领域岗位数: {len(wf_jobs)}")

    # ---- 构建岗位技能画像（从训练数据提取） ----
    print(f"  构建岗位技能画像...")
    featured_jobs = resolve_featured_jobs(domain_of, tranges)
    job_profiles = build_job_profiles(quads, rel2id, domain_of, tranges, top_k=5)
    print(f"  已为 {len(job_profiles)} 个岗位构建技能画像")
    print(f"  命名岗位: {featured_jobs}")

    # ---- 获取所有 hard_skill 实体 ----
    hs_start, hs_end = tranges["hard_skill"]
    all_skills = np.arange(hs_start, hs_end, dtype=np.int64)
    print(f"  hard_skill 实体数: {len(all_skills)}")

    # ---- 构造 2023 年时间戳（季度） ----
    print(f"\n[3/5] 构造 {TARGET_YEAR} 年季度时间戳...")
    quarters = [f"{TARGET_YEAR}-01-01", f"{TARGET_YEAR}-04-01",
                f"{TARGET_YEAR}-07-01", f"{TARGET_YEAR}-10-01"]
    ts_target = np.array([
        (np.datetime64(d) - START_DATE).astype(np.int64) for d in quarters
    ], dtype=np.int64)
    print(f"  {TARGET_YEAR} 季度时间戳: {ts_target}")
    print(f"  注: {TARGET_YEAR} 超出训练范围({TOTAL_DAYS}天)，属于模型外推预测")

    # ---- 加载模型并计算分数 ----
    print(f"\n[4/5] 加载模型并计算 {TARGET_DOMAIN} 岗位的技能需求强度...")
    print(f"  计算量: {len(wf_jobs)} 岗位 × {len(all_skills)} 技能 × {len(ts_target)} 季度 "
          f"= {len(wf_jobs)*len(all_skills)*len(ts_target):,} 次打分")
    ensemble_scores = []
    loaded_models = []
    for mname in ENSEMBLE_MODELS:
        print(f"  加载 {mname}...")
        model = load_trained_model(mname, len(etypes), len(id2rel), TOTAL_DAYS + 1, device)
        # 分批计算避免 OOM
        import time
        t0 = time.time()
        scores = score_over_time_batched(model, wf_jobs, all_skills, ts_target,
                                         requires_rid, device, pair_batch=2000)
        print(f"    {mname} 打分完成 ({time.time()-t0:.1f}s)")
        # 4个季度取平均 -> (N_wf_jobs, N_skills)
        avg_scores = scores.mean(axis=2)
        # 对每个岗位，对所有技能分数求和 -> 综合需求强度 (N_wf_jobs,)
        job_demand = avg_scores.sum(axis=1)
        # z-score 归一化便于集成
        ensemble_scores.append(zscore(job_demand.reshape(-1, 1)).flatten())
        loaded_models.append(mname)

    # 集成：多个模型 z-score 归一化后取平均
    final_scores = np.mean(ensemble_scores, axis=0)
    print(f"  集成完成 (模型: {loaded_models})")

    # ---- 排序 ----
    print(f"\n[5/5] 对 {TARGET_DOMAIN} 岗位按需求强度排序...")
    order = np.argsort(final_scores)[::-1]  # 降序

    # ---- 输出结果 ----
    print("-" * 70)
    print(f"\n【{TARGET_YEAR}年 {TARGET_DOMAIN} 领域 Python 需求分数最高的 Top 20 岗位实体】")
    print(f"{'排名':<6}{'岗位id':<12}{'分数':<12}")
    for rank, i in enumerate(order[:20], 1):
        jid = int(wf_jobs[i])
        print(f"{rank:<6}{jid:<12}{final_scores[i]:<+12.4f}")

    # ---- 保存结果到 JSON ----
    result_json = {
        "task": f"预测{TARGET_YEAR}年{TARGET_DOMAIN}领域岗位需求Top20",
        "target_year": TARGET_YEAR,
        "target_domain": TARGET_DOMAIN,
        "metric": "技能需求强度(对所有hard_skill的requires分数总和, 季度平均, 集成)",
        "models_used": loaded_models,
        "timestamps_quarters": quarters,
        "n_wf_jobs": int(len(wf_jobs)),
        "n_skills": int(len(all_skills)),
        "top20_jobs": [
            {"rank": i + 1, "job_id": int(wf_jobs[idx]),
             "score": float(final_scores[idx])}
            for i, idx in enumerate(order[:20])
        ],
        "note": f"{TARGET_YEAR}超出训练数据时间范围(2005-2022)，分数为模型外推预测，用于趋势判断",
    }
    out_json = os.path.join(RESULTS_DIR, f"predict_{TARGET_DOMAIN}_{TARGET_YEAR}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out_json}")

    # ---- 可视化 ----
    print("\n生成可视化图表...")
    plot_top20_bar(order, wf_jobs, final_scores)
    print(f"图表已保存到: {VIZ_DIR}")
    print(f"\n{TARGET_YEAR}年 {TARGET_DOMAIN} 领域预测完成。")


# ---------------------------------------------------------------------------
# 可视化函数
# ---------------------------------------------------------------------------
def plot_top20_bar(order, wf_jobs, final_scores):
    """条形图: 目标年份 web_frontend 需求 Top 20 岗位。"""
    top_idx = order[:20]
    top_ids = wf_jobs[top_idx]
    top_sc = final_scores[top_idx]

    fig, ax = plt.subplots(figsize=(13, 7))
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, 20))
    labels = [f"job#{int(j)}" for j in top_ids]
    bars = ax.barh(range(20), top_sc, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(range(20))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("技能需求强度 (z-score, 集成平均)", fontsize=11)
    ax.set_title(f"{TARGET_YEAR}年 {TARGET_DOMAIN} 领域岗位需求预测 Top 20\n"
                 f"(集成模型: {', '.join(ENSEMBLE_MODELS)})", fontsize=13)
    ax.grid(True, axis="x", alpha=0.3)
    for bar, sc in zip(bars, top_sc):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{sc:+.3f}", va="center", fontsize=8)
    plt.tight_layout()
    p = os.path.join(VIZ_DIR, f"predict{TARGET_YEAR}_{TARGET_DOMAIN}_top20_jobs.png")
    plt.savefig(p, dpi=130, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
