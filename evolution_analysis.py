"""训练数据时间内（2005-11 ~ 2019-01）软件开发工程师岗位与 Python 技能需求演化分析。

输出两部分：
  1. 软件开发工程师岗位（software_dev 域）的演化过程
     - 真实统计：每年该域岗位的招聘记录数（出现在 belongs_to/in_sector/located/
       has_function/requires 等关系中以 software_dev 域 job 为头的四元组数）
     - 模型推断：TA-DistMult 对代表性 software_dev 岗位实体的时间得分曲线
  2. Python 技能需求的演化过程
     - 真实统计：每年 (job, requires, Python, ts) 四元组数量
     - 模型推断：TA-DistMult 对 (software_dev 代表性岗位, requires, Python, ts) 的得分曲线

训练数据时间范围：2005-11-01 ~ 2019-01-01（time_split 中 train_until="2019-01-01"）
"""
from __future__ import annotations
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import (load_trained_model, score_over_time as score_over_time_shared,
                   setup_chinese_font, resolve_skill_id_by_name, get_device)

# 中文字体
setup_chinese_font()

from data_gen import (load_or_generate, time_split, START_DATE, END_DATE,
                      ENTITY_COUNTS, SKILL_POOL, DOMAINS, FEATURED_JOBS,
                      _assign_domains, _skill_name)
from models import build_model, normalize_timestamps, precompute_time_tokens

REQUIRES_REL = "requires"

CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
VIZ_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(VIZ_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

TOTAL_DAYS = (END_DATE - START_DATE).astype(int)
TRAIN_UNTIL = np.datetime64("2019-01-01")
TRAIN_CUT_IDX = (TRAIN_UNTIL - START_DATE).astype(int)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def year_of_ts(ts_idx):
    """day-index -> 年份"""
    dates = START_DATE + ts_idx.astype("timedelta64[D]")
    return (dates.astype("datetime64[Y]").astype(int) + 1970)


# ---------------------------------------------------------------------------
# 主分析
# ---------------------------------------------------------------------------
def main():
    device = get_device()
    print("=" * 72)
    print("训练数据时间内（2005-11 ~ 2019-01）演化分析")
    print("  · 软件开发工程师岗位（software_dev 域）")
    print("  · Python 技能需求")
    print("=" * 72)

    # ---- 加载数据 ----
    print("\n[1/4] 加载合成 T-JobEdKG 数据...")
    quads, etypes, tranges, rel2id, id2rel, meta = load_or_generate(seed=42, verbose=False)
    train, val, test = time_split(quads, etypes)
    requires_rid = rel2id[REQUIRES_REL]
    print(f"  训练集四元组数: {len(train):,}")
    print(f"  训练时间范围: {START_DATE} ~ {TRAIN_UNTIL}")

    # 从缓存获取 domain_of
    domain_of = meta["domain_of"]

    jt_start, jt_end = tranges["job_title"]
    hs_start, hs_end = tranges["hard_skill"]

    # ---- 定位 software_dev 域岗位与 Python 技能实体 ----
    print("\n[2/4] 定位 software_dev 域岗位与 Python 技能实体...")
    sw_dev_jobs = np.array([j for j in range(jt_start, jt_end)
                            if domain_of.get(j) == "software_dev"], dtype=np.int64)
    print(f"  software_dev 域岗位实体数: {len(sw_dev_jobs)}")

    python_id = resolve_skill_id_by_name(domain_of, tranges, "Python")
    if python_id is None:
        raise RuntimeError("未找到 Python 技能实体")
    print(f"  Python 技能实体 id = {python_id}")

    # 选一个代表性 software_dev 岗位（与 FEATURED_JOBS 中 Full Stack Developer 一致）
    rep_sw_job = None
    for jname, jdom in FEATURED_JOBS.items():
        if jdom == "software_dev":
            for j in range(jt_start, jt_end):
                if domain_of.get(j) == "software_dev":
                    rep_sw_job = j
                    rep_sw_name = jname
                    break
            break
    print(f"  代表性软件开发岗位: {rep_sw_name} (id={rep_sw_job})")

    # ---- 真实统计：训练数据内的年度分布 ----
    print("\n[3/4] 统计训练数据内的真实年度分布...")
    train_ts = train[:, 3]
    train_years = year_of_ts(train_ts)

    # (a) software_dev 岗位年度招聘记录数：四元组中 head 属于 software_dev 域 job_title
    sw_job_set = set(sw_dev_jobs.tolist())
    head_is_sw = np.isin(train[:, 0].astype(int), list(sw_job_set))
    sw_year_counts = {}
    for y in np.unique(train_years):
        mask = (train_years == y) & head_is_sw
        sw_year_counts[int(y)] = int(mask.sum())

    # (b) Python 技能需求：四元组 (job, requires, python, ts)
    is_requires = train[:, 1] == requires_rid
    is_py = train[:, 2] == python_id
    py_mask = is_requires & is_py
    py_year_counts = {}
    for y in np.unique(train_years):
        mask = (train_years == y) & py_mask
        py_year_counts[int(y)] = int(mask.sum())

    # 打印统计表
    years = sorted(set(list(sw_year_counts.keys()) + list(py_year_counts.keys())))
    print(f"\n{'年份':<8}{'软件开发岗位记录数':<22}{'Python技能需求数':<18}")
    print("-" * 48)
    for y in years:
        print(f"{y:<8}{sw_year_counts.get(y, 0):<22}{py_year_counts.get(y, 0):<18}")
    print("-" * 48)
    print(f"{'合计':<8}{sum(sw_year_counts.values()):<22}{sum(py_year_counts.values()):<18}")

    # ---- 模型推断：训练时间内得分曲线 ----
    print("\n[4/4] 加载 TA-DistMult 计算训练时间内得分曲线...")
    model = load_trained_model("TA-DistMult", len(etypes), len(id2rel), TOTAL_DAYS + 1, device)

    # 季度时间戳：2006Q1 ~ 2018Q4（落在训练区间内）
    q_dates = []
    q_years = []
    y, m = 2006, 1
    while (y, m) < (2019, 1):
        q_dates.append(np.datetime64(f"{y:04d}-{m:02d}-01"))
        q_years.append(y)
        m += 3
        if m > 12:
            m -= 12; y += 1
    q_dates = np.array(q_dates, dtype="datetime64[D]")
    q_ts_idx = (q_dates - START_DATE).astype(np.int64)
    q_ts_idx = np.clip(q_ts_idx, 0, TRAIN_CUT_IDX)

    # (a) 软件开发岗位演化得分：(rep_sw_job, requires, Python, ts) - 用 Python 作为代表技能
    #     另取一个 trending skill (Java, 下降) 作为对照
    java_id = None
    for s in range(hs_start, hs_end):
        if _skill_name(s, domain_of) == "Java":
            java_id = s
            break

    sw_py_scores = score_over_time_shared(model, np.array([rep_sw_job]), np.array([python_id]), q_ts_idx, requires_rid, device)[0, 0, :]
    sw_java_scores = score_over_time_shared(model, np.array([rep_sw_job]), np.array([java_id]), q_ts_idx, requires_rid, device)[0, 0, :] \
        if java_id is not None else np.zeros_like(sw_py_scores)

    # (b) Python 技能需求演化得分：在 software_dev 代表岗位上 Python 的得分
    #     已经由 sw_py_scores 给出；另取一个非 software_dev 岗位对照（consulting 域）
    cons_job = None
    for j in range(jt_start, jt_end):
        if domain_of.get(j) == "consulting":
            cons_job = j
            break
    cons_py_scores = score_over_time_shared(model, np.array([cons_job]), np.array([python_id]), q_ts_idx, requires_rid, device)[0, 0, :] \
        if cons_job is not None else np.zeros_like(sw_py_scores)

    # ---- 可视化 ----
    print("\n生成可视化图表...")
    fig, axes = plt.subplots(2, 2, figsize=(18, 11))

    # (1a) 软件开发岗位真实记录数（年度柱状图）
    ax = axes[0, 0]
    ys = sorted(sw_year_counts.keys())
    cs = [sw_year_counts[y] for y in ys]
    bars = ax.bar(ys, cs, color="#2c7fb8", edgecolor="black", linewidth=0.5)
    ax.set_title("软件开发工程师岗位招聘记录数（训练数据真实统计）\nsoftware_dev 域岗位实体作为头实体的四元组数",
                 fontsize=12)
    ax.set_xlabel("年份")
    ax.set_ylabel("记录数")
    ax.grid(True, axis="y", alpha=0.3)
    for bar, c in zip(bars, cs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                str(c), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(ys)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    # (1b) 软件开发岗位模型得分曲线（Python vs Java）
    ax = axes[0, 1]
    ax.plot(q_dates, sw_py_scores, marker="o", markersize=4, linewidth=2,
            color="#d62728", label="Python 技能需求得分")
    ax.plot(q_dates, sw_java_scores, marker="s", markersize=4, linewidth=2,
            color="#1f77b4", label="Java 技能需求得分")
    ax.set_title(f'代表性软件开发岗位"{rep_sw_name}"技能需求得分演化\n(TA-DistMult, 训练时间内)',
                 fontsize=12)
    ax.set_xlabel("时间（季度）")
    ax.set_ylabel("模型得分（越高表示越可能要求该技能）")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    # (2a) Python 技能真实需求数（年度柱状图）
    ax = axes[1, 0]
    ys2 = sorted(py_year_counts.keys())
    cs2 = [py_year_counts[y] for y in ys2]
    bars2 = ax.bar(ys2, cs2, color="#ff7f0e", edgecolor="black", linewidth=0.5)
    ax.set_title("Python 技能需求数（训练数据真实统计）\n(job, requires, Python, ts) 四元组数",
                 fontsize=12)
    ax.set_xlabel("年份")
    ax.set_ylabel("记录数")
    ax.grid(True, axis="y", alpha=0.3)
    for bar, c in zip(bars2, cs2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                str(c), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(ys2)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    # (2b) Python 需求模型得分曲线（software_dev 岗 vs consulting 岗）
    ax = axes[1, 1]
    ax.plot(q_dates, sw_py_scores, marker="o", markersize=4, linewidth=2,
            color="#d62728", label="软件开发岗位 (software_dev)")
    ax.plot(q_dates, cons_py_scores, marker="^", markersize=4, linewidth=2,
            color="#2ca02c", label="咨询岗位 (consulting)")
    ax.set_title("Python 技能需求得分演化（TA-DistMult, 训练时间内）\n不同岗位类型对比",
                 fontsize=12)
    ax.set_xlabel("时间（季度）")
    ax.set_ylabel("模型得分（越高表示越可能要求 Python）")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    plt.tight_layout()
    out_png = os.path.join(VIZ_DIR, "evolution_training_period.png")
    plt.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  图表已保存: {out_png}")

    # ---- 保存结果 JSON ----
    result = {
        "task": "训练数据时间内演化分析",
        "training_period": {"start": str(START_DATE), "end": str(TRAIN_UNTIL)},
        "software_dev_engineer": {
            "domain": "software_dev",
            "n_job_entities": int(len(sw_dev_jobs)),
            "representative_job": rep_sw_name,
            "representative_job_id": int(rep_sw_job),
            "yearly_record_counts": {str(y): int(c) for y, c in sw_year_counts.items()},
            "total_records": int(sum(sw_year_counts.values())),
        },
        "python_skill": {
            "skill_id": int(python_id),
            "yearly_demand_counts": {str(y): int(c) for y, c in py_year_counts.items()},
            "total_demand": int(sum(py_year_counts.values())),
        },
        "model_scores": {
            "model": "TA-DistMult",
            "timestamps_quarterly": [str(d) for d in q_dates],
            "software_dev_job_python_scores": [float(x) for x in sw_py_scores],
            "software_dev_job_java_scores": [float(x) for x in sw_java_scores],
            "consulting_job_python_scores": [float(x) for x in cons_py_scores],
        },
    }
    out_json = os.path.join(RESULTS_DIR, "evolution_training_period.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"  结果已保存: {out_json}")

    # ---- 控制台输出演化趋势摘要 ----
    print("\n" + "=" * 72)
    print("演化趋势摘要")
    print("=" * 72)
    print("\n【软件开发工程师岗位（software_dev 域）】")
    print(f"  · 训练数据时间范围: {START_DATE} ~ {TRAIN_UNTIL}")
    print(f"  · 域内岗位实体数: {len(sw_dev_jobs)}")
    print(f"  · 训练数据内招聘记录总数: {sum(sw_year_counts.values()):,}")
    sw_sorted = sorted(sw_year_counts.items())
    if sw_sorted:
        print(f"  · 最早年份 {sw_sorted[0][0]}: {sw_sorted[0][1]} 条记录")
        print(f"  · 最晚年份 {sw_sorted[-1][0]}: {sw_sorted[-1][1]} 条记录")
        mid = len(sw_sorted) // 2
        print(f"  · 中期年份 {sw_sorted[mid][0]}: {sw_sorted[mid][1]} 条记录")
        trend = sw_sorted[-1][1] - sw_sorted[0][1]
        print(f"  · 趋势: {'上升' if trend > 0 else '下降' if trend < 0 else '持平'} ({trend:+d})")

    print("\n【Python 技能需求】")
    print(f"  · 技能实体 id: {python_id}")
    print(f"  · 训练数据内需求数: {sum(py_year_counts.values()):,}")
    py_sorted = sorted(py_year_counts.items())
    if py_sorted:
        print(f"  · 最早年份 {py_sorted[0][0]}: {py_sorted[0][1]} 条记录")
        print(f"  · 最晚年份 {py_sorted[-1][0]}: {py_sorted[-1][1]} 条记录")
        mid = len(py_sorted) // 2
        print(f"  · 中期年份 {py_sorted[mid][0]}: {py_sorted[mid][1]} 条记录")
        trend = py_sorted[-1][1] - py_sorted[0][1]
        print(f"  · 趋势: {'上升' if trend > 0 else '下降' if trend < 0 else '持平'} ({trend:+d})")

    print("\n【模型推断（TA-DistMult 得分曲线）】")
    print(f"  · 软件开发岗位 Python 得分: {sw_py_scores[0]:.4f}({q_dates[0]}) -> "
          f"{sw_py_scores[-1]:.4f}({q_dates[-1]})")
    print(f"  · 软件开发岗位 Java 得分:   {sw_java_scores[0]:.4f}({q_dates[0]}) -> "
          f"{sw_java_scores[-1]:.4f}({q_dates[-1]})")
    print(f"  · 咨询岗位 Python 得分:     {cons_py_scores[0]:.4f}({q_dates[0]}) -> "
          f"{cons_py_scores[-1]:.4f}({q_dates[-1]})")
    print("\n分析完成。")


if __name__ == "__main__":
    main()
