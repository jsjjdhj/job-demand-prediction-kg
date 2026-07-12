"""共享工具模块：模型加载、时间序列打分、实体解析、字体配置。

消除 predict_python_2026.py、evolution_analysis.py、viz_case_study.py 之间的重复逻辑。
"""
from __future__ import annotations
import os
import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt

from models import build_model, normalize_timestamps, precompute_time_tokens
from data_gen import START_DATE, END_DATE, SKILL_POOL, FEATURED_JOBS, _skill_name

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(_PROJECT_ROOT, "checkpoints")

TOTAL_DAYS = (END_DATE - START_DATE).astype(int)


# ---------------------------------------------------------------------------
# 设备检测
# ---------------------------------------------------------------------------
def get_device(prefer_cuda=True):
    """返回可用设备：安装了 CUDA 版 PyTorch 且有 GPU 时返回 'cuda'，否则 'cpu'。"""
    if prefer_cuda and torch.cuda.is_available():
        print(f"[device] using CUDA: {torch.cuda.get_device_name(0)}", flush=True)
        return "cuda"
    print("[device] using CPU (CUDA not available)", flush=True)
    return "cpu"


# ---------------------------------------------------------------------------
# 模型加载
# ---------------------------------------------------------------------------
def load_trained_model(name, n_ent, n_rel, n_time, device="cpu"):
    """加载已训练的模型 checkpoint。

    Args:
        name: 模型名称，如 "TA-DistMult"
        n_ent, n_rel, n_time: 实体数、关系数、时间戳数
        device: "cpu" 或 "cuda"

    Returns:
        加载好权重的模型（eval 模式）
    """
    safe = name.replace("-", "_")
    ckpt_path = os.path.join(CKPT_DIR, f"{safe}_final.pt")
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(CKPT_DIR, f"{safe}.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"找不到 {name} 的 checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, weights_only=False, map_location=device)
    params = ckpt["params"]
    model = build_model(name, n_ent, n_rel, n_time,
                        emb_dim=params["emb_dim"], gamma_ratio=params["gamma_ratio"],
                        device=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 时间序列打分
# ---------------------------------------------------------------------------
def score_over_time(model, head_ids, tail_ids, timestamps, rel_id, device="cpu"):
    """计算 (head, rel, tail, ts) 在多个时间戳下的分数。

    Args:
        model: 已训练的 TKG 模型
        head_ids: int 或 np.ndarray (N,)，头实体 id
        tail_ids: int 或 np.ndarray (M,)，尾实体 id
        timestamps: np.ndarray (T,)，day-index 数组
        rel_id: int，关系 id
        device: "cpu" 或 "cuda"

    Returns:
        np.ndarray (N, M, T) — scores[i,j,t] = score(head_ids[i], rel_id, tail_ids[j], timestamps[t])
    """
    model.eval()
    head_ids = np.atleast_1d(np.asarray(head_ids, dtype=np.int64))
    tail_ids = np.atleast_1d(np.asarray(tail_ids, dtype=np.int64))
    timestamps = np.atleast_1d(np.asarray(timestamps, dtype=np.int64))
    N, M, T = len(head_ids), len(tail_ids), len(timestamps)
    scores = np.zeros((N, M, T), dtype=np.float32)

    with torch.no_grad():
        for ti, ts in enumerate(timestamps):
            # 构建 N*M 个 (h, r, t) 对
            h_grid = np.repeat(head_ids, M)  # (N*M,)
            t_grid = np.tile(tail_ids, N)    # (N*M,)
            B = N * M
            h = torch.tensor(h_grid, dtype=torch.long, device=device)
            r = torch.full((B,), rel_id, dtype=torch.long, device=device)
            t = torch.tensor(t_grid, dtype=torch.long, device=device)

            if model.kind == "de":
                sig = torch.full((B,),
                                 float(normalize_timestamps(np.array([ts]), TOTAL_DAYS)[0]),
                                 device=device)
            elif model.kind == "ta":
                sig = torch.tensor(precompute_time_tokens(np.array([ts]), START_DATE),
                                   dtype=torch.long, device=device).repeat(B, 1)
            else:  # tero
                ts_clipped = min(int(ts), model.n_time - 1)
                sig = torch.full((B,), ts_clipped, dtype=torch.long, device=device)

            sc = model.score(h, r, t, sig)
            scores[:, :, ti] = sc.cpu().numpy().reshape(N, M)
    return scores


# ---------------------------------------------------------------------------
# 实体解析
# ---------------------------------------------------------------------------
def resolve_skill_id_by_name(domain_of, type_ranges, skill_name):
    """按名称查找技能实体 id。返回第一个匹配的 id，未找到返回 None。"""
    hs_start, hs_end = type_ranges["hard_skill"]
    for s in range(hs_start, hs_end):
        if _skill_name(s, domain_of) == skill_name:
            return s
    return None


def resolve_job_id_by_domain(domain_of, type_ranges, domain):
    """按域查找第一个岗位实体 id。未找到返回 None。"""
    jt_start, jt_end = type_ranges["job_title"]
    for j in range(jt_start, jt_end):
        if domain_of.get(j) == domain:
            return j
    return None


def resolve_featured_jobs(domain_of, type_ranges):
    """解析所有代表性岗位（与 FEATURED_JOBS 定义一致）。"""
    jt_start, jt_end = type_ranges["job_title"]
    job_ids = {}
    for jname, jdom in FEATURED_JOBS.items():
        for j in range(jt_start, jt_end):
            if domain_of.get(j) == jdom and j not in job_ids.values():
                job_ids[jname] = j
                break
    return job_ids


# ---------------------------------------------------------------------------
# 字体配置
# ---------------------------------------------------------------------------
def setup_chinese_font():
    """配置 matplotlib 中文字体（Windows: Microsoft YaHei / SimHei）。"""
    _font_candidates = ["Microsoft YaHei", "SimHei", "SimSun"]
    _available_fonts = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    for _f in _font_candidates:
        if _f in _available_fonts:
            plt.rcParams["font.sans-serif"] = [_f]
            break
    plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# 时间戳工具
# ---------------------------------------------------------------------------
def quarterly_timestamps(start_year=2010, end_year=2025, end_month=1):
    """生成季度时间戳。

    Args:
        start_year: 起始年份
        end_year: 结束年份
        end_month: 结束月份（不包含）

    Returns:
        (dates: np.ndarray[datetime64[D]], ts_idx: np.ndarray[int64])
    """
    dates = []
    y, m = start_year, 1
    while (y, m) < (end_year, end_month):
        dates.append(np.datetime64(f"{y:04d}-{m:02d}-01"))
        m += 3
        if m > 12:
            m -= 12
            y += 1
    dates = np.array(dates, dtype="datetime64[D]")
    ts_idx = (dates - START_DATE).astype(np.int64)
    return dates, ts_idx
