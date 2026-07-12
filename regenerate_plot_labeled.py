"""用已保存的带标签 JSON 重新生成 web_frontend 2023 Top20 图表（翻译版）。"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils import setup_chinese_font

setup_chinese_font()

VIZ_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# 读取带标签结果
with open(os.path.join(RESULTS_DIR, "predict_web_frontend_2023_labeled.json"),
          "r", encoding="utf-8") as f:
    result = json.load(f)

top20 = result["top20_jobs"]
target_year = result["target_year"]
target_domain = result["target_domain"]

# 从 job_label 中提取简短显示名（去掉 job#id 前缀，保留关键信息）
def short_label(item):
    label = item["job_label"]
    jid = item["job_id"]
    # 命名岗位
    if "(命名岗位)" in label:
        return label.replace(" (命名岗位)", "")
    # 技能分布类：提取领域分布部分
    if "技能领域分布:" in label:
        dist = label.split("技能领域分布:")[1].strip()
        return f"#{jid} {dist}"
    # 命名技能类
    if "命名技能:" in label:
        skills = label.split("命名技能:")[1].strip()
        return f"#{jid} {skills}"
    return label

labels = [short_label(item) for item in top20]
scores = [item["score"] for item in top20]

# 反转顺序（barh 从下往上画）
labels_rev = labels[::-1]
scores_rev = scores[::-1]

fig, ax = plt.subplots(figsize=(15, 9))
colors = plt.cm.viridis(np.linspace(0.15, 0.85, 20))
bars = ax.barh(range(20), scores_rev, color=colors, edgecolor="black", linewidth=0.5)
ax.set_yticks(range(20))
ax.set_yticklabels(labels_rev, fontsize=9)
ax.set_xlabel("技能需求强度 (z-score, 集成平均)", fontsize=11)
ax.set_title(f"{target_year}年 {target_domain} 领域岗位需求预测 Top 20\n"
             f"(集成模型: {', '.join(result['models_used'])})", fontsize=13)
ax.grid(True, axis="x", alpha=0.3)
for bar, sc in zip(bars, scores_rev):
    ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
            f"{sc:+.3f}", va="center", fontsize=8)

plt.tight_layout()
out_path = os.path.join(VIZ_DIR, f"predict{target_year}_{target_domain}_top20_jobs.png")
plt.savefig(out_path, dpi=130, bbox_inches="tight")
plt.close()
print(f"图表已重新生成: {out_path}")
