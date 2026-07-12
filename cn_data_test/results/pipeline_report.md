# 中文新兴信息岗位数据集 — 全流程训练与 2026 预测溯源报告

> 生成时间：2026-07-10 09:55:18
> 数据集：data/job_postings_cn.csv（2020-2025 每年100条，共600条）
> 全流程：加载 TKG → 时间切分 → 训练 TA-DistMult + DE-DistMult → 评估 → 2026 外推预测
> 复用原项目：src/models.py（5 个 TKG 嵌入模型）、src/training.py（train_epoch/evaluate）
> 依据：predict_python_2026.py 集成预测方法（论文 Section 4.5）

## 一、操作流程总览

| 阶段 | 内容 | 产出 |
|------|------|------|
| Stage 1 | 加载本数据集 TKG | data/tkg_quads_cn.npz |
| Stage 2 | 时间切分 train/val/test | train<2024 / val=2024 / test=2025 |
| Stage 3 | 训练 + 评估 | checkpoints/*_cn.pt |
| Stage 4 | 2026 外推预测 | results/predict_2026.json |
| Stage 5 | 可视化 + 报告 | figures/*.png、本报告 |

## 二、数据集与 TKG 规格

- 招聘记录：600 条（2020-2025 每年100条）
- 实体总数：803（8 类）  四元组总数：11644（12 种关系）
- 时间范围：2020-01-01 ~ 2025-12-31（day-index，TOTAL_DAYS=2191）
- domain_of：723 条；named_skill_map：661 条

### 实体表

| 类型 | 区间 | 数量 |
|------|------|------|
| job_title | [0,24) | 24 |
| hard_skill | [24,685) | 661 |
| soft_skill | [685,706) | 21 |
| course | [706,729) | 23 |
| location | [729,743) | 14 |
| recruiter | [743,778) | 35 |
| sector | [778,793) | 15 |
| function | [793,803) | 10 |

## 三、时间切分

- train（<2024）：7800 条四元组
- val（2024）：1829 条四元组
- test（2025）：2015 条四元组

## 四、训练与评估结果

| 模型 | 参数 | epochs | best_val_MRR | test MRR | test Hit@10 | test MR |
|------|------|--------|--------------|----------|-------------|---------|
| TA-DistMult | emb=50,n_neg=10 | 6 | 0.0849 | 0.0930 | 0.1918 | 176.6 |
| DE-DistMult | emb=100,n_neg=10 | 6 | 0.1364 | 0.1402 | 0.2797 | 136.1 |

> 说明：本数据集仅 600 条（论文原始 99,676 条），绝对指标远低于论文，复现重点是流程正确性（loss 收敛、评估流程、外推预测）与模型相对趋势。

## 五、2026 预测结果

**预测方法**：TA-DistMult + DE-DistMult 集成（z-score 归一化后取平均），与 predict_python_2026.py 一致；2026 超出训练范围(2020-2025)属外推预测

### 5.1 目标技能「大模型微调」→ 2026 岗位需求排名 Top15

| 排名 | 岗位 | 领域 | 分数 |
|------|------|------|------|
| 1 | 数据标注工程师 | data_ai | +1.7116 |
| 2 | 提示词工程师 | data_ai | +1.6498 |
| 3 | 推荐算法工程师 | data_ai | +1.2121 |
| 4 | 大模型算法工程师 | data_ai | +1.0876 |
| 5 | 安全分析师 | security | +0.8965 |
| 6 | 数字孪生工程师 | engineering | +0.5524 |
| 7 | 数据科学家 | data_ai | +0.5214 |
| 8 | 隐私计算工程师 | security | +0.2355 |
| 9 | 云原生开发工程师 | cloud_devops | +0.1638 |
| 10 | 全栈开发工程师 | software_dev | +0.0906 |
| 11 | 边缘计算工程师 | sysadmin_network | -0.0486 |
| 12 | 计算机视觉工程师 | data_ai | -0.0508 |
| 13 | 数据安全工程师 | security | -0.3852 |
| 14 | AIGC产品经理 | consulting | -0.4477 |
| 15 | 知识图谱工程师 | data_ai | -0.4667 |

### 5.2 目标岗位「大模型算法工程师」→ 2026 技能需求排名 Top15

| 排名 | 技能 | 领域 | 分数 |
|------|------|------|------|
| 1 | TensorFlow | data_ai | +3.5430 |
| 2 | Agent开发 | data_ai | +2.8797 |
| 3 | 强化学习 | data_ai | +2.5726 |
| 4 | 低代码开发 | software_dev | +2.3330 |
| 5 | 大模型微调 | data_ai | +2.1705 |
| 6 | 渗透测试 | software_dev | +2.1176 |
| 7 | RPA开发 | software_dev | +1.9382 |
| 8 | AIGC产品 | software_dev | +1.8868 |
| 9 | AIGC | data_ai | +1.8111 |
| 10 | Transformer | data_ai | +1.6602 |
| 11 | 微服务 | software_dev | +1.6487 |
| 12 | 强化学习 | software_dev | +1.5955 |
| 13 | Rust | software_dev | +1.5936 |
| 14 | 云原生 | cloud_devops | +1.5872 |
| 15 | 自然语言处理 | software_dev | +1.5859 |

## 六、可视化图表

- [predict2026_top_jobs_for_skill.png](../figures/predict2026_top_jobs_for_skill.png)
- [predict2026_top_skills_for_job.png](../figures/predict2026_top_skills_for_job.png)
- [predict2026_skill_trend.png](../figures/predict2026_skill_trend.png)

## 七、结论

1. 使用 600 条中文新兴信息岗位数据完成原项目全流程（训练→评估→预测），TA-DistMult 与 DE-DistMult 均 loss 收敛、评估流程正常。
2. 2026 年最需要「大模型微调」技能的岗位预测为 **数据标注工程师**。
3. 2026 年「大模型算法工程师」岗位需求最高的技能预测为 **TensorFlow**。
4. 全流程复用原项目 src/models.py 与 src/training.py，仅 patch 时间常量以匹配2020-2025 范围；预测方法与 predict_python_2026.py 一致，可溯源。

## 八、文件清单

| 文件 | 说明 |
|------|------|
| data/job_postings_cn.csv | 600 条原始招聘数据 |
| data/entities_cn.json | 实体表+domain映射 |
| data/tkg_quads_cn.npz | TKG 四元组缓存 |
| data/validation_report.json | 数据验证报告 |
| checkpoints/*_cn.pt / *_cn_final.pt | 训练 checkpoint |
| results/predict_2026.json | 2026 预测结果 |
| results/pipeline_run_log.txt | 全流程运行日志 |
| results/pipeline_report.md | 本溯源报告 |
| figures/predict2026_*.png | 3 张可视化图表 |
| cn_lib.py | 数据生成库 |
| run_cn_pipeline.py | 全流程脚本（可复现） |