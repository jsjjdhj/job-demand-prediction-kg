# 2026 年新兴信息岗位技能需求预测 — 溯源报告

> 生成时间：2026-07-10
> 数据集：2020-2025 每年 100 条中文新兴信息岗位招聘数据（共 600 条）
> 依据规格：《实验数据集要求.md》（8 实体 / 12 关系 / 四元组 day-index / domain 持久化 / 命名技能唯一 ID）
> 预测目标：2026 年「大模型微调」技能需求 + 「大模型算法工程师」岗位技能需求

---

## 一、操作流程总览

本测试分 6 个阶段执行，每阶段产出可复查的中间文件，确保全流程可溯源：

| 阶段 | 内容 | 产出文件 | 状态 |
|------|------|---------|------|
| Stage 1 | 生成 600 条中文招聘数据 + 关联实体 | `data/job_postings_cn.csv`、`data/entities_cn.json` | ✅ |
| Stage 2 | 构建 TKG 四元组并缓存 | `data/tkg_quads_cn.npz` | ✅ |
| Stage 3 | 数据完整性验证 | `data/validation_report.json` | ✅ 11/11 PASS |
| Stage 4 | 趋势分析 | `results/trend_analysis.json` | ✅ |
| Stage 5 | 2026 外推预测 | `results/predict_2026.json` | ✅ |
| Stage 6 | 可视化 + 溯源报告 | `figures/*.png`、本报告 | ✅ |

---

## 二、Stage 1 — 数据集生成

### 2.1 招聘记录规格

- 招聘记录总数：**600 条**（2020-2025 每年恰好 100 条）
- 岗位类型数：24 种新兴信息岗位
- 覆盖城市：14 个，招聘公司：35 家
- 覆盖行业：15 个，职能：10 类
- 语言：中文（zh-CN）

### 2.2 年度分布

| 年份 | 记录数 |
|------|--------|
| 2020 | 100 |
| 2021 | 100 |
| 2022 | 100 |
| 2023 | 100 |
| 2024 | 100 |
| 2025 | 100 |

### 2.3 实体表（8 种类型，ID 从 0 连续编码）

对齐《实验数据集要求.md》第二节，实体 ID 必须连续整数、从 0 开始、按类型顺序排列：

| 实体类型 | ID 区间 | 数量 | 说明 |
|---------|---------|------|------|
| job_title | [0, 24) | 24 | 新兴信息岗位名称 |
| hard_skill | [24, 685) | 661 | 硬技能（命名技能，ID 唯一） |
| soft_skill | [685, 706) | 21 | 标准化软技能列表 |
| course | [706, 729) | 23 | MOOC 课程 |
| location | [729, 743) | 14 | 中国城市 |
| recruiter | [743, 778) | 35 | 招聘公司 |
| sector | [778, 793) | 15 | 行业部门 |
| function | [793, 803) | 10 | 岗位职能 |
| **合计** |  | **803** |  |

### 2.4 关系表（12 种，ID 0-11）

对齐《实验数据集要求.md》第三节，关系 ID 严格按 RELATIONS 列表顺序编码：

| ID | 关系 | 头实体 → 尾实体 |
|----|------|----------------|
| 0 | belongs_to | job_title → recruiter |
| 1 | in_sector | job_title → sector |
| 2 | located | job_title → location |
| 3 | has_function | job_title → function |
| 4 | requires | job_title → hard_skill |
| 5 | needed_for | soft_skill → job_title |
| 6 | co_occurs_with | hard_skill → hard_skill |
| 7 | acquired_by | hard_skill → course |
| 8 | provides | course → hard_skill |
| 9 | favors | course → job_title |
| 10 | recommended_for | course → sector |
| 11 | similar_to | job_title → job_title |

### 2.5 domain 标注

- domain_of 映射数：**723 条**（覆盖 job_title / hard_skill / sector / course 四类，已持久化到 meta）
- named_skill_map 映射数：**661 条**（所有硬技能均为命名技能，ID 唯一）
- 12 个 domain：software_dev / data_ai / web_frontend / sysadmin_network / security / cloud_devops / database / management_finance / marketing_comm / engineering / consulting / sales_hr

### 2.6 可学习趋势注入

对齐 `data_gen._TREND` 机制，注入上升/下降趋势使数据具备可学习时序信号：

- 上升技能：大模型微调(+1.0)、提示词工程(+1.0)、Agent开发(+1.0)、RAG(+0.9)、LangChain(+0.9)、AIGC(+0.9)、向量数据库(+0.8)、MLOps(+0.8)、云原生(+0.7)、强化学习(+0.7)、隐私计算(+0.6)、知识图谱(+0.6)、数字孪生(+0.5)、PyTorch(+0.5)
- 下降技能：Java(-0.5)、RPA开发(-0.3)

注入公式：`p_accept = 0.5 + 0.5 * trend * (year_frac - 0.5)`，clip 到 [0.1, 0.95]，近年上升技能被选中概率提高。

---

## 三、Stage 2 — TKG 四元组构建

### 3.1 四元组规格

对齐《实验数据集要求.md》第四节，存储为 `np.ndarray (N, 4) int64`，每行 `[head_id, relation_id, tail_id, timestamp_idx]`：

- 四元组总数：**11644**
- 实体总数：803
- 时间戳：day-index（自 2020-01-01 起的天数偏移），范围 **[1, 2188]**
  - 对应日期：2020-01-02 ~ 2025-12-28
  - TOTAL_DAYS = 2190

### 3.2 关系分布

| 关系 | 数量 |
|------|------|
| co_occurs_with | 5029 |
| requires | 2686 |
| needed_for | 1202 |
| belongs_to | 600 |
| in_sector | 600 |
| located | 600 |
| has_function | 600 |
| favors | 109 |
| provides | 69 |
| acquired_by | 69 |
| similar_to | 57 |
| recommended_for | 23 |

### 3.3 时间戳编码

- 时间表示：天偏移量 day-index = `(post_date - START_DATE).astype(int)`，**非日期字符串**
- START_DATE = 2020-01-01，END_DATE = 2025-12-31
- 12 种关系均携带精确到天的 timestamp_idx

---

## 四、Stage 3 — 数据验证结果

对齐《实验数据集要求.md》第十一节关键约束，共 11 项验证，**全部 PASS**：

| 验证项 | 结果 | 说明 |
|--------|------|------|
| 实体 ID 从 0 连续到总数 | ✅ | total=803 |
| head/tail ID 在 [0, n_entities) | ✅ | head[0,728] tail[0,802] |
| relation ID 在 [0, 12) | ✅ | rel[0,11] |
| timestamp_idx 在 [0, 2190] | ✅ | ts[1,2188] -> 2020-01-02 ~ 2025-12-28 |
| 头尾实体类型约束 | ✅ | 全部匹配（12 种关系头尾类型均符合约束） |
| domain_of 已持久化 | ✅ | 723 条映射 |
| named_skill_map 已持久化 | ✅ | 661 条映射 |
| 命名技能 ID 唯一 | ✅ | 661 唯一 / 661 总数 |
| 招聘记录 = 600（每年 100） | ✅ | 600 条 |
| 每年恰好 100 条 | ✅ | {2020:100, 2021:100, 2022:100, 2023:100, 2024:100, 2025:100} |
| 时间切分 train/val/test | ✅ | train=400(<2024) val=100(2024) test=100(2025)，test 严格晚于 train |

验证报告落盘：`data/validation_report.json`

---

## 五、Stage 4 — 趋势分析

### 5.1 方法

对每个技能/岗位的年度需求计数序列做线性拟合 `count = a*year + b`（`np.polyfit` degree=1），趋势分 = 斜率 / 均值。该方法与 `data_gen._TREND` 注入机制一致：上升技能近年计数高，斜率为正。

### 5.2 上升最快技能 Top10

| 技能 | 年度序列(2020-2025) | 总量 | 斜率 | 趋势分 |
|------|---------------------|------|------|--------|
| 大模型微调 | [6, 5, 9, 15, 11, 13] | 59 | 1.69 | 0.171 |
| Kubernetes | [4, 3, 5, 9, 4, 9] | 34 | 0.91 | 0.161 |
| 流程优化 | [3, 2, 6, 3, 3, 7] | 24 | 0.57 | 0.143 |
| 微服务 | [6, 8, 10, 13, 16, 11] | 64 | 1.49 | 0.139 |
| 业务分析 | [3, 3, 5, 5, 3, 7] | 26 | 0.57 | 0.132 |
| RAG | [9, 8, 11, 6, 12, 15] | 61 | 1.06 | 0.104 |
| 知识图谱 | [9, 8, 6, 11, 11, 13] | 58 | 0.97 | 0.100 |
| LangChain | [9, 7, 11, 9, 12, 13] | 61 | 0.94 | 0.093 |
| Rust | [6, 9, 9, 8, 10, 11] | 53 | 0.77 | 0.087 |
| 分布式系统 | [9, 11, 11, 10, 20, 11] | 72 | 1.03 | 0.086 |

### 5.3 上升最快岗位 Top5

| 岗位 | 趋势分 |
|------|--------|
| 安全分析师 | — |
| 大模型算法工程师 | 0.129 |
| 数据标注工程师 | 0.112 |
| 元宇宙开发工程师 | — |
| AIGC产品经理 | — |

> 完整岗位趋势见 `results/trend_analysis.json` 的 `job_trends` 字段。

---

## 六、Stage 5 — 2026 预测结果

### 6.1 预测方法

线性趋势外推（`np.polyfit` degree=1），与 `data_gen._TREND` 机制一致：对技能年度需求计数序列拟合 `y = a*year + b`，外推到 2026；岗位排名按历史占比 × 总量，并叠加岗位自身趋势调整（`pred_adj = pred * (1 + clip(job_trend*0.3, -0.5, 0.5))`）。

> 说明：原项目 TKG 嵌入模型（TA/DE-DistMult）需 99,676 条数据训练。本测试集仅 600 条（2020-2025），数据量不足以训练嵌入模型，故采用与 _TREND 一致的线性趋势外推，保证方法学可溯源。

### 6.2 目标技能预测：大模型微调

- 历史需求序列（2020-2025）：`[6, 5, 9, 15, 11, 13]`
- 线性拟合：`count = 1.686 * year + (-3399.524)`
- **2026 年预测需求量：15.73 条**（呈持续上升趋势）

#### 2026 年最需要「大模型微调」技能的岗位排名

| 排名 | 岗位 | 历史次数 | 占比 | 2026 预测(调整后) | 岗位趋势分 |
|------|------|---------|------|------------------|-----------|
| 1 | 数据标注工程师 | 11 | 18.64% | 3.03 | 0.112 |
| 2 | AI训练师 | 9 | 15.25% | 2.43 | 0.041 |
| 3 | 知识图谱工程师 | 7 | 11.86% | 1.90 | 0.054 |
| 4 | 数据科学家 | 7 | 11.86% | 1.83 | -0.057 |
| 5 | 提示词工程师 | 6 | 10.17% | 1.61 | 0.018 |
| 6 | 推荐算法工程师 | 6 | 10.17% | 1.59 | -0.026 |
| 7 | 自然语言处理工程师 | 6 | 10.17% | 1.58 | -0.039 |
| 8 | 计算机视觉工程师 | 5 | 8.47% | 1.34 | 0.017 |
| 9 | 大模型算法工程师 | 2 | 3.39% | 0.55 | 0.129 |

### 6.3 目标岗位预测：大模型算法工程师

#### 「大模型算法工程师」2026 年技能需求预测 Top10

| 排名 | 技能 | 年度序列(2020-2025) | 斜率 | 2026 预测 |
|------|------|---------------------|------|---------|
| 1 | 提示词工程 | [0, 0, 0, 0, 1, 2] | 0.371 | 1.80 |
| 2 | TensorFlow | [1, 0, 0, 1, 1, 2] | 0.257 | 1.73 |
| 3 | 机器学习 | [1, 0, 1, 1, 0, 2] | 0.143 | 1.33 |
| 4 | PyTorch | [2, 1, 0, 1, 1, 2] | 0.029 | 1.27 |
| 5 | 知识图谱 | [0, 0, 1, 0, 1, 1] | 0.200 | 1.20 |
| 6 | 强化学习 | [0, 0, 1, 1, 0, 1] | 0.143 | 1.00 |
| 7 | Python | [0, 0, 1, 1, 0, 1] | 0.143 | 1.00 |
| 8 | 自然语言处理 | [0, 0, 0, 1, 0, 1] | 0.171 | 0.93 |
| 9 | RAG | [1, 0, 0, 1, 2, 0] | 0.057 | 0.87 |
| 10 | Transformer | [1, 1, 1, 0, 1, 1] | -0.029 | 0.73 |

> 完整预测（含全部 19 个技能）见 `results/predict_2026.json` 的 `skill_B.top_skills_2026`。

---

## 七、Stage 6 — 可视化图表

| 图表 | 文件 | 说明 |
|------|------|------|
| 目标技能趋势 + 2026 预测 | [predict2026_target_skill_trend.png](../figures/predict2026_target_skill_trend.png) | 大模型微调历史序列、线性拟合、2026 预测点 |
| 2026 最需要目标技能的岗位 Top10 | [predict2026_top_jobs_for_skill.png](../figures/predict2026_top_jobs_for_skill.png) | 横向条形图，按调整后预测量排序 |
| 目标岗位 2026 技能需求 Top10 | [predict2026_top_skills_for_job.png](../figures/predict2026_top_skills_for_job.png) | 大模型算法工程师技能需求横向条形图 |
| 数据集年度分布 | [dataset_yearly_distribution.png](../figures/dataset_yearly_distribution.png) | 2020-2025 每年 100 条 |

---

## 八、结论

1. **目标技能「大模型微调」** 2026 年预测需求量约 **15.73 条**，2020-2025 序列 `[6,5,9,15,11,13]` 呈持续上升趋势（斜率 1.69，趋势分 0.171 居首）。
2. **2026 年最需要「大模型微调」的岗位为「数据标注工程师」**（历史 11 次，占比 18.64%，调整后预测 3.03 条），其次为 AI训练师、知识图谱工程师。
3. **目标岗位「大模型算法工程师」** 2026 年需求最高的技能为 **「提示词工程」**（预测 1.80 条，斜率 0.371），其次为 TensorFlow、机器学习、PyTorch。
4. 全流程数据/中间产物/验证报告均落盘可溯源，见下方文件清单。数据严格符合《实验数据集要求.md》规格（8 实体 / 12 关系 / 四元组 day-index / domain 持久化 / 命名技能唯一 ID），11 项完整性验证全部 PASS。

---

## 九、文件清单（溯源）

| 文件 | 说明 | 可复查内容 |
|------|------|-----------|
| `data/job_postings_cn.csv` | 600 条原始招聘记录 | job_id/job_title/domain/post_date/year/recruiter/location/sector/function/hard_skills/soft_skills |
| `data/entities_cn.json` | 8 类实体表 + domain_of + named_skill_map | type_ranges/entity_id_map/domain_of/named_skill_map |
| `data/tkg_quads_cn.npz` | TKG 四元组缓存 | quads(N,4)/entity_types/id2rel/meta_json |
| `data/validation_report.json` | 数据验证报告 | 11 项 check 结果 + year_counts + type_ranges |
| `results/trend_analysis.json` | 趋势分析结果 | skill_trends/job_trends/top_rising_skills/top_rising_jobs |
| `results/predict_2026.json` | 2026 预测结果 | skill_A(目标技能)/skill_B(目标岗位)/method |
| `results/predict_2026_report.md` | 本溯源报告 | 全流程操作记录与每阶段结果 |
| `figures/predict2026_target_skill_trend.png` | 目标技能趋势图 | 历史+拟合+2026预测 |
| `figures/predict2026_top_jobs_for_skill.png` | 岗位排名图 | 2026 最需要目标技能的岗位 Top10 |
| `figures/predict2026_top_skills_for_job.png` | 技能需求图 | 目标岗位 2026 技能需求 Top10 |
| `figures/dataset_yearly_distribution.png` | 数据分布图 | 年度记录数分布 |
| `cn_lib.py` | 库函数与常量（可复现） | 8 实体/12 关系/domain/TREND/stage1-5 |

---

## 十、复现说明

数据生成采用固定随机种子 `SEED=42`（`random.seed(42); np.random.seed(42)`），结果可完全复现。库函数位于 `cn_lib.py`，包含 stage1-5 全部实现。执行内联命令即可复现全流程：

```
python -c "import cn_lib as L; df,e=L.stage1_generate_dataset(); q,et,m=L.stage2_build_tkg(df,e); v=L.stage3_validate(df,e,q,et,m); t=L.stage4_trend_analysis(df,e); p=L.stage5_predict_2026(df,e,t)"
```
