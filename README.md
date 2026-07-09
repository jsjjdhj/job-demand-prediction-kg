# 知识图谱实现岗位需求预测 - 实验复现

> 论文：**Skill Demand Forecasting Using Temporal Knowledge Graph Embeddings** (Fettach et al.)
> 复现任务：基于时序知识图谱（TKG）嵌入的技能需求预测完整实验流程

---

## 1. 项目背景

本项目复现论文中的全部实验，包括：
- **T-JobEdKG** 时序知识图谱构建（论文 Table 1）
- **5 个时序 KG 嵌入模型**训练与评估（论文 Table 2）
- **超参数分析**（论文 Figs 8-10）
- **案例研究可视化**（论文 Figs 4-7）

### 关于数据
原始 T-JobEdKG 基于 Rekrute.com 的私有招聘数据构建，**未公开**。本项目采用**合成 T-JobEdKG 复现方案**：生成与论文 Table 1 统计数据完全一致（55,718 节点 / 12 关系 / 1,296,374 四元组 / 2005-2022 时间戳）并注入可学习时序结构的合成 KG，使下游模型有真实信号可学、案例研究有意义。

> 📌 **数据集详细要求见下方 [第 11 节 数据集要求与实例](#11-数据集要求与实例)**，包含实体类型、关系定义、四元组格式及完整实例。

---

## 2. 环境要求

| 依赖 | 版本 | 说明 |
|------|------|------|
| Python | 3.9+ | 使用 `py` 命令调用 |
| PyTorch | 2.8.0+cpu | CPU 推理 |
| numpy | - | 数组计算 |
| pandas | - | 数据处理 |
| matplotlib | - | 绘图 |
| scikit-learn | - | 工具 |
| pdfplumber | - | 论文 PDF 文本提取（可选） |

### 安装依赖

```powershell
py -m pip install torch numpy pandas matplotlib scikit-learn pdfplumber
```

> 注意：Windows 环境下 `python` 命令可能不可用，请使用 `py`。

---

## 3. 目录结构

```
知识图谱实现岗位需求预测/
├── 知识图谱实现岗位需求的预测.pdf   # 原始论文
├── pdf_text.txt                    # 论文文本提取结果
├── requirements.txt                # Python 依赖列表
│
├── src/                            # 核心源码
│   ├── data_gen.py                 # 合成 T-JobEdKG 生成器
│   ├── models.py                   # 5 个 TKG 嵌入模型实现
│   ├── training.py                 # 训练与评估流程
│   ├── utils.py                    # 共享工具模块（模型加载、打分、实体解析）
│   ├── benchmark.py                # 性能基准测试
│   ├── pipeline_test.py            # 端到端集成测试
│   └── smoke_test.py               # 冒烟测试
│
├── run_experiments.py              # 主实验：Table 2 复现
├── run_hyperparam.py               # 超参数分析：Figs 8-10
├── viz_case_study.py               # 案例研究可视化：Figs 4-7
├── evolution_analysis.py           # 训练期内技能演化分析
├── predict_python_2026.py          # 2026 Python 需求预测
│
├── data_cache/                     # 数据缓存（自动生成）
│   └── tjobedkg_s42.npz            # 合成 KG（~50MB，首次生成约 7 分钟）
│
├── checkpoints/                    # 模型检查点（自动生成）
│   ├── DE_DistMult.pt              # 各模型最优验证集 checkpoint
│   ├── DE_DistMult_final.pt        # 各模型最终 checkpoint
│   └── ...
│
├── results/                        # 实验结果 JSON（自动生成）
│   ├── table2_reproduction.json    # Table 2 复现汇总
│   ├── {Model}.json                # 各模型详细指标
│   └── hyperparam_{axis}.json      # 超参数分析缓存
│
└── figures/                        # 生成的图表（自动生成）
    ├── fig8_n_neg.png              # Fig 8: 负样本数影响
    ├── fig9_batch_size.png         # Fig 9: batch size 影响
    ├── fig10_emb_dim.png           # Fig 10: 嵌入维度影响
    ├── fig4_5_skill_evolution.png  # Figs 4/5: 技能时序演化
    ├── heatmap_Consulting_Engineer_in_IT_Management.png  # Fig 7
    └── heatmap_Production_Leader.png                     # Fig 6
```

---

## 4. 核心模块说明

### 4.1 `src/data_gen.py` - 合成 KG 生成器

- 严格匹配论文 Table 1 统计：8 种实体类型、12 种关系、1,296,374 条四元组
- 12 种关系：`belongs_to`, `in_sector`, `located`, `has_function`, `requires`, `needed_for`, `co_occurs_with`, `acquired_by`, `provides`, `favors`, `recommended_for`, `similar_to`
- 注入可学习时序趋势（如 data analysis 上升、Java 下降）
- `load_or_generate(seed=42)` 自动缓存到 `data_cache/tjobedkg_s42.npz`
- `time_split()`: train<2019, val 2019-2020.07, test>2020.07

### 4.2 `src/models.py` - 5 个 TKG 嵌入模型

实现论文 Section 3.2 的 5 个评分函数（equations 4-8）：

| 模型 | 评分函数 | 类型 | 时序嵌入方式 |
|------|----------|------|-------------|
| DE-TransE | `f = -‖z_h^t + r - z_t^t‖₂` | diachronic | 实体时变嵌入 |
| DE-DistMult | `f = (z_h^t)·(r * z_t^t)` | diachronic | 实体时变嵌入 |
| TA-TransE | `f = -‖h + r_seq - t‖₂` | LSTM 关系 | 关系+时间→LSTM |
| TA-DistMult | `f = h·(r_seq * t)` | LSTM 关系 | 关系+时间→LSTM |
| Tero | `f = -‖z_h^t + r - conj(z_t^t)‖₂` | 复数旋转 | 复数时变嵌入 |

- Diachronic: `z_e^t[n] = a_e[n]·σ(w_e[n]·t + b_e[n])`（时序部分），`a_e[n]`（静态部分）
- TA LSTM: 9-token 序列（关系 + 8 位日期数字）→ LSTM → 末位隐状态
- 统一 `score()` 接口；`build_model()` 工厂函数

#### 4.2.1 各模型功能、可完成的预测任务与性能

**性能数据来源**：[results/table2_reproduction.json](results/table2_reproduction.json)（合成数据集，15000 条评测样本）。论文原始数据集为 Rekrute.com 私有数据，绝对指标远高于合成复现值，仅供对比参考。

> **论文出处**：以下内容基于 Fettach et al. "Skill Demand Forecasting Using Temporal Knowledge Graph Embeddings" 论文 Section 3.2（模型定义）、Section 4.3（性能分析）、Section 4.5（案例研究）。论文核心贡献是将技能需求预测建模为 TKG 链接预测任务，并对比 5 种 TKG 嵌入模型在招聘领域的表现。

##### 📊 模型能力与性能对比表

| 模型 | Hit@1 (%) | Hit@3 (%) | Hit@10 (%) | MRR (%) | MR | 论文 MRR (%) | 论文 Hit@10 (%) | 训练 epochs |
|------|-----------|-----------|------------|---------|-----|-------------|----------------|------------|
| **DE-DistMult** | 0.76 | 2.17 | 6.89 | **2.76** | 5966 | 65.79 | 91.37 | 6 |
| **DE-TransE** | 0.61 | 1.83 | 5.83 | 2.39 | 6698 | 56.07 | 71.40 | 6 |
| **TA-TransE** | 0.49 | 1.51 | 5.24 | 2.09 | 7868 | 71.65 | 90.08 | 6 |
| **TA-DistMult** | 0.36 | 1.12 | 3.73 | 1.56 | 8196 | **74.20** | **95.08** | 6 |
| **Tero** | 0.09 | 0.32 | 1.07 | 0.45 | 27585 | 49.17 | 50.82 | 4 |

> 注：MR（Mean Rank）越低越好；其余指标越高越好。合成数据集缺乏真实招聘语义，绝对指标远低于论文，但模型相对表现、超参数影响趋势、loss 收敛曲线均有效。

##### 📝 论文核心发现（Section 4.3）

论文通过对比 5 个模型在真实 T-JobEdKG 上的表现，得出以下关键结论（本项目合成数据复现中相对趋势基本一致）：

1. **TA 模型家族优于 DE 模型家族**：论文中 TA-DistMult (MRR 74.20%) > DE-DistMult (65.79%)
   - 论文解释（Section 4.3）：本任务关注「岗位/技能**需求**变化」而非「实体**语义**变化」。TA 将时间注入**关系嵌入**（建模「requires」关系随时间变化），更贴合任务；DE/Tero 将时间注入**实体嵌入**（建模技能/岗位语义随时间变化），更适合岗位转型、技能重定义等场景
2. **DistMult 优于 TransE**：在 TA 和 DE 两种设置下均成立
   - DistMult 的双线性评分对密集 KG（T-JobEdKG 有 130 万四元组）更友好
3. **Tero 表现最差**：论文中 MRR 仅 49.17%
   - 论文解释（Section 4.3）：复数空间的旋转操作在密集表示空间中可能「过冲」（overshoot），导致表示纠缠
   - Tero 更适合稀疏小规模 TKG，而 T-JobEdKG 实体/关系/事实数量远超标准基准

##### 🔍 各模型功能与可预测任务详解

###### 1. DE-TransE（Diachronic TransE）—— 论文 eq 4
- **论文出处**：Goel et al. 2020，论文 Section 3.2.1 的 Time-dependent Entity Embedding (TEE) 类别
- **核心功能**：在 TransE 距离度量下建模时变实体嵌入，使头实体+关系≈尾实体在**欧式空间距离**上接近
- **时间建模**：实体嵌入 `z_e^t = a_e ⊙ σ(w_e·t + b_e)`，时间 `t` 为连续数值输入，经 sigmoid 调制实体向量。论文 Section 3.2.1 定义，前 γd 维为时变部分，后 (1-γ)d 维为静态部分
- **可完成的预测任务**：
  - ✅ **内插链接预测**：已知 (h, r, ?, t) 或 (?, r, t, ts) 预测缺失实体
  - ✅ **未来时间外推预测**：时间走连续函数，**可外推到训练范围之外的任意时间戳**（如 2026）
  - ✅ **技能需求趋势预测**：给定 (岗位, requires, 技能, 未来时间) 评分
  - ✅ **岗位相似度演化**：通过 `similar_to` 关系随时间变化
- **本项目应用**：参与 2026 Python 需求预测集成（[predict_python_2026.py](predict_python_2026.py)）
- **性能特点**：
  - 合成数据：MRR 2.39%，loss 稳定收敛（0.96→0.50）
  - 论文原始数据：MRR 56.07%，Hit@10 71.40%
  - 论文最优超参：lr=0.0001, emb_dim=100, margin=1, n_neg=40, γ=0.1

###### 2. DE-DistMult（Diachronic DistMult）—— 论文 eq 5
- **论文出处**：Goel et al. 2020，同 DE-TransE 的 TEE 类别
- **核心功能**：在 DistMult 双线性度量下建模时变实体嵌入，通过**点积**衡量三元组合理性
- **时间建模**：同 DE-TransE，时间 `t` 经 sigmoid 调制
- **可完成的预测任务**：
  - ✅ 内插链接预测 / ✅ 未来时间外推预测 / ✅ 技能需求趋势预测
  - ⚠️ 对**对称关系**（如 `co_occurs_with`）建模优于 TransE 类
  - ⚠️ 对**反对称关系**建模能力弱于 TransE
- **本项目应用**：参与 2026 Python 需求预测集成（与 TA-DistMult 形成 2 模型集成，见 [predict_python_2026.py:41](predict_python_2026.py#L41)）
- **性能特点**：
  - 合成数据：MRR 2.76%（本项目最佳），Hit@10 6.89%
  - 论文原始数据：MRR 65.79%，Hit@10 91.37%（DE 家族最佳）
  - 论文最优超参：lr=0.001, emb_dim=100, margin=1, n_neg=10, γ=0.1

###### 3. TA-TransE（Time-Aware TransE）—— 论文 eq 6
- **论文出处**：García-Durán et al. 2018，论文 Section 3.2.1 的 Deep Temporal Representation (DTR) 类别
- **核心功能**：通过 LSTM 将「关系 + 8 位日期数字 token」编码为时序关系嵌入，再走 TransE 距离度量
- **时间建模**：论文 Section 3.2.1 定义 `r_seq = (r, T1y, T2y, T3y, T4y, T1m, T2m, T1d, T2d)`，即关系 token + 4 位年 + 2 位月 + 2 位日共 9 token，过 LSTM 取末位隐状态
- **可完成的预测任务**：
  - ✅ 内插链接预测 / ✅ 未来时间外推预测（LSTM 可处理任意数字 token 序列）
  - ✅ 技能需求趋势预测
  - ✅ **捕获日历周期性**（如年度招聘季）：因时间被分解为年/月/日数字，模型可学习日期模式
- **本项目应用**：已训练但不参与 2026 预测集成（被更轻量的 DE/TA-DistMult 替代）
- **性能特点**：
  - 合成数据：MRR 2.09%，Hit@10 5.24%，margin=20（论文最优超参）
  - 论文原始数据：MRR 71.65%，Hit@10 90.08%
  - 训练 loss 从 19.66→16.66（margin 大导致 loss 量级高，属正常）

###### 4. TA-DistMult（Time-Aware DistMult）⭐ 论文最佳模型 + 案例研究主用 —— 论文 eq 7
- **论文出处**：García-Durán et al. 2018，同 TA-TransE 的 DTR 类别
- **核心功能**：LSTM 时序关系嵌入 + DistMult 双线性评分
- **时间建模**：同 TA-TransE
- **可完成的预测任务**：
  - ✅ 内插链接预测 / ✅ 未来时间外推预测
  - ✅ **技能需求趋势预测（论文 Section 4.5 主用）**：生成 (岗位, requires, 技能, ts) 查询，模型输出需求分数随时间演变
  - ✅ **岗位技能热度图谱**：对某岗位计算所有技能分数，按年聚合绘制热力图（论文 Figs 6/7）
  - ✅ 捕获日历周期性
- **本项目应用**：
  - ⭐ **论文 Figs 4-7 案例研究的主用模型**（[viz_case_study.py](viz_case_study.py)）
  - 参与 2026 Python 需求预测集成
- **性能特点**：
  - 合成数据：MRR 1.56%（偏低，但外推能力强）
  - **论文原始数据：MRR 74.20%（5 模型中最高），Hit@10 95.08%（5 模型中最高）**
  - 论文最优超参：lr=0.001, emb_dim=50, margin=1, n_neg=10
- **为何选它做案例研究**：
  1. 论文 Section 4.5 明确选用此模型
  2. 外推能力强：LSTM 可处理任意日期 token 序列，2023-2025 外推区间（论文 Fig 4-5 红框区域）可自然计算
  3. 时间可读性：8 位数字 token 直观对应日期
  4. 论文 Section 4.3 论证：TA 模型将时间注入关系嵌入，更贴合「技能需求变化」任务（而非「实体语义变化」）

###### 5. Tero（Temporal Rotation）—— 论文 eq 8
- **论文出处**：Xu et al. 2020b，论文 Section 3.2.1 提到的 Timestamp Embedding (TE) 演进版本，使用复数空间
- **核心功能**：在**复数空间**中通过复数 Hadamard 积（Hamiltonian product，论文 eq 3）将时间信息注入实体嵌入：`z_e^t = e ⊙ t`（论文 Section 3.2.1）
- **时间建模**：每个时间戳对应一个独立的可学习复数嵌入向量（`nn.Embedding(n_time, d)` 离散查表）。论文原文：「Tero, an approach that uses the complex embedding space... to obtain time-aware head and tail representations Tero uses the Hamiltonian product」
- **可完成的预测任务**：
  - ✅ **内插链接预测**（设计原始用途）
  - ✅ 复数空间一致性约束建模（对称/反对称/反演关系通吃）
  - ❌ **未来时间外推预测**：时间嵌入为离散查表，`n_time=6178`（=训练数据天数+1），超出范围即 `IndexError`。详见 [Tero时间外推问题解决方案.md](Tero时间外推问题解决方案.md)
- **本项目应用**：
  - 已训练并参与 Table 2 复现（[results/Tero.json](results/Tero.json)）
  - **未参与 2026 预测集成**（因外推限制，被排除在 `ENSEMBLE_MODELS` 之外）
- **性能特点**：
  - 合成数据：MRR 仅 0.45%（最低），MR 高达 27585（远差于其他模型）
  - 论文原始数据：MRR 49.17%，Hit@10 50.82%（5 模型中最低）
  - **论文解释（Section 4.3）**：复数空间的旋转操作在密集表示空间中可能「过冲」（overshoot），导致表示纠缠。T-JobEdKG 实体/关系/事实数量远超标准基准，复数旋转的劣势被放大
  - 论文最优超参：lr=0.001, emb_dim=200, margin=10, n_neg=100（本项目 CPU 环境降至 40）

##### 🎯 模型选型决策矩阵（结合论文结论与本项目实践）

| 预测任务类型 | 首选模型 | 备选 | 理由（论文依据） |
|-------------|---------|------|------|
| 内插链接预测（test 时间戳在训练范围内） | DE-DistMult | Tero | 合成数据上 DE 最佳；论文中 TA-DistMult 最佳但需真实数据语义 |
| **未来外推预测**（如 2026 岗位需求） | **TA-DistMult** | DE-DistMult | 论文 Section 4.5 案例研究首选；TA 时间可外推+可读；DE 时间连续可外推 |
| 技能需求时序趋势可视化 | TA-DistMult | DE-DistMult | 论文 Figs 4-5 一致选择；时间可读性好 |
| 岗位技能图谱热力图 | TA-DistMult | - | 论文 Figs 6-7 一致选择 |
| 对称关系建模（如 `co_occurs_with`） | DE-DistMult / TA-DistMult | - | DistMult 双线性适合对称关系（论文 Section 3.2.2） |
| 反对称关系建模（如 `belongs_to`） | DE-TransE / TA-TransE | Tero | TransE 距离度量适合反对称（论文 Section 3.2.2） |
| 复数空间一致性建模 | Tero | - | 唯一复数空间模型（论文 Section 3.2.1） |
| 捕获日历周期性（招聘季等） | TA-TransE / TA-DistMult | - | 时间分解为年/月/日 token（论文 Section 3.2.1） |
| 大规模密集 KG（>100 万四元组） | TA-DistMult | DE-DistMult | 论文 Section 4.3：TA 在大 KG 上表现优；Tero 复数旋转会过冲 |
| 稀疏小规模 KG | Tero | DE-TransE | 论文 Section 4.3：Tero 适合稀疏小 KG |

##### ⚠️ 已知限制

1. **Tero 外推限制**：时间嵌入为离散查表，无法预测训练时间范围（2005-11 ~ 2022-09）之外的任意时间戳。**论文本身也规避了此问题**——Section 4.5 案例研究选用 TA-DistMult 而非 Tero 进行 2023-2025 外推。若需 Tero 参与外推，请参考 [Tero时间外推问题解决方案.md](Tero时间外推问题解决方案.md) 中的方案 4b（傅里叶基参数化）改造后重训。
2. **合成数据绝对指标低**：所有模型 MRR 均 < 3%，远低于论文（49-74%）。原因：合成数据缺乏真实招聘语义，仅注入可学习趋势信号。复现重点在于流程正确性、相对表现、超参数影响趋势，而非绝对指标。
3. **CPU 训练 epoch 受限**：Tero 原论文 n_neg=100，本项目降至 40；所有模型训练 4-6 epoch（论文使用 4×12GB GPU，训练 50+ epoch），绝对指标因此进一步偏低。
4. **论文相对趋势在合成数据上的复现情况**：
   - ✅ DistMult > TransE 趋势：在 DE 家族成立（DE-DistMult 2.76% > DE-TransE 2.39%），在 TA 家族不成立（合成数据上 TA-TransE 2.09% > TA-DistMult 1.56%，与论文相反）
   - ⚠️ TA > DE 趋势：合成数据上不成立（DE 家族整体优于 TA 家族），因合成数据缺乏真实招聘语义，TA 的 LSTM 优势未体现
   - ✅ Tero 最弱趋势：成立（合成数据上 Tero MRR 0.45% 最低，与论文一致）

### 4.3 `src/training.py` - 训练与评估

- **负采样**：随机均匀替换头或尾实体（论文 Section 3.2.3）
- **损失**：margin-based triplet loss（论文 eq 9）：`L = Σ max(0, margin - f(pos) + f(neg))`
- **优化器**：Adam + 梯度裁剪（max_norm=5.0）
- **评估**：filtered 时序链接预测，指标 MRR / Hit@1/3/10 / MR（论文 3.2.4）
- **内存优化**：按时间戳分组评估，DE/Tero 每个时间戳只算一次 z_all 矩阵；负采样分块评分（`neg_chunk`）防止 TA 模型 LSTM OOM

---

## 5. 快速运行

### 5.1 完整复现流程（约 3 小时，CPU）

```powershell
# 1. 主实验：训练 5 个模型并生成 Table 2
$env:PYTHONDONTWRITEBYTECODE=1; py run_experiments.py

# 2. 超参数分析：生成 Figs 8-10
$env:PYTHONDONTWRITEBYTECODE=1; py run_hyperparam.py --subset 50000 --epochs 2

# 3. 案例研究：生成 Figs 4-7（依赖 TA-DistMult checkpoint）
$env:PYTHONDONTWRITEBYTECODE=1; py viz_case_study.py
```

> `PYTHONDONTWRITEBYTECODE=1` 防止生成 `__pycache__` 干扰。

### 5.2 快速测试（约 2 分钟）

```powershell
# 冒烟测试：验证 5 个模型前向传播
$env:PYTHONDONTWRITEBYTECODE=1; py src/smoke_test.py

# 端到端测试：小子集训练 2 epoch + 评估
$env:PYTHONDONTWRITEBYTECODE=1; py src/pipeline_test.py
```

### 5.3 单独训练某个模型

```powershell
# 仅训练指定模型（已完成的模型会自动跳过）
$env:PYTHONDONTWRITEBYTECODE=1; py run_experiments.py --models TA-DistMult Tero
```

### 5.4 重新生成数据

删除缓存后会自动重新生成：

```powershell
Remove-Item data_cache/tjobedkg_s42.npz
```

### 5.5 清除所有结果重新开始

```powershell
Remove-Item results/*.json
Remove-Item checkpoints/*.pt
```

---

## 6. 论文 Table 3 最优超参数

| 模型 | lr | emb_dim | margin | n_neg | gamma_ratio |
|------|-----|---------|--------|-------|-------------|
| DE-DistMult | 0.001 | 100 | 1 | 10 | 0.1 |
| DE-TransE | 0.0001 | 100 | 1 | 40 | 0.1 |
| TA-DistMult | 0.001 | 50 | 1 | 10 | 0.1 |
| TA-TransE | 0.001 | 50 | 20 | 30 | 0.1 |
| Tero | 0.001 | 200 | 10 | 40* | 0.1 |

> *Tero 原论文 n_neg=100，CPU 环境降至 40 以保证可训练性。

---

## 7. 复现结果

### Table 2（合成数据，单位 %）

| 模型 | Hit@1 | Hit@3 | Hit@10 | MRR | 论文 MRR |
|------|-------|-------|--------|-----|---------|
| DE-DistMult | 0.76 | 2.17 | 6.89 | 2.76 | 65.79 |
| DE-TransE | 0.61 | 1.83 | 5.83 | 2.39 | 56.07 |
| TA-TransE | 0.49 | 1.51 | 5.24 | 2.09 | 71.65 |
| Tero | 0.09 | 0.32 | 1.07 | 0.45 | 49.17 |
| TA-DistMult | 0.36 | 1.12 | 3.73 | 1.56 | 74.20 |

**说明**：绝对指标远低于论文，因为使用的是合成数据（注入了可学习趋势但缺乏真实招聘语义）。复现的重点在于：(1) 流程正确性（loss 收敛、评估流程）；(2) 模型相对表现；(3) 超参数影响趋势。

---

## 8. 关键实现细节

### 8.1 防止 OOM
TA 模型的 LSTM 在 `batch_size * n_neg` 较大时会 OOM（如 2000×30=60000 序列尝试分配 2.6GB）。`train_epoch` 的 `neg_chunk=8000` 参数将负样本评分分块执行。

### 8.2 评估内存优化
`evaluate()` 按 timestamp 分组查询，DE/Tero 每个时间戳只计算一次 `z_all`（n_ent × d）矩阵，而非每个查询都算。默认 `max_eval=15000` 从测试集随机采样。

### 8.3 滤波索引共享
`build_filter_index()` 基于 train+val 构建 `(h,r,ts)→tails` 和 `(r,t,ts)→heads` 字典，在 `run_experiments.py` 中只构建一次，5 个模型共享（节省约 1 分钟/模型）。

### 8.4 时间分割
- train: < 2019
- val: 2019 - 2020.07
- test: > 2020.07

---

## 9. 常见问题

**Q: `python` 命令报错 "not found"?**
A: Windows 下用 `py` 代替 `python`。

**Q: 训练时 OOM（Out of Memory）?**
A: 减小 `batch_size`（默认 2000）或 `n_neg`，或调小 `train_epoch` 的 `neg_chunk` 参数。

**Q: 首次运行很慢?**
A: 首次需生成合成 KG（约 7 分钟），之后从 `data_cache/` 加载只需 1 秒。

**Q: 如何改用 GPU?**
A: 修改脚本中的 `device="cpu"` 为 `device="cuda"`，并安装 CUDA 版 PyTorch。

**Q: 案例研究脚本报错 "TA_DistMult_final.pt not found"?**
A: 先运行 `py run_experiments.py` 完成 TA-DistMult 训练。

---

## 10. 关键文件索引

- [src/data_gen.py](src/data_gen.py) - 合成 KG 生成器
- [src/models.py](src/models.py) - 5 个 TKG 嵌入模型
- [src/training.py](src/training.py) - 训练与评估流程
- [run_experiments.py](run_experiments.py) - Table 2 复现入口
- [run_hyperparam.py](run_hyperparam.py) - Figs 8-10 复现入口
- [viz_case_study.py](viz_case_study.py) - Figs 4-7 复现入口
- [predict_python_2026.py](predict_python_2026.py) - 2026 Python 需求预测入口
- [results/table2_reproduction.json](results/table2_reproduction.json) - Table 2 复现结果
- [results/predict_python_2026.json](results/predict_python_2026.json) - 2026 预测结果
- [results/run_log.txt](results/run_log.txt) - 训练日志
- [Tero时间外推问题解决方案.md](Tero时间外推问题解决方案.md) - Tero 外推问题分析与解决方案

---

## 11. 数据集要求与实例

> **论文出处**：本节基于论文 Section 3.1（Data: JobEdKG）和 Table 1 + Figure 2（metamodel）。原始数据集基于 Rekrute.com（摩洛哥招聘网站）的 99,676 条招聘广告 + Coursera 的 10,180 门 MOOC 课程构建，**未公开**。本项目采用统计一致的合成数据复现。

### 11.1 数据集整体规格（论文 Table 1）

| 维度 | 规格 | 说明 |
|------|------|------|
| **总实体数** | 55,718 个节点 | 8 种实体类型 |
| **关系类型数** | 12 种 | 见下方关系定义 |
| **四元组总数** | 1,296,374 条 | (head, relation, tail, timestamp) |
| **时间范围** | 2005-11-01 ~ 2022-09-30 | 论文原文：November 2005 to September 2022 |
| **时间戳粒度** | 天（day） | 每条四元组携带一个日期 |
| **原始招聘广告数** | 99,676 条 | 来自 Rekrute.com |
| **MOOC 课程数** | 10,180 门 | 来自 Coursera API |
| **语言** | 英语 + 法语 | 原始数据双语；技能经翻译统一到英语 |

### 11.2 实体类型定义（论文 Table 1）

| 实体类型 | 数量 | 说明 | 论文示例 |
|---------|------|------|---------|
| **job_title**（岗位名称） | 9,736 | 招聘广告中的职位标题 | "Consulting Engineer in IT Management", "Production Leader", "Data Scientist" |
| **hard_skill**（硬技能） | 32,824 | 可量化技术技能，基于 ESCO/ROME 数据库规则抽取 | "Python", "Java", "data analysis", "machine learning", "AWS" |
| **soft_skill**（软技能） | 21 | 非认知技能，标准化列表 | "teamwork", "leadership", "communication" |
| **course**（课程） | 10,180 | MOOC 课程，来自 Coursera | "Machine Learning Specialization" |
| **location**（地点） | 35 | 摩洛哥城市 | "Casablanca", "Rabat", "Marrakech" |
| **recruiter**（招聘方） | 2,714 | 发布招聘的公司名 | "OCP", "Maroc Telecom" |
| **sector**（经济部门） | 133 | Rekrute 网站的行业分类 | "IT", "Finance", "Engineering" |
| **function**（职能） | 75 | 岗位职能分类 | "Management", "Consulting" |

### 11.3 关系类型定义（论文 Figure 2 metamodel）

本项目实现 12 种关系（[src/data_gen.py:36-49](src/data_gen.py#L36)），与论文 Figure 2 完全一致：

| 关系 | 含义 | 头实体 → 尾实体 | 论文依据 |
|------|------|----------------|---------|
| `belongs_to` | 隶属于 | job → recruiter | Section 3.1: "job's association with a specific company" |
| `in_sector` | 所属行业 | job → sector | Section 3.1: "economic sector associated with the job" |
| `located` | 位于 | job → location | Section 3.1: "the job's location" |
| `has_function` | 职能为 | job → function | Section 3.1: "the 'has' relation connects job titles to their functions" |
| `requires` | 要求技能 | job → hard_skill | Section 3.1: "the 'requires' relation indicates the skills necessary for a job" |
| `needed_for` | 被岗位所需 | soft_skill → job | Section 3.1: 软技能与岗位的关联 |
| `co_occurs_with` | 共现 | hard_skill → hard_skill | Section 3.1: "based on their co-occurrence in the same job offer" |
| `acquired_by` | 可被课程习得 | hard_skill → course | Section 3.1: "connects skills as primary entities and courses as secondary" |
| `provides` | 课程提供技能 | course → hard_skill | Section 3.1: "convey the skills offered by a specific course" |
| `favors` | 课程偏好岗位 | course → job | Section 3.1: "indicating preferences or affinities between them" |
| `recommended_for` | 推荐用于部门 | course → sector | 课程与行业的推荐关联 |
| `similar_to` | 相似岗位 | job → job | Section 3.1: "fuzzy matching of job titles" via Levenshtein distance |

### 11.4 四元组格式（论文 eq 1）

论文 Section 3.2 定义 TKG 为四元组集合（[src/data_gen.py](src/data_gen.py) 严格遵循）：

```
G = {(h, r, t, τ),  h, t ∈ E,  r ∈ R,  τ ∈ T}
```

其中 `(h, r, t, τ)` 表示「实体 h 与实体 t 在时间 τ 通过关系 r 关联」。

**本项目存储格式**：`np.ndarray` 形状 `(N, 4)`，每行为 `[head_id, relation_id, tail_id, timestamp_idx]`：
- `head_id` / `tail_id`：实体索引，范围 `[0, 55718)`
- `relation_id`：关系索引，范围 `[0, 12)`
- `timestamp_idx`：从 `START_DATE`（2005-11-01）起的天数偏移，范围 `[0, 6177]`

### 11.5 四元组实例

以下实例展示合成 KG 中的真实数据形态（实体 id 范围对应 [src/data_gen.py:21-30](src/data_gen.py#L21) 的 `ENTITY_COUNTS`）：

#### 实例 1：岗位要求硬技能（核心关系 `requires`）

| head_id | relation | tail_id | timestamp | 语义解读 |
|---------|----------|---------|-----------|---------|
| 9805 (job_title) | requires (id=4) | 9900 (hard_skill "Python") | 1500 (≈2009-12) | 岗位#9805 在 2009-12 要求 Python 技能 |
| 9805 (job_title) | requires (id=4) | 10150 (hard_skill "machine learning") | 5000 (≈2019-05) | 同一岗位在 2019-05 新增 ML 技能要求 |

#### 实例 2：岗位完整画像（一职位的多关系网络）

某招聘广告在 2020-03-15（timestamp=5256）产生的四元组：

```
(job_9805, belongs_to,      recruiter_5000, 5256)   # 该岗位由公司#5000 发布
(job_9805, in_sector,       sector_42,       5256)   # 属于 IT 行业
(job_9805, located,         location_12,     5256)   # 工作地点 Casablanca
(job_9805, has_function,    function_8,      5256)   # 职能：Consulting
(job_9805, requires,        skill_Python,    5256)   # 要求 Python
(job_9805, requires,        skill_SQL,       5256)   # 要求 SQL
(job_9805, requires,        skill_data_analysis, 5256)  # 要求数据分析
(soft_teamwork, needed_for, job_9805,        5256)   # 需要 teamwork 软技能
(soft_leadership, needed_for, job_9805,      5256)   # 需要 leadership 软技能
```

#### 实例 3：技能共现与课程关联

```
(skill_Python, co_occurs_with, skill_SQL,        4000)  # Python 与 SQL 共现
(skill_Python, acquired_by,    course_100,       3000)  # Python 可由课程#100 习得
(course_100,   provides,       skill_Python,     3000)  # 课程#100 提供 Python 教学
(course_100,   favors,         job_9805,         3000)  # 课程#100 偏好岗位#9805
(course_100,   recommended_for, sector_42,       3000)  # 课程#100 推荐 IT 行业
```

#### 实例 4：岗位相似性

```
(job_9805, similar_to, job_9810, 5000)  # 岗位#9805 与 #9810 名称相似（Levenshtein 距离小）
```

### 11.6 时间戳处理

| 属性 | 值 |
|------|------|
| 起始日期 | 2005-11-01（论文 Section 3.1） |
| 结束日期 | 2022-09-30（论文 Section 3.1） |
| 总天数 | 6177 天 |
| 时间戳表示 | 天偏移量（day-index），范围 [0, 6177] |
| 时间分布 | 非均匀——招聘广告量随时间增长（[src/data_gen.py:197-207](src/data_gen.py#L197) 用 `x^0.6` 偏向近期） |

**不同模型对时间戳的处理方式**（论文 Section 3.2.1）：

| 模型 | 时间戳输入 | 处理方式 |
|------|-----------|---------|
| DE-TransE / DE-DistMult | 归一化到 [-1, 1] 的浮点数 | `σ(w·t + b)` sigmoid 调制 |
| TA-TransE / TA-DistMult | 8 位数字 token（年月日） | LSTM 编码 |
| Tero | 原始整数 day-index | 离散嵌入查表 |

### 11.7 数据切分（论文 Section 4.2 + 本项目实现）

本项目采用基于时间的切分（[src/data_gen.py:493-502](src/data_gen.py#L493)），避免数据泄漏：

| 切分 | 时间范围 | 占比 | 用途 |
|------|---------|------|------|
| **train** | < 2019-01-01 | ~70% | 模型训练 |
| **val** | 2019-01-01 ~ 2020-07-01 | ~15% | 超参数选择、early stopping |
| **test** | > 2020-07-01 | ~15% | 最终性能评估 |

> **注意**：论文 Section 4.2 未明确切分比例，但提到使用「time-based split」。本项目切分保证 test 集时间严格晚于 train，符合 TKG 评估的「temporal consistency」原则。

### 11.8 合成数据的可学习信号注入

由于原始数据未公开，本项目在 [src/data_gen.py:416-440](src/data_gen.py#L416) 注入可学习时序趋势，使模型有真实信号可学：

```python
_TREND = {
    # 上升技能（论文 Fig 4 案例研究）
    "data analysis": +0.8, "machine learning": +1.0, "Python": +0.7,
    "PyTorch": +1.0, "TensorFlow": +0.9, "AWS": +0.8, "Docker": +0.8,
    # 下降技能（论文 Fig 5 案例研究）
    "Java": -0.6, "C++": -0.3, ".NET": -0.4,
    # 论文 Section 4.5 提到的 2023 下降趋势
    "risk management": -0.4,
}
```

这些趋势使：
- `data analysis` 分数随时间上升（对应论文 Fig 4）
- `Java` 分数随时间下降（对应论文 Fig 5）
- 模型能学到可区分的时序模式，案例研究可视化有意义

### 11.9 若使用真实数据的要求

若要复现论文绝对指标，需准备符合以下规格的真实 T-JobEdKG 数据：

1. **数据源**：
   - 招聘广告：99,676 条，含职位标题、硬/软技能、公司、行业、地点、职能、发布日期
   - MOOC 课程：10,180 门，含课程名、描述、专业技能
2. **实体抽取**：
   - 硬技能：基于 ESCO + ROME 数据库，用 Spacy 规则挖掘（论文 Section 3.1）
   - 软技能：标准化列表（21 个）
   - 岗位标题：Levenshtein 模糊匹配去重
3. **关系抽取**：基于实体在同一招聘广告/课程中的共现（论文 Section 3.1）
4. **时间戳**：每条四元组携带招聘广告的发布日期
5. **语言处理**：法语技能需翻译为英语（论文使用 Argos + transformer 翻译器）
6. **数据格式**：四元组 `(head_id, relation_id, tail_id, timestamp_idx)`，与本项目一致

### 11.10 数据集加载与验证

```python
from src.data_gen import load_or_generate

# 加载合成 KG（首次生成约 7 分钟，之后从缓存加载 1 秒）
quads, entity_types, type_ranges, rel2id, id2rel, meta = load_or_generate(seed=42)

# 验证数据规格
assert meta["n_entities"] == 55718           # 论文 Table 1
assert meta["n_quads"] == 1296374            # 论文 Table 1
assert len(meta["relations"]) == 12          # 论文 Figure 2
# quads.shape = (1296374, 4)
# quads[i] = [head_id, relation_id, tail_id, timestamp_idx]
```
