# Tero 模型时间戳外推问题分析与解决方案

## 一、问题背景

在执行「预测 2026 年最需要 Python 技能的岗位」任务时，发现 **Tero 模型无法直接外推到 2026 年时间戳**，因此在集成预测中被排除。本文档详细分析问题根因、文献中是否存在同样问题，并给出多种可行的解决方案。

---

## 二、问题根因

### 2.1 Tero 的时间表示机制

Tero（Temporal Rotation，Xu et al. 2020b）的核心思想是在**复数空间**中建模实体、关系和时间，通过复数 Hadamard 积（即复数旋转）将时间信息注入实体嵌入：

$$
z_e^t = e \odot t \quad (\text{复数 Hadamard 积})
$$

其中：
- $e \in \mathbb{C}^d$ 是实体的复数嵌入（`ent_re`, `ent_im`）
- $t \in \mathbb{C}^d$ 是**时间戳的复数嵌入**（`time_re`, `time_im`）
- $\odot$ 表示复数 Hadamard 积：$(a+bi)\odot(c+di) = (ac-bd) + (ad+bc)i$

### 2.2 关键代码位置

在 [src/models.py#L219-L220](file:///c:/Users/itobase/Desktop/知识图谱实现岗位需求预测/src/models.py#L219) 中，时间嵌入被实现为 `nn.Embedding`：

```python
self.time_re = nn.Embedding(n_time, emb_dim)   # n_time = 6178
self.time_im = nn.Embedding(n_time, emb_dim)
```

### 2.3 问题本质

`nn.Embedding(n_time, emb_dim)` 本质上是一个**离散查找表**：

| 时间戳 day-index | 是否可查表 | 说明 |
|---|---|---|
| 0 ~ 6177 | ✅ 可查 | 训练数据范围内（2005-11 ~ 2022-09） |
| 6178+ | ❌ 越界 | 2022-10 及以后，索引超出 `n_time` |

**2026 年时间戳对应的 day-index：**
- 2026-01-01 → 7366
- 2026-04-01 → 7456
- 2026-07-01 → 7547
- 2026-10-01 → 7639

这些值全部超过 `n_time - 1 = 6177`，调用 `self.time_re(ts_idx)` 会触发 `IndexError: index out of range in self`。

### 2.4 与其他模型对比

| 模型 | 时间表示方式 | 是否可外推 | 原因 |
|---|---|---|---|
| **DE-TransE / DE-DistMult** | $z_e^t[n] = a_e[n] \cdot \sigma(w_e[n] \cdot t + b_e[n])$ | ✅ 可外推 | 时间 $t$ 是连续数值输入，通过 sigmoid 函数计算，任意 $t$ 均可计算 |
| **TA-TransE / TA-DistMult** | 时间被分解为 8 位数字 token，过 LSTM | ✅ 可外推 | 2026 → tokens `[2,0,2,6,0,1,0,1]`，LSTM 可处理任意 token 序列 |
| **Tero** | 时间戳索引 → `nn.Embedding` 查表 | ❌ 不可外推 | 离散查找表，索引超出范围即报错 |

---

## 三、文献中是否存在此问题？

### 3.1 答案：**存在，且是 Tero 原始设计的固有局限**

Tero 模型出自 **Xu et al. 2020b**（"Temporal Relation Embedding for Complex Temporal Knowledge Graph Completion"），原文中时间嵌入即为**每个时间戳对应一个独立的可学习向量**。这种设计在原始任务设定（TKG 链接预测）下没有问题，因为：

1. **评测协议是内插（interpolation）而非外推（extrapolation）**：
   - TKG 链接预测的数据集（如 ICEWS14、ICEWS18、YAGO、WIKI、GDELT）通常按时间切分：train < val < test
   - test 集的时间戳**仍然在训练时间戳范围内**（或在 val 之后但很近）
   - 模型只需对**已见过的时间戳**做查询，不需要外推

2. **Tero 在 TKG 链接预测基准上表现优秀**，因为这些基准的设计不要求外推

### 3.2 与 Fettach et al. 论文的关系

本项目复现的论文 **"Skill Demand Forecasting Using Temporal Knowledge Graph Embeddings"**（Fettach et al.）：

- **训练数据**：2005-11 ~ 2020-07（train）/ 2020-07 ~ 2022-09（val/test）
- **案例研究（Section 4.5）**：生成 2010-2025 季度时间戳查询
- **论文原文 Figure 4-7 中 2023-2025 区间**确实是外推，但论文使用的是 **TA-DistMult** 作为案例研究模型（论文 Section 4.5 明确说明），**并未在案例研究中使用 Tero**

因此，**Fettach et al. 论文实际上规避了 Tero 的外推问题**——他们选择 TA-DistMult（时间通过 LSTM 处理，可外推）做案例研究，而非 Tero。

### 3.3 相关文献中的处理方式

| 文献 | 模型 | 时间表示 | 外推能力 | 说明 |
|---|---|---|---|---|
| Goel et al. 2020 | DE-TransE/DistMult | 连续函数（sigmoid） | ✅ 强 | 任意时间可计算 |
| Garcia-Duran et al. 2018 | TA-TransE/DistMult | LSTM(数字token) | ✅ 强 | 数字 token 可组合外推 |
| Xu et al. 2020a | RE-NET | 循环神经网络 | ✅ 强 | 按时间步循环演化 |
| Xu et al. 2020b | **Tero** | **离散嵌入查表** | ❌ 弱 | 本文档讨论的问题 |
| Lacroix et al. 2020 | TNTComplEx | 时间基函数分解 | ✅ 中 | 需选择合适基函数 |
| Han et al. 2021 | xERTE | 图神经网络 | ✅ 强 | 局部聚合，时间作为边特征 |

**结论**：Tero 的外推局限是该模型**原始设计固有问题**，在要求外推预测的任务（如本项目预测 2026 年）中需要专门处理。

---

## 四、解决方案

按实施难度从低到高排列，每种方案标注**适用场景**和**预期效果**。

### 方案 1：时间戳裁剪（Clipping）—— 最简单

**思路**：将超出范围的时间戳裁剪到 `[0, n_time-1]`，使用最后一个已知时间戳的嵌入。

**实现**：

```python
def score(self, h_idx, r_idx, t_idx, ts_idx):
    # 裁剪到合法范围
    ts_clipped = torch.clamp(ts_idx, 0, self.n_time - 1)
    zh_re, zh_im = self.entity_emb_at_ts(h_idx, ts_clipped)
    ...
```

**优点**：
- 改动最小（1 行代码）
- 不需重新训练
- 可立即让 Tero 参与集成

**缺点**：
- **语义错误**：2026 被当作 2022-09 处理，丢失外推信息
- 2022-10 ~ 2026 全部映射到同一时间嵌入，无差异

**适用场景**：仅需让 Tero「不报错」参与的快速验证。

**预期效果**：⭐ 弱（等价于用 2022 年数据预测，不是真正的 2026 预测）

---

### 方案 2：最近邻时间戳（Nearest Neighbor）—— 改进版裁剪

**思路**：用训练范围内**最接近**的时间戳嵌入代替越界时间戳。

**实现**：

```python
def score(self, h_idx, r_idx, t_idx, ts_idx):
    ts_nn = torch.clamp(ts_idx, 0, self.n_time - 1)
    # 可选：对越界时间戳做小幅扰动（线性外推到边界）
    return self._score_internal(h_idx, r_idx, t_idx, ts_nn)
```

**优点**：实现简单

**缺点**：与方案 1 实质相同，无真正外推

**预期效果**：⭐ 弱

---

### 方案 3：扩展时间嵌入表 + 微调 —— 中等难度

**思路**：
1. 扩大 `nn.Embedding` 的 `n_time` 到覆盖 2026（例如 `n_time = 8000`）
2. 原有时间戳嵌入从旧 checkpoint 加载
3. **新增的时间戳嵌入**用邻近时间戳嵌入初始化
4. 在 val/test 数据上微调（fine-tune）几个 epoch，让新增嵌入学到合理值

**实现步骤**：

```python
# Step 1: 扩展嵌入表
old_time_re = model.time_re.weight.data  # (6178, d)
new_n_time = 8000  # 覆盖到 2027
model.time_re = nn.Embedding(new_n_time, emb_dim)
model.time_im = nn.Embedding(new_n_time, emb_dim)

# Step 2: 复制旧嵌入
model.time_re.weight.data[:6178] = old_time_re

# Step 3: 新增时间戳用最后一个嵌入初始化（或线性外推）
model.time_re.weight.data[6178:] = old_time_re[-1].unsqueeze(0)

# Step 4: 微调（冻结其他参数，仅训练新增时间嵌入）
for p in model.parameters():
    p.requires_grad = False
model.time_re.weight.requires_grad = True
model.time_im.weight.requires_grad = True
# ... 训练几个 epoch
```

**优点**：
- 保持 Tero 原始结构
- 新时间戳有独立可学习嵌入
- 不破坏已有训练成果

**缺点**：
- **需要训练数据支撑**：2022-10 ~ 2026 没有真实数据，微调只能用 val/test 拟合，过拟合风险
- 新增嵌入缺乏监督信号，可能学不到有意义的趋势
- 实质上仍是**内插式建模**，外推能力有限

**适用场景**：有少量近期数据可微调时

**预期效果**：⭐⭐ 中弱

---

### 方案 4：时间嵌入参数化（推荐）—— 将查表替换为连续函数

**思路**：将 Tero 的离散时间嵌入 `nn.Embedding(n_time, d)` 替换为**关于时间索引的连续函数**，使任意时间戳可计算。

**子方案 4a：线性投影**

```python
class TeroParamLinear(Tero):
    """时间嵌入改为 t -> W @ normalize(t) 的连续函数。"""
    def __init__(self, n_ent, n_rel, n_time, emb_dim, gamma_ratio=0.1, device="cpu"):
        super().__init__(n_ent, n_rel, n_time, emb_dim, gamma_ratio, device)
        # 用线性层替代 Embedding
        self.time_proj_re = nn.Linear(1, emb_dim)
        self.time_proj_im = nn.Linear(1, emb_dim)
        # 初始化为接近原始小幅度
        nn.init.uniform_(self.time_proj_re.weight, -0.001, 0.001)
        nn.init.uniform_(self.time_proj_im.weight, -0.001, 0.001)

    def time_embedding(self, ts_idx):
        # 归一化到 [-1, 1]，任意时间戳均可计算
        ts_norm = (ts_idx.float() / self.n_time) * 2.0 - 1.0
        ts_norm = ts_norm.unsqueeze(-1)  # (B, 1)
        return self.time_proj_re(ts_norm), self.time_proj_im(ts_norm)
```

**优点**：
- 真正的连续外推能力
- 参数量小（仅 2 × emb_dim）
- 任意时间戳可计算

**缺点**：
- **需要重新训练**（结构变了，旧 checkpoint 不可用）
- 线性函数表达能力有限

**子方案 4b：傅里叶基函数（推荐）**

使用三角函数基展开时间，捕获周期性模式：

```python
class TeroFourierTime(Tero):
    """时间嵌入用傅里叶基展开，可外推且能建模周期性。"""
    def __init__(self, n_ent, n_rel, n_time, emb_dim, gamma_ratio=0.1,
                 n_harmonics=16, device="cpu"):
        super().__init__(n_ent, n_rel, n_time, emb_dim, gamma_ratio, device)
        self.n_harmonics = n_harmonics
        # 可学习的频率与相位
        self.freq_re = nn.Parameter(torch.randn(n_harmonics, emb_dim) * 0.01)
        self.freq_im = nn.Parameter(torch.randn(n_harmonics, emb_dim) * 0.01)
        self.phase_re = nn.Parameter(torch.zeros(n_harmonics, emb_dim))
        self.phase_im = nn.Parameter(torch.zeros(n_harmonics, emb_dim))
        # 基础常数项
        self.base_re = nn.Parameter(torch.zeros(emb_dim))
        self.base_im = nn.Parameter(torch.zeros(emb_dim))

    def time_embedding(self, ts_idx):
        # ts_idx: (B,) long
        ts = ts_idx.float() / self.n_time  # 归一化到 [0, 1]
        # (B, 1) * (n_harmonics,) -> (B, n_harmonics)
        k = torch.arange(1, self.n_harmonics + 1, device=ts.device).float()
        args = 2 * np.pi * ts.unsqueeze(-1) * k.unsqueeze(0)  # (B, n_harmonics)
        # 傅里叶基: sum_k a_k * cos(2πkt) + b_k * sin(2πkt)
        cos_basis = torch.cos(args)  # (B, n_harmonics)
        sin_basis = torch.sin(args)
        t_re = self.base_re + (cos_basis @ self.freq_re + sin_basis @ self.phase_re)
        t_im = self.base_im + (cos_basis @ self.freq_im + sin_basis @ self.phase_im)
        return t_re, t_im  # (B, emb_dim)
```

**优点**：
- ✅ 真正的连续外推能力
- ✅ 可建模周期性（年度季节性、技术趋势周期）
- ✅ 参数量适中（n_harmonics × emb_dim × 4）
- ✅ 数学上保证平滑性，外推更稳定

**缺点**：
- 需要重新训练
- 需调 `n_harmonics` 超参数

**预期效果**：⭐⭐⭐⭐ 强（推荐方案）

---

### 方案 5：时间戳映射 + 共享嵌入（Bucketing）

**思路**：将连续时间索引离散化为固定数量的「时间桶」，每个桶共享一个嵌入。预测时，新时间戳映射到最近的桶。

**实现**：

```python
class TeroBucketed(Tero):
    def __init__(self, n_ent, n_rel, n_time, emb_dim, gamma_ratio=0.1,
                 n_buckets=2048, device="cpu"):
        # n_buckets 远小于 n_time，但覆盖范围可扩展
        super().__init__(n_ent, n_rel, n_buckets, emb_dim, gamma_ratio, device)
        self.n_buckets = n_buckets
        self.max_day = n_time  # 原始时间范围

    def time_to_bucket(self, ts_idx):
        # 线性映射到 [0, n_buckets-1]，超出范围用模运算或裁剪
        bucket = (ts_idx.float() / self.max_day * self.n_buckets).long()
        return torch.clamp(bucket, 0, self.n_buckets - 1)

    def score(self, h_idx, r_idx, t_idx, ts_idx):
        bucket = self.time_to_bucket(ts_idx)
        # 用 bucket 查表
        ...
```

**优点**：
- 实现简单
- 参数量减少（n_buckets < n_time）
- 一定程度支持外推（通过模运算或线性映射）

**缺点**：
- 桶内精度损失
- 外推仍是近似（线性映射假设时间均匀分布）

**预期效果**：⭐⭐⭐ 中

---

### 方案 6：多模型集成 + 置信度加权 —— 工程化方案

**思路**：不修改 Tero，而是**利用可外推模型（DE/TA）预测 Tero 在 2026 的输出**。

**步骤**：
1. 在训练时间范围内，记录 Tero 与 DE-DistMult 的输出对应关系
2. 训练一个轻量回归器 `f: score_DE(t) → score_Tero(t)` 
3. 预测 2026 时，用 DE-DistMult 算 2026 分数，通过 `f` 映射得到 Tero 的「虚拟 2026 分数」
4. 集成时用虚拟分数参与平均

**优点**：
- 不需改 Tero 结构、不需重训练 Tero
- 保留 Tero 在内插区间的影响力

**缺点**：
- 引入额外模型 `f`，增加复杂度
- 假设 DE 与 Tero 输出存在稳定映射关系（可能不成立）

**预期效果**：⭐⭐⭐ 中

---

### 方案 7：重新设计 Tero 的时间模块（学术方案）

**思路**：参考 RE-NET、Cygnet 等外推型 TKG 模型，将 Tero 的时间模块改为**基于历史演化的循环结构**：

$$
t_{emb}(T) = \text{GRU}(t_{emb}(T-1), t_{emb}(T-2), \ldots, t_{emb}(T-k))
$$

即用历史时间嵌入序列预测未来时间嵌入。这是 TKG 外推预测的主流方向（RE-NET, CyGNet, CENET 等）。

**优点**：
- 真正的外推能力
- 学界主流方案

**缺点**：
- 改动大，需重新设计训练流程
- 需要历史时间序列数据组织
- 偏离论文复现目标

**预期效果**：⭐⭐⭐⭐⭐ 强（但实施成本高）

---

## 五、方案对比与推荐

| 方案 | 难度 | 外推能力 | 需重训 | 代码改动 | 推荐度 |
|------|------|---------|--------|---------|--------|
| 1. 裁剪 | ⭐ | ❌ | 否 | 1行 | 仅验证用 |
| 2. 最近邻 | ⭐ | ❌ | 否 | 1行 | 仅验证用 |
| 3. 扩表+微调 | ⭐⭐ | ⭐ | 是 | 中 | 有数据时可用 |
| **4a. 线性参数化** | ⭐⭐ | ⭐⭐⭐ | 是 | 中 | **推荐** |
| **4b. 傅里叶基** | ⭐⭐⭐ | ⭐⭐⭐⭐ | 是 | 中 | **强推** |
| 5. 桶化 | ⭐⭐ | ⭐⭐ | 是 | 小 | 中 |
| 6. 虚拟映射 | ⭐⭐⭐ | ⭐⭐⭐ | 否 | 中 | 工程折中 |
| 7. 循环演化 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 是 | 大 | 学术方向 |

---

## 六、针对本项目的具体建议

### 6.1 短期（无需重训练，立即可用）

**采用方案 1（裁剪）+ 显式标注**：

```python
# 在 predict_python_2026.py 中
if model.name == "Tero":
    ts_2026_clipped = np.clip(ts_2026, 0, model.n_time - 1)
    scores = score_jobs_for_skill(model, all_jobs, python_id, ts_2026_clipped, ...)
    # 注意：Tero 实质预测的是 2022-09 的状态，非真正 2026 预测
```

**适用条件**：仅作为「Tero 不报错」的工程兜底，结果需在报告中明确标注「Tero 使用 2022-09 末端嵌入」。

### 6.2 中期（推荐落地方案）

**采用方案 4b（傅里叶基参数化）**：

1. 在 [src/models.py](file:///c:/Users/itobase/Desktop/知识图谱实现岗位需求预测/src/models.py) 中新增 `TeroFourier` 类
2. 用相同超参数（emb_dim=50, margin=1, n_neg=10）重新训练
3. 加入集成预测，与 DE-DistMult、TA-DistMult 形成三模型集成

**预期收益**：
- Tero 可真正参与 2026 预测
- 傅里叶基可捕获年度季节性（如招聘季节性波动）
- 集成结果更稳健

### 6.3 长期（学术方向）

**采用方案 7（循环演化）**：参考 RE-NET，将 TKG 补全建模为序列预测问题，时间嵌入由 GRU/LSTM 从历史演化生成，从根本上解决外推问题。

---

## 七、代码实施示例（方案 4b 傅里叶基）

在 [src/models.py](file:///c:/Users/itobase/Desktop/知识图谱实现岗位需求预测/src/models.py) 中新增以下类：

```python
class TeroFourier(TKGModel):
    """Tero 的可外推变体：用傅里叶基参数化时间嵌入，替代离散查表。
    
    时间嵌入: t_emb(ts) = base + sum_k [a_k*cos(2πk·ts/T) + b_k*sin(2πk·ts/T)]
    任意 ts 均可计算，支持外推。
    """
    name = "Tero-Fourier"
    kind = "tero_fourier"

    def __init__(self, n_ent, n_rel, n_time, emb_dim, gamma_ratio=0.1,
                 n_harmonics=16, device="cpu"):
        super().__init__(n_ent, n_rel, n_time, emb_dim, gamma_ratio, device)
        self.n_harmonics = n_harmonics
        # 实体与关系嵌入（同原 Tero）
        self.ent_re = nn.Embedding(n_ent, emb_dim)
        self.ent_im = nn.Embedding(n_ent, emb_dim)
        self.rel_re = nn.Embedding(n_rel, emb_dim)
        self.rel_im = nn.Embedding(n_rel, emb_dim)
        # 傅里叶基参数（替代 time_re/time_im Embedding）
        self.base_re = nn.Parameter(torch.zeros(emb_dim))
        self.base_im = nn.Parameter(torch.zeros(emb_dim))
        self.cos_w_re = nn.Parameter(torch.randn(n_harmonics, emb_dim) * 0.01)
        self.sin_w_re = nn.Parameter(torch.randn(n_harmonics, emb_dim) * 0.01)
        self.cos_w_im = nn.Parameter(torch.randn(n_harmonics, emb_dim) * 0.01)
        self.sin_w_im = nn.Parameter(torch.randn(n_harmonics, emb_dim) * 0.01)
        self._init()

    def _init(self):
        for emb in [self.ent_re, self.ent_im, self.rel_re, self.rel_im]:
            nn.init.xavier_uniform_(emb.weight)
        # 时间参数初始化为小值，确保初始时接近 base
        for p in [self.cos_w_re, self.sin_w_re, self.cos_w_im, self.sin_w_im]:
            nn.init.uniform_(p, -0.01, 0.01)

    def time_embedding(self, ts_idx):
        """ts_idx: (B,) long, 任意值（可超出 n_time）。返回 (re, im) 各 (B, d)。"""
        ts = ts_idx.float() / max(1, self.n_time)  # 归一化
        k = torch.arange(1, self.n_harmonics + 1,
                         device=ts_idx.device).float()  # (n_harmonics,)
        args = 2.0 * np.pi * ts.unsqueeze(-1) * k.unsqueeze(0)  # (B, n_harmonics)
        cos_b = torch.cos(args)  # (B, n_harmonics)
        sin_b = torch.sin(args)
        t_re = self.base_re + cos_b @ self.cos_w_re + sin_b @ self.sin_w_re
        t_im = self.base_im + cos_b @ self.cos_w_im + sin_b @ self.sin_w_im
        return t_re, t_im

    @staticmethod
    def _hadamard(a_re, a_im, b_re, b_im):
        re = a_re * b_re - a_im * b_im
        im = a_re * b_im + a_im * b_re
        return re, im

    def entity_emb_at_ts(self, ent_idx, ts_idx):
        h_re = self.ent_re(ent_idx); h_im = self.ent_im(ent_idx)
        t_re, t_im = self.time_embedding(ts_idx)
        if t_re.dim() == 1:
            t_re = t_re.unsqueeze(0).expand(h_re.shape[0], -1)
            t_im = t_im.unsqueeze(0).expand(h_im.shape[0], -1)
        return self._hadamard(h_re, h_im, t_re, t_im)

    def score(self, h_idx, r_idx, t_idx, ts_idx):
        zh_re, zh_im = self.entity_emb_at_ts(h_idx, ts_idx)
        zt_re, zt_im = self.entity_emb_at_ts(t_idx, ts_idx)
        r_re = self.rel_re(r_idx); r_im = self.rel_im(r_idx)
        diff_re = zh_re + r_re - zt_re
        diff_im = zh_im + r_im + zt_im
        return -((diff_re ** 2 + diff_im ** 2).sum(dim=-1).sqrt())
```

并在 `training.py` 的 `make_signals` 中新增 `tero_fourier_idx` 信号（与 `tero_idx` 相同，但走 `TeroFourier` 分支）。

---

## 八、总结

1. **Tero 外推问题是原始设计的固有局限**，根因是时间嵌入用 `nn.Embedding` 离散查表，索引越界即报错。
2. **Fettach et al. 论文规避了此问题**：案例研究选用 TA-DistMult（可外推），未在 2023-2025 外推区间使用 Tero。
3. **学术界的 TKG 外推任务**通常采用 RE-NET/CyGNet 等循环演化模型，Tero 主要用于内插链接预测。
4. **本项目推荐方案 4b（傅里叶基参数化）**：在保持 Tero 复数旋转机制的前提下，将时间嵌入改为连续函数，支持任意时间戳外推，且能捕获周期性模式。需重新训练，但收益明显。

---

## 参考文献

- Xu, C., et al. "Temporal relation embedding for complex temporal knowledge graph completion." CIKM 2020b.（Tero 原文）
- Goel, R., et al. "Diachronic entity embeddings." AAAI 2020.（DE 模型）
- Garcia-Duran, A., et al. "Learning sequence encoders for temporal knowledge graph completion." EMNLP 2018.（TA 模型）
- Jin, W., et al. "Recurrent event network: autoregressive structure inference over temporal knowledge graphs." ICLR 2020.（RE-NET，外推型）
- Zhu, C., et al. "Learning cycles for complex temporal knowledge graph completion." AAAI 2021.（CyGNet，外推型）
- Fettach, O., et al. "Skill demand forecasting using temporal knowledge graph embeddings." 2024.（本项目复现论文）
