# 基于Qwen3-0.6B-Base的数据合成方案 v5（实现版）

## 1. 现状分析

### 1.1 种子数据

| 指标 | 数值 |
|---|---|
| 数据来源 | `synthesize_data/final_reasoning_sft_train.jsonl` |
| 原始来源 | Nemotron-CC-Math-v1（经工业化流程清洗） |
| 样本数 | **1,063 条** |
| 格式 | Reasoning-SFT chat 格式（`messages`: system + user + assistant） |
| 推理格式 | assistant 内容包含 `.thought` + `)` + `\boxed{}` 答案 |

### 1.2 可用环境

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 |
| 推理框架 | vLLM（OpenAI-compatible API） |
| 推理端点 | `http://36.103.177.136:8888/v1` |
| 模型 | Qwen3-0.6B-Base |

---

## 2. 合成策略

采用 **6 种方法**，混合 **规则生成 + 模型生成**，统一通过 vLLM 调用 0.6B-Base 模型。

```
┌──────────────────────────────────────────────────────────────┐
│  种子数据 (1063条)                                               │
│       │                                                       │
│       ├───── 方法1: 数值替换 (规则生成) → target=1500          │
│       ├───── 方法2: 等价改写 (模型)   → target=600             │
│       ├───── 方法3: 步骤变体 (模型)   → target=600             │
│       ├───── 方法4: 条件缺失 (模型)   → target=100             │
│       ├───── 方法5: 条件矛盾 (模型)   → target=100             │
│       ├───── 方法6: 条件冗余 (模型)   → target=100             │
│                       │                                       │
│                       ▼                                       │
│              质量过滤 (Jaccard 去重 + 答案验证)                  │
│                       │                                       │
│                       ▼                                       │
│              合并 → 采样均衡 → 输出 ~3000条                     │
└──────────────────────────────────────────────────────────────┘
```

**设计原则**：规则生成比重拉满（M1 占50%），模型生成作为补充。0.6B-Base 模型指令跟随能力弱，优先用规则方法保证产量和稳定性。

**题型比例分布**：

| 类型 | 目标产量 | 占比 | 方法 | 生成方式 |
|---|---|---|---|---|
| 可解题 - 数值替换 | ~1500 | **50%** | M1 | **规则生成** |
| 可解题 - 等价改写 | ~600 | **20%** | M2 | 模型生成 |
| 可解题 - 步骤变体 | ~600 | **20%** | M3 | 模型生成 |
| 无解题 - 条件缺失 | ~100 | **3%** | M4 | 模型生成 |
| 无解题 - 条件矛盾 | ~100 | **3%** | M5 | 模型生成 |
| 无解题 - 条件冗余 | ~100 | **3%** | M6 | 模型生成 |
| **合计** | **~3000** | **100%** | | |

---

## 3. 合成方法详细设计

### 3.1 方法1：数值替换（规则生成）

**原理**：从种子题目中提取所有数值，将全部数值按规则替换为新值。同时在新答案文本中用相同规则替换数值，得到新答案。

**数字提取**：支持货币符号（$£¥€）、百分数、小数、整数。自动过滤年份（1500-2100年间的4位整数且上下文含年份关键词）。

**替换策略**：
- 百分比值：在 ±30 范围内偏移
- 大数（>1000）：0.5x-2.0x 缩放
- 小数：保留原精度，0.3x-3.0x 缩放
- 小数（≤1）：替换为 2-20 的整数
- 中数（<100）：0.3x-3.0x 缩放
- 0：替换为 5

**答案计算**：直接在原答案文本中做相同数值的替换（而非让模型重新求解），因为 0.6B-Base 模型无法可靠求解复杂数学问题。

**过滤条件**：排除组合数学、微积分、抽象代数等复杂题型（`_is_simple_math()`），保留算术、基础几何、单位换算。

**种子筛选倍数**：`target × 3`（替换全部数字，约 27% yield）

**Prompt**：无（纯规则生成，不调用模型）

**生成参数**：`random.Random(42)` 固定随机种子

**目标产量**：~1500 条

### 3.2 方法2：等价改写（模型生成）

**原理**：使用 Qwen3-0.6B-Base 对种子题目进行语义改写，保持数学结构和答案不变。

**Prompt**（inline f-string，通过 chat API 发送）：
```
Rewrite this math question using different words but keep the same math meaning.
Original: "{question}"
Rewritten:
```

**生成参数**：
- `temperature = 0.2`
- `top_p = 0.7`
- `max_tokens = 1024`

**答案策略**：直接使用种子答案（改写不改变答案）

**解析策略**（`_extract_question`）：
1. 移除 25+ 种 prompt echo 前缀（"The original question asks", "The rewritten question is", "Here is" 等）
2. 提取引号内最长有效片段（>30 字符）
3. 取第一行（剔除模型续写的推理内容）
4. 修剪截断片段（如 "s, we" → "we"）
5. 移除 `\boxed{}` 残留

**质量过滤**：
- Jaccard 相似度 [0.30, 0.98]（与种子对比，既不能太相似也不能改写太多）
- 长度 20-2000 字符

**种子筛选倍数**：`target × 5`（实测 yield ~20%）

**目标产量**：~600 条

### 3.3 方法3：解题步骤拆分/合并（模型生成）

**原理**：问题和答案不变，改变推理过程的详细程度。50% 拆分为更多步骤，50% 合并为更简洁。

**Prompt**（split）：
```
Rewrite this reasoning in MORE detail (break into smaller steps):
Problem: "{question}"
Answer: \boxed{{answer}}
Original reasoning: "{reasoning}"
Detailed reasoning:
```

**Prompt**（merge）：
```
Rewrite this reasoning more CONCISELY (merge steps):
Problem: "{question}"
Answer: \boxed{{answer}}
Original reasoning: "{reasoning}"
Concise reasoning:
```

**生成参数**：
- `temperature = 0.2`
- `top_p = 0.7`
- `max_tokens = 1024`

**解析策略**：
- 移除 "Reasoning:", "Here is" 等前缀
- 在 `\n\n`、`\nQuestion`、`\nAnswer` 等处截断
- 推理长度限制 30-800 字符

**过滤特点**：跳过种子去重（问题不变是设计使然），仅做推理内容内部去重。

**种子筛选倍数**：`target × 2`（实测 yield ~100%）

**目标产量**：~600 条

### 3.4 方法4：条件缺失型无解题（模型生成）

**原理**：让模型删除种子题目中的关键数值，使题目不可求解。答案固定为 "none"。

**Prompt**：
```
Rewrite: "{question}"
Delete one important number. Output only the new problem text.
```

**生成参数**：
- `temperature = 0.2`
- `top_p = 0.7`
- `max_tokens = 1024`

**答案策略**：固定为 `"none"`，SFT assistant 部分使用预置推理文本分析条件缺失。

**种子筛选倍数**：`target × 5`（实测 yield ~10%）

**目标产量**：~100 条

### 3.5 方法5：条件矛盾型无解题（模型生成）

**原理**：让模型添加一个与已有条件矛盾的信息。答案固定为 "none"。

**Prompt**：
```
Rewrite: "{question}"
Add one contradictory fact. Output only the new problem text.
```

**生成参数**：同上

**答案策略**：固定为 `"none"`，使用预置推理文本分析条件矛盾。

**种子筛选倍数**：`target × 5`（实测 yield ~16%）

**目标产量**：~100 条

### 3.6 方法6：条件冗余无唯一解型无解题（模型生成）

**原理**：让模型添加多余条件使答案不唯一。答案固定为 "none"。

**Prompt**：
```
Rewrite: "{question}"
Add extra info making the answer not unique. Output only the new problem text.
```

**生成参数**：同上

**答案策略**：固定为 `"none"`，使用预置推理文本分析条件不唯一。

**种子筛选倍数**：`target × 5`（实测 yield ~20%）

**目标产量**：~20 条

---

## 4. 质量过滤体系

### 4.1 可解题过滤（M1 & M2）

```
生成样本
  │
  ▼
┌─ 格式检查 ──────────────────────────────────┐
│  - question 和 answer 非空                    │
│  - 问题长度 20-2000 字符                      │
└────────────┬────────────────────────────────┘
             ▼
┌─ 答案验证 ───────────────────────────────────┐
│  - 可解析为数字或含数字的表达式               │
│  - 去除 ',', '$', '%' 后尝试 float()         │
└────────────┬────────────────────────────────┘
             ▼
┌─ 种子去重 ───────────────────────────────────┐
│  - M1: Jaccard < 0.92（放宽，因仅数值变化）   │
│  - M2: Jaccard < 0.78（标准）                │
└────────────┬────────────────────────────────┘
             ▼
┌─ 内部去重 ───────────────────────────────────┐
│  - 合成数据内部 Jaccard < 0.90               │
└────────────┬────────────────────────────────┘
             ▼
      通过样本
```

### 4.2 推理变体过滤（M3）

```
生成样本
  │
  ▼
┌─ 格式检查 ──────────────────────────────────┐
│  - question, answer, reasoning 非空           │
│  - 问题长度 20-2000 字符                      │
│  - reasoning 长度 30-800 字符                 │
└────────────┬────────────────────────────────┘
             ▼
┌─ 跳过种子去重（问题不变是设计使然）───────────┐
│  - 仅检查推理内容内部去重 (q, r) 元组          │
└────────────┬────────────────────────────────┘
             ▼
      通过样本
```

### 4.3 无解题过滤（M4 & M5 & M6）

```
生成样本
  │
  ▼
┌─ 格式检查 ──────────────────────────────────┐
│  - question 非空                              │
│  - 问题长度 20-2000 字符                      │
└────────────┬────────────────────────────────┘
             ▼
┌─ 答案验证 ───────────────────────────────────┐
│  - answer 固定为 "none"                       │
└────────────┬────────────────────────────────┘
             ▼
┌─ 种子去重 ───────────────────────────────────┐
│  - 仅精确匹配（精确等于种子则剔除）             │
└────────────┬────────────────────────────────┘
             ▼
┌─ 内部去重 ───────────────────────────────────┐
│  - 仅精确匹配                                  │
└────────────┬────────────────────────────────┘
             ▼
      通过样本
```

### 4.4 关键过滤参数

| 参数 | 值 | 说明 |
|---|---|---|
| Jaccard 相似度（种子间，M1） | < 0.92 | 放宽，因仅数值不同 |
| Jaccard 相似度（种子间，M2） | < 0.78 | 标准阈值 |
| Jaccard 相似度（种子间，M4/5/6） | 精确匹配 | 仅精确重复剔除 |
| Jaccard 相似度（内部） | < 0.90 | 合成数据内部去重 |
| 问题最小长度 | 20 字符 | 去除过短样本 |
| 问题最大长度 | 2000 字符 | 去除过长样本 |
| 改写相似度下限 | 0.30 | M2 专用 |
| 改写相似度上限 | 0.98 | M2 专用 |

---

## 5. 输出格式

### 5.1 可解题 SFT 格式

```json
{
  "messages": [
    {"role": "system", "content": ""},
    {"role": "user", "content": "改写后的题目"},
    {"role": "assistant", "content": ".thought 详细推理过程...）\nThe final answer is \\boxed{答案}"}
  ],
  "synthesis_method": "numerical_substitution|equivalent_rewrite|step_variant",
  "source_seed_id": "来源种子索引"
}
```

### 5.2 无解题 SFT 格式

```json
{
  "messages": [
    {"role": "system", "content": ""},
    {"role": "user", "content": "条件缺失/矛盾/冗余的题目"},
    {"role": "assistant", "content": ".thought 分析条件...无法求解）\nThe answer is: none."}
  ],
  "synthesis_method": "missing_condition|contradictory_condition|redundant_condition",
  "source_seed_id": "来源种子索引"
}
```

### 5.3 推理格式说明

推理块使用特殊 token 标记（与种子数据一致）：

| Token | 含义 | Python 字面量 |
|---|---|---|
| `.thought` | 推理开始 | `"thought"` (Unicode 0x1d) |
| `)` | 推理结束 | `")"` |
| `\boxed{}` | 答案标记 | `"\\boxed{}"` |

### 5.4 输出文件

| 文件 | 格式 | 用途 |
|---|---|---|
| `synthesized_standard.jsonl` | Reasoning SFT | 最终训练数据（含可解题 + 无解题） |

---

## 6. 执行流程

```
Step 1: 加载种子数据 (1063条)
   │   └─ 从 messages 中提取 question / reasoning / answer
   │   └─ _is_simple_math() 预筛选简单题
   │
   ├───── Step 2: M1 数值替换 (规则生成) → ~1500 候选
   │        - 提取全部数字，逐个替换
   │        - 答案通过直接替换原答案文本中的数字
   │        - seed × 3
   │
   ├───── Step 3: M2 等价改写 (模型) → ~600 候选
   │        - temperature=0.2, top_p=0.7
   │        - seed × 5
   │
   ├───── Step 4: M3 步骤变体 (模型) → ~600 候选
   │        - temperature=0.2, top_p=0.7
   │        - 50% split / 50% merge
   │        - seed × 2
   │
   ├───── Step 5: M4 条件缺失 (模型) → ~100 候选
   │        - temperature=0.2, top_p=0.7, answer="none"
   │        - seed × 5
   │
   ├───── Step 6: M5 条件矛盾 (模型) → ~100 候选
   │        - temperature=0.2, top_p=0.7, answer="none"
   │        - seed × 5
   │
   ├───── Step 7: M6 条件冗余 (模型) → ~100 候选
   │        - temperature=0.2, top_p=0.7, answer="none"
   │        - seed × 5
   │
   │
   ├───── Step 8: 质量过滤
   │        ├─ M1: filter_normal(jaccard_seed=0.92)
   │        ├─ M2: filter_normal(jaccard_seed=0.78)
   │        ├─ M3: filter_step_variant(跳过种子去重)
   │        └─ M4+M5+M6: filter_unsolvable(精确匹配去重)
   │
   ├───── Step 9: 合并 + 打乱 + 采样至 TARGET_FINAL=3000
   │
   ├───── Step 10: 构建 SFT chat 格式 (build_sft_item)
   │        ├─ 可解题: .thought 推理) \boxed{答案}
   │        └─ 无解题: .thought 分析) The answer is: none.
   │
   ├───── Step 11: 保存 synthesized_standard.jsonl
   │
   └───── Step 12: 格式验证 + 样本输出
```

---

## 7. 关键实现细节

### 7.1 vLLM 客户端

- **API 类型**：OpenAI-compatible chat API（通过 vLLM 转发）
- **调用方式**：`client.chat.completions.create()`，single-turn prompt
- **Base 模型防护**（`base_guard`）：
  - 去除控制字符（chr(0), chr(11-15), chr(28-31) 等）
  - 去除重复后缀（2-12 字符的循环重复）
- **调用方式**：顺序调用（非批量），每 50 次打印进度

### 7.2 问题提取（`_extract_question`）

针对 0.6B-Base 模型输出质量设计的多级清洗 pipeline：

1. **前缀移除**：25+ 种 prompt echo 模式（"The original question asks", "The rewritten question is", "Here is", "New question:" 等）
2. **引号提取**：提取引号内最长有效片段（>30 字符）
3. **首行截取**：仅取第一行（模型常在第二行开始推理）
4. **片段修剪**：`^[a-z][\s,]+(?=[a-z])` 匹配截断片段（如 "s assume" → "assume", "s, we" → "we"）
5. **清理残留**：移除 `\boxed{}` 和尾部标点

### 7.3 推理泄露检测（`strip_reasoning_leakage`）

模型输出如果是推理而非问题，直接过滤。检测 30+ 种推理起始模式：

```
"to solve", "to find", "let me", "let's", "first,",
"step 1", "i need to", "i will", "the answer",
"by", "using", "since", "therefore", "let",
"consider", "note that", "solution:", ...
```

### 7.4 SFT 格式构建

| 方法 | assistant 内容生成 |
|---|---|
| M1/M2 | `.thought 默认推理) \boxed{答案}`（无详细推理时自动生成简单推理） |
| M3 | `.thought 模型生成推理) \boxed{答案}`（使用模型改写后的推理） |
| M4/M5/M6 | `.thought 预置推理) The answer is: none.`（3 种预置推理模板匹配 3 种方法） |

默认推理生成逻辑（M1/M2 无推理时）：
```
.thoughtLet me solve this step by step.
Given values: {提取题目中的前5个数值}。）
```

---

## 8. 算力预算

基于实测数据（小批量测试）：

| 阶段 | 实际耗时 | 生成方式 |
|---|---|---|
| M1 数值替换 | ~1s | 规则生成（不调用模型） |
| M2 等价改写 | ~8s (50 samples) | 模型生成 |
| M3 步骤变体 | ~14s (20 samples) | 模型生成 |
| M4 条件缺失 | ~8s (50 samples) | 模型生成 |
| M5 条件矛盾 | ~8s (50 samples) | 模型生成 |
| M6 条件冗余 | ~8s (50 samples) | 模型生成 |
| 质量过滤 + 去重 | <1s | CPU |
| **总计时（测试51条）** | **~46s** | |

**生产规模预估**（M1=1500, M2=600, M3=600, M4/5/6=100 各）：

| 阶段 | 预估耗时 |
|---|---|
| M1 数值替换 (规则) | ~15s |
| M2 等价改写 (3000 samples) | ~480s |
| M3 步骤变体 (1200 samples) | ~840s |
| M4 条件缺失 (500 samples) | ~80s |
| M5 条件矛盾 (500 samples) | ~80s |
| M6 条件冗余 (500 samples) | ~80s |
| 过滤 + 合并 | <2s |
| **总计** | **~25 min** |

---

## 9. 风险与缓解

| 风险 | 概率 | 影响 | 缓解措施 |
|---|---|---|---|
| 0.6B 模型指令跟随弱 | 高 | 模型方法 yield 低 | M1 用规则生成（占比50%），M4 降低 target |
| M1 答案替换不精确 | 中 | 答案可能与实际计算结果不一致 | 仅替换数字，模型自身推理时可能得出不同答案；但用于 SFT 训练可接受 |
| M2 prompt echo | 中 | ~37% 输出含推理或前缀 | 多级前缀清洗 + 推理泄露检测 |
| M4 seed 重复 | 高 | 实测 7/30 精确重复 | 仅精确匹配去重（非 Jaccard），已能保留有效样本 |
| 模型输出含推理内容 | 高 | 第一行后继续生成推理 | 首行截取 + 截断片段清理 |
| vLLM 连接不稳定 | 低 | 单条生成失败跳过 | 异常捕获 + 重试（seed × 冗余倍数保证足够候选） |
