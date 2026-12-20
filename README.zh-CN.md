# AgentDecision · 这个智能体团队能完成任务吗？

[English](README.md) · **简体中文**

[论文（PDF）](paper/main.pdf) · [基准数据](#what-is-in-agentdecision) · [Go 同题对比](#head-to-head-with-opencode-go) · [本地运行](#run-the-judge) · [已训练的适配器](agentdecision/frontier/artifacts/)

**AgentDecision** 研究**一个候选智能体团队能否完成请求中的全部操作**：输入任务文本和自由文本形式的团队技能列表，即使没有其他团队可供排序，判决模型也只返回 `true` 或 `false`。

### 为什么只看排序不够？

铁路调度员需要禁止本周运输的一批危险品经由沿海线通行。一个“能按类别找货、并显示计划路线”的团队，能接下这个任务吗？

不能。两个团队都能按货物类别查找批次，但只有一个能为指定线路设置禁行限制。

| 针对同一批货的请求 | 查找 + 显示路线 | 查找 + 设置线路限制 |
|---|:---:|:---:|
| 显示计划运输路线 | **是** | 否 |
| 禁止这批货经由沿海线通行 | 否 | **是** |

*上表采用 [CrossAction 合成测试样本](agentdecision/data/contrasts.json#L4783-L4789)的**参考标签**（请求为简译，英文原文见[本地运行示例](#run-the-judge)）。判决模型只返回布尔值，无法更改铁路调度安排。*

### 速度与质量总览

| 模型 | 本地 · Dock（240）<br>中位 / p95（ms） | 远程计时<br>中位 / p95（ms） | Dock · 240 次判决<br>Acc/F1 · FP/FN · Δ | Go 1,456 汇总<br>准确率 / F1（%） |
|---|---:|---:|---:|---:|
| [ModernBERT（精选版）](agentdecision/frontier/artifacts/modern-clean.safetensors) | 3.58 / 3.69 | — | 77.50 / 79.39%<br>FP 38 · FN 16 · 基线 | **82.83 / 82.90** |
| [Duo](agentdecision/frontier/#serve-duo-or-trio) | 13.55 / 14.13 | — | 82.92 / 83.53%<br>FP 25 · FN 16 · +5.42 pp | 80.15 / 78.95 |
| [Trio](agentdecision/frontier/#serve-duo-or-trio)¹ | 106.93 / 123.71 | — | 85.83 / 85.95%<br>FP 18 · FN 16 · +8.33 pp | 78.71 / 77.92 |
| Jev 1.16（Dock · 240，远程） | — | 1,275.81 / —² | 93.75 / 93.45%³<br>FP 2 · FN 13 | — |
| Jev 1.16（Go · 1,456） | — | 384.92 / 532.60 | — | 76.72 / 76.11 |
| Jev 1.14（Go · 1,456） | — | 388.53 / 544.78 | — | 74.86 / 71.67 |
| GPT-6 Luna Decision（Go · 1,456） | — | 472.54 / 621.72 | — | 72.25 / 69.30 |
| Gemini Decision 2（Go · 1,456） | — | 562.11 / 1,179.79 | — | 76.51 / 73.61 |
| Gemini Decision 1（Go · 1,456） | — | 613.53 / 1,178.30 | — | 77.40 / 75.90 |

* **读表提示**　`—` 表示该范围内未测量或未直接报告。FP 为错误放行，FN 为错误拒绝。Δ 是本地组合相对精选版编码器的 Dock 准确率增幅，单位为百分点（pp）。
* **Dock**　同一批 120 个请求、240 次判决。本地在预热后的 RTX 3090 上用 CUDA Graphs 逐条串行测速，含分词与数据传输，不含 HTTP。¹Trio 与另一项工作负载共用 GPU。²Jev 1.16 的远程计时含网络与排队，未直接报告 Dock p95。³[论文表 2](paper/main.pdf#page=4) 给出离线质量指标。Dock 是开发期间查看过的合成诊断集（[得分记录](agentdecision/frontier/results/scores.csv)中的 `blind`）。离线批量与单条推理相比，Duo 有 2 次判决不同，精选版编码器和 Trio 均一致。见[附录 C](paper/main.pdf#page=11)。
* **Go 汇总**　另取每个模型 1,456 次判决，计时含成功请求的网络与排队时间，不含此前失败和重试等待。合并[各分项毫秒记录](decision/generalist/results/)后用线性插值计算 p95。两个 Gemini 模型的 `shared` 分项按[对比协议](agentdecision/frontier/evaluation/go_comparison.py#L33-L37)分别跳过[原始日志](decision/results/)前 128 次校准调用。**不同计时范围或任务集的延迟比不能用来推断硬件加速比。**

---

<a name="主要贡献"></a>

<a name="what-we-built"></a>

<a name="what-is-in-agentdecision"></a>

## AgentDecision 包含哪些数据？

AgentDecision 覆盖七个分项，共 **10,881 个配对任务、21,762 次判决**。每个请求配有一个**参考正例**团队和一个等规模的**参考负例**团队，模型每次只看到其中一个团队（输入仅限任务文本与纯文本技能列表）。标签遵循**各源数据集自身的目标语义**，不等同于现实中绝对可完成——只有 **AgentSearchBench** 使用基于实际执行结果的判定。

| 数据来源 | 判决次数 | 参考正例的含义 | v3 准确率 / F1（%） |
|---|---:|---|---:|
| [AgentSelect](https://proceedings.mlr.press/v306/shi26ac.html) | 7,092 | 保留参考方案中的能力 | 83.53 / 83.88 |
| [SGD](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) | 6,080 | 匹配请求中的服务意图 | 86.32 / 86.73 |
| [AgentSearchBench](https://arxiv.org/abs/2604.22436) | 4,822 | 实际执行结果获判为正例 | 47.86 / 33.39 |
| [BFCL](https://proceedings.mlr.press/v267/patil25a.html) | 2,470 | 覆盖实际调用的函数 | 84.98 / 86.27 |
| [ToolRet](https://huggingface.co/datasets/mteb/ToolRetrieval) | 690 | 包含列出的相关工具 | 72.75 / 73.30 |
| [CrossAction（本文）](agentdecision/data/contrasts.json) | 476 | 在留出的合成行业中覆盖确切操作 | 94.75 / 94.78 |
| [LiveMCPBench](https://github.com/icip-cas/LiveMCPBench) | 132 | 包含标注的 MCP 工具 | 55.30 / 47.79 |

*上表基线为 **ModernBERT v3**（阈值 `-0.2`；正负标签均衡；正类为 `true`）。* [数据集构建](agentdecision/#data-sources) · [配对样本索引](agentdecision/results/index.csv) · [完整基准结果](agentdecision/results/metrics.csv)

---

## 核心实验

<a name="head-to-head-with-opencode-go"></a>

<a name="与-opencode-go-同题对比"></a>

### 与 OpenCode Go 同题对比（1,456 次判决）

将冻结的本地预测与 [OpenCode Go 模型目录](https://opencode.ai/zen/go/v1/models)全部五个决策模型的存档响应按同一批 728 个任务对齐（单元格为**准确率 / 正类 F1 %**）：

| 模型 | 全部 · 1,456 | AgentSelect · 1,216 | 早期跨行业 · 192 | 早期相似动作 · 48 |
|---|---:|---:|---:|---:|
| **ModernBERT（精选版）** | **82.83 / 82.90** | **81.74 / 81.74** | 90.62 / 90.62 | 79.17 / 81.48 |
| Duo（本文） | 80.15 / 78.95 | 77.88 / 76.17 | 94.27 / 94.24 | 81.25 / 83.02 |
| Trio（本文） | 78.71 / 77.92 | 75.74 / 74.72 | 94.79 / 94.74 | 89.58 / 89.36 |
| Gemini Decision 1 | 77.40 / 75.90 | 73.68 / 71.73 | 95.83 / 95.70 | **97.92 / 97.87** |
| Gemini Decision 2 | 76.51 / 73.61 | 73.03 / 69.29 | 93.75 / 93.41 | 95.83 / 95.65 |
| Jev 1.14 | 74.86 / 71.67 | 70.64 / 66.16 | **96.35 / 96.30** | 95.83 / 95.83 |
| Jev 1.16 | 76.72 / 76.11 | 73.03 / 72.39 | 94.79 / 94.57 | **97.92 / 97.87** |
| GPT-6 Luna Decision | 72.25 / 69.30 | 68.67 / 65.27 | 90.10 / 89.02 | 91.67 / 91.30 |

* **不要仅凭汇总分数推广：** 精选版编码器相对 Go 中准确率最高的 Gemini Decision 1 领先 **+5.43 pp**（少判错 `79` 次，95% CI `[+3.23, +7.49]`），相对 F1 最高的 Jev 1.16 领先 **+6.79 pp**（`[+4.51, +9.05]`），优势主要来自占 **83.5%** 的 **AgentSelect**。在两组动作测试合并后，它比 Gemini Decision 1 **多判错 19 次**（在 AgentSelect 上少错 98 次）。
* **Go 模型在两组动作分项均占优：** **Jev 1.14** 领先早期跨行业测试（`96.35%`），**Jev 1.16** 与 **Gemini Decision 1** 在早期相似动作测试并列（各答对 `47/48`）。置信区间通过在五个子样本内按完整请求配对重采样 5,000 次得到（三组互不重叠的 AgentSelect 子集——仅第一组保留显式服务商名称——加上早期跨行业测试与早期相似动作测试）。[分项得分、错误数与耗时](agentdecision/frontier/results/go_comparison.csv) · [配对置信区间](agentdecision/frontier/results/go_intervals.csv) · [复现对比](agentdecision/frontier/#opencode-go-comparison)

### 动作诊断与公开数据子集

* **五组动作测试（1,436 次判决）：** 按 [`macro.csv`](agentdecision/frontier/results/macro.csv) 正式等权宏平均（每组在原始精度下占 20%，再分别四舍五入），**Trio**（准确率 `92.16%` / F1 `92.15%`）与 **Jev 1.16**（`92.03%` / `92.35%`）均值接近，准确率差值为 `+0.13 pp`（`[-2.40, +2.60]`），**不构成等效证明**。优势随测试反转：`Trio` 在 **NearAction**（`93.75%` 对 `79.17%`，`+14.58 pp`）和 **CrossAction**（`96.85%` 对 `94.54%`）领先；`Jev 1.16` 在 **Dock**（`93.75%` 对 `85.83%`，Jev 领先 `7.92 pp`）和**早期相似动作测试**（`97.92%` 对 `89.58%`）领先；两者在**早期跨行业测试**准确率打平（均为 `94.79%`）。*（v3 / 精选版 / Duo 宏平均：`82.80 / 83.59`、`85.91 / 86.88`、`88.93 / 89.45`。）*
* **六个过滤后的公开数据子集（700 次判决）：** `Trio` 等权平均 `73.98%` / `66.62%`，`Jev 1.16` 为 `72.51%` / `70.28%`。上述动作测试均属开发期间查看过的合成诊断集，未逐例完成人工裁决。
* **样本重叠提醒（切勿相加）：** **CrossAction**（476 次判决）复用七轨基准；**早期跨行业测试**（192）与**早期相似动作测试**（48）也与上方 Go 对比重叠；六个公开子集（700）抽自七轨基准的其余六个分项（其中 AgentSelect 与 Go 对比有 12 个相同请求 ID）。[完整表格（论文表 2）](paper/main.pdf#page=4) · [得分明细](agentdecision/frontier/results/scores.csv) · [配对置信区间](agentdecision/frontier/results/paired.csv)

---

<a name="how-we-train-the-local-judges"></a>

## 本地判决模型如何训练？

我们用**交叉动作块**训练：固定两个团队并互换请求，使参考正例团队反转（如开头的铁路调度示例）。只看请求或只看团队的确定性规则恰好答对 `2/4`，**但交叉构造并未消除词面捷径**——按词重叠度 Jaccard 比较仍能赢下精选训练对的 `92.52%` 和 Dock 的 `65.00%`。

* **ModernBERT（精选版）：** 在 **ModernBERT v3** 基础上，用筛选后的 GLM-5.3-Flash 对照样本与改写样本（`823` 条原始、`423` 条改写）做 rank-8 LoRA 继续训练。
* **Duo 与 Trio** 分别拟合逻辑回归，直接组合底层模型对同一团队给出的原始分数。[Duo](agentdecision/frontier/artifacts/duo.json) 使用精选版编码器和 `Qwen3-Reranker-0.6B` 的分数。[Trio](agentdecision/frontier/artifacts/trio.json) 使用这两个分数和 `Qwen3-4B-Instruct-2507` 的分数。两个 Qwen 模型都经过低秩适配，学习二元判决。

在 400 对 NearAction + CrossAction 开发样本上（按 10 个行业做 5 折交叉验证），**同一请求两次判决均正确**的比例由 `79.25%` 升至 `85.25%` 再到 `87.25%`（准确率 `89.50% → 92.25% → 93.38%`）。这里仅对最终线性分类器做了交叉验证；底层模型在选检查点时已使用开发集标签，且继续训练仅使用单一随机种子（`291`）。[训练与公式](paper/main.pdf#page=3) · [复现](agentdecision/frontier/#retrain-and-validate) · [分折结果](agentdecision/frontier/results/folds.csv)

---

<a name="what-changes-a-dispatch-decision"></a>

## 什么会改变调度判决？

### 增加可选技能会破坏放行，即使排序完全正确

<a name="增加同一项技能可能同时改变两个团队的判决结果"></a>

<a name="the-same-extra-skill-can-change-both-decisions"></a>

在 **598 个请求**上（Dock、NearAction、CrossAction，编码器零截断），给正负两个团队同时加上同一项可选技能后，`Trio` 的配对排序准确率仍保持 **≥97.5%**，却撤回了 **59 次原本正确的放行**（仅新增 3 次），准确率下降 **4.58–5.42 pp**。在 **CrossAction** 上，所有样本仍位于对角线上方（排序 100% 正确），却有 **31 个请求两个团队均被拒绝**（插入前为 10 个）。

![CrossAction 中插入一项技能前后的成对得分。所有团队对的排序都正确，但插入技能后，有 31 个请求的两个团队均被拒绝。](paper/ranking.png)

* 在 800 个开发面板上拟合的全局偏移量（`δ = 0.622`）无法修复这种非对称偏移（CrossAction 上正类平均 logit 下降 `2.17`，负类上升 `0.25`）。
* **可选子集检查**（拥有三项技能时，任意两项子集通过即放行；**默认关闭**，最多调用四次）可将 `Trio` 在 Dock 移除技能测试中的全对三元组从 **51/120 提至 86/120**（`Jev 1.16` 为 **105/120**，零反转），并恢复 CrossAction 插入后准确率（`92.23% → 96.01%`），**但会放大错误放行**：Dock 阴性对照由 `14` 升至 `21/120`；NearAction 仅净增 `+0.42 pp`（`+24` 正确 / `+22` 错误，若误放行代价为误拒的两倍则净收益消失）；单独使用 4B 模型时准确率反而下降（`82.08% → 75.00%`）。[论文第 6 节](paper/main.pdf#page=5) · [移除测试](agentdecision/frontier/results/deletion.csv) · [插入测试](agentdecision/frontier/results/insertion.csv) · [配对对照](agentdecision/frontier/results/closure.csv) · [按标签变化](agentdecision/frontier/results/skill_changes.csv) · [说明](agentdecision/frontier/#controlled-changes-to-the-candidate-sets)

### 执行结果预测在重匹配后仍接近随机

在 **AgentSearchBench** 上，“较短描述优先”规则能赢下 2,411 对样本中的 `66.11%`（跨平台 `88.96%`，同平台 `52.58%`）。按**同平台且长度比 ≤ 1.2** 重新匹配候选团队后，配对**排序**接近随机：**ModernBERT v3** 为 **`49.75%`**（2,169 个请求；独立二元准确率 `49.93%`），**Trio** 为 **`49.12%`**（2,168 个请求；独立二元准确率 `49.58%`，且在 **1,533 个请求**上拒绝了双方）。即便使用测试标签挑选最优统一阈值，重匹配后的准确率上限也仅 **`50.42%`**——文本匹配无法替代实际执行验证。[论文第 7 节](paper/main.pdf#page=6) · [重匹配 CSV](agentdecision/frontier/results/transfer_match.csv)

---

<a name="扩展研究工具失效时如何选择工具组合"></a>

<a name="extension-to-tool-selection-under-outages"></a>

## 扩展研究：工具失效时如何选择检索工具？

*[`discovery/`](discovery/) 中的独立研究，衡量的是**检索联合覆盖率**，而非 AgentDecision 判决准确率。*

参与投票的检索模块可能挤掉必要证据：在 **28,971 / 588,000** 次比较中（涉及 `1,586 / 2,100` 个问题），三模块子集成功而四模块超集失败，因此单调性子集检查不适用于此。在 **2,100 个独立多跳问题**（HotpotQA、2WikiMultiHopQA、MuSiQue 各 700 个）上，从八个模块中按**共有证据**选出四个，相对 maximin 路由将“正常 + 任意单模块失效”五次联合成功率由 **`69.24%` 提至 `70.24%`**（净增 **21 题**，其中 **16 题来自 MuSiQue**；95% CI `[+0.48, +1.57]`），代价是正常运行覆盖率下降 **3.86 pp**（`77.52% → 73.67%`），平均单次移除覆盖率也有所降低（该项由 **Mean** 以 `76.01%` 领先）。[论文第 8 节](paper/main.pdf#page=7) · [快速开始](discovery/#quick-start) · [检索结果](discovery/results/scores.csv)

---

<a name="run-the-judge"></a>

## 运行判决模型

<a name="如何选择本地模型"></a>
<a name="which-local-model-should-i-use"></a>

输入为**任务文本（`task`）与团队技能列表（`skills`）**。在已测的三种本地配置中，没有单一模型处处占优：**ModernBERT（精选版）**速度最快（支持 CPU 或 CUDA），在 AgentSelect 占多数的 Go 1,456 汇总中最高；**Duo / Trio** 在 Dock 上降低了错误放行并提高了五组动作测试宏平均，但本地耗时更高、在 Go 1,456 汇总上落后于精选版编码器，且现有服务路径需要额外的 Qwen 模型和**支持 BF16 的 CUDA**（见[部署 Duo 或 Trio](agentdecision/frontier/#serve-duo-or-trio)）。

请在仓库根目录执行（若已解压 v2 基础模型，可跳过下载步骤）：

```bash
bash decision/generalist/download.sh modern
uv sync --locked --project decision/generalist
py=decision/generalist/.venv/bin/python
"$py" -m agentdecision.frontier.export
SKILL_MODEL=dist/generalist/modern-clean "$py" -m uvicorn decision.generalist.service:app --host 127.0.0.1 --port 8894
```

```bash
curl -sS http://127.0.0.1:8894/decide -H 'Content-Type: application/json' \
  --data-binary @- <<'JSON'
{"task":"Find the hazardous cargo load moving this week and block it from the coastal line.","skills":["Restrict a load from a track line.","Search loads by cargo class."]}
JSON
```

[基准标签](agentdecision/data/squares.py#L5-L10)为 `true`。将第一项技能替换为 `Display a load's planned route.`，标签变为 `false`；将任务改为 `Find the hazardous cargo load moving this week and show its route plan.`，两个团队的标签随之互换。*（此处列出参考标签，未实测本次 API 调用。）*

**主要局限：** 参考标签不等同于实际执行保证 · 合成动作诊断与检查点选择曾使用开发集（单一种子 `291`，词面捷径仍存在） · 子集检查默认关闭；本地与远程及不同工作负载耗时不可直接相除比较。

[复现训练与评测](agentdecision/frontier/) · [工具路由模型](discovery/#quick-start) · [早期基于标签的训练](agentdecision/curriculum/) · [论文与资料来源](paper/) · [智能体复用研究](agentselect/)
