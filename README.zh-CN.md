# AgentDecision · 这个智能体团队能完成任务吗？

[English](README.md) · **简体中文**

[论文（PDF）](paper/main.pdf) · [七个基准评测分项](#what-is-in-agentdecision) · [全部五个 Go 模型](#head-to-head-with-opencode-go) · [本地运行](#run-the-judge) · [已训练的适配器](agentdecision/frontier/artifacts/)

AgentDecision 研究**一个候选团队能否完成请求中的全部操作**。输入任务和自由文本形式的技能列表，即使没有其他团队可供排序，本地判决模型也能回答“是”或“否”。

**本地模型中，ModernBERT 最快，Duo 和 Trio 在 Dock 上能识别出更多能力不足的团队。** 面对相同的 120 个请求（240 次判决），三个模型的错误放行次数从 **38 次降至 25 次，再降至 18 次**，各自误拒能力充分团队的次数均为 16 次。

| 模型 | 计时范围 | 中位数（ms） | p95（ms） | Dock 准确率 / 正类 F1（%） |
|---|---|---:|---:|---:|
| [ModernBERT（精选版）](agentdecision/frontier/artifacts/modern-clean.safetensors) | 本地 · Dock | 3.58 | 3.69 | 77.50 / 79.39 |
| [Duo](agentdecision/frontier/#serve-duo-or-trio) | 本地 · Dock | 13.55 | 14.13 | 82.92 / 83.53 |
| [Trio](agentdecision/frontier/#serve-duo-or-trio) | 本地 · Dock | 106.93 | 123.71 | **85.83 / 85.95** |
| Jev 1.16 | Go · 1,456 次判决 | 384.92 | 532.60 | — |
| Jev 1.14 | Go · 1,456 次判决 | 388.53 | 544.78 | — |
| GPT-6 Luna Decision | Go · 1,456 次判决 | 472.54 | 621.72 | — |
| Gemini Decision 2 | Go · 1,456 次判决 | 562.11 | 1,179.79 | — |
| Gemini Decision 1 | Go · 1,456 次判决 | 613.53 | 1,178.30 | — |

**增加模型带来的收益。** 以精选版编码器为基线，Duo 加入经过训练的重排序模型，Dock 准确率提高 **5.42 个百分点**。Trio 再加入指令模型，相对同一基线提高 **8.33 个百分点**。Jev 1.16 在 Dock 上仍然领先（准确率 93.75%，F1 为 93.45%）。表中用横线将 Dock 分数与另一批 Go 测速结果分开。

**Dock 测量条件。** [论文表 2](paper/main.pdf#page=4) 报告了离线得分，[错误数](agentdecision/frontier/results/scores.csv)见标为 `blind` 的各行。模型开发期间已使用这组合成诊断样本。我们另用相同输入在预热后的 RTX 3090 上测速，每个模型串行调用 240 次，包含分词，不含 HTTP 开销。Trio 与另一项工作负载共用 GPU。[附录 C](paper/main.pdf#page=11) 记录了离线批量判决与单条推理的差异，Duo 有 2 次判决不同，编码器和 Trio 的判决均一致。

**另一组 [Go 同题对比](#head-to-head-with-opencode-go)。** 在 1,456 次判决中（AgentSelect 占 83.5%），ModernBERT 以 **82.83% 的准确率和 82.90% 的 F1** 领先。Duo 和 Trio 均低于该基线，准确率 / F1 分别为 80.15% / 78.95% 和 78.71% / 77.92%。

**Go 远程端点延迟**按[每个模型 1,456 次判决](agentdecision/frontier/results/go_comparison.csv)中每次成功请求的耗时统计，包含网络和排队时间，不含此前失败的尝试及重试等待。我们合并五个分项的[逐次毫秒记录](decision/generalist/results/)，用线性插值计算 p95。两个 Gemini 模型的 shared 分项按[对比协议](agentdecision/frontier/evaluation/go_comparison.py#L33-L37)分别跳过[原始日志](decision/results/)中的前 128 次校准调用。本地和远程测试的输入与计时范围不同，不能据此推断硬件加速比。

**铁路调度员需要禁止本周运输的一批危险品经由沿海线通行。能找到这批货并显示计划路线的团队，能接下这个任务吗？**

不能。调度员能看到运输计划，但这批货仍可被安排走沿海线。两个团队都能按货物类别查找运输批次，只有一个能为指定批次设置线路禁行限制。

| 针对同一批货的请求 | 查找 + 显示路线 | 查找 + 设置线路限制 |
|---|:---:|:---:|
| 显示计划运输路线 | **是** | 否 |
| 禁止这批货经由沿海线通行 | 否 | **是** |

上表采用 [CrossAction 合成测试样本](agentdecision/data/contrasts.json#L4783-L4789)的**参考标签**。表中请求为简译，[API 示例](#run-the-judge)使用英文原文。判决模型只返回布尔值，无法更改铁路调度安排。

## 主要贡献

1. **[团队能力充分性基准](agentdecision/)** 覆盖七个分项，共 10,881 个配对任务、21,762 次判决。每个任务都检验模型能否放行能力充分的团队，同时拒绝看似合理的替代团队。
2. **[本地判决模型](agentdecision/frontier/)** 使用成对请求训练，改变请求中的动作会使正确团队互换。快速编码器在 Dock 上的单次请求延迟中位数为 **3.58 ms**。Trio 在五组动作测试上的**平均准确率为 92.16%，平均正类 F1 为 92.15%**。
3. **[判决变化分析](agentdecision/frontier/#controlled-changes-to-the-candidate-sets)** 考察增删技能、按平台和描述长度重新匹配智能体对判决的影响。在 CrossAction 上增加技能后，Trio 的配对排序全部正确，却在 31 个请求中拒绝了两个团队。

<a name="what-is-in-agentdecision"></a>

## AgentDecision 包含哪些数据？

每个任务都配有一个正例团队和一个规模相同的负例团队。模型每次只看到其中一个团队。构建时，我们对规范化后的请求去重，并排除无法区分的团队对。各来源的标签含义不同。缺少参考方案中的一项能力时，团队仍可能有其他解法。只有 AgentSearchBench 使用基于实际执行结果的判定。最后两列是 **ModernBERT v3** 在完整基准上的结果。

| 数据来源 | 判决次数 | 正例标签的含义 | 准确率 | F1 |
|---|---:|---|---:|---:|
| [AgentSelect](https://proceedings.mlr.press/v306/shi26ac.html) | 7,092 | 保留参考方案中的能力 | 83.53 | 83.88 |
| [Schema-Guided Dialogue (SGD)](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) | 6,080 | 匹配请求中的服务意图 | 86.32 | 86.73 |
| [AgentSearchBench](https://arxiv.org/abs/2604.22436) | 4,822 | 执行结果获判为正例 | 47.86 | 33.39 |
| [BFCL](https://proceedings.mlr.press/v267/patil25a.html) | 2,470 | 覆盖实际调用的函数 | 84.98 | 86.27 |
| [ToolRet](https://huggingface.co/datasets/mteb/ToolRetrieval) | 690 | 包含列出的相关工具 | 72.75 | 73.30 |
| [CrossAction（本文）](agentdecision/data/contrasts.json) | 476 | 在留出的行业中覆盖指定的确切操作 | 94.75 | 94.78 |
| [LiveMCPBench](https://github.com/icip-cas/LiveMCPBench) | 132 | 包含标注的 MCP 工具 | 55.30 | 47.79 |

[数据集构建](agentdecision/#data-sources) · [配对样本索引](agentdecision/results/index.csv) · [完整基准结果](agentdecision/results/metrics.csv)

## 本地判决模型如何训练？

我们固定候选团队，改变请求中的动作，正如开头的铁路调度示例。为了区分相似操作，我们用筛选后的对照样本和改写样本，通过低秩适配器继续训练 v3。Go 对比表中的 **ModernBERT** 指更新后的编码器。完整基准和动作测试表仍保留原始 v3 作为基线。

即使把能力充分的团队排在首位，模型仍可能同时放行两个团队。我们额外训练两个判决模型，检验它们的得分能否帮助编码器**放行正确团队，同时拒绝另一个团队**。两个 Qwen 模型均通过低秩适配学习二元判决。[Duo](agentdecision/frontier/artifacts/duo.json) 组合精选版编码器和 Qwen3-Reranker-0.6B，[Trio](agentdecision/frontier/artifacts/trio.json) 再加入 Qwen3-4B-Instruct-2507。两种组合分别用原始得分拟合逻辑回归模型，每次只评估一个团队。

在 NearAction 和 CrossAction 的 400 对开发样本上，**同一请求下两次判决都正确**的比例从仅用编码器得分时的 79.25%，升至使用两个得分时的 85.25% 和三个得分时的 87.25%。我们仅对最终分类器按行业分组做五折交叉验证，再用全部 400 对样本重新拟合。底层模型在选择检查点时已使用开发集。[训练与评测](agentdecision/frontier/#retrain-and-validate) · [分折结果](agentdecision/frontier/results/folds.csv)

<a name="head-to-head-with-opencode-go"></a>

## 与 OpenCode Go 同题对比

**在 1,456 次判决的汇总结果中，ModernBERT 的两项指标均领先于全部五个 Go 模型。** 优势主要来自 AgentSelect，该分项包含 1,216 次判决（占 83.5%）。

- **准确率领先 5.43 个百分点**。与 Go 模型中准确率最高的 Gemini Decision 1 相比（82.83% 对 77.40%），ModernBERT **少判错 79 次**。准确率差值的配对 95% 置信区间为 +3.23 至 +7.49 个百分点。
- **正类 F1 领先 6.79 个百分点**。ModernBERT 的正类 F1 为 82.90%，Go 模型中该项得分最高的 Jev 1.16 为 76.11%。差值的配对 95% 置信区间为 +4.51 至 +9.05 个百分点。[配对置信区间](agentdecision/frontier/results/go_intervals.csv)

我们将本地模型与 [Go 模型目录](https://opencode.ai/zen/go/v1/models)中的全部五个决策模型进行了对比。每个系统都对**相同的 728 个任务、1,456 个候选团队**做出判决。下表按任务 ID 和候选团队，将冻结的本地模型预测与已存档的 Go 响应配对。每个单元格给出**准确率 / 正类 F1（%）**。

| 模型 | 全部 1,456 | AgentSelect · 1,216 | 跨行业 · 192 | 相似动作 · 48 |
|---|---:|---:|---:|---:|
| ModernBERT（本文） | **82.83 / 82.90** | **81.74 / 81.74** | 90.62 / 90.62 | 79.17 / 81.48 |
| Duo（本文） | 80.15 / 78.95 | 77.88 / 76.17 | 94.27 / 94.24 | 81.25 / 83.02 |
| Trio（本文） | 78.71 / 77.92 | 75.74 / 74.72 | 94.79 / 94.74 | 89.58 / 89.36 |
| Gemini Decision 1 | 77.40 / 75.90 | 73.68 / 71.73 | 95.83 / 95.70 | **97.92 / 97.87** |
| Gemini Decision 2 | 76.51 / 73.61 | 73.03 / 69.29 | 93.75 / 93.41 | 95.83 / 95.65 |
| Jev 1.14 | 74.86 / 71.67 | 70.64 / 66.16 | **96.35 / 96.30** | 95.83 / 95.83 |
| Jev 1.16 | 76.72 / 76.11 | 73.03 / 72.39 | 94.79 / 94.57 | **97.92 / 97.87** |
| GPT-6 Luna Decision | 72.25 / 69.30 | 68.67 / 65.27 | 90.10 / 89.02 | 91.67 / 91.30 |

**整体优势来自哪里？** 与 Gemini Decision 1 相比，ModernBERT 在 AgentSelect 上少判错 98 次，在两组动作测试中合计多判错 19 次。**Jev 1.14 在 192 次跨行业判决中领先。** 在 48 个相似动作样例中，Jev 1.16 和 Gemini Decision 1 各答对 47 个。

汇总时每次判决权重相同。三个互不重叠的 AgentSelect 样本集分别复用基准中的 256、192 和 160 个请求。仅第一组保留显式服务商名称，因此请求 ID 相同的样本，技能文本也可能不同。另两组动作测试也出现在下文中。[各分项得分、错误数与远程耗时](agentdecision/frontier/results/go_comparison.csv) · [复现对比实验](agentdecision/frontier/#opencode-go-comparison)

## 如何选择本地模型？

快速筛选可选 **ModernBERT**。在我们的模型中，**Trio** 的动作测试平均分最高。论文分两组比较本地模型与 Jev 1.16，在每组内部对各分项的指标分别取等权平均。

- **动作诊断（1,436 次判决）。** CrossAction 复用完整基准中的全部 476 次判决。早期跨行业测试（192）和早期相似动作测试（48）与 Go 表中的两组动作测试相同。NearAction（480）和 Dock（240）分别补充相似操作和独立编写的场景。Trio 的**平均准确率为 92.16%，平均 F1 为 92.15%**，Jev 分别为 **92.03% 和 92.35%**。
- **公开数据子集（700 次判决）。** 对基准中其余六个分项按长度和敏感文本进行过滤，再按哈希抽样。五个分项各取 64 对，LiveMCPBench 取 30 对。AgentSelect 子集与 Go 对比有 12 个相同的请求 ID。Trio 的**平均准确率为 73.98%，平均 F1 为 66.62%**，Jev 分别为 **72.51% 和 70.28%**。

这 2,136 次判决与其他评测存在样本重叠。各组均值对应不同的任务构成，不能用来衡量相对 Go 汇总分数的提升。[评测样本](agentdecision/frontier/results/index.csv) · [宏平均](agentdecision/frontier/results/macro.csv)

<details>
<summary>论文中的五组动作测试 · Trio 与 Jev 1.16 对比</summary>

| 动作测试 | 判决次数 | 编码器 v3 | Duo | Trio | Jev 1.16 |
|---|---:|---:|---:|---:|---:|
| NearAction · 相似操作 | 480 | 85.00 / 84.81 | 91.25 / 91.50 | **93.75 / 93.90** | 79.17 / 81.41 |
| CrossAction · 留出的行业 | 476 | 94.75 / 94.78 | 94.96 / 94.96 | **96.85 / 96.82** | 94.54 / 94.47 |
| 早期跨行业测试 | 192 | 90.10 / 90.16 | 94.27 / 94.24 | 94.79 / 94.74 | 94.79 / 94.57 |
| Dock · 独立编写的场景 | 240 | 71.25 / 71.84 | 82.92 / 83.53 | 85.83 / 85.95 | **93.75 / 93.45** |
| 早期相似动作测试 | 48 | 72.92 / 76.36 | 81.25 / 83.02 | 89.58 / 89.36 | **97.92 / 97.87** |

**NearAction 上的提升最大。** Trio 的准确率领先 Jev 14.58 个百分点，配对 95% 置信区间为 +10.00 至 +18.54。在 Dock 上，Jev 领先 7.92 个百分点。对五组测试等权汇总后，准确率差值的区间为 −2.40 至 +2.60 个百分点。两者的均值接近，但尚无证据证明二者等效。这些合成诊断测试已经过检查，未逐例完成人工裁决。

[完整动作测试与公开数据源结果](agentdecision/frontier/results/scores.csv) · [配对置信区间](agentdecision/frontier/results/paired.csv)

</details>

## 什么会改变调度判决？

**执行结果。** 在 AgentSearchBench 的 2,168 个请求上，Trio 对原始候选团队的判决准确率为 49.84%，按平台和描述长度重新匹配后为 49.58%。即使用测试标签选择最优统一阈值，重新匹配后的准确率也只达到 50.42%。这项诊断复用了已有执行结果。调度器仍需验证实际执行情况。[重新匹配实验](agentdecision/frontier/results/transfer_match.csv)

**技能变化。** 删除实验复用 Dock 的 120 个请求。增加技能的实验还纳入 NearAction 的 240 个请求和 CrossAction 的 238 个请求。这些实验固定请求，只改变团队的技能组合。

<details>
<summary>为什么排序正确，调度仍可能失败？</summary>

一个已经能完成任务的团队，增加一件可选工具后，应该仍能完成任务。我们先测试完整团队，再分别移除一项可选技能和一项必需技能，各调用一次模型。**三次回答必须全部正确。** 另设一组阴性对照，给能力不全的团队增加一项无关技能。

| 系统 | 三次判决全对的组数 ↑ | 对照组中错误放行的次数 ↓ |
|---|---:|---:|
| Trio | 51 / 120 | 14 / 120 |
| 启用子集检查的 Trio | **86 / 120** | 21 / 120 |
| Jev 1.16 | 105 / 120 | 5 / 120 |

子集检查是一条可选规则。对于拥有三项技能的团队，只要任意两项技能组成的子集通过判决，整个团队就会获准执行任务。这条规则能消除自相矛盾的判决，也会传播部分错误，最多可能需要调用模型四次。此规则默认关闭。[移除技能测试](agentdecision/frontier/results/deletion.csv) · [配对对照](agentdecision/frontier/results/closure.csv)

### 增加同一项技能可能同时改变两个团队的判决结果

在 598 个请求中，我们给每对团队都增加了所属行业的同一项可选技能。Trio 撤回了 **59 次原本正确的放行**，同时新增了三次正确放行。扩充后的 1,196 条描述均未被编码器截断。

![CrossAction 中插入一项技能前后的成对得分。所有团队对的排序都正确，但插入技能后，有 31 个请求的两个团队均被拒绝。](paper/ranking.png)

在 CrossAction 上，子集检查将准确率从 92.23% 提升至 96.01%。在 NearAction 上，它增加了 24 次正确放行和 22 次错误放行。当错误放行的代价是错误拒绝的两倍时，这点净收益就会消失。[配对比较](agentdecision/frontier/results/insertion.csv) · [按标签统计的变化](agentdecision/frontier/results/skill_changes.csv)

</details>

## 扩展研究：工具失效时如何选择工具组合？

团队可以忽略可选技能。参与投票的检索模块却可能改变下一个入选的段落，挤掉必要证据。在这项独立实验中，我们从八个模块中选出四个，每次移除其中一个并重新检索。只有正常运行和每种单模块失效情形下都找齐了必要段落，才算成功。

在 **2,100 个多跳问题**上（HotpotQA、2WikiMultiHopQA 和 MuSiQue 各 700 个），按各次运行共有的证据选择工具，比最大化最差表现的路由策略（maximin）**多为 21 个问题找齐了必要证据**（69.24% → 70.24%）。正常运行时的覆盖率下降了 3.86 个百分点。这里衡量的是检索联合成功率，与判决模型的准确率分开评估。[路由方法](discovery/) · [检索结果](discovery/results/scores.csv)

<a name="run-the-judge"></a>

## 运行判决模型

快速编码器支持 CPU 或 CUDA。请在仓库根目录执行以下命令。如果已经解压 v2 基础模型，可以跳过下载步骤。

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

[基准标签](agentdecision/data/squares.py#L5-L10)为 `true`。将第一项技能替换为 `Display a load's planned route.`，标签变为 `false`。要测试表格第一行，将任务改为 `Find the hazardous cargo load moving this week and show its route plan.`，两个团队的标签随之互换。这里列出的是参考标签，未经本次 API 实测。

[复现训练与评测](agentdecision/frontier/) · [工具路由模型](discovery/#quick-start) · [早期基于标签的训练](agentdecision/curriculum/) · [研究流程与资料来源](paper/) · [智能体复用研究](agentselect/)
