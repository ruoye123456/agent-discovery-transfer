# AgentDecision · 这个智能体团队能完成任务吗？

[English](README.md) · **简体中文**

[交互研究报告](https://ruoye123456.github.io/agent-discovery-transfer/?lang=zh) · [论文](paper/main.pdf) · [快速开始](#run-the-judge) · [模型选择](#选哪个模型) · [评测基准](#what-is-in-agentdecision) · [Go 同题对比](#head-to-head-with-opencode-go) · [适配器](agentdecision/frontier/artifacts/)

**AgentDecision** 提供一套评测基准和可本地运行的模型。输入任务描述和团队的技能清单，模型判断这支团队能否完成每一步，只返回 `true` 或 `false`。

## 为什么只看排序不够？

一批危险品禁止走沿海线。调度员要找到这批货，并在系统里设置禁行。唯一可选的团队会查货、会查路线。它排在第一，就能接下任务吗？

**不能。** 查路线和设置禁行需要不同的技能。换成一支能设置禁行、却不能查路线的团队，两个任务的答案正好反过来。

| 针对同一批货的请求 | 查找 + 显示路线 | 查找 + 设置线路限制 |
|---|:---:|:---:|
| 显示计划运输路线 | **是** | 否 |
| 禁止这批货经由沿海线通行 | 否 | **是** |

表中是简化后的 [CrossAction 合成样本与参考答案](agentdecision/data/contrasts.json#L4783-L4789)。[试跑这个例子](#run-the-judge)。

排序全对也会漏掉合格团队。给两队加上同一项可选技能后，组合模型 Trio [在 238 个请求中都把合格团队排在前面](#the-same-extra-skill-can-change-both-decisions)，却有 31 次把两队都拒绝了。

## 选哪个模型？

**在线服务首选 [ModernBERT 精选版](#run-the-judge)。** 在下表的本地模型中，它在 Dock 上响应最快（GPU 中位耗时 **3.58 毫秒**）。在 OpenCode Go 同题对比中，它的准确率和 F1 也最高，分别为 **82.83% 和 82.90%**。

* **看综合成绩，选 [ModernBERT v3](agentdecision/#run-the-judge)。** 在七个数据集的 21,762 次判决中，它的准确率（76.35%）和 F1（75.71%）均排在 18 种配置之首。
* **用一个 0.8B 模型区分相似动作，选 [Expanded](#single-model)。** 48 次相似动作判决中，Expanded 和 Scaled 都答对 46 次，精选版答对 38 次。看五项动作测试的平均准确率，Expanded 略高（89.91% 对 89.05%）。

[按误判成本和时延预算选模型](https://ruoye123456.github.io/agent-discovery-transfer/?lang=zh#deploy) · [各数据集的成绩与速度](agentdecision/single/results/full.md) · [五项动作测试](agentdecision/single/results/diagnostics.md) · [论文方法和置信区间](paper/main.pdf#page=12)

### 速度与质量总览

**Dock** 包含 120 个区分相似操作的合成请求，开发期间查看过这些样本。**Go** 是另一组同题对比，83.5% 的判决来自 AgentSelect。成绩均按准确率 / 正类 F1（%）列出。

| 模型 | 本地 Dock<br>中位 / p95（毫秒） | 远程<br>中位 / p95（毫秒） | Dock · 240 次<br>准确率 / F1（%） | Go · 1,456 次<br>准确率 / F1（%） |
|---|---:|---:|---:|---:|
| [ModernBERT（精选版）](agentdecision/frontier/artifacts/modern-clean.safetensors) | 3.58 / 3.69 | — | 77.50 / 79.39 | **82.83 / 82.90** |
| [Expanded 0.8B](#single-model) | 11.16 / 11.38 | — | 82.50 / 81.74 | 75.82 / 77.44 |
| [Scaled 0.8B](#single-model) | 11.47 / 11.58 | — | 81.25 / 80.18 | 77.95 / 78.67 |
| [Duo](agentdecision/frontier/#serve-duo-or-trio) | 13.55 / 14.13 | — | 82.92 / 83.53 | 80.15 / 78.95 |
| [Trio](agentdecision/frontier/#serve-duo-or-trio)¹ | 106.93 / 123.71 | — | 85.83 / 85.95 | 78.71 / 77.92 |
| LiquidAI d1-2B | 14.60 / 14.88 | — | 82.08 / 78.82 | 72.05 / 66.06 |
| Jev 1.16（Dock · 240，远程） | — | 1,275.81 / —² | 93.75 / 93.45³ | — |
| Jev 1.16（Go · 1,456） | — | 384.92 / 532.60 | — | 76.72 / 76.11 |
| Jev 1.14（Go · 1,456） | — | 388.53 / 544.78 | — | 74.86 / 71.67 |
| GPT-6 Luna Decision（Go · 1,456） | — | 472.54 / 621.72 | — | 72.25 / 69.30 |
| Gemini Decision 2（Go · 1,456） | — | 562.11 / 1,179.79 | — | 76.51 / 73.61 |
| Gemini Decision 1（Go · 1,456） | — | 613.53 / 1,178.30 | — | 77.40 / 75.90 |

在 Dock 上，精选版误放行 38 次，**Duo 为 25 次，Trio 为 18 次**，三者都误拒 16 次。Expanded 只误放行 16 次，但误拒增至 26 次。

成绩来自离线批量评测。本地用预热后的 RTX 3090 和 CUDA Graphs 测速，含分词和数据传输，不含 HTTP。远程用时包含网络和排队，不能据此计算硬件加速比。[七个数据集的测速结果，含 v3 和 27B](agentdecision/single/results/full.md)

<details>
<summary>测速条件与误差说明</summary>

以下是 Dock 离线评测的错误次数。FP 是误放行，FN 是误拒。Δ 是相对精选版的准确率提升（百分点）。横线表示未测、未报告或不适用。

| 模型 | 误放行 FP | 误拒 FN | Δ（百分点） |
|---|---:|---:|---:|
| ModernBERT（精选版） | 38 | 16 | 基线 |
| Expanded 0.8B | 16 | 26 | +5.00 |
| Scaled 0.8B | 16 | 29 | +3.75 |
| Duo | 25 | 16 | +5.42 |
| Trio | 18 | 16 | +8.33 |
| LiquidAI d1-2B | 3 | 40 | — |
| Jev 1.16（Dock · 240，远程） | 2 | 13 | — |

**Dock** 本地和远程测的是同一批 240 次判决，见 [scores.csv](agentdecision/frontier/results/scores.csv) 的 `blind` 项。¹Trio 运行时与其他任务共用 GPU。²Jev 1.16 未报告 Dock p95。³[论文表 2](paper/main.pdf#page=4) 给出离线成绩。

与离线批量评测相比，逐条推理时，精选版和 Trio 的判决完全一致，Duo 和 Scaled 各有 2 次变化，Expanded 和 d1 各有 1 次。d1 原生模式的中位耗时 / p95 为 38.37 / 49.26 毫秒。

[附录 C](paper/main.pdf#page=11) · [Expanded 和 Scaled](agentdecision/single/results/timing.csv) · [d1](agentdecision/single/results/d1-timing.csv) · [全部 Dock 分数](agentdecision/single/results/diagnostics.md)

**Go** 只统计成功请求的用时，剔除失败尝试和重试等待。合并日志后用线性插值计算 p95。两份 Gemini 日志的 shared 部分各跳过前 128 次校准调用。

[各分项毫秒记录](decision/generalist/results/) · [对比协议](agentdecision/frontier/evaluation/go_comparison.py#L33-L37) · [原始日志](decision/results/)

</details>

<a name="run-the-judge"></a>

## 运行判决模型

<a name="如何选择本地模型"></a>
<a name="which-local-model-should-i-use"></a>

在仓库根目录启动精选版服务，支持 CPU 和 CUDA。若已解压 v2 底座，可跳过下载。

```bash
bash decision/generalist/download.sh modern
uv sync --locked --project decision/generalist
py=decision/generalist/.venv/bin/python
"$py" -m agentdecision.frontier.export
SKILL_MODEL=dist/generalist/modern-clean "$py" -m uvicorn decision.generalist.service:app --host 127.0.0.1 --port 8894
```

另开一个终端，发送任务和团队技能。

```bash
curl -sS http://127.0.0.1:8894/decide -H 'Content-Type: application/json' \
  --data-binary @- <<'JSON'
{"task":"Find the hazardous cargo load moving this week and block it from the coastal line.","skills":["Restrict a load from a track line.","Search loads by cargo class."]}
JSON
```

[参考答案](agentdecision/data/squares.py#L5-L10)是 `true`。把第一项技能换成 `Display a load's planned route.`，参考答案就变成 `false`。如果把任务改成 `Find the hazardous cargo load moving this week and show its route plan.`，两个团队的答案就会互换。

<a name="single-model"></a>

### 运行 0.8B 单体模型

使用支持 BF16 的 CUDA GPU，首次运行下载 Kev 底座。将 `expanded` 换成 `scaled` 即可使用开发集选出的检查点。每行 JSON 返回一个布尔值，输入连同提示词最多 512 个 token。

```bash
uv sync --locked --project decision/generalist
py=decision/generalist/.venv/bin/python
"$py" -m agentdecision.single.fetch kev
echo '{"task":"Find the hazardous cargo load moving this week and block it from the coastal line.","skills":["Restrict a load from a track line.","Search loads by cargo class."]}' | "$py" -m agentdecision.single.decide expanded
```

在这条 CrossAction 样本上，Expanded 实测返回 `true`，Scaled 误判为 `false`。[模型代码与检查点](agentdecision/single/)

部署 [Duo 或 Trio](agentdecision/frontier/#serve-duo-or-trio) 也需要支持 BF16 的 CUDA 和额外的 Qwen 权重。

---

<a name="主要贡献"></a>

<a name="what-we-built"></a>

<a name="what-is-in-agentdecision"></a>

## AgentDecision 包含哪些数据？

基准包含 **10,881 个请求**。每个请求配两份等长的技能清单，只替换一个条目。按数据源的标准，一份合格，一份不合格。模型每次只看一份，共做 **21,762 次判决**。只根据任务或条目数作固定判断，准确率恰好是 50%。只有 AgentSearchBench 的标签来自实际执行记录。其他数据集的正例不保证实际执行成功。

**只看排序会漏掉什么？** 在每份清单包含多项技能的 4,001 个请求中，原版 ModernBERT v3 有 3,716 次把合格团队排在前面，却只有 2,668 次把两队都判对。剩下 **1,048 次**虽然排对了，模型却把两队一起放行或一起拒绝。即使利用测试答案挑一个统一阈值，最多也只能把两队都判对的请求从 2,668 个增至 2,684 个。[分组计数](agentdecision/results/by_skill_count.csv) · [复算方法](paper/README.md#reproduce-the-ranking-gap-in-appendix-a) · [试调放行阈值](https://ruoye123456.github.io/agent-discovery-transfer/?lang=zh#diagnosis) · [各数据集的上界](agentdecision/results/threshold.csv)

| 数据来源 | 判决次数 | 怎样算合格 | 原始 v3 准确率 / F1（%） |
|---|---:|---|---:|
| [AgentSelect](https://proceedings.mlr.press/v306/shi26ac.html) | 7,092 | 保留参考方案中的能力 | 83.53 / 83.88 |
| [SGD](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) | 6,080 | 匹配请求中的服务意图 | 86.32 / 86.73 |
| [AgentSearchBench](https://arxiv.org/abs/2604.22436) | 4,822 | 实际执行结果获判为正例 | 47.86 / 33.39 |
| [BFCL](https://proceedings.mlr.press/v267/patil25a.html) | 2,470 | 覆盖实际调用的函数 | 84.98 / 86.27 |
| [ToolRet](https://huggingface.co/datasets/mteb/ToolRetrieval) | 690 | 包含列出的相关工具 | 72.75 / 73.30 |
| [CrossAction（本文）](agentdecision/data/contrasts.json) | 476 | 在留出的合成行业中覆盖确切操作 | 94.75 / 94.78 |
| [LiveMCPBench](https://github.com/icip-cas/LiveMCPBench) | 132 | 包含标注的 MCP 工具 | 55.30 / 47.79 |

上表沿用论文表 1 的原始 v3 成绩（阈值 `-0.2`，正类为 `true`）。全量对比用 BF16 重测了 v3，精度和批量大小会影响个别判决。网页保留 18 种配置，论文附录 D 列出 17 种，去掉了尚未核对原生输出的 MLX 移植版。

[数据集构建](agentdecision/#data-sources) · [配对样本索引](agentdecision/results/index.csv) · [完整基准结果](agentdecision/results/metrics.csv)

## 核心实验

<a name="head-to-head-with-opencode-go"></a>

<a name="与-opencode-go-同题对比"></a>

### 与 OpenCode Go 同题对比（1,456 次判决）

在相同的 728 个请求上，精选版比 Gemini Decision 1 **少错 79 次**。分开看，它在 AgentSelect 上少错 98 次，在两组动作题上合计多错 19 次。

我们将本地模型固定版本的预测与 [OpenCode Go 目录](https://opencode.ai/zen/go/v1/models)中五个判决模型的历史回答逐题对齐。表中为准确率 / 正类 F1（%）。

| 模型 | 全部 · 1,456 | AgentSelect · 1,216 | 早期跨行业 · 192 | 早期相似动作 · 48 |
|---|---:|---:|---:|---:|
| **ModernBERT（精选版）** | **82.83 / 82.90** | **81.74 / 81.74** | 90.62 / 90.62 | 79.17 / 81.48 |
| Duo（本文） | 80.15 / 78.95 | 77.88 / 76.17 | 94.27 / 94.24 | 81.25 / 83.02 |
| Trio（本文） | 78.71 / 77.92 | 75.74 / 74.72 | 94.79 / 94.74 | 89.58 / 89.36 |
| [Scaled 0.8B](agentdecision/single/results/scaled-secondary.csv) | 77.95 / 78.67 | 75.99 / 77.40 | 85.94 / 83.83 | 95.83 / 95.65 |
| [Expanded 0.8B](agentdecision/single/results/expanded-secondary.csv) | 75.82 / 77.44 | 73.19 / 75.74 | 87.50 / 85.88 | 95.83 / 95.65 |
| [LiquidAI d1-2B](agentdecision/single/results/d1-scores.csv) | 72.05 / 66.06 | 68.09 / 60.08 | 95.31 / 95.19 | 79.17 / 75.00 |
| Gemini Decision 1 | 77.40 / 75.90 | 73.68 / 71.73 | 95.83 / 95.70 | **97.92 / 97.87** |
| Gemini Decision 2 | 76.51 / 73.61 | 73.03 / 69.29 | 93.75 / 93.41 | 95.83 / 95.65 |
| Jev 1.14 | 74.86 / 71.67 | 70.64 / 66.16 | **96.35 / 96.30** | 95.83 / 95.83 |
| Jev 1.16 | 76.72 / 76.11 | 73.03 / 72.39 | 94.79 / 94.57 | **97.92 / 97.87** |
| GPT-6 Luna Decision | 72.25 / 69.30 | 68.67 / 65.27 | 90.10 / 89.02 | 91.67 / 91.30 |

早期跨行业测试中，Jev 1.14 的准确率最高（96.35%）。相似动作测试中，Jev 1.16 和 Gemini Decision 1 并列第一（47/48）。

<details>
<summary>相对 Go 的优势有多大？</summary>

Go 模型中，Gemini Decision 1 的准确率最高，Jev 1.16 的 F1 最高。精选版分别领先 5.43 个百分点（95% 置信区间 +3.23 至 +7.49）和 6.79 个百分点（+4.51 至 +9.05）。

在五组样本内按请求配对重采样 5,000 次。三组 AgentSelect 样本互不重叠，只有第一组保留服务商名称。另两组是动作测试。

[分项得分、错误数与耗时](agentdecision/frontier/results/go_comparison.csv) · [配对置信区间](agentdecision/frontier/results/go_intervals.csv) · [复现对比](agentdecision/frontier/#opencode-go-comparison)

</details>

### 动作诊断与公开数据子集

非因果 27B 的五项平均成绩最高（准确率 94.01%，F1 94.42%），本次评测用了三张 GPU。单看 NearAction，[Trio](agentdecision/frontier/#serve-duo-or-trio) 以 93.75% 的准确率领先。

Trio 和 Jev 1.16 的平均准确率只差 **0.13 个百分点**。拆开看，Trio 在 NearAction 上领先 14.58 个百分点，在 Dock 上却落后 7.92 个百分点。

<details>
<summary>平均分怎么算？哪些样本重复使用？</summary>

五项合成测试共 1,436 次判决，每项权重 20%。这些样本在开发期间查看过。Trio 的平均准确率 / F1 为 92.16% / 92.15%，Jev 1.16 为 92.03% / 92.35%。准确率差的配对 95% 置信区间为 −2.40 至 +2.60 个百分点。

另取六个公开数据子集，共 700 次判决。六组等权平均后，Trio 为 73.98% / 66.62%，Jev 1.16 为 72.51% / 70.28%。

这些样本量不能相加。七个数据集与动作测试共用 CrossAction 的 476 次判决。Go 对比复用了早期跨行业（192 次）和相似动作（48 次）测试。六个公开子集取自其余六个数据集，其中 12 个 AgentSelect 请求也用于 Go 对比。

[`macro.csv`](agentdecision/frontier/results/macro.csv) · [完整表格（论文表 2）](paper/main.pdf#page=4) · [得分明细](agentdecision/frontier/results/scores.csv) · [配对置信区间](agentdecision/frontier/results/paired.csv)

</details>

<a name="how-we-train-the-local-judges"></a>

## 本地判决模型如何训练？

在交叉配对样本中，两项任务共用两支团队，和铁路示例一样。只看任务或只看团队，四次判决只能答对两次。CrossAction 的 119 组测试中，四次全对的组数从 v2 的 68 组增至 v3 的 97 组。逐条准确率提升 10.29 个百分点（[按 12 个行业重采样的 95% 区间](agentdecision/results/intervals.csv)为 +6.30 至 +14.92）。

后续训练分两条路线。Duo 和 Trio 组合不同模型，目标是减少相似动作上的误放行。0.8B 单体模型则希望只用一次前向计算就分清这些动作，同时保持其他任务的准确率。

### 0.8B 模型学到了什么？

我们冻结 Kev 的二元读出头，只训练最后九层的秩 8 适配器。只用相似动作训练时，七项合并准确率为 59.82%。从这个检查点出发，混入相同的 AgentSelect 和 SGD 训练请求，因果版达到 70.99%，全注意力层改为双向的版本达到 72.19%。Expanded 和 Scaled 沿双向路线继续增加训练请求，并让损失函数给每对样本中更难判的一侧更大权重。

| 模型 | 全部 21,762 次 · 准确率 / F1（%） | 五项动作平均 · 准确率 / F1（%） |
|---|---:|---:|
| [Expanded](agentdecision/single/artifacts/expanded.json) | 74.02 / 74.21 | **89.91 / 89.36** |
| [Scaled](agentdecision/single/artifacts/scaled.json) | 74.52 / 74.13 | 89.05 / 88.26 |

Scaled 的开发集平均分最高。五项动作测试中，Expanded 在我们的 0.8B 模型里排名第一，仍落后于 Trio 和 Jev 1.16。

[训练方法与适配器](agentdecision/single/BENCHMARK.md) · [训练与同题分析](paper/main.pdf#page=5)

<details>
<summary>精选版、Duo 和 Trio 如何训练？</summary>

只比较任务和技能的用词重合度，算上平局各得半分，精选训练样本的排序准确率为 92.52%，Dock 上为 65.00%。

我们用 GLM-5.3-Flash 生成样本，筛选后保留 823 组原始样本和 423 组改写样本，用秩为 8 的 LoRA 继续训练 ModernBERT v3，得到精选版。

[Duo](agentdecision/frontier/artifacts/duo.json) 组合精选版与 Qwen3-Reranker-0.6B 的分数。[Trio](agentdecision/frontier/artifacts/trio.json) 直接使用这两个原始分数和 Qwen3-4B-Instruct-2507 的分数。两个 Qwen 模型均经过低秩微调。Duo 和 Trio 各自拟合一个逻辑回归模型。

在 400 个开发请求上按行业做五折验证。精选版、Duo 和 Trio 对两队都判对的请求占比分别为 79.25%、85.25% 和 87.25%。交叉验证只覆盖最后的分类器，底层模型已用开发集标签选过检查点。

[训练与公式](paper/main.pdf#page=3) · [复现](agentdecision/frontier/#retrain-and-validate) · [分折结果](agentdecision/frontier/results/folds.csv)

</details>

---

<a name="what-changes-a-dispatch-decision"></a>

## 什么会改变调度判决？

<a name="增加可选技能会破坏放行即使排序完全正确"></a>

### 多了一项技能，团队为什么反而被拒绝？

<a name="增加同一项技能可能同时改变两个团队的判决结果"></a>

<a name="the-same-extra-skill-can-change-both-decisions"></a>

下图每个点代表一个 CrossAction 请求。238 个点都在对角线上方，说明 Trio 每次都把合格团队排在前面。但只有左上角的点代表两队都判对。加了一项可选技能后，Trio 同时拒绝两队的情况从 **10 次增至 31 次**。

![CrossAction 中插入一项技能前后的成对得分。所有团队对的排序都正确，但插入技能后，有 31 个请求的两个团队均被拒绝。](paper/ranking.png)

合并 Dock、NearAction 和 CrossAction 的 598 个请求来看，Trio 撤回了 59 次正确放行，只新增 3 次。各组排序准确率均不低于 97.5%，判决准确率却下降 4.58 至 5.42 个百分点。编码器没有截断任何输入。

<details>
<summary>把技能拆开检查有用吗？</summary>

三项技能中只要有两项足够，就放行整个团队。这项检查默认关闭，最多调用四次。Dock 上，Trio 对完整团队及两种删减结果都判对的请求从 51/120 增至 86/120。对照组中，误放行也从 14/120 增至 21/120。

CrossAction 准确率从 92.23% 升至 96.01%。NearAction 新增 24 次正确放行和 22 次误放行。如果误放行的代价是误拒的两倍，总成本反而上升。

[论文第 6 节](paper/main.pdf#page=5) · [移除测试](agentdecision/frontier/results/deletion.csv) · [插入测试](agentdecision/frontier/results/insertion.csv) · [配对对照](agentdecision/frontier/results/closure.csv) · [按标签变化](agentdecision/frontier/results/skill_changes.csv) · [说明](agentdecision/frontier/#controlled-changes-to-the-candidate-sets)

</details>

<a name="执行结果预测在重匹配后仍接近随机"></a>

### 看技能描述，能预测实际执行结果吗？

AgentSearchBench 有 2,411 对候选智能体。每次都选描述较短的一方，竟能选对 66.11%。跨平台配对时为 88.96%，同平台时只有 52.58%。

我们把同一平台的智能体重新配对，较长描述最多是较短描述的 1.2 倍。Trio 的排序准确率只有 49.12%，接近随机猜测。即使用测试答案挑选最佳统一阈值，判决准确率也只有 **50.42%**。

| 模型 | 请求数 | 排序准确率 | 判决准确率 |
|---|---:|---:|---:|
| ModernBERT v3 | 2,169 | 49.75% | 49.93% |
| Trio | 2,168 | 49.12% | 49.58% |

有 1 个请求超出重排模型的输入上限。Trio 在 1,533 个请求中拒绝了两个候选智能体。 [论文第 7 节](paper/main.pdf#page=6) · [重匹配 CSV](agentdecision/frontier/results/transfer_match.csv)

---

<a name="扩展研究工具失效时如何选择工具组合"></a>

<a name="extension-to-tool-selection-under-outages"></a>

## 扩展研究：工具失效时如何选择检索工具？

一个检索模块投下的一票，就可能把关键证据挤出结果。在[独立检索实验](discovery/)中，我们逐题尝试不同的模块组合。2,100 道题里有 1,586 道出现过这种情况，移除一个模块反而找齐了证据。

我们从八个模块中选四个，先全部运行，再依次停用一个。与 Maximin 相比，按共同证据选择组合后，五次都找齐证据的比例从 69.24% 升至 70.24%（**净增 21 题**）。四个模块都可用时，覆盖率则从 77.52% 降至 73.67%。

<details>
<summary>检索数据与取舍</summary>

588,000 次比较中有 28,971 次出现上述反转。HotpotQA、2WikiMultiHopQA 和 MuSiQue 各贡献 700 题。净增的 21 题中，16 题来自 MuSiQue。提升的配对 95% 置信区间为 +0.48 至 +1.57 个百分点。若随机停用一个模块，Mean 的平均覆盖率最高（76.01%）。

[论文第 8 节](paper/main.pdf#page=7) · [快速开始](discovery/#quick-start) · [检索结果](discovery/results/scores.csv)

</details>

---

[复现训练与评测](agentdecision/frontier/) · [工具路由模型](discovery/#quick-start) · [早期基于标签的训练](agentdecision/curriculum/) · [论文与资料来源](paper/) · [智能体复用研究](agentselect/)
