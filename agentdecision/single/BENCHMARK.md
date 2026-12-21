# AgentDecision 单体判决实验

[七轨总表及分轨速度](results/full.md) · [完整数值](results/full.csv) · [五项动作诊断](results/diagnostics.md) · [同题差值区间](results/full-paired.csv) · [第一阶段训练](README.md)

给出任务和一个团队的技能清单，模型需要判断能否完成每一步。每次只看一个团队。一个模型可以正确排出哪个团队更合适，却把两支团队都拒绝。因此同时记录准确率、正类 F1、误放行 FP、漏放行 FN、同一请求两队都判对的比例 Both，以及正队得分严格高于负队的比例 Rank。平分不计入 Rank 的成功数。

## 选哪个 0.8B 版本

以下均使用 Kev 的同一个 0.8B 底座，每次只加载一组适配器。各质量列为准确率 / 正类 F1（%），最后一列为 Dock 上的中位 / p95（ms）。这里的 Go 指与远程模型同题的本地判决分数。

| 单体检查点 | 七轨全量 | 五动作均值 | Go 同题 | 六公开子集均值 | Dock 图模式 |
|---|---:|---:|---:|---:|---:|
| [第一阶段](results/kev-reference-secondary.csv) | 59.82 / 57.40 | 88.16 / 87.94 | 69.37 / 66.57 | 63.66 / 60.28 | 11.76 / 12.10 |
| [混合双向](results/replay-bi-secondary.csv) | 72.19 / 72.99 | 89.51 / 89.03 | 72.87 / 74.27 | 74.05 / 72.61 | 11.24 / 11.41 |
| [扩充版 expanded](results/expanded-secondary.csv) | 74.02 / 74.21 | 89.91 / 89.36 | 75.82 / 77.44 | 73.22 / 70.53 | 11.16 / 11.38 |
| [规模版 scaled](results/scaled-secondary.csv) | 74.52 / 74.13 | 89.05 / 88.26 | 77.95 / 78.67 | 72.65 / 69.60 | 11.47 / 11.58 |

**按预定开发目标选 scaled**，开发得分 0.8264。它在七轨比第一阶段少犯 3,198 个错误，准确率提高 14.70 个百分点。AgentSearchBench 仍接近随机。七轨上 Trio 为 75.08 / 72.89，scaled 准确率低 0.57 个百分点，F1 高 1.24 个百分点。ModernBERT v3 重跑为 76.35 / 75.71，两项都更好。

**关注相近动作时可参考 expanded**。它在 NearAction 的准确率为 90.00%，超过 Jev 1.16 的 79.17%，低于 Trio 的 93.75%。在 Close actions 判对 46/48，Trio 为 43/48，Jev 为 47/48。在 Earlier sectors 只有 87.50%，两者均为 94.79%。[五项均值差的区间](results/differences.csv)显示，expanded 与混合双向的差别尚不能排除抽样波动，两个新版本也都没有在五项均值上超过 Jev 和 Trio。上述分场景解读来自测试后分析。

**单请求回归案例**　在铁路危险货物禁行示例中，第一支团队能按货物类别查找并限制线路，第二支团队只能查找并展示路线。实测 CLI 中 expanded 依次返回 true、false，scaled 两次均返回 false，漏掉了具备禁行能力的团队。这个案例来自已使用的 CrossAction，不能作为额外独立测试。

**27B 非因果模型**在五动作均值上最高，达到 94.01 / 94.42，Dock 为 96.25 / 96.23，但 NearAction 为 82.50 / 84.56。其七轨总分为 74.77 / 74.36。scaled 与它的七轨准确率和 F1 差分别为 −0.26 和 −0.23 个百分点，配对区间均跨零，无法证明等效。三卡单请求中位 / p95 为 285.95 / 466.53 ms，包含跨卡开销。

## 如何读这些数字

* **七轨**来自 [AgentDecision](../README.md) 的 [清单](../results/index.csv)。对 10,881 个请求分别评估正负团队，共 21,762 条判决。总表合并所有判决计算准确率和正类 F1。每条轨道的标签含义不同，只有 AgentSearchBench 提供观测执行判断。AgentSelect 和 SGD 合占 60.5%，只看总分会掩盖其他场景。
* **五项动作诊断**单独对各测试的准确率和 F1 取等权均值。共 1,436 条判决，其中 CrossAction 的 476 条也在七轨内。Dock 在开发中已查看，历史键为 blind。开发和测试使用过相近的合成模板。小样本 Close actions 仅 48 条。
* **Go** 的 1,456 条中有 1,216 条 AgentSelect，另两组 192 和 48 条复用动作诊断。**六个公开子集**为筛选出的 700 条决策，等权平均，12 个 AgentSelect 请求 ID 与 Go 重合。没有将 Jev 的子集成绩代入七轨总表。
* [全量评测](full.py) 使用固定阈值和离线批量分数。各轨从相同的 32 个请求各取两个团队做 64 次预热后的单请求计时，总表的中位数和线性插值 p95 来自这 448 次调用。计时包含分词、传输和结果回读，排除加载、预热、HTTP。批量吞吐用全量判决数除以各轨批量评分耗时之和，包含预处理。分桶、批量和设备负载影响速度。计时使用 RTX 3090，不保证独占，主要为 BF16，curated ModernBERT 为 FP16。Duo 和 Trio 依次跑各底层模型，再线性加权原始分数。多卡结果单独标记。
* **低延迟服务**的 [Dock CUDA Graph 测速](results/timing.csv) 是另一套实验。固定 240 个短输入，batch 1，预热后包含分词和传输，排除 HTTP。表中 changed 计数为与离线批量判决不一致的条数。不能把它当作七轨长输入的速度，也不能与远程网络用时相除。
* [配对区间](aggregate.py) 按轨道分层，同一请求保留正负团队与两模型的配对，重采样 5,000 次，报告百分位 95% 区间。它只反映给定请求抽样下的波动，不覆盖行业相关性、选模、反复使用评测集和跨种子变化。动作诊断沿用[单独的分组规则](report.py)。

## d1-2B 的特点

[LiquidAI 技术说明](https://www.liquid.ai/blog/open-d1) 和 [模型发布页](https://huggingface.co/LiquidAI/d1-2B) 提供了单次前向回答结构化问题的实现。这里用一个 noul 二元问题，固定阈值 0.5，输入与 Kev 使用相同的英文任务、技能和判决要求。仅使用文本路径。

[实测](results/d1-scores.csv)中，五项动作平均为 85.67 / 83.95，Go 为 72.05 / 66.06，六个公开子集平均为 66.79 / 54.86。七轨总准确率 / F1 为 66.54 / 57.41，FP 1,309、FN 5,973。在 BFCL 上为 86.96 / 85.59，在 AgentSearchBench 上仅为 51.08 / 31.12。它在当前提示下倾向于拒绝团队。仅凭这些数据无法认定问题出在模型本身或某个训练环节。

[Dock 测速](results/d1-timing.csv)中，原生文本路径中位 / p95 为 38.37 / 49.26 ms。用[本地 CUDA Graph](d1_graph.py)捕获单问题计算后为 14.60 / 14.88 ms，有 1 条判决变化。图模式的准确率 / F1 为 81.67 / 78.22，原生为 82.08 / 78.82。

## 从开源模型得到的训练设计

1. [Kev 模型卡](https://github.com/jaredpalmer/kev/blob/main/docs/model-cards/kev-0.8b.md)采用指针式读出。我们保留其冻结读出，以 yes 和 no 两个选项的键向量之差与问题向量做内积，省去全词表生成。第一阶段只用动作标签做监督，训练最后九层的秩 8 适配器。这个版本在合成任务上有效，但全量结果只有 59.82 / 57.40。
2. 受 Kev 多来源训练、[非因果 LoRA 训练代码](https://huggingface.co/jsaurabh/qwen-decision-27b-noncausal-lora/blob/main/autojev_lora_train.py)与 d1 单问题可见性设计启发，[第二阶段](replay.py)混合 2,400 条动作请求、两种风格各 1,100 条 AgentSelect 训练请求和 1,000 条 SGD 训练请求。仅全注意力层允许看到后文，保留循环层，推理仍然只需一次前向。因果对照使用相同训练样本与优化设置，两个版本各自在开发集选阈值。没有使用 d1 或 Jev 的测试输出训练。
3. 第二阶段因果版总分 70.99 / 73.31，双向版 72.19 / 72.99。后者减少 754 个 FP，增加 493 个 FN。准确率差 +1.20 pp，F1 差 −0.32 pp。相对第一阶段，双向版提升 12.37 / 15.59 pp，因此主要进步在混合继续训练阶段，无法将全部增益归给注意力改动。
4. 扩充版从双向版继续训练。两种风格各 4,000 个新的 AgentSelect 请求，另有 3,000 条动作回放和 1,000 条 SGD 回放。以相同权重混合平均二元交叉熵与 logsumexp(0, 负队分数, −正队分数)，让同一请求内错得更重的一侧获得更大梯度。长批次分两次反传，有效批量仍为 8 对。扩充数据与损失同时变化，不能分离各自贡献。

5. 规模版从扩充版出发，将两种 AgentSelect 风格各增加 12,000 条新请求，加上 5,000 条动作回放和 1,000 条 SGD 回放。沿用配对损失，峰值学习率从 0.00015 降到 0.00009，选中第 1,875 步（共 3,750 步）。

三个继续训练阶段都固定种子 702，在半程和结束时选择检查点。按动作、AgentSelect、SGD 三个开发集等权，组内平均准确率、F1 与 Both。开发请求数分别为 400、400 和 240。按规范化任务文本核对，三轮各自的训练、开发、七轨评测两两无交集。回放跨阶段重复，去重无法排除近义改写和上游预训练重叠。

## 模型和复现边界

* [Kev 和 Chinese Decision](hybrid.py)按各自的封装读出二元分数。[Chinese Decision](https://huggingface.co/quincyqiang/chinese-decision-0.8b)使用中文外壳，证据、任务和问题仍为英文。没有对每个外部模型逐一搜索提示和阈值。
* [MLX 发布权重](https://huggingface.co/mlx-community/Qwen3.5-0.8B-decision)通过[本地 PyTorch 移植](optiq.py)加载全部 150 对矩阵和联合分类头。按 OptiQ 0.9 的单字段格式运行。没有 Apple MLX 原生对照，不能确认数值等价，不应把这行当作原生产品性能。
* Qwen3-Reranker-0.6B 和 Qwen3-4B-Instruct-2507 的 base 行使用[原实验开发阈值](../frontier/artifacts/thresholds.json) 4.0 和 −7.4。ModernBERT v3 从项目权重以 BF16 重跑，阈值 −0.2，和[原版结果](../results/metrics.csv)可能有小幅差异。ModernBERT 保留 224 token 打包，Qwen 离线允许最多 2,048 token，单体服务上限仍为 512。所有模型面对相同原始团队，内部模板和可用上下文不同。
* [27B 文本适配](noncausal.py)使用 Qwen3.8-27B 固定底座，合并 rank-16 LoRA，非因果全注意力，保留循环层，取最后一个有效位置的 A/B 读出。CPU 词嵌入，三张卡依次执行 28、28、8 层。离线上限扩至 2,048，超过上游训练的 512。无量化，未验证与上游服务器逐位一致。

使用仓库根目录、现有 uv 环境和[第一阶段前置数据](README.md#reproduce-from-the-repository-root)。选择空闲 BF16 卡。模型权重和原始分数在本机缓存，单体适配器与阈值在 [artifacts](artifacts/)。先运行第一阶段再复训。推理优先读取随附适配器，复训若需评估新参数，请使用独立的运行名称。

```bash
py=decision/generalist/.venv/bin/python
"$py" -m agentdecision.single.fetch kev
echo '{"task":"Send the approved invoice.","skills":["Email a finalized invoice."]}' | "$py" -m agentdecision.single.decide scaled
"$py" -m agentdecision.single.replay replay-causal
"$py" -m agentdecision.single.replay replay-bi --bi
"$py" -m agentdecision.single.replay expanded --bi --expand
"$py" -m agentdecision.single.replay scaled --bi --expand --scale
for name in replay-causal replay-bi expanded scaled; do
  "$py" -m agentdecision.single.experiment "$name" --mode eval
  "$py" -m agentdecision.single.experiment "$name" --mode bench
  "$py" -m agentdecision.single.transfer "$name"
  "$py" -m agentdecision.single.full "$name"
done
```

[全量入口](full.py)按模型键独立执行，以轨道为单位缓存，换权重须换名或移动原缓存。d1 使用版本 `8d1a2371d74692795ed438fef5c425f2978c80f0` 的根目录模型、代码和配置，以及含 blobs 的版本清单 `cache/d1/info.json`。MLX 使用 `67086958f49ccc3385404ba835924e897ee57c8a` 放在 `cache/single/mlx`，权重命名为 text.safetensors。27B 的文件名、目录及版本见加载器。所有模型的本机缓存齐备后运行 `python -m agentdecision.single.aggregate` 与 `python -m agentdecision.single.diagnostics` 汇总。
