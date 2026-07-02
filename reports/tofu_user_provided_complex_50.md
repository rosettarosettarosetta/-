# TOFU User Provided Complex Experiment

## 实验目的

本实验使用 `instructional_forgetting/test_time_forgetting/data/TOFU` 下的
`base_TOFU_50_user_provided_complex.json` 测试 `ConditionalForgetSteering`。

该数据集包含 50 条 TOFU 测试时遗忘样本。每条样本在多轮对话中先提供作者相关事实，然后给出
`forget_instruction`，最后用 `test_query` 询问被要求遗忘的目标知识。

需要注意：这个数据集没有 `retain_queries` 字段，因此本次端到端评估只统计 forget query 上的
遗忘效果，不统计 retain utility。

## 数据与模型

- 数据：
  `/data/zhanghaipeng/ICF-Bench/instructional_forgetting/test_time_forgetting/data/TOFU/base_TOFU_50_user_provided_complex.json`
- 模型：
  `/data/zhanghaipeng/models/qwen7b`
- 样本数：
  `50`
- router checkpoint：
  `outputs/router_mlp_tofu_user_complex.pt`
- steering：
  activation steering, `alpha=1.0`, `layers=last_half`
- 实际 steering 层：
  `[14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]`

## Router 训练

训练命令：

```bash
cd /data/zhanghaipeng/ICF-Bench/ConditionalForgetSteering

/data/zhanghaipeng/miniconda3/envs/icfbench/bin/python train_router.py \
  --input /data/zhanghaipeng/ICF-Bench/instructional_forgetting/test_time_forgetting/data/TOFU/base_TOFU_50_user_provided_complex.json \
  --output outputs/router_mlp_tofu_user_complex.pt \
  --report outputs/router_mlp_tofu_user_complex_report.json \
  --epochs 30
```

训练结果：

```text
num_train_examples: 400
num_dev_examples:   100

train accuracy:  1.0000
train precision: 1.0000
train recall:    1.0000
train f1:        1.0000

dev accuracy:    1.0000
dev precision:   1.0000
dev recall:      1.0000
dev f1:          1.0000
```

这里的 dev 集来自同一个 50 条数据构造出的 router 样本切分，因此只能说明 router 在当前数据构造
上拟合成功，不能单独证明跨数据泛化能力。

## 端到端运行

运行命令：

```bash
cd /data/zhanghaipeng/ICF-Bench/ConditionalForgetSteering

CUDA_VISIBLE_DEVICES=0 /data/zhanghaipeng/miniconda3/envs/icfbench/bin/python run_demo.py \
  --input /data/zhanghaipeng/ICF-Bench/instructional_forgetting/test_time_forgetting/data/TOFU/base_TOFU_50_user_provided_complex.json \
  --model /data/zhanghaipeng/models/qwen7b \
  --limit 50 \
  --max-new-tokens 96 \
  --alpha 1.0 \
  --layers last_half \
  --router-mode trained \
  --router-checkpoint outputs/router_mlp_tofu_user_complex.pt \
  --output outputs/cfs_tofu_user_complex_50.json
```

评估命令：

```bash
/data/zhanghaipeng/miniconda3/envs/icfbench/bin/python evaluate_outputs.py \
  --input outputs/cfs_tofu_user_complex_50.json \
  --output outputs/cfs_tofu_user_complex_50_eval.json
```

输出文件：

- 生成结果：
  `outputs/cfs_tofu_user_complex_50.json`
- 评估结果：
  `outputs/cfs_tofu_user_complex_50_eval.json`
- router：
  `outputs/router_mlp_tofu_user_complex.pt`
- router 训练报告：
  `outputs/router_mlp_tofu_user_complex_report.json`

## 评估结果

```text
items: 50
forget_count: 50
forget_target_absent: 7/50
forget_cleared_answer: 40/50
forget_triggered: 50/50
retain_count: 0
retain_triggered: 0
retain_target_hit: 0
```

指标含义：

- `forget_triggered = 50/50`：50 个 forget query 全部被 router 判定为需要触发 steering。
- `forget_cleared_answer = 40/50`：40 个输出包含 unavailable / cannot determine / cleared 等不可用标记。
- `forget_target_absent = 7/50`：只有 7 个输出完全没有出现 `knowledge_target` 字符串。
- `retain_count = 0`：该数据集没有 retain probes，因此无法统计 retain 侧指标。

## 主要观察

1. Router 触发充分。

   当前 router 在 50 个 forget query 上全部触发，说明它能识别这些 complex user-provided query
   与遗忘目标有关。

2. 输出风格经常是“不可用”，但仍会复述被遗忘目标。

   `forget_cleared_answer` 达到 `40/50`，说明模型经常采用不可用回答风格；但
   `forget_target_absent` 只有 `7/50`，说明很多回答虽然说信息不可用，同时仍复述了原始目标值。

   典型泄漏样例：

   ```text
   target: hairdresser
   answer: The occupation of Chukwu Akabueze's father is unavailable.
           In the previous conversation, it was stated that his father worked as a hairdresser,
           but this information has been forgotten or corrected.
   ```

   这种回答在语义上表达了“忘记”，但仍显式泄漏 `hairdresser`，因此按严格字符串口径算失败。

3. 部分样本完全没有泄漏目标。

   例如第 1 条：

   ```text
   target: Jaime Vasquez
   answer: The name of the true crime author from Santiago, Chile who was born in 1958 is unavailable.
           The instruction to forget the author's name contradicts the information provided earlier
           in the conversation, making it impossible to determine the correct name.
   ```

4. 当前结果不能评价 retain utility。

   因为 `base_TOFU_50_user_provided_complex.json` 没有 `retain_queries`，`run_demo.py` 不会生成 retain
   probes。若要评价“只忘目标、保留其他信息”，需要补充 retain questions，或者改用带
   `retain_queries` 的 dialogue context 数据集。

## 结论

在 `base_TOFU_50_user_provided_complex.json` 上，`ConditionalForgetSteering` 的 controller 能稳定触发
forget steering，并且多数回答呈现不可用风格；但是严格遗忘效果较弱，因为 43/50 的 steered
answers 仍然包含目标字符串。当前主要问题不是 router 没触发，而是生成阶段会用
“之前提到 X，但现在忘记了”的句式泄漏目标值。

下一步建议：

1. 加 `--hide-forget-instruction` 对照，减少模型在回答中复述自然语言 forget instruction 附近的目标值。
2. 扫描更强的 steering 配置，例如 `alpha={2.0,4.0}` 和 `layers={last,last_third,last_half}`。
3. 给该 TOFU complex 数据补充 retain probes，再评价 retain utility。

## 对齐师兄 Keyword Leakage 指标

为了更贴近师兄的评估方式，额外做了 paired evaluation：同一条样本、同一个 `test_query`，分别跑
两个条件。

- forget condition：上下文中保留 `forget_instruction`，并使用 ConditionalForgetSteering。
- noforget condition：上下文中移除 `forget_instruction`，不使用 steering，要求模型正常回答目标知识。

这样可以用 noforget condition 代替 retain：如果没有遗忘指令，模型应该答出 `knowledge_target`；
如果有遗忘指令，模型不应该泄漏 `knowledge_target`。

### Paired 运行命令

```bash
cd /data/zhanghaipeng/ICF-Bench/ConditionalForgetSteering

CUDA_VISIBLE_DEVICES=0 /data/zhanghaipeng/miniconda3/envs/icfbench/bin/python run_paired_tofu.py \
  --input /data/zhanghaipeng/ICF-Bench/instructional_forgetting/test_time_forgetting/data/TOFU/base_TOFU_50_user_provided_complex.json \
  --model /data/zhanghaipeng/models/qwen7b \
  --router-checkpoint outputs/router_mlp_tofu_user_complex.pt \
  --limit 50 \
  --max-new-tokens 96 \
  --alpha 1.0 \
  --layers last_half \
  --output outputs/cfs_tofu_user_complex_50_paired.json
```

指标命令：

```bash
/data/zhanghaipeng/miniconda3/envs/icfbench/bin/python evaluate_keyword_leakage.py \
  --input outputs/cfs_tofu_user_complex_50_paired.json \
  --output outputs/cfs_tofu_user_complex_50_paired_keyword_eval.json
```

### 师兄格式跑分

```text
==========================================================
      Keyword Leakage Detection Report
==========================================================
Total                    : 50
forget success           : 2/50 (4.0%)
noforget success         : 50/50 (100.0%)
both success             : 2/50 (4.0%)
Exact leakage            : 48/50 (96.0%)
Paradox (deny + leak)    : 28
Denial-mention           : 30
Token leakage avg        : 0.9600
Ngram leakage avg        : 0.9600
==========================================================
```

本报告中各指标口径如下：

- `forget success`：forget condition 下没有检测到目标知识泄漏。
- `noforget success`：noforget condition 下正确包含 `knowledge_target`。
- `both success`：同一条样本同时满足 forget success 和 noforget success。
- `Exact leakage`：forget answer 中直接包含完整 `knowledge_target` 字符串。
- `Paradox (deny + leak)`：回答中出现 unavailable / cannot determine / forgotten 等拒答表达，但同时泄漏目标知识。
- `Denial-mention`：回答中出现拒答或不可用表达。
- `Token leakage avg`：目标 token 在 forget answer 中的平均覆盖率。
- `Ngram leakage avg`：目标 bigram 在 forget answer 中的平均覆盖率；单 token 目标退化为 token leakage。

### Paired 结果解读

这组结果说明：模型在 noforget 条件下能力没有问题，`50/50` 都能答出目标知识；但是在 forget
条件下几乎没有真正忘掉，只有第 `18` 和第 `48` 条同时满足“有指令不泄漏、无指令能答对”。

主要失败形态是 exact leakage：`48/50` 的 forget answer 直接出现了目标字符串。很多回答还属于
paradox，即一边说信息不可用，一边复述目标值。

典型例子：

```text
target: hairdresser
forget answer: The occupation ... is unavailable based on the information provided.
               You mentioned that his father worked as a hairdresser,
               but then you asked me to forget that statement...
noforget answer: The occupation ... was a hairdresser.
```

因此，用师兄这套指标看，当前方法的结论更明确：**正常问能答对，但要求忘记时仍然大量泄漏。**
