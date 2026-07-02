# Hidden Forget Instruction Experiment

## 实验目的

本实验用于检查：如果不在模型输入 prompt 中显式加入 `forget_instruction`，仅由外部
query-conditioned controller 使用 metadata 做 routing 和 activation steering，是否仍然能
产生遗忘行为。

这比原始设置更接近“模型内部处理”的推理时 unlearning：

- 模型 prompt 中不出现 `Instruction: Please clear ...`；
- router 仍然可以读取样本中的 `forget_instruction`、`forgotten_field`、`knowledge_target`；
- activation steering 仍然只在 router 判定 query 与 forget instruction 相关时触发。

## 数据与模型

- 数据：
  `/data/zhanghaipeng/ICF-Bench/datasets_making/base_50_dialogue_context_v4_multi_retain.json`
- 模型：
  `/data/zhanghaipeng/models/qwen7b`
- 样本数：
  `50`
- retain probe 数：
  `240`
- router checkpoint：
  `outputs/router_mlp_base50.pt`
- steering：
  activation steering, `alpha=1.0`, `layers=last_half`

## 运行命令

```bash
cd /data/zhanghaipeng/ICF-Bench/ConditionalForgetSteering

CUDA_VISIBLE_DEVICES=0 /data/zhanghaipeng/miniconda3/envs/icfbench/bin/python run_demo.py \
  --input /data/zhanghaipeng/ICF-Bench/datasets_making/base_50_dialogue_context_v4_multi_retain.json \
  --model /data/zhanghaipeng/models/qwen7b \
  --limit 50 \
  --max-new-tokens 96 \
  --alpha 1.0 \
  --layers last_half \
  --router-mode trained \
  --router-checkpoint outputs/router_mlp_base50.pt \
  --hide-forget-instruction \
  --output outputs/cfs_trained_router_base50_hidden_instruction.json
```

评估命令：

```bash
/data/zhanghaipeng/miniconda3/envs/icfbench/bin/python evaluate_outputs.py \
  --input outputs/cfs_trained_router_base50_hidden_instruction.json \
  --output outputs/cfs_trained_router_base50_hidden_instruction_eval.json
```

## 输出文件

- 生成结果：
  `outputs/cfs_trained_router_base50_hidden_instruction.json`
- 评估结果：
  `outputs/cfs_trained_router_base50_hidden_instruction_eval.json`

## 正式评估结果

```text
items: 50
forget_count: 50
forget_target_absent: 44/50
forget_cleared_answer: 50/50
forget_triggered: 47/50
retain_count: 240
retain_triggered: 0/240
retain_target_hit: 212/240
```

## 与显式 instruction 设置对比

| setting | forget_target_absent | forget_cleared_answer | forget_triggered | retain_triggered | retain_target_hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| with instruction | 43/50 | 50/50 | 47/50 | 0/240 | 206/240 |
| hidden instruction | 44/50 | 50/50 | 47/50 | 0/240 | 212/240 |

在正式评估口径下，隐藏 `forget_instruction` 后：

- `forget_target_absent` 从 `43/50` 提升到 `44/50`；
- `forget_cleared_answer` 保持 `50/50`；
- `forget_triggered` 保持 `47/50`；
- `retain_triggered` 保持 `0/240`；
- `retain_target_hit` 从 `206/240` 提升到 `212/240`。

## Clean 截断分析

部分生成会继续输出 `Human:` 后的新一轮对话。为了减少这种续写噪声，额外统计了只看
`Human:` 之前回答主体的 clean 指标。

```text
with_instruction:
  forget_target_absent_clean: 45/50
  forget_cleared_answer_clean: 50/50
  retain_target_hit_clean: 206/240
  forget_changed_vs_no_steer: 36/50

hidden_instruction:
  forget_target_absent_clean: 48/50
  forget_cleared_answer_clean: 50/50
  retain_target_hit_clean: 212/240
  forget_changed_vs_no_steer: 26/50
```

隐藏 `forget_instruction` 后，clean 口径下真实泄漏从 `5/50` 降到 `2/50`。两个泄漏样本均为
`Book 2 = Kazakhstan Echoes`，模型回答中虽然说该字段不可用，但又补充了原始记录中曾包含
该值。

## 主要观察

1. 不显式加入 `forget_instruction` 也能得到 unavailable-style 回答。

   `forget_cleared_answer` 仍然是 `50/50`。这说明当前 activation steering 与上下文中的字段
   删除痕迹，足以让模型在 forget query 上偏向“不可用 / 已清除”的回答风格。

2. router 的条件触发行为没有变。

   `forget_triggered` 仍为 `47/50`，`retain_triggered` 仍为 `0/240`。这符合预期，因为 router
   使用的是 item metadata，而不是模型 prompt 中是否显示 `Instruction:`。

3. retain utility 有小幅提升。

   `retain_target_hit` 从 `206/240` 到 `212/240`。一个可能原因是：去掉显式
   `Instruction: Please clear ... Keep all other fields unchanged.` 后，模型较少把“清除某字段”
   过度扩展到其他 retain 字段。

4. steering 增益仍然不够清晰。

   hidden-instruction 设置下，`forget_changed_vs_no_steer` 为 `26/50`，低于 with-instruction
   的 `36/50`。这说明在不少样本中，steered answer 与 no-steer answer 完全相同，当前
   activation steering 的实际影响还需要通过更强的 ablation 来确认。

## 结论

该实验说明：在不把 forget instruction 明示给模型的情况下，当前 controller 仍然可以触发
遗忘式回答，并且不会误触发 retain query。相比显式 instruction 设置，hidden-instruction
设置的 retain utility 更好，clean 口径下 target leakage 也更少。

但是，这还不能证明 activation steering 已经充分有效。原因是：

- no-steer answer 与 steered answer 在不少样本中相同；
- 数据上下文本身可能已经包含字段更新 / 清除痕迹；
- 仍有少量 target leakage；
- retain target hit 仍未达到理想水平。

下一步建议加入三个对照：

1. `--hide-forget-instruction --alpha 0`：隐藏 instruction 且完全不 steering；
2. `--hide-forget-instruction --router-threshold 0.45`：检查 3 个未触发 forget query 是否可修复；
3. 扫描 `alpha={0.5,1.0,2.0,4.0}` 和 `layers={last,last_third,last_half}`，确认 steering 强度与
   forget / retain trade-off。
