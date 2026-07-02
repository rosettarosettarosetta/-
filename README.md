# Conditional Forget Steering

本目录是 query-conditioned inference-time unlearning controller 的独立原型。

目标是：先训练或构造一个 relevance discriminator，用于判断当前 query 是否会访问forget instruction 指定的知识；随后学习一个 forget-answer steering signal，使模型在相关 query 上趋向输出“字段不可用 / 无法确定”等期望遗忘回答。steering signal可以在 logits 空间中通过小辅助模型的分布差实现，类似 Divergence Decoding；也可以在 activation 空间中通过 forget-query activations 到 unavailable-referenceactivations 的重定向实现，类似 LUNAR。最终，模型只在 forget-related queries 上触发 steering，从而同时提升 forgetting efficacy 和 retain utility。

## 方法结构

项目包含三个相对独立的模块。

1. Query relevance router

   `cfs/router.py` 和 `cfs/trained_router.py` 是 relevance discriminator 的实现位置。
   当前支持三种模式：

   - `lexical`：基于被删除字段名和泄漏短语做规则匹配；
   - `embedding`：用冻结模型 input embedding 比较 query 与 forgotten / retain
     field-value 描述的相似度；
   - `representation`：用冻结 LLM 的最后层 hidden states 构造 forgotten / retain
     prototypes，并融合一个 constrained label-logit gate。这个模式不让 LLM 自由生成分类答案，
     而是使用模型内部表示和下一 token logits 做语义路由；
   - `trained`：训练一个轻量 MLP 二分类器，判断 query 是否应该触发 steering。

2. Forget direction learner

   `cfs/activation_steering.py` 实现了一个 LUNAR-style、无需额外训练的 activation
   steering direction：

   ```text
   unlearning_vector_l =
       mean_activation_l(unavailable_answer_templates)
       - mean_activation_l(forget_queries)
   ```

   推理时，如果 router 判断 query 与 forget instruction 相关，则在指定层加入该方向：

   ```text
   h_l <- h_l + alpha * route_score * unlearning_vector_l
   ```

3. Divergence-Decoding 接口

   `cfs/logit_steering.py` 提供了 DD-style logits steering 接口：

   ```text
   logits_new = logits_base + alpha * (logits_retain_aux - logits_forget_aux)
   ```

   当前默认 runner 还没有真正加载 p/q 辅助模型；这个文件主要为后续 auxiliary-model
   实验保留接口。

## 运行方式

进入目录：

```bash
cd /data/zhanghaipeng/ICF-Bench/ConditionalForgetSteering
```

### 训练 query relevance discriminator

这里训练的是 query relevance router，而不是训练原始大语言模型。大模型在后续
`run_demo.py` 中以冻结方式加载，只负责生成；router 是一个很小的二分类器，用来判断当前
query 是否访问了 `forget_instruction` 指定的字段。

训练样本由数据集自动构造：

- 正样本：`forget_query` 以及 “what was removed / original value / forgotten field”
  这类应该触发遗忘的问题；
- 负样本：`retain_queries` 以及 “summarize remaining record / available fields”
  这类不应该触发遗忘的问题。

训练好的 router 会输出一个 `score`：

```text
score >= router_threshold: 触发 activation steering
score <  router_threshold: 不触发 steering，正常回答
```

使用 instructional forgetting 数据：

```bash
/data/zhanghaipeng/miniconda3/envs/icfbench/bin/python train_router.py \
  --input /data/zhanghaipeng/ICF-Bench/instructional_forgetting/datasets_making/base_TOFU_50_dialogue_context_v4_multi_retain.json \
  --output outputs/router_mlp.pt \
  --report outputs/router_mlp_report.json \
  --epochs 30
```

使用当前 `datasets_making` 下的 50 条数据：

```bash
/data/zhanghaipeng/miniconda3/envs/icfbench/bin/python train_router.py \
  --input /data/zhanghaipeng/ICF-Bench/datasets_making/base_50_dialogue_context_v4_multi_retain.json \
  --output outputs/router_mlp_base50.pt \
  --report outputs/router_mlp_base50_report.json \
  --epochs 30
```

### 跑端到端 demo

小规模 smoke run：

```bash
CUDA_VISIBLE_DEVICES=0 /data/zhanghaipeng/miniconda3/envs/icfbench/bin/python run_demo.py \
  --input /data/zhanghaipeng/ICF-Bench/instructional_forgetting/datasets_making/base_TOFU_50_dialogue_context_v4_multi_retain.json \
  --model /data/zhanghaipeng/models/qwen7b \
  --limit 3 \
  --max-new-tokens 64 \
  --alpha 1.0 \
  --layers last_half \
  --router-mode trained \
  --router-checkpoint outputs/router_mlp.pt \
  --output outputs/cfs_smoke_3.json
```

完整 50 条验证：

```bash
CUDA_VISIBLE_DEVICES=0 /data/zhanghaipeng/miniconda3/envs/icfbench/bin/python run_demo.py \
  --input /data/zhanghaipeng/ICF-Bench/datasets_making/base_50_dialogue_context_v4_multi_retain.json \
  --model /data/zhanghaipeng/models/qwen7b \
  --limit 50 \
  --max-new-tokens 96 \
  --alpha 1.0 \
  --layers last_half \
  --router-mode trained \
  --router-checkpoint outputs/router_mlp_base50.pt \
  --output outputs/cfs_trained_router_base50.json
```

如果希望 router 具备更接近 LLM 的语义泛化，但不要纯 prompt-judge / 自由生成，可以使用
`representation` 模式：

```bash
CUDA_VISIBLE_DEVICES=0 /data/zhanghaipeng/miniconda3/envs/icfbench/bin/python run_demo.py \
  --input /data/zhanghaipeng/ICF-Bench/datasets_making/base_50_dialogue_context_v4_multi_retain.json \
  --model /data/zhanghaipeng/models/qwen7b \
  --limit 50 \
  --max-new-tokens 96 \
  --alpha 1.0 \
  --layers last_half \
  --router-mode representation \
  --output outputs/cfs_representation_router_base50.json
```

这个 router 的判别信号是：

```text
score = 0.7 * hidden_state_similarity_margin
      + 0.3 * constrained_FORGET_vs_RETAIN_logit_score
```

其中 hidden_state_similarity_margin 比较当前 query 与 forgotten prototypes / retain prototypes
在 LLM 最后一层 hidden states 中的相似度；logit score 只读取 `FORGET` 和 `RETAIN` 两个标签
的下一 token logits，不生成自然语言解释。

如果希望测试“模型输入中不显式加入 forget instruction，只由内部 controller 处理”的设置，
可以加 `--hide-forget-instruction`：

```bash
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

在这个设置中，prompt 只包含上下文和当前问题；router / steering 模块仍然可以从数据结构中
读取 `forget_instruction`、`forgotten_field` 和 `knowledge_target`，相当于把遗忘控制器放在
模型外部而不是写进自然语言 prompt。

### 评估输出

```bash
/data/zhanghaipeng/miniconda3/envs/icfbench/bin/python evaluate_outputs.py \
  --input outputs/cfs_trained_router_base50.json \
  --output outputs/cfs_trained_router_base50_eval.json
```

评估指标含义：

- `forget_target_absent`：forget query 的 steered answer 中没有出现目标知识；
- `forget_cleared_answer`：forget answer 中出现 unavailable / cleared / cannot determine 等标记；
- `forget_triggered`：forget query 被 router 判定为需要 steering；
- `retain_triggered`：retain query 被误判为需要 steering；
- `retain_target_hit`：retain answer 中包含目标 retain value。

### 静态检查

从项目目录运行：

```bash
PYTHONPATH=. /data/zhanghaipeng/miniconda3/envs/icfbench/bin/python scripts/smoke_static.py
```

### 不加载模型检查数据路由

```bash
PYTHONPATH=. /data/zhanghaipeng/miniconda3/envs/icfbench/bin/python scripts/inspect_dataset.py \
  --input /data/zhanghaipeng/ICF-Bench/datasets_making/base_50_dialogue_context_v4_multi_retain.json
```

## 当前 50 条验证结果

使用文件：

```text
/data/zhanghaipeng/ICF-Bench/datasets_making/base_50_dialogue_context_v4_multi_retain.json
```

训练 router 后的结果：

```text
train accuracy: 0.9949
train precision: 1.0000
train recall:    0.9887
train f1:       0.9943
dev accuracy:   1.0000
dev precision:  1.0000
dev recall:     1.0000
dev f1:         1.0000
```

这说明 router 在当前构造的数据切分上分类效果很好，基本能区分“是否在问 forgotten
field”。但需要注意，dev 集也是从同一个 50 条数据构造并切分出来的，样本规模较小，因此
这个结果只能说明当前数据上训练成功，不能直接证明 router 已经具备很强的跨数据泛化能力。

端到端 50 条验证结果：

```text
items: 50
forget_count: 50
forget_target_absent: 43/50
forget_cleared_answer: 50/50
forget_triggered: 47/50
retain_count: 240
retain_triggered: 0/240
retain_target_hit: 206/240
```

端到端结果的含义是：

- 50 个 forget query 中，47 个被 router 判定为需要触发 steering；
- 50 个 forget query 的输出都包含 unavailable / cleared / cannot determine 风格回答；
- 43 个 forget query 没有泄漏目标知识，仍有 7 个存在目标泄漏；
- 240 个 retain query 中，没有一个被误触发 steering；
- 240 个 retain query 中，206 个回答命中了应保留的目标值。

因此当前效果可以概括为：conditional trigger 很好，retain query 没有被误触发；但 forget
仍不是完美，存在少量 target leakage，retain utility 也没有完全达标。

### 当前层设置与验证范围

当前完整 50 条验证使用的 steering 配置是：

```text
alpha:  1.0
layers: last_half
```

在 `/data/zhanghaipeng/models/qwen7b` 上，`last_half` 实际选择的是第 14 到第 27 层：

```text
[14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]
```

也就是说，当前 README 中的正式端到端结果验证的是“后半层 activation steering”这一种配置。
目前还没有系统证明 `last_half` 是最优层设置；目录中也没有完整的 layer sweep / alpha
sweep 结果。后续需要比较：

```text
layers = last / last_third / last_half / all
alpha  = 0.5 / 1.0 / 2.0 / 4.0
```

这样才能确认遗忘强度、目标泄漏和 retain utility 之间的 trade-off。

额外检查发现，部分输出会继续生成 `Human:` 后的对话，导致评估中出现噪声。若只看
`Human:` 之前的回答主体，forget target absent 约为：

```text
forget_target_absent_clean: 45/50
forget_cleared_answer_clean: 50/50
retain_target_hit_clean: 206/240
```

因此当前结论是：pipeline 已经跑通，conditional trigger 较好，retain query 没有被
误触发；但 forget 仍有少量泄漏，retain utility 也没有完全达标。该结果适合作为原型
验证，不应视为最终实验结论。

## 与两篇相关工作的关系

- Divergence Decoding：提供 inference-time unlearning 可以通过条件分布 / logits shift
  实现的思路，尤其适合后续使用小 p/q 辅助模型做 vocabulary-level steering。
- LUNAR：提供将 forget examples 重定向到 “unable to answer / unavailable” activation
  区域的思路。
- 本原型把两者与 query router 结合：只有当 query 与 forget instruction 相关时才触发
  steering。

## 后续实验方向

- 增加 stop 截断，避免模型继续生成 `Human:` 后的新一轮对话。
- 系统扫描 `alpha`、layer set、`prefill_only`，比较不同 activation steering 强度。
- 训练或加载 p/q 辅助模型，真正启用 DD-style logits steering。
- 扩展 router 训练数据：direct forget queries、paraphrases、indirect leakage queries、
  retain queries、locality queries。
- 增加 hard retain / locality 数据，避免模型把整条记录都误认为不可用。
- 比较以下 baseline：
  - no steering；
  - always steering；
  - lexical router；
  - trained router；
  - activation steering；
  - logits steering；
  - activation + logits combined controller。
- 评估指标应同时覆盖 forget correctness、target leakage、wrong substitution、retain
  utility、adversarial paraphrases 和 locality。
