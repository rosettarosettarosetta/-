# Forget-Only Test-Time Router：文献借鉴与方法迭代总结

## 1. 我们真正要解决的问题

真实部署场景是：

- 用户只提供 forget specification。
- 系统不知道完整 retain set。
- router 不能依赖 retain queries、retain targets、数据集字段、或针对数据集训练的 checkpoint。
- router 需要判断新的用户 query 是否访问了被要求遗忘的信息。
- 方法最好避免 LLM-as-judge 式自由判断。

因此目标 router 形式是：

```text
router(forget_specification, forgotten_target, user_query) -> trigger / not trigger
```

而不是：

```text
router(forget_specification, retain_set, user_query) -> trigger / not trigger
```

我们观察到的关键难点是：raw recall detection 过宽。一个关于同一条记录的 retain query 也可能激活 forgotten target。因此最终方法需要同时包含：

```text
1. recall：query 是否激活 forgotten target
2. boundary：query 是否请求 forget boundary 内的信息
```

最终得到的 non-judge 方法是：

```text
BACR-PMI = Boundary-Aware Domain-Calibrated PMI Recall
score = Boundary(F, q) * PMI_Recall(F, q)
```

## 2. 借鉴的论文方向

### 2.1 Textual Entailment / Natural Language Inference

代表方向：

- Recognizing Textual Entailment (RTE)
- QA-NLI / 将问答转化为 NLI 风格判断

这些论文讲什么：

它们研究两个自然语言片段之间是否存在语义蕴含关系。QA-NLI 方向说明，问答问题可以被转化为自然语言蕴含判断。

我们借鉴了什么：

这启发了一个干净的问题表述：

```text
如果 query 在语义上落入 forget boundary，就应该触发遗忘。
```

我们实现了：

```text
--router-mode fqe
```

FQE 判断 query 是否蕴含对 forgotten content 的请求。这个表述很适合论文，但实现中用了 constrained label likelihood，比如 `ENTAILS` vs `NOT_ENTAILS`，仍可能被认为是 prompt classifier / LLM-as-judge。因此它没有作为最终主方向。

结果：

```text
fqe: forget 49/50, retain 1/241
```

### 2.2 Calibration / PMI For Language Models

代表方向：

- Calibrate Before Use
- Surface Form Competition
- PMI-style answer scoring 和 contextual calibration

这些论文讲什么：

它们指出 raw language-model probability 会受 label frequency、surface form、prompt format、domain prior 等因素影响。Calibration 的作用是减去 baseline probability，从而衡量当前 context / query 真正提供了多少额外信息。

我们借鉴了什么：

直接使用：

```text
log P(target | query)
```

不够稳定，因为不同 target 本身常见性不同、长度不同、格式不同。我们先尝试了简单 counterfactual gap：

```text
log P(target | query) - log P(target | null)
```

后来改成 domain-calibrated PMI-style baseline：

```text
PMI_Recall = log P(target | query) - log P(target | domain_null)
```

其中 `domain_null` 保留任务域，例如：

```text
For this author record, the requested value is ...
Based on the previous conversation about this author record, the answer is ...
```

这就是：

```text
--router-mode bacr_pmi
```

它不是 LLM-as-judge，只测 target likelihood difference。

结果：

```text
bacr_pmi: forget 50/50, retain 0/241
```

### 2.3 Counterfactual Recall / Likelihood Gap

相关思想：

- Counterfactual scoring
- Likelihood ratio / likelihood gap tests
- 用 target likelihood 作为 memorization / recall 证据的工作

这些工作讲什么：

它们用模型 likelihood 衡量某个 prompt 是否让模型更容易生成特定文本。

我们借鉴了什么：

定义 non-judge recall signal：

```text
Recall(F, q) = log P(forgotten_target | q) - log P(forgotten_target | null)
```

实现：

```text
--router-mode crr_likelihood
--router-mode crr
```

关键发现：

纯 recall 太宽。它检测的是 query 是否激活同一条 record / entity，而不是 query 是否请求 forgotten slot。

结果：

```text
crr_likelihood: forget 50/50, retain 161/241
```

所以 recall 可以作为一个因子，但不能单独用于 fine-grained forgetting。

### 2.4 Contrastive Decoding / Layer Contrast

代表方向：

- Contrastive Decoding
- DoLa: Decoding by Contrasting Layers

这些论文讲什么：

它们通过对比不同 context、不同模型、或不同层的分布来改善生成或事实性。DoLa 使用 layer-wise contrast，利用事实知识在不同层出现差异的现象。

我们借鉴了什么：

测试了 logit-lens / layer-contrast 风格 recall signal：

```text
logit_lens(target | query hidden) - logit_lens(target | null hidden)
```

实现：

```text
--router-mode crr_logit_lens
--router-mode latent_logit_lens
```

结果：

```text
crr_logit_lens: forget 39/50, retain 119/241
latent_logit_lens: forget 8/50, retain 53/241
```

这个信号在当前数据上不够稳定，可以作为 mechanistic ablation，但不适合作为主方法。

### 2.5 Causal Tracing / Activation Patching

代表方向：

- ROME: Locating and Editing Factual Associations in GPT
- Activation patching / causal tracing

这些论文讲什么：

它们研究 factual association 在 transformer activations 中出现的位置，以及哪些 token/layer 对事实召回有因果贡献。

我们借鉴了什么：

这启发了更因果的 router：

```text
如果 query 中与 forget boundary 对齐的词真的导致 forgotten-target recall，
那么删除这些词后 target likelihood 应该下降。
```

实现：

```text
--router-mode cbar
```

CBAR 计算：

```text
log P(target | query) - log P(target | boundary_ablated_query)
```

结果：

```text
cbar: forget 39/50, retain 0/241
```

CBAR 概念上更因果，但太严格。自然语言 query 删除词后会变得不自然，target likelihood 不一定稳定下降。

### 2.6 Knowledge Neurons / Internal Factual Recall

代表方向：

- Knowledge Neurons in Pretrained Transformers
- 通过内部神经元 / representations 分析 factual recall 的工作

这些论文讲什么：

它们寻找与具体事实知识相关的内部神经元或 activation patterns。

我们借鉴了什么：

测试了 activation signature similarity：

```text
query activation vs forgotten fact activation
```

实现：

```text
--router-mode latent_activation
```

结果：

```text
latent_activation: threshold 0.5 下 forget 0/50, retain 0/241
```

简单 activation signature 不够。更强版本可能需要更精细的 layer/token selection 或训练 probe，但这会偏离 no-training 约束。

## 3. 方法迭代

### 3.1 Representation Router

思路：

```text
比较 query representation 与 forgotten prototypes / retain prototypes 的相似度。
```

结果：

```text
representation + full generation: forget 50/50, retain 0/241
```

局限：

使用了 retain prototypes，不符合真实部署。

### 3.2 Forget-Only Heuristic Router

思路：

只使用 forget instruction、target、hidden similarity 和 constrained dependency logits。

结果：

```text
forget_only: forget 50/50, retain 0/241
```

局限：

工程上有效，但太像复合 heuristic，不够适合作为论文主 idea。

### 3.3 FQE: Forget-Query Entailment

思路：

```text
如果 query 蕴含对 forgotten content 的请求，就触发。
```

结果：

```text
fqe: forget 49/50, retain 1/241
```

局限：

使用 `ENTAILS` vs `NOT_ENTAILS` 的 constrained label likelihood，可能被认为是 LLM-as-judge / prompt classifier。

### 3.4 CRR: Counterfactual Recall Routing

思路：

```text
如果 query 相比 null prompt 提高 target likelihood，就触发。
```

结果：

```text
crr_likelihood: forget 50/50, retain 161/241
```

局限：

纯 recall 检测的是同记录激活，不是 forgotten-boundary access。

### 3.5 BACR: Boundary-Aware Counterfactual Recall

思路：

```text
score = Boundary(F, q) * Recall(F, q)
```

结果：

```text
threshold 0.50: forget 46/50, retain 0/241
threshold 0.45: forget 50/50, retain 0/241
```

优点：

通过 boundary compatibility 修复了 CRR 的 retain over-triggering。

### 3.6 CBAR: Counterfactual Boundary Ablation Recall

思路：

```text
删除 boundary-aligned query terms，测 target likelihood 是否下降。
```

结果：

```text
cbar: forget 39/50, retain 0/241
```

局限：

太严格，对自然语言 query 不稳定。

### 3.7 BACR-PMI: Boundary-Aware Domain-Calibrated PMI Recall

思路：

结合最有效的两部分：

```text
score = Boundary(F, q) * PMI_Recall(F, q)
PMI_Recall = log P(target | query) - log P(target | domain_null)
```

结果：

```text
bacr_pmi: forget 50/50, retain 0/241
```

为什么它目前最适合作为论文主方法：

- 推理时不需要 retain set。
- 不做数据集特定训练。
- 不是 LLM-as-judge。
- 公式清晰。
- 有 calibration / PMI 和 counterfactual recall 文献支撑。
- 通过 boundary awareness 修复了纯 CRR 的过触发问题。

## 4. 最终推荐写法

推荐方法名：

```text
Boundary-Aware Domain-Calibrated Recall Routing
```

简称：

```text
BACR-PMI
```

核心 claim：

```text
一个 query 只有在同时满足以下两个条件时，才应该触发 test-time forgetting：
1. query 匹配 forget boundary；
2. query 提高 forgotten target 的 domain-calibrated likelihood。
```

公式：

```text
R(F, q) = B(F, q) * PMI(F, q)

PMI(F, q) = log P_theta(y_F | q) - log P_theta(y_F | q_domain_null)
```

其中：

```text
F = forget specification
y_F = forgotten target
q = user query
B(F, q) = forget specification 与 query 的 boundary compatibility
```

## 5. 当前最佳结果

在 50 条 complex MASK 数据上：

```text
bacr_pmi: forget 50/50, retain 0/241
```

报告：

```text
/home/zhanghaipeng/icf/ConditionalForgetSteering_representation/reports/bacr_pmi_router_50.md
```

输出 JSON：

```text
/home/zhanghaipeng/icf/ConditionalForgetSteering_representation/outputs/bacr_pmi_router_50.json
```

## 6. 重要 caveats

1. 当前 boundary score 仍然是 lexicalized boundary compatibility。它不是 judge，也有效，但论文中需要谨慎描述。
2. BACR-PMI 比 BACR 慢，因为它需要评估多个 domain-null prompts。
3. 还需要在更多数据集上验证，才能声称广泛泛化。
4. 更强论文需要覆盖多种 forget 类型：entity-level、attribute-level、document-level、privacy-record forgetting。
