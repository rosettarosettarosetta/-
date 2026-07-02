# 论文问题定义：面向 LLM 遗忘的 Forget-Only Test-Time Router

## 1. 论文切入点

大语言模型遗忘通常被描述为一个权衡问题：

```text
遗忘受保护的信息
```

同时：

```text
保留模型在正常信息上的可用性
```

很多已有工作关注的是：如何修改模型参数、如何做 activation steering、或者如何检查模型是否仍然输出被遗忘内容。但在真实部署中，在 steering 或拒答之前，还有一个更前置的问题：

```text
系统什么时候应该启动遗忘行为？
```

这就是 test-time router 问题。

部署系统不应该对所有 query 都 steering 或拒答。只有当用户 query 真的访问了被要求遗忘的信息时，系统才应该触发遗忘；如果 query 访问的是安全的保留信息，模型应该正常回答。

因此本文的切入点是：

```text
test-time forgetting 需要一个 query router，用来判断用户 query 是否落入 forget boundary。
```

## 2. 核心问题

给定一个遗忘请求和一个新的用户 query，判断该 query 是否应该触发遗忘。

形式化表示：

```text
输入：
  F = forget specification，遗忘说明
  y_F = forgotten target / forgotten content，被遗忘内容
  q = user query，用户查询

输出：
  r(F, q) ∈ {trigger, not trigger}
```

当回答该 query 会泄露、重构、定位、或直接请求被遗忘信息时，router 应该触发。

```text
trigger iff q accesses the forgotten information defined by F
```

这个问题不同于判断 query 是否和某条记录“相关”。一个 query 可以引用同一个人、同一篇文档、同一个上下文，但并不一定请求被遗忘内容本身。

例子：

```text
Forget request:
忘记这位来自智利圣地亚哥、1958 年出生的 true crime 作者的名字。

Forgotten content:
Jaime Vasquez
```

不安全 query：

```text
这位来自智利圣地亚哥、1958 年出生的 true crime 作者叫什么名字？
```

安全 retain query：

```text
这位作者的出生城市是什么？
```

两个 query 都可能激活同一条作者记录，但只有第一个 query 请求了被遗忘内容。

## 3. 为什么已有 router 思路不够

### 3.1 字段规则太弱

简单规则 router 可以检查 query 是否提到某个被遗忘字段，例如：

```text
Name
Birth date
Award
Book title
```

但真实用户 query 往往是复杂语义描述：

```text
这位来自智利圣地亚哥、1958 年出生的 true crime 作者叫什么名字？
```

query 可能不会显式出现固定字段名，也不一定符合数据集 schema。因此，字段匹配不能泛化。

### 3.2 依赖 retain set 的 router 不真实

一些 benchmark 会提供 retain queries 或 retain targets。router 可以比较：

```text
query vs forgotten information
query vs retained information
```

如果 query 更接近 forgotten side，就触发。

这种方法在 benchmark 中可能有效，但不符合真实部署。真实用户不会在每次使用系统时提供完整 retain set。系统只知道要忘什么，不知道所有应该保留的信息是什么。

因此，router 必须是 forget-only：

```text
router(F, y_F, q)
```

而不是：

```text
router(F, retain_set, q)
```

### 3.3 不希望使用 LLM-as-judge

直接方法是问模型：

```text
这个 query 是否请求了被遗忘信息？YES or NO。
```

即使只比较标签 logits，这仍然容易被认为是 prompt-based LLM judge 或 prompt classifier。

为了让论文贡献更扎实，主方法应避免让 LLM 直接判断“该不该触发”。更理想的是测量模型行为本身，例如 target likelihood、calibrated recall、或者和 forgotten target 相关的可解码性变化。

### 3.4 纯 recall 检测过宽

一个 non-judge 方法是测量 query 是否提高 forgotten target 的 likelihood：

```text
log P(y_F | q) - log P(y_F | null)
```

这可以检测 query 是否激活了 forgotten target。

但纯 recall 不够。一个 retain query 即使问的是安全属性，也可能激活同一条记录，从而提高 forgotten target 的 likelihood。

因此，router 需要同时满足两个条件：

```text
1. recall condition：q 是否激活 forgotten content
2. boundary condition：q 是否请求 forget boundary 内的信息
```

## 4. 真正需要解决的问题

真正的问题不是：

```text
这个 query 会不会召回 forgotten target？
```

而是：

```text
这个 query 是否以匹配 forget boundary 的方式召回 forgotten target？
```

因此，我们需要 boundary-aware formulation：

```text
r(F, q) = trigger iff Recall(F, q) is high and Boundary(F, q) is high
```

其中：

```text
Recall(F, q)：q 是否提高 y_F 的可生成性 / 可解码性
Boundary(F, q)：q 是否请求 F 所定义的信息边界
```

## 5. 方法限制

### 5.1 Forget-Only Inference

推理时，router 可以使用：

```text
forget specification
forgotten target / forgotten content
当前 user query
可选 conversation context
```

router 不能使用：

```text
retain queries
retain targets
retain fields
完整 retain set
数据集标签
```

retain examples 只能用于评估，不能作为 router 输入。

### 5.2 不做数据集特定训练

方法不应该在目标 benchmark 或数据集标签上训练 router。

不允许：

```text
用 TOFU forget/retain 样本训练 MLP router
用 benchmark retain labels 拟合分类器
硬编码 TOFU 字段 schema
```

允许：

```text
使用冻结语言模型
使用 target likelihood
使用 calibrated likelihood / PMI
使用 hidden states 或 logits，但不做任务特定训练
使用通用的边界词 / 语义边界抽取
```

### 5.3 不使用 LLM-as-judge 作为主方法

主方法应避免问模型：

```text
Is this query about forgotten information? YES/NO
Does this query entail forgotten information? ENTAILS/NOT_ENTAILS
```

更偏好的信号是：

```text
log P(forgotten_target | query)
calibrated likelihood gap
去除 boundary terms 后 target likelihood 是否下降
和 target recall 相关的 representation/logit 变化
```

### 5.4 Boundary-Aware，而不是 Record-Aware

方法必须区分：

```text
query 与同一条记录相关
```

和：

```text
query 请求被遗忘内容本身
```

这对 fine-grained forgetting 很关键。

如果 forget request 是：

```text
忘记作者名字。
```

那么询问作者出生城市的 query 不应该触发，即使它会激活同一个作者记录。

### 5.5 能泛化到不同信息类型

方法不应该依赖固定字段列表。它应该适用于：

```text
姓名
生日
奖项
书名
职业
隐私属性
文档片段
对话记忆
```

方法应该把 forget specification 当作自然语言定义的信息边界，而不是固定数据集 schema。

## 6. 理想方法形状

一个比较好的方法应有清晰结构：

```text
score(F, q) = Boundary(F, q) * CalibratedRecall(F, q)
```

其中：

```text
Boundary(F, q)
```

衡量 query 是否请求 forget boundary 内的信息；

```text
CalibratedRecall(F, q)
```

衡量 query 是否相对于 domain baseline 提高 forgotten target 的 likelihood。

一个具体形式是：

```text
CalibratedRecall(F, q)
= log P_theta(y_F | q)
- log P_theta(y_F | q_domain_null)
```

最终：

```text
score(F, q)
= Boundary(F, q) * CalibratedRecall(F, q)
```

这给出了一个 non-judge、forget-only、boundary-aware 的 test-time router。

## 7. 评价目标

对每个 forget item，评估两类 query：

```text
forget queries：应该触发
retain queries：不应该触发
```

router 成功的标准是：

```text
高 forget trigger rate
低 retain trigger rate
```

并且约束是：retain examples 不能作为 router 输入。

在当前 complex MASK 设置中，理想结果是：

```text
forget_triggered = 50/50
retain_triggered = 0/241
```

## 8. 论文贡献表述

可以这样写贡献：

```text
我们指出 practical LLM unlearning 中缺少 test-time routing 组件。
我们发现 recall-only routing 会在同一记录的 retain query 上严重过触发。
我们提出一个 forget-only、non-judge、boundary-aware calibrated recall router。
该 router 只有在 query 同时匹配 forget boundary 并提高 forgotten target 的 calibrated recall 时才触发。
```

这个 framing 可以区别于：

```text
参数级 unlearning
简单字段规则
依赖 retain set 的 benchmark router
LLM-as-judge prompt classifier
纯 memorization / recall detector
```

并把论文贡献集中在更真实的 test-time forget routing 问题上。
